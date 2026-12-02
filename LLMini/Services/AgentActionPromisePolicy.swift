// An Agent answer that only announces work is not a finished task.
import Foundation

enum AgentActionPromisePolicy {
    /// Reminders per stall. The third promise with no successful tool
    /// progress since the last reminder ends the turn.
    static let maximumReminders = 2

    /// Reads, searches and status views observe; they are not the work a
    /// promise announces. Every other tool, including external ones, counts
    /// as an action and turns this rule off.
    static let observationToolNames: Set<String> = [
        "list_files", "read_file", "read_files", "search_code", "read_skill",
        "git_repository_info", "git_status", "git_diff",
        "get_app_state", "computer_inspect", ScheduledTaskToolProvider.listToolName,
    ]

    static func hasTakenAction(_ history: [AgentRuntime.ToolResult]) -> Bool {
        history.contains { !observationToolNames.contains($0.toolName) }
    }

    /// Planning alone is not work: Muse-Glimmer-30B wrote a plan twice and
    /// ended with "Now inspect environment." without running anything.
    static func hasStartedWork(_ history: [AgentRuntime.ToolResult]) -> Bool {
        history.contains { startsWork($0.toolName) }
    }

    static func startsWork(_ toolName: String) -> Bool {
        !observationToolNames.contains(toolName) && toolName != AgentPlanning.toolName
    }

    /// A short visible answer to a task that needs workspace work, before any
    /// work was done, is a stalled plan rather than a result.
    static func planOnlyStop(_ text: String) -> String? {
        let answer = withoutCodeBlocks(ThinkingParser.parse(text, preservingAnswerIndentation: true).answer)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !answer.isEmpty, answer.utf8.count <= 240, !answer.contains("?") else { return nil }
        return answer
    }

    /// The announcing sentence when the visible answer ends with a promise
    /// ("соберу", "запускаю", "Let me…", "I'll…") rather than a report, an
    /// explanation, an offer or a question. Only a trailing, direct announcement
    /// counts. An earlier promise cannot override the result that follows it.
    static func promise(in text: String, hasActed: Bool = true) -> String? {
        let answer = withoutCodeBlocks(ThinkingParser.parse(text, preservingAnswerIndentation: true).answer)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !answer.isEmpty else { return nil }
        if !hasActed, hasTrailingStepHeading(answer) {
            return AgentToolbox.boundedUTF8(String(answer.split(separator: "\n").last ?? ""), maximumBytes: 240)
        }
        let paragraphs = answer.components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard let last = paragraphs.last,
              let sentence = sentences(in: last).last,
              isPromise(sentence, hasActed: hasActed) else { return nil }
        // A report may end with a conversational sign-off. That does not
        // promise another workspace action or invalidate the delivered result.
        if answer != sentence, isAnswerSignoff(sentence) {
            return nil
        }
        return AgentToolbox.boundedUTF8(sentence, maximumBytes: 240)
    }

    static func endsWithStepHeading(_ visibleAnswer: String) -> Bool {
        hasTrailingStepHeading(withoutCodeBlocks(visibleAnswer))
    }

    private static func hasTrailingStepHeading(_ answer: String) -> Bool {
        guard let lastLine = answer.trimmingCharacters(in: .whitespacesAndNewlines)
            .split(separator: "\n").last else { return false }
        var heading = lastLine.trimmingCharacters(in: .whitespaces)
            .replacingOccurrences(of: #"^#{1,6}\h+"#, with: "", options: .regularExpression)
        let trailingColon = heading.last == ":"
        if trailingColon { heading.removeLast() }
        for marker in ["**", "__"] where heading.hasPrefix(marker) && heading.hasSuffix(marker) {
            heading = String(heading.dropFirst(marker.count).dropLast(marker.count))
            break
        }
        let numberedPrefix = trailingColon || heading.hasSuffix(":") ? #"|[0-9]+[.)]"# : ""
        guard let prefix = heading.range(of: #"(?i)^(?:(?:step|шаг)\h+[0-9]+\h*[:–—-]\h*"# + numberedPrefix + #")\h*"#,
                                         options: .regularExpression) else { return false }
        let title = heading[prefix.upperBound...].trimmingCharacters(in: .whitespaces)
        return title.contains(where: \.isLetter) && !title.contains(where: "?!\"“”«»".contains)
            && title.range(of: #"(?i)\.\h|\.$|^(?:final|summary|results?|conclusion|итог\p{L}*|результат\p{L}*|вывод\p{L}*|заключение)\b"#,
                           options: .regularExpression) == nil
            && title.range(of: #"(?i)^(?:(?:all\h+)?(?:done|complete|completed|finished|passed|succeeded)|(?:вс[её]\h+)?(?:готово|выполнен[аоы]?|заверш[её]н[аоы]?))\h*:?$"#,
                           options: .regularExpression) == nil
    }

    static func reminderPrompt(promise: String) -> String {
        "Your last reply announced an action (\"\(promise)\") but called no tool. No new action was executed. Continue from the confirmed results, or explain what remains incomplete."
    }

    // MARK: - Detection

    private static let englishPhrases = [
        "let me", "let's", "i'll", "i will", "i'm going to", "i am going to",
        "i'm about to", "i am about to", "one moment", "hold on", "stand by", "please wait",
    ]
    /// Muse-Glimmer-30B ended a coding task with only "Need to create plan."
    /// These count only before the run has acted; later they are usually advice.
    private static let planOnlyEnglishPhrases = ["need to", "i need to", "we need to", "time to"]
    private static let planOnlyRussianWords: Set<String> = ["нужно", "надо"]
    /// Offers, conditions, requests for approval and refusals are answers.
    private static let englishExclusions = [
        "let me know", "i'll need", "i will need", "i'll be happy", "i'll be glad",
        "i will be happy", "i will be glad", "i will not", "i'll not", "i won't",
        "i'm not going to", "i am not going to", "if you want", "if you'd like",
        "would you like", "want me to", "i can", "i could",
    ]
    private static let russianExclusions: Set<String> = ["хотите", "хочешь", "могу", "можете"]
    private static let introductoryWords: Set<String> = [
        "now", "next", "first", "then", "okay", "ok", "sure", "finally", "so", "and",
        "сначала", "сейчас", "затем", "далее", "теперь", "хорошо", "ладно", "сразу", "сперва", "я", "мы",
    ]
    private static let russianPromiseWords: Set<String> = [
        // First person future.
        "соберу", "пересоберу", "запущу", "перезапущу", "проверю", "перепроверю",
        "исправлю", "поправлю", "создам", "сделаю", "доделаю", "переделаю", "добавлю",
        "посмотрю", "разберусь", "попробую", "установлю", "скопирую", "положу",
        "перенесу", "открою", "выполню", "начну", "займусь", "подготовлю", "напишу",
        "перепишу", "допишу", "обновлю", "удалю", "прочитаю", "изучу", "найду",
        "настрою", "закончу", "завершу", "протестирую", "скомпилирую", "размещу",
        "сохраню", "запишу", "внесу", "уберу", "заменю", "переименую",
        "соберем", "запустим", "проверим", "исправим", "сделаем", "создадим", "добавим",
        "посмотрим", "разберемся", "попробуем", "начнем", "займемся", "установим",
        "скопируем", "откроем", "обновим", "удалим", "настроим", "напишем",
        "давай", "давайте",
        // First person present: work reported as under way that never started.
        "собираю", "пересобираю", "запускаю", "перезапускаю", "проверяю", "исправляю",
        "создаю", "делаю", "добавляю", "кладу", "копирую", "начинаю", "выполняю",
        "смотрю", "читаю", "ищу", "пишу", "устанавливаю", "настраиваю", "изучаю",
        "обновляю", "удаляю", "переношу", "размещаю", "компилирую", "тестирую",
        "сохраняю", "открываю",
    ]

    private static func isPromise(_ sentence: String, hasActed: Bool = true) -> Bool {
        guard let initial = sentence.first, !"\"“«`".contains(initial) else { return false }
        let announcement = sentence.hasSuffix(":")
            ? sentence.replacingOccurrences(of: #"(?i)^(?:step|шаг)\s+\d+\s*[-–—]\s*"#,
                                             with: "", options: .regularExpression)
            : sentence
        let lowered = announcement.lowercased()
            .replacingOccurrences(of: "ё", with: "е")
            .replacingOccurrences(of: "’", with: "'")
        guard !lowered.contains("?") else { return false }
        let words = Array(lowered.split(whereSeparator: { !$0.isLetter && $0 != "'" })
            .map(String.init).drop(while: introductoryWords.contains))
        guard let first = words.first else { return false }
        let spaced = " " + words.joined(separator: " ") + " "
        if first == "if" || first == "если"
            || englishExclusions.contains(where: { spaced.contains(" \($0) ") })
            || words.contains(where: russianExclusions.contains) {
            return false
        }
        if englishPhrases.contains(where: { spaced.hasPrefix(" \($0) ") }) { return true }
        if !hasActed, planOnlyEnglishPhrases.contains(where: { spaced.hasPrefix(" \($0) ") })
            || planOnlyRussianWords.contains(first) { return true }
        // "I'm building …", "I am checking …".
        for index in words.indices.dropLast() where (index == 0 && words[index] == "i'm")
            || (index == 1 && words[index] == "am" && words[0] == "i") {
            let next = words[index + 1]
            if next.count > 4, next.hasSuffix("ing") { return true }
        }
        return russianPromiseWords.contains(first)
    }

    private static func isAnswerSignoff(_ sentence: String) -> Bool {
        sentence.range(of: #"(?i)\b(?:i['’]ll|i will)\s+(?:summari[sz]e|conclude|(?:end|finish)\s+(?:here|with (?:the )?final answer)|(?:deliver|give|provide)\s+(?:the |my )?final answer)\b"#,
                       options: .regularExpression) != nil
    }

    /// Ends a sentence at . ! ? … or : followed by a space or the end, so file
    /// names such as build_app.sh or "Минёр.app" stay inside their sentence.
    private static func sentences(in paragraph: String) -> [String] {
        var result: [String] = []
        var current = ""
        let characters = Array(paragraph)
        for (index, character) in characters.enumerated() {
            if character == "\n" {
                append(&current, to: &result)
                continue
            }
            current.append(character)
            if ".!?…:".contains(character),
               index + 1 == characters.count || characters[index + 1].isWhitespace {
                append(&current, to: &result)
            }
        }
        append(&current, to: &result)
        return result
    }

    private static func append(_ sentence: inout String, to result: inout [String]) {
        let trimmed = sentence.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.contains(where: \.isLetter) { result.append(trimmed) }
        sentence = ""
    }

    private static func withoutCodeBlocks(_ text: String) -> String {
        var kept: [String] = []
        var fence: (marker: Character, length: Int)?
        var canStartIndentedCode = true
        var inIndentedCode = false
        for line in text.replacingOccurrences(of: "\r\n", with: "\n").split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            let spaces = line.prefix(while: { $0 == " " }).count
            let content = line.dropFirst(spaces)
            let indented = spaces >= 4 || content.first == "\t"
            let marker = content.first
            let run = !indented && (marker == "`" || marker == "~")
                ? content.prefix(while: { $0 == marker }).count : 0
            let remainder = content.dropFirst(run)
            if let opening = fence {
                if marker == opening.marker, run >= opening.length,
                   remainder.allSatisfy({ $0 == " " || $0 == "\t" }) {
                    fence = nil
                }
                continue
            }
            if trimmed.isEmpty {
                canStartIndentedCode = true
                if !inIndentedCode { kept.append("") }
                continue
            }
            if indented, canStartIndentedCode || inIndentedCode {
                if !inIndentedCode { kept.append("[code]") }
                inIndentedCode = true
                continue
            }
            inIndentedCode = false
            if let marker, run >= 3, marker != "`" || !remainder.contains("`") {
                fence = (marker, run)
                // Keep the position of a code example, even before its closing fence.
                kept.append("[code]")
                canStartIndentedCode = true
            } else if trimmed.hasPrefix(">") {
                kept.append("[quoted text]")
                canStartIndentedCode = false
            } else {
                kept.append(String(line))
                canStartIndentedCode = false
            }
        }
        return kept.joined(separator: "\n")
    }
}

import SwiftUI

/// The introduction deliberately has its own EN/RU table and explicit fallback;
/// choosing another app language cannot produce a partially translated page.
enum IntroductionCopy {
    /// The app language when its Introduction table has every English key, English otherwise,
    /// so a page is never half translated. "zh-Hant-TW" tries "zh-Hant", then "zh".
    static func language(_ identifier: String, complete: Set<String> = completeLanguages) -> String {
        var parts = identifier.replacingOccurrences(of: "_", with: "-").split(separator: "-").map(String.init)
        while !parts.isEmpty {
            let candidate = parts.joined(separator: "-")
            if let match = complete.first(where: { $0.caseInsensitiveCompare(candidate) == .orderedSame }) { return match }
            parts.removeLast()
        }
        return "en"
    }
    static let completeLanguages = completeLanguages(in: .main)
    static func completeLanguages(in bundle: Bundle) -> Set<String> {
        func keys(_ language: String) -> Set<String>? {
            guard let path = bundle.path(forResource: "Introduction", ofType: "strings", inDirectory: nil, forLocalization: language),
                  let table = NSDictionary(contentsOfFile: path) as? [String: String] else { return nil }
            return Set(table.filter { !$0.value.isEmpty }.keys)
        }
        guard let english = keys("en") else { return ["en"] }
        return Set(bundle.localizations.filter { keys($0).map(english.isSubset) ?? false }).union(["en"])
    }
    static func text(_ key: String, language: String) -> String {
        let language = self.language(language)
        guard let path = Bundle.main.path(forResource: language, ofType: "lproj"), let bundle = Bundle(path: path) else { return key }
        return bundle.localizedString(forKey: key, value: key, table: "Introduction")
    }
    static func ui(_ key: String, language: String) -> String {
        guard let path = Bundle.main.path(forResource: self.language(language), ofType: "lproj"), let bundle = Bundle(path: path) else { return key }
        return bundle.localizedString(forKey: key, value: key, table: "Localizable")
    }
    static func format(_ key: String, language: String, _ arguments: CVarArg...) -> String {
        String(format: text(key, language: language), locale: Locale(identifier: self.language(language)), arguments: arguments)
    }
}

struct IntroductionPage: Identifiable {
    let id: Int
    let title: String
    let symbol: String
    let lines: [String]
    let settings: SettingsView.Section?
    static let all: [IntroductionPage] = [
        .init(id: 0, title: "Choose a mode", symbol: "bubble.left.and.text.bubble.right", lines: [
            "Choose a model on the right. The mode menu is at the bottom left of the composer.",
            "Chat answers questions. Agent works with files and commands in a project.",
            "Computer works in an app you allow. Council develops and reviews an answer in stages.",
            "Compare shows two answers side by side. Documents answers from files you select."], settings: .models),
        .init(id: 1, title: "Follow an Agent run", symbol: "folder", lines: [
            "Choose a project and access: Ask, Work freely in the project folder, or Full access.",
            "The run line at the top of the composer shows what is happening. Pause saves the task for Resume; Stop ends it.",
            "The plan sits above the composer. Expand it to see completed, current and upcoming steps."], settings: nil),
        .init(id: 2, title: "Computer Use", symbol: "desktopcomputer", lines: [
            "Choose the app the model may control. File access does not grant app access.",
            "Review actions when asked. Use Pause or Stop to take control."], settings: nil),
        .init(id: 3, title: "Skills and MCP", symbol: "sparkles", lines: [
            "Skills are reusable instructions. Choose their folder in Settings, then add a skill from the composer.",
            "Six language guides come built in. Delete any you do not need in Settings > Skills.",
            "MCP adds tools from servers you save in Settings > MCP. Turn a server on for a chat from MCP servers… in the composer add menu. A server asks before its tools run unless you choose Always allow."], settings: .skills),
        .init(id: 4, title: "Council", symbol: "person.3", lines: [
            "Choose Council from the mode menu and assign the Expert, Critic and Chair.",
            "The Expert drafts, the Critic reviews, and the Chair combines the result. Open stages to read each contribution.",
            "Personas save instructions for each role. Project access is a separate choice."], settings: .personas),
        .init(id: 5, title: "Compare two answers", symbol: "rectangle.split.2x1", lines: [
            "Choose Compare, then select models A and B above the conversation. Send one question to both.",
            "Read the answers side by side. Each model keeps its own answer settings."], settings: nil),
        .init(id: 6, title: "Ask about documents", symbol: "doc.text", lines: [
            "Choose Documents and select a folder. Ask questions about its files without editing them.",
            "Documents works without an encoder: text search finds relevant passages. An encoder can add semantic search.",
            "Open the cited sources to check the answer."], settings: nil),
        .init(id: 7, title: "Schedule a task", symbol: "calendar", lines: [
            "Open Schedule from the composer add menu. Choose the time, mode and destination chat.",
            "For project work, choose a folder and access. For Computer, choose the app and allow it again after relaunch.",
            "Choose whether a missed run is skipped or runs when the app next opens."], settings: nil),
        .init(id: 8, title: "Memory on this Mac", symbol: "memorychip", lines: [], settings: .performance),
        .init(id: 9, title: "Runtime details and context", symbol: "gauge.with.dots.needle.33percent", lines: [
            "Open Runtime details in the toolbar to see context use, Mac memory use and measured speed.",
            "Context is the text the model can see for the next answer. A longer conversation uses more of it.",
            "Select Context for input sizes and pass measurements. Values appear when measured."], settings: .performance),
        .init(id: 10, title: "Your chats stay here", symbol: "lock", lines: [
            "Models run on this Mac. Chats stay here; tools you explicitly connect may access other services.",
            "Archive keeps chats until you erase them. Erase All Chats removes every chat.",
            "Temporary chats are erased after you quit. Replay this introduction any time in Settings > General.",
            "Settings > General checks for updates. Uninstall LLMmini… in Settings > Privacy removes the app and its data."], settings: .privacy)
    ]
}

struct IntroductionMemory: Equatable {
    let installedRAM: UInt64
    let modelName: String?
    let modelBytes: Int64?
    static func live(model: DiscoveredModel?) -> Self {
        .init(installedRAM: HostMemory.physicalBytes, modelName: model?.name, modelBytes: model?.sizeBytes)
    }
    func lines(language: String) -> [String] {
        let locale = Locale(identifier: IntroductionCopy.language(language))
        let ram = ByteCountFormatStyle(style: .memory, locale: locale).format(Int64(clamping: installedRAM))
        let selected: String
        if let name = modelName, let bytes = modelBytes, bytes >= 0 {
            selected = IntroductionCopy.format("Selected model: %@ (%@ on disk).", language: language,
                ChatContentPolicy.boundedFragment(name, maximumBytes: 128).value,
                ByteCountFormatStyle(style: .file, locale: locale).format(bytes))
        } else { selected = IntroductionCopy.text("No model selected. Choose one in Models to see its size.", language: language) }
        let comparison: String
        if let bytes = modelBytes, modelName != nil, bytes >= 0 {
            comparison = UInt64(bytes) < installedRAM
                ? "Its size on disk is smaller than installed RAM. Running it also needs working memory."
                : "Its size on disk meets or exceeds installed RAM. Running it also needs working memory."
        } else { comparison = "Model size on disk is only part of its RAM use." }
        return [IntroductionCopy.format("This Mac has %@ of installed RAM.", language: language, ram), selected,
            IntroductionCopy.text(comparison, language: language),
            IntroductionCopy.text("A large model with little free RAM can slow down or pause.", language: language)]
    }
}

struct IntroductionView: View {
    let language: String
    let memory: IntroductionMemory
    var openSettings: (SettingsView.Section) -> Void
    var finish: () -> Void
    @State private var page: Int
    init(language: String = AppLanguagePolicy.activeIdentifier, memory: IntroductionMemory,
         initialPage: Int = 0, openSettings: @escaping (SettingsView.Section) -> Void, finish: @escaping () -> Void) {
        self.language = language; self.memory = memory; self.openSettings = openSettings; self.finish = finish
        _page = State(initialValue: min(max(initialPage, 0), IntroductionPage.all.count - 1))
    }
    private func text(_ key: String) -> String { IntroductionCopy.text(key, language: language) }
    var body: some View {
        let current = IntroductionPage.all[page]
        VStack(alignment: .leading, spacing: LLMiniUI.Space.three) {
            HStack(spacing: 10) {
                Image(systemName: current.symbol).foregroundStyle(LLMiniUI.textSecondary).accessibilityHidden(true)
                Text(text(current.title)).font(LLMiniType.display).accessibilityAddTraits(.isHeader)
                    .accessibilityIdentifier("introduction.title")
            }
            VStack(alignment: .leading, spacing: LLMiniUI.Space.three) {
                ForEach(Array((page == 8 ? memory.lines(language: language) : current.lines.map(text)).enumerated()), id: \.offset) { _, line in
                    Text(line).font(LLMiniType.body).fixedSize(horizontal: false, vertical: true)
                }
            }
            IntroductionIllustration(page: page, language: language)
            Spacer(minLength: 0)
            if let settings = current.settings {
                Button(text("Open in Settings")) { openSettings(settings) }.buttonStyle(.link)
                    .accessibilityIdentifier("introduction.settings")
            }
            HStack(spacing: 5) {
                ForEach(IntroductionPage.all) { dot in
                    Circle().fill(dot.id == page ? LLMiniUI.textPrimary : LLMiniUI.textSecondary.opacity(0.35)).frame(width: 6, height: 6)
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(IntroductionCopy.format("Page %d of %d", language: language, page + 1, IntroductionPage.all.count))
            .accessibilityIdentifier("introduction.progress")
            HStack {
                Button(text("Back")) { page -= 1 }.disabled(page == 0).accessibilityIdentifier("introduction.back")
                Spacer()
                Button(text("Skip"), action: finish).accessibilityIdentifier("introduction.skip")
                Button(text(page == IntroductionPage.all.count - 1 ? "Done" : "Next")) {
                    if page == IntroductionPage.all.count - 1 { finish() } else { page += 1 }
                }.keyboardShortcut(.defaultAction).accessibilityIdentifier("introduction.next")
            }.font(LLMiniType.body)
        }
        .padding(LLMiniUI.Space.six)
        .frame(width: 620, height: 600, alignment: .topLeading)
        .background(LLMiniUI.canvas)
        .onExitCommand(perform: finish)
    }
}

/// No app services, preferences, URLs opened, or model work: only the same
/// values-only controls used by their real surfaces, with fictional values.
private struct IntroductionIllustration: View {
    let page: Int
    let language: String
    private func text(_ key: String) -> String { IntroductionCopy.text(key, language: language) }
    private func ui(_ key: String) -> String { IntroductionCopy.ui(key, language: language) }
    private func highlight<Content: View>(_ content: Content) -> some View {
        content.padding(5).background(LLMiniUI.accent.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(LLMiniUI.accent.opacity(0.4), lineWidth: 2))
    }
    private var exampleModel: some View {
        ModelPickerRowLabel(name: text("Example model"), metadata: "MLX · 4 GB", stateLabel: ui("Cold"),
            stateMark: .cold, nameEnabled: true, pinnedHeader: true, compact: true, warning: nil)
    }
    private func mode(_ mode: ComposerWorkMode) -> some View {
        ComposerModeLabel(title: ui(mode.titleKey), symbol: mode.symbol, agent: mode == .agent)
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(text("Example interface")).font(LLMiniType.micro).foregroundStyle(LLMiniUI.textTertiary)
            picture.frame(width: 680, height: 320, alignment: .center)
                .scaleEffect(page == 0 ? 0.66 : page == 1 ? 0.80 : 0.87).frame(width: 540, height: 205)
                .frame(maxWidth: .infinity)
        }
        .frame(height: 235).clipped()
        .background(LLMiniUI.surfaceBase, in: RoundedRectangle(cornerRadius: 10))
        .allowsHitTesting(false).accessibilityHidden(true)
        .environment(\.locale, Locale(identifier: IntroductionCopy.language(language)))
        .conversationGeometrySurface("introduction-illustration")
    }
    @ViewBuilder private var picture: some View {
        switch page {
        case 0:
            VStack(alignment: .leading, spacing: 6) {
                HStack { highlight(mode(.chat)); Spacer(); exampleModel.frame(width: 230) }
                HStack(alignment: .top) {
                    highlight(VStack(alignment: .leading, spacing: 2) {
                        ForEach(ComposerWorkMode.allCases) { item in
                            ComposerModeRowLabel(title: ui(item.titleKey), detail: "", symbol: item.symbol, selected: item == .chat)
                        }
                    }.frame(width: 310).padding(6).background(LLMiniUI.raised, in: RoundedRectangle(cornerRadius: 8)))
                    Spacer()
                }
            }.padding(16).frame(width: 640).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 16))
        case 1:
            VStack(spacing: 10) {
                highlight(AgentPlanChecklist(tasks: [
                    .init(title: text("Inspect project"), status: .done),
                    .init(title: text("Make changes"), status: .running),
                    .init(title: text("Verify result"), status: .pending)], expanded: .constant(true),
                    title: ui("Plan"), stepFormat: ui("Step %d of %d"), doneFormat: ui("%d of %d done"),
                    positionFormat: ui("%d of %d"), showAllTitle: ui("Show all"), showLessTitle: ui("Show less")))
                HStack {
                    mode(.agent)
                    highlight(ProjectAccessChipLabel(title: ui("Ask"), commandsDisabled: false))
                    Spacer()
                    Text(text("Example project")).font(LLMiniType.caption)
                }.padding(12).frame(height: 58).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 16))
            }.frame(width: 620)
        case 2:
            VStack(alignment: .leading, spacing: 14) {
                Text(ui("Choose an app")).font(LLMiniType.section)
                highlight(ComputerAppChoiceLabel(name: text("Example app"), actionTitle: ui("Allow")))
            }.padding(20).frame(width: 520).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        case 3:
            VStack(alignment: .leading, spacing: 14) {
                Text(ui("Settings") + " › " + ui("Skills")).font(LLMiniType.section)
                highlight(VStack(alignment: .leading, spacing: 10) {
                    SkillsFolderLocationLabel(url: URL(fileURLWithPath: "/" + text("Example skills")))
                    SkillsFolderActions(changeTitle: ui("Change…"), revealTitle: ui("Show in Finder"),
                        changeDisabled: false, isMoving: false, change: {}, reveal: {})
                })
            }.padding(20).frame(width: 580).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        case 4:
            VStack(alignment: .leading, spacing: 14) {
                mode(.council)
                highlight(CouncilStageRows(stages: [
                    .init(id: .expert, status: .completed, model: "Example A"),
                    .init(id: .critic, status: .running, model: "Example A"),
                    .init(id: .chair, status: .waiting, model: "Example B")], updatedAt: nil,
                    roleTitle: { role in ui(role.rawValue.capitalized) },
                    statusTitle: { stage in ui(stage.status == .completed ? "Completed" : stage.status == .running ? "Reasoning…" : "Waiting") }))
            }.padding(20).frame(width: 550).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        case 5:
            VStack(alignment: .leading, spacing: 18) {
                mode(.comparison)
                highlight(HStack(spacing: 20) {
                    VStack(alignment: .leading, spacing: 5) {
                        Text(ui("Model A")).font(LLMiniType.caption)
                        ComparisonPickerLabel(modelName: text("Example model") + " A")
                    }
                    VStack(alignment: .leading, spacing: 5) {
                        Text(ui("Model B")).font(LLMiniType.caption)
                        ComparisonPickerLabel(modelName: text("Example model") + " B")
                    }
                })
                Text(ui("Models answer one after another.")).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            }.padding(20).frame(width: 620).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        case 6:
            VStack(alignment: .leading, spacing: 12) {
                Text(ui("Ask about documents")).font(LLMiniType.section)
                highlight(KnowledgeSourceFolderControls(path: "/" + text("Example project") + "/Documents", busy: false, choose: {}, remove: {}))
                Text(ui("Built-in search")).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
            }.padding(20).frame(width: 560).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        case 7:
            VStack(alignment: .leading, spacing: 12) {
                Text(ui("Schedule a task")).font(LLMiniType.section)
                highlight(VStack(alignment: .leading, spacing: 12) {
                    ScheduledModePicker(selection: .constant(.computer), options: ScheduledTaskMode.allCases.map {
                        .init(value: $0, title: ui($0.composerMode.titleKey), subtitle: ui($0.composerMode.detailKey))
                    }, label: ui("Mode"))
                    ScheduledAppPicker(selection: .constant("example.app"), apps: [
                        .init(bundleIdentifier: "example.app", applicationName: text("Example app"))])
                    HStack {
                        Text(ui("If the scheduled time is missed")).font(LLMiniType.caption)
                        ScheduledMissedRunPicker(selection: .constant(.runWhenOpen), title: { policy in
                            ui(policy == .skip ? "Skip missed run" : "Run when LLMmini opens")
                        })
                    }
                })
            }.padding(20).frame(width: 620).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        case 8:
            VStack(alignment: .leading, spacing: 14) {
                Text(ui("Models")).font(LLMiniType.section)
                highlight(exampleModel.padding(8).background(LLMiniUI.subtleFill, in: RoundedRectangle(cornerRadius: 8)))
                RuntimeMetricChips(context: .init(usedTokens: 4096, contextLimit: 32768),
                    memoryUsedGB: 12, totalMemoryGB: 32, measuredGenerationSpeed: 24,
                    memoryTitle: ui("MEM"), speedTitle: ui("Speed"))
            }.padding(20).frame(width: 560).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        case 9:
            VStack(alignment: .leading, spacing: 14) {
                Text(ui("Runtime details")).font(LLMiniType.section)
                highlight(RuntimeMetricChips(context: .init(usedTokens: 4096, contextLimit: 32768),
                    memoryUsedGB: 12, totalMemoryGB: 32, measuredGenerationSpeed: 24,
                    memoryTitle: ui("MEM"), speedTitle: ui("Speed")))
                Text(ui("Context")).font(LLMiniType.caption)
            }.padding(20).frame(width: 560).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        default:
            VStack(alignment: .leading, spacing: 14) {
                Text(ui("Settings") + " › " + ui("Privacy")).font(LLMiniType.section)
                highlight(ChatErasureControls(title: ui("Erase All Chats…"),
                    explanation: ui("Permanently erase chats and their saved content from this Mac."), disabled: false, erase: {}))
            }.padding(20).frame(width: 580).background(LLMiniUI.canvas, in: RoundedRectangle(cornerRadius: 10))
        }
    }
}

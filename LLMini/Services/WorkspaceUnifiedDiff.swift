import Foundation

/// Produces a bounded, review-only unified diff for one direct workspace
/// mutation. The result is presentation history and is never used as rollback
/// input or placed in the model transcript.
enum WorkspaceUnifiedDiff {
    static let maximumInputLines = 400
    static let maximumOutputLines = 120
    static let maximumOutputBytes = 8 * 1_024
    static let contextLineCount = 2

    /// How much of a change a diff may cover before it is cut or refused.
    struct Limits: Sendable, Equatable {
        let inputLines: Int
        /// Old and new lines together: what the line comparison costs grows
        /// with both, fastest when the two texts share little.
        let totalInputLines: Int
        let outputLines: Int
        let outputBytes: Int

        /// The transcript's review history: small on purpose.
        static let history = Limits(inputLines: maximumInputLines, totalInputLines: 2 * maximumInputLines,
                                    outputLines: maximumOutputLines, outputBytes: maximumOutputBytes)
        /// An approval must show the whole change. Up to 6,000 lines in all
        /// the comparison stays near a quarter of a second in its worst case
        /// (two texts with no line in common); beyond that the caller shows
        /// the complete new content, which costs no comparison at all.
        static let approval = Limits(inputLines: 5_000, totalInputLines: 6_000, outputLines: 12_000,
                                     outputBytes: 2 * 1_024 * 1_024)
    }

    static let inputLimitMessage =
        "Diff unavailable: change exceeds bounded 400-line input"
    static let nonTextMessage = "Binary or non-text change"
    static let truncationMarker = "[truncated by LLMmini]"

    private enum LineKind {
        case context
        case removal
        case insertion

        var prefix: Character {
            switch self {
            case .context: " "
            case .removal: "-"
            case .insertion: "+"
            }
        }
    }

    private struct DiffLine {
        let kind: LineKind
        let text: String

        var contributesOldLine: Bool { kind != .insertion }
        var contributesNewLine: Bool { kind != .removal }
        var endsWithCarriageReturn: Bool { text.unicodeScalars.last == "\r" }

        /// With `spellingCarriageReturn`, a carriage return at the end of
        /// the line is written out, so that a line whose ending changed does
        /// not look the same before and after.
        func rendered(spellingCarriageReturn: Bool) -> String {
            guard spellingCarriageReturn, endsWithCarriageReturn else { return String(kind.prefix) + text }
            var scalars = text.unicodeScalars
            scalars.removeLast()
            return String(kind.prefix) + String(scalars) + WorkspaceUnifiedDiff.spelledCarriageReturn
        }
    }

    /// One line of a text, compared by its exact bytes. Swift compares
    /// strings by canonical equivalence ("é" as one scalar equals "e" with a
    /// combining accent), which would call a rewrite that changes only the
    /// encoding of such characters no change at all.
    private struct Line: Equatable {
        let text: String
        let bytes: [UInt8]

        init(_ text: String) {
            self.text = text
            bytes = Array(text.utf8)
        }

        static func == (left: Line, right: Line) -> Bool { left.bytes == right.bytes }
    }

    static let spelledCarriageReturn = "\\u{000D}"

    /// The lines of a text. A line ends at a line feed, found among the
    /// Unicode scalars: to Swift a carriage return followed by a line feed is
    /// one character, which a split on the character "\n" never finds, so a
    /// CRLF file came out as one line. The carriage return stays at the end
    /// of its line.
    static func lines(in text: String) -> [String] {
        text.unicodeScalars.split(separator: "\n", omittingEmptySubsequences: false).map { part -> String in
            var scalars = String.UnicodeScalarView()
            scalars.append(contentsOf: part)
            return String(scalars)
        }
    }

    /// True when `diff` shows the whole change: it is neither a refusal nor cut.
    static func isComplete(_ diff: String) -> Bool {
        diff != inputLimitMessage && diff != nonTextMessage && !diff.hasSuffix(truncationMarker)
    }

    static func make(
        relativePath: String,
        previous: Data?,
        resulting: Data,
        limits: Limits = .history
    ) -> String? {
        if let previous, previous == resulting { return nil }

        guard let newText = decodedText(resulting),
              previous == nil || decodedText(previous!) != nil
        else {
            return nonTextMessage
        }
        let oldText = previous.flatMap(decodedText)
        let oldLines = previous == nil ? [] : lines(in: oldText ?? "").map(Line.init)
        let newLines = lines(in: newText).map(Line.init)
        guard oldLines.count <= limits.inputLines,
              newLines.count <= limits.inputLines,
              oldLines.count + newLines.count <= limits.totalInputLines
        else {
            return inputLimitMessage
        }

        let body = diffLines(from: oldLines, to: newLines)
        if previous != nil, body.allSatisfy({ $0.kind == .context }) {
            return nil
        }

        var rendered = [
            "--- \(previous == nil ? "/dev/null" : relativePath)",
            "+++ \(relativePath)",
        ]
        if body.isEmpty {
            // An empty newly created file still has a durable mutation worth
            // reviewing even though CollectionDifference has no line change.
            rendered.append("@@ -0,0 +1,0 @@")
        } else {
            // A text that ends every line with CRLF reads as it is. Where
            // some lines end with a carriage return and others do not, the
            // ending is part of the change and is written out.
            let mixedEndings = body.contains(where: \.endsWithCarriageReturn)
                && body.contains(where: { !$0.text.isEmpty && !$0.endsWithCarriageReturn })
            rendered.append(contentsOf: renderHunks(body, spellingCarriageReturn: mixedEndings))
        }
        return bounded(rendered, limits: limits)
    }

    private static func decodedText(_ data: Data) -> String? {
        guard let text = String(data: data, encoding: .utf8),
              !text.unicodeScalars.contains(where: isNonTextScalar)
        else { return nil }
        return text
    }

    private static func isNonTextScalar(_ scalar: Unicode.Scalar) -> Bool {
        if scalar.value == 0x09 || scalar.value == 0x0A || scalar.value == 0x0D {
            return false
        }
        return scalar.properties.generalCategory == .control
    }

    private static func diffLines(
        from oldLines: [Line],
        to newLines: [Line]
    ) -> [DiffLine] {
        let difference = newLines.difference(from: oldLines)
        var removals: [Int: String] = [:]
        var insertions: [Int: String] = [:]
        for change in difference {
            switch change {
            case .remove(let offset, let element, _):
                removals[offset] = element.text
            case .insert(let offset, let element, _):
                insertions[offset] = element.text
            }
        }

        var result: [DiffLine] = []
        var oldIndex = 0
        var newIndex = 0
        while oldIndex < oldLines.count || newIndex < newLines.count {
            if let removed = removals[oldIndex] {
                result.append(DiffLine(kind: .removal, text: removed))
                oldIndex += 1
                continue
            }
            if let inserted = insertions[newIndex] {
                result.append(DiffLine(kind: .insertion, text: inserted))
                newIndex += 1
                continue
            }
            if oldIndex < oldLines.count, newIndex < newLines.count {
                result.append(DiffLine(kind: .context, text: oldLines[oldIndex].text))
                oldIndex += 1
                newIndex += 1
                continue
            }
            if oldIndex < oldLines.count {
                result.append(DiffLine(kind: .removal, text: oldLines[oldIndex].text))
                oldIndex += 1
            } else if newIndex < newLines.count {
                result.append(DiffLine(kind: .insertion, text: newLines[newIndex].text))
                newIndex += 1
            }
        }
        return result
    }

    private static func renderHunks(_ body: [DiffLine], spellingCarriageReturn: Bool) -> [String] {
        let changed = body.indices.filter { body[$0].kind != .context }
        guard !changed.isEmpty else { return [] }

        var ranges: [ClosedRange<Int>] = []
        for index in changed {
            let lowerBound = max(body.startIndex, index - contextLineCount)
            let upperBound = min(
                body.index(before: body.endIndex),
                index + contextLineCount
            )
            let proposed = lowerBound...upperBound
            if let last = ranges.last,
               proposed.lowerBound <= last.upperBound + 1 {
                ranges[ranges.count - 1] = last.lowerBound...max(
                    last.upperBound,
                    proposed.upperBound
                )
            } else {
                ranges.append(proposed)
            }
        }

        var rendered: [String] = []
        for range in ranges {
            let oldBefore = body[..<range.lowerBound]
                .count(where: \.contributesOldLine)
            let newBefore = body[..<range.lowerBound]
                .count(where: \.contributesNewLine)
            let oldCount = body[range].count(where: \.contributesOldLine)
            let newCount = body[range].count(where: \.contributesNewLine)
            let oldStart = oldCount == 0 ? oldBefore : oldBefore + 1
            let newStart = newCount == 0 ? newBefore : newBefore + 1
            rendered.append(
                "@@ -\(oldStart),\(oldCount) +\(newStart),\(newCount) @@"
            )
            rendered.append(contentsOf: body[range].map { $0.rendered(spellingCarriageReturn: spellingCarriageReturn) })
        }
        return rendered
    }

    private static func bounded(_ lines: [String], limits: Limits) -> String {
        let complete = lines.joined(separator: "\n")
        guard lines.count <= limits.outputLines,
              complete.utf8.count <= limits.outputBytes
        else {
            let reservedBytes = truncationMarker.utf8.count + 1
            var retained: [String] = []
            var byteCount = 0
            for line in lines {
                guard retained.count < limits.outputLines - 1 else { break }
                let addedBytes = line.utf8.count + (retained.isEmpty ? 0 : 1)
                guard byteCount + addedBytes + reservedBytes <= limits.outputBytes else {
                    break
                }
                retained.append(line)
                byteCount += addedBytes
            }
            retained.append(truncationMarker)
            return retained.joined(separator: "\n")
        }
        return complete
    }
}

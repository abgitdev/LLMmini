import Foundation

/// Ephemeral UI value only. It has no Codable/storage/context representation.
struct StreamedFilePreview: Sendable {
    let callID: UUID
    let revision: UUID
    let document: WorkspaceFileDocument
}

/// Fixed-capacity UTF-8 ring, shared by nested encoded-argument readers. A long
/// call retains exactly one tail regardless of the number of escaped wrappers.
final class StreamedFileContent {
    static let maximumBytes = 64 * 1024
    private var bytes = [UInt8](repeating: 0, count: maximumBytes)
    private var head = 0
    private(set) var retainedBytes = 0
    private(set) var truncated = false
    private(set) var started = false
    /// A non-blank byte has arrived: the content is not empty.
    private(set) var hasVisibleText = false
    private(set) var revision = 0
    private(set) var callID = UUID()
    func reset() {
        head = 0; retainedBytes = 0; truncated = false; started = false; hasVisibleText = false
        callID = UUID(); changed()
    }
    func begin() { started = true; changed() }
    func changed() { revision &+= 1 }
    func append(_ byte: UInt8) {
        if !hasVisibleText, byte != 9, byte != 10, byte != 13, byte != 32 { hasVisibleText = true }
        if retainedBytes == Self.maximumBytes {
            bytes[head] = byte; head = (head + 1) % Self.maximumBytes; truncated = true
        } else {
            bytes[(head + retainedBytes) % Self.maximumBytes] = byte; retainedBytes += 1
        }
        changed()
    }
    var text: String {
        var tail = Array(bytes[head..<min(bytes.count, head + retainedBytes)])
        if tail.count < retainedBytes { tail += bytes[0..<(retainedBytes - tail.count)] }
        // Fragments may end mid-scalar; withhold it until the next fragment.
        while let first = tail.first, first & 0xC0 == 0x80 { tail.removeFirst() }
        for omitted in 0...min(3, tail.count) {
            if let text = String(bytes: tail.dropLast(omitted), encoding: .utf8) { return text }
        }
        return "" // Malformed UTF-8 is display-unavailable, never a tool failure.
    }
}

/// What a tool call is writing into its string arguments, for the live
/// "Writing" row: per call, the line count of its longest string value and the
/// last bytes of the value shown. Display state only, bounded whatever the call's size.
final class StreamedCallText {
    static let maximumTailBytes = 2 * 1024
    static let maximumLines = 4
    private struct Value {
        var tail: [UInt8] = []
        var lines = 0
        var bytes = 0
        var endsWithNewline = false
    }
    private var current: Value?
    private var longest: Value?
    private(set) var revision = 0
    /// A new call: nothing written yet.
    func reset() { current = nil; longest = nil; revision &+= 1 }
    /// A string argument begins.
    func begin() { finish(); current = Value(); revision &+= 1 }
    func append(_ byte: UInt8) {
        guard current != nil else { return }
        if current!.bytes == 0 { current!.lines = 1 }
        if byte == 10 { current!.lines += 1 }
        current!.endsWithNewline = byte == 10
        current!.bytes += 1
        current!.tail.append(byte)
        // Trimmed in steps, so each byte costs O(1) on average.
        if current!.tail.count >= 2 * Self.maximumTailBytes { current!.tail.removeFirst(current!.tail.count - Self.maximumTailBytes) }
        revision &+= 1
    }
    /// The string argument ended.
    func finish() {
        guard let value = current else { return }
        if value.bytes > 0, longest.map({ Self.lines(value) >= Self.lines($0) }) ?? true { longest = value }
        current = nil
    }
    private static func lines(_ value: Value) -> Int { value.endsWithNewline ? max(1, value.lines - 1) : value.lines }
    /// Lines of the longest string argument so far; it never goes down within a call.
    var lineCount: Int { max(current.map(Self.lines) ?? 0, longest.map(Self.lines) ?? 0) }
    var preview: StreamedCallPreview {
        let shown: Value?
        if let current, current.bytes > 0, Self.lines(current) >= (longest.map(Self.lines) ?? 0) { shown = current } else { shown = longest }
        guard let shown, Self.lines(shown) >= 2 else { return StreamedCallPreview(lineCount: lineCount, tail: []) }
        var bytes = Array(shown.tail.suffix(Self.maximumTailBytes))
        // A cut may fall inside a character or inside the first line.
        let cut = shown.tail.count > bytes.count || shown.bytes > shown.tail.count
        while let first = bytes.first, first & 0xC0 == 0x80 { bytes.removeFirst() }
        var text = String(decoding: bytes, as: UTF8.self)
        if cut, let newline = text.firstIndex(of: "\n") { text = String(text[text.index(after: newline)...]) }
        var lines = text.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        if lines.last?.isEmpty == true { lines.removeLast() }
        return StreamedCallPreview(lineCount: lineCount, tail: Array(lines.suffix(Self.maximumLines)))
    }
}

/// The live view of a tool call being written.
struct StreamedCallPreview: Equatable, Sendable {
    /// Lines of the call's longest string argument.
    let lineCount: Int
    /// Its last lines, at most four, decoded; empty when no argument is long.
    let tail: [String]
}

/// The producer only submits immutable fragments. The serial consumer owns all
/// parsing; UI snapshots read a small published value and never join its work.
final class StreamedFileTargetConsumer: @unchecked Sendable {
    static let maximumPendingBytes = 256 * 1024
    static let maximumPendingFragments = 8192
    private struct Fragment { let text: String; let epoch: UInt64; let revision: UInt64; let tokenCount: Int }
    private let queue = DispatchQueue(label: "io.github.abgitdev.llmmini.streamed-file-target", qos: .utility)
    private let resultLock = NSLock()
    private var lexer = StreamedFileTargetLexer(allowsToolCallsToEndReasoning: true)
    private var published: (epoch: UInt64, target: String?, channel: GenerationTokenProgress.Channel?, preview: StreamedFilePreview?, writingTokens: Int) = (0, nil, nil, nil, 0)
    /// The call being written, published at most once per UI interval.
    private var publishedCall: StreamedCallPreview?
    private var lastCallAt: TimeInterval?
    private var callRevision = -1
    private var callScheduled = false
    private var writingCallID: UUID?
    private var writingStartToken = 0
    private var lastPreviewAt: TimeInterval?
    private var previewRevision = -1
    private var previewScheduled = false
    private var pending: [Fragment?] = []
    private var head = 0
    private var pendingBytes = 0
    private var scheduled = false
    private var unavailable = false
    private var revision: UInt64 = 0
    private var workerRevision: UInt64 = 0
    private var renderedSuffix = ""
    private var batches = 0
    private var bytes = 0
    func submit(_ fragment: String, epoch: UInt64, tokenCount: Int) {
        let schedule = resultLock.withLock { () -> Bool in
            guard !unavailable else { return false }
            guard fragment.utf8.count <= Self.maximumPendingBytes - pendingBytes,
                  pending.count - head < Self.maximumPendingFragments else {
                // Display parsing alone fails closed on overload. Generation
                // keeps running; no producer waits for this utility consumer.
                pending = []; head = 0; pendingBytes = 0; unavailable = true; revision &+= 1
                published = (epoch, nil, nil, nil, 0); publishedCall = nil
                return false
            }
            pending.append(Fragment(text: fragment, epoch: epoch, revision: revision, tokenCount: tokenCount)); pendingBytes += fragment.utf8.count
            guard !scheduled else { return false }; scheduled = true; return true
        }
        if schedule { queue.async { self.drain() } }
    }
    func reset(epoch: UInt64, renderedSuffix: String = "") {
        let schedule = resultLock.withLock { () -> Bool in
            revision &+= 1; self.renderedSuffix = renderedSuffix
            pending = []; head = 0; pendingBytes = 0; unavailable = false
            published = (epoch, nil, nil, nil, 0); publishedCall = nil
            guard !scheduled else { return false }; scheduled = true; return true
        }
        if schedule { queue.async { self.drain() } }
    }
    private func drain() {
        while true {
            let job = resultLock.withLock { () -> (Fragment?, UInt64, String, Bool) in
                let current = revision, suffix = renderedSuffix
                guard !unavailable, head < pending.count else {
                    scheduled = false; return (nil, current, suffix, unavailable)
                }
                let fragment = pending[head]!
                pending[head] = nil; head += 1; pendingBytes -= fragment.text.utf8.count
                if head >= Self.maximumPendingFragments { pending = Array(pending[head...]); head = 0 }
                return (fragment, current, suffix, false)
            }
            if workerRevision != job.1 {
                lexer = StreamedFileTargetLexer(allowsToolCallsToEndReasoning: true)
                lexer.prepare(renderedSuffix: job.2); workerRevision = job.1
                lastPreviewAt = nil; previewRevision = -1; writingCallID = nil; writingStartToken = 0
                lastCallAt = nil; callRevision = -1
            }
            guard let fragment = job.0 else { return }
            lexer.consume(fragment.text)
            // A fresh call owns a fresh count, even after reasoning or a
            // same-name sibling. Producer ordinals count tokens, not chunks.
            if lexer.isFileMutation, writingCallID != lexer.content.callID {
                writingCallID = lexer.content.callID
                writingStartToken = max(0, fragment.tokenCount - 1)
            }
            let writingTokens = lexer.isFileMutation ? max(0, fragment.tokenCount - writingStartToken) : 0
            // Decode, line indexing and syntax work stay on this serial worker.
            // A copy is published at most once per UI interval, even under a burst.
            let now = ProcessInfo.processInfo.systemUptime
            let canPreview = lexer.isWriting && lexer.content.started
            let refresh = canPreview && (lastPreviewAt == nil || now - lastPreviewAt! >= PromptProcessingProgress.refreshInterval)
                && previewRevision != lexer.content.revision
            let preview = refresh ? lexer.makePreview() : nil
            if refresh { lastPreviewAt = now; previewRevision = lexer.content.revision }
            if canPreview, !refresh, !previewScheduled {
                previewScheduled = true
                queue.asyncAfter(deadline: .now() + PromptProcessingProgress.refreshInterval) { self.publishDeferredPreview() }
            }
            // Any other call: its longest string argument, read the same way.
            let writesCall: Bool
            if case .tool = lexer.channel, !lexer.isFileMutation { writesCall = true } else { writesCall = false }
            let callChanged = writesCall && lexer.callText.revision != callRevision
                && (lastCallAt == nil || now - lastCallAt! >= PromptProcessingProgress.refreshInterval)
            let call = callChanged ? lexer.callText.preview : nil
            if callChanged { lastCallAt = now; callRevision = lexer.callText.revision }
            // What a burst wrote after the last picture is shown one interval later.
            if writesCall, !callChanged, lexer.callText.revision != callRevision, !callScheduled {
                callScheduled = true
                queue.asyncAfter(deadline: .now() + PromptProcessingProgress.refreshInterval) { self.publishDeferredCall() }
            }
            let lineCount = writesCall ? lexer.callText.lineCount : 0
            resultLock.withLock {
                guard revision == fragment.revision, !unavailable else { return }
                if !writesCall { publishedCall = nil }
                else if let call { publishedCall = call }
                else if let previous = publishedCall, previous.lineCount != lineCount {
                    publishedCall = StreamedCallPreview(lineCount: lineCount, tail: previous.tail)
                } else if publishedCall == nil { publishedCall = StreamedCallPreview(lineCount: lineCount, tail: []) }
                let previous = published.preview
                published = (fragment.epoch, lexer.target, lexer.channel,
                    canPreview ? (preview ?? (previous?.callID == lexer.content.callID ? previous : nil)) : nil, writingTokens)
                batches += 1; bytes += fragment.text.utf8.count
            }
        }
    }
    private func publishDeferredCall() {
        callScheduled = false
        let current = resultLock.withLock { (revision, unavailable) }
        guard !current.1, workerRevision == current.0, case .tool = lexer.channel, !lexer.isFileMutation,
              lexer.callText.revision != callRevision else { return }
        let call = lexer.callText.preview
        lastCallAt = ProcessInfo.processInfo.systemUptime; callRevision = lexer.callText.revision
        resultLock.withLock {
            guard revision == current.0, !unavailable else { return }
            publishedCall = call
        }
    }
    private func publishDeferredPreview() {
        previewScheduled = false
        let current = resultLock.withLock { (revision, published.epoch, unavailable) }
        guard !current.2, workerRevision == current.0, lexer.isWriting, lexer.content.started,
              lexer.content.revision != previewRevision else { return }
        let now = ProcessInfo.processInfo.systemUptime
        if let lastPreviewAt, now - lastPreviewAt < PromptProcessingProgress.refreshInterval {
            previewScheduled = true
            queue.asyncAfter(deadline: .now() + PromptProcessingProgress.refreshInterval - (now - lastPreviewAt)) {
                self.publishDeferredPreview()
            }
            return
        }
        let preview = lexer.makePreview()
        previewRevision = lexer.content.revision; lastPreviewAt = ProcessInfo.processInfo.systemUptime
        resultLock.withLock {
            guard revision == current.0, !unavailable else { return }
            published = (current.1, lexer.target, lexer.channel, preview, published.writingTokens)
        }
    }
    func snapshot(epoch: UInt64) -> (target: String?, channel: GenerationTokenProgress.Channel?, preview: StreamedFilePreview?, writingTokens: Int) {
        resultLock.withLock { published.epoch == epoch ? (published.target, published.channel, published.preview, published.writingTokens) : (nil, nil, nil, 0) }
    }
    /// The call being written in this epoch, if it is not a file write.
    func callSnapshot(epoch: UInt64) -> StreamedCallPreview? {
        resultLock.withLock { published.epoch == epoch ? publishedCall : nil }
    }
    var parseCount: Int { resultLock.withLock { batches } }
    var processedBytes: Int { resultLock.withLock { bytes } }
    #if DEBUG
    var pendingByteCount: Int { resultLock.withLock { pendingBytes } }
    var retainedContentBytes: Int { queue.sync { lexer.content.retainedBytes } }
    func flush() { queue.sync {} }
    func block(entered: DispatchSemaphore, release: DispatchSemaphore) {
        queue.async { entered.signal(); release.wait() }
    }
    #endif
}

/// A display-only lexer. It never dispatches a tool or treats a path-looking
/// substring inside a JSON/content string as a key. Only a bounded text tail lives here.
final class StreamedFileTargetLexer {
    /// Written text: whole files and the replacement side of edits.
    static let contentKeys: Set<String> = ["content", "new_string", "new_text"]
    private let allowsToolCallsToEndReasoning: Bool
    let content = StreamedFileContent()
    let callText = StreamedCallText()
    private lazy var json = StreamedTargetJSON(content: content, callText: callText)
    var isFileMutation: Bool {
        guard case .tool(let name) = channel else { return false }
        let normalized = name?.replacingOccurrences(of: "functions.", with: "") ?? ""
        return ["write_file", "edit_file", "replace_file_lines"].contains(AgentToolCallRepairPolicy.nameAliases[normalized] ?? normalized)
    }
    /// Whole-file writes and edits both stream the text being written.
    var isWriting: Bool { isFileMutation }
    /// The current call's name as far as the call itself says it: its own JSON
    /// "name", or the tag (or tagged header, `<|tool_call>call:write_file{`)
    /// that opened it. A name left from an earlier call or batch member, or
    /// one written in prose, is not known.
    var knownCallName: String? {
        if json.isActive {
            if let name = json.toolName { return name }
            return json.members <= 1 ? structuralName : nil
        }
        return structuralName
    }
    /// A call opened by a tag is in progress; a header name inside it is its name.
    private var callTagOpen = false
    private var structuralName: String?
    /// The call's whole path argument, for the write guard; `target` stays the
    /// file name shown to the user. The revision counts completed paths.
    private(set) var targetPath: String?
    private(set) var targetPathRevision = 0
    private func notePath(_ path: String?) {
        let trimmed = path?.trimmingCharacters(in: .whitespacesAndNewlines)
        targetPath = trimmed?.isEmpty == false ? trimmed : nil
        if targetPath != nil { targetPathRevision &+= 1 }
    }
    func makePreview() -> StreamedFilePreview {
        let text = content.text
        let path = target ?? ""
        return StreamedFilePreview(callID: content.callID, revision: UUID(),
            document: WorkspaceFileDocument(path: path, text: text, isTruncated: content.truncated,
                lines: WorkspaceFileLineIndex(text: text), tokens: WorkspaceFileSyntax.tokens(in: text,
                    language: WorkspaceFileLanguage.detect(path: path))))
    }
    private var tag: [UInt8]?
    private var tagOverflow = false
    private var value: (closing: String, isPath: Bool, isContent: Bool)?
    /// An XML parameter value that is not a path: the call's text, for its live view.
    private var valueIsArgument = false
    private var valueBytes: [UInt8] = []
    private var valueOverflow = false
    private var valueHasCDATA = false
    private var isFirstXMLContentByte = false
    private var cdata = false
    private var cdataTail: [UInt8] = []
    private var jsonRevision = 0
    private var insideReasoning = false
    private var reasoningLineLead = true
    private var reasoningFence: UInt8?
    private var fenceCandidate: UInt8?
    private var fenceLength = 0
    private var tagStartsReasoningLine = false
    private var reasoningQuote: UInt8?
    private var escapedReasoningQuote = false
    private var reasoningBlockquote = false
    private var previousReasoningByte: UInt8?
    private var tagOutsideReasoningQuote = false
    private var pendingInlineTool = false
    private var allowsJSONCall = false
    private var outsideHeader = ""
    private var entity: [UInt8]?
    private(set) var channel: GenerationTokenProgress.Channel?

    /// The live preview can infer an unclosed thought ended at a tool opener.
    /// The write guard must wait for an explicit reasoning boundary.
    init(allowsToolCallsToEndReasoning: Bool = false) {
        self.allowsToolCallsToEndReasoning = allowsToolCallsToEndReasoning
    }

    func prepare(renderedSuffix: String) {
        insideReasoning = ReasoningSegmentTracker.openings.contains { renderedSuffix.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix($0) }
        if insideReasoning { channel = .reasoning }
    }
    private(set) var target: String?
    static let pathKeys: Set<String> = ["path", "file_path", "filepath", "filename", "file", "relativepath"]

    static func filename(_ path: String) -> String? {
        let name = (path.trimmingCharacters(in: .whitespacesAndNewlines) as NSString).lastPathComponent
        guard !name.isEmpty, name.utf8.count <= 255,
              !name.contains(where: { $0.isNewline || $0.asciiValue.map { $0 < 32 } == true || "<>{}".contains($0) }) else { return nil }
        return name
    }
    func consume(_ fragment: String) { for byte in fragment.utf8 { consume(byte) } }
    private func consume(_ byte: UInt8) {
        let startsReasoningLine = reasoningLineLead
        let outsideReasoningQuote = reasoningQuote == nil && reasoningFence == nil && !reasoningBlockquote
        if allowsToolCallsToEndReasoning, insideReasoning {
            readReasoningLine(byte)
            if pendingInlineTool, tag == nil, readInlineTool(byte) { return }
        }
        if json.isActive, !insideReasoning {
            json.consume(byte)
            publishJSON()
            return
        }
        if cdata {
            cdataTail.append(byte)
            if cdataTail == Array("]]>".utf8) { cdata = false; cdataTail = []; return }
            while cdataTail.count > 2 { appendValue(cdataTail.removeFirst(), literal: true) }
            return
        }
        if tag != nil {
            if value != nil {
                // File text contains comparisons and incomplete markup. Only
                // closing tags and CDATA need buffering inside a value; a new
                // '<' always starts a fresh candidate for the real closer.
                if byte == 60 {
                    for byte in tag! { appendValue(byte) }
                    tag = [byte]; return
                }
                if tag == [60], byte != 47, byte != 33 {
                    tag = nil; appendValue(60); appendValue(byte); return
                }
            } else if byte == 60 {
                // Outside a value a stray '<' (`x < 0`, `0..<n`, `a <= b`) is
                // not a tag: the candidate restarts at the new '<', so a later
                // `</think>` or call tag is still read.
                tag = [60]; tagOverflow = false
                tagStartsReasoningLine = startsReasoningLine; tagOutsideReasoningQuote = outsideReasoningQuote
                return
            }
            if !tagOverflow {
                tag!.append(byte)
                if tag!.count > 512 {
                    if value != nil {
                        // A malformed candidate is literal file text. Leave
                        // tag mode so it cannot swallow a later </parameter>.
                        for byte in tag! { appendValue(byte) }
                        tag = nil; return
                    }
                    tagOverflow = true; tag = []
                }
                else if tag == Array("<![CDATA[".utf8) { cdata = true; valueHasCDATA = true; cdataTail = []; tag = nil; return }
            }
            if byte == 62 {
                if !tagOverflow { completeTag(String(decoding: tag!, as: UTF8.self)) }
                tag = nil; tagOverflow = false
            }
            return
        }
        if byte == 60 {
            tag = [byte]; tagStartsReasoningLine = startsReasoningLine; tagOutsideReasoningQuote = outsideReasoningQuote
            return
        }
        if value != nil { appendValue(byte); return }
        if byte == 123 || byte == 91 {
            let header = outsideHeader.trimmingCharacters(in: .whitespacesAndNewlines)
            if let name = Self.callName(in: outsideHeader) {
                channel = .tool(name); allowsJSONCall = true
                if callTagOpen { structuralName = name }
            }
            else if case .tool = channel { allowsJSONCall = true }
            else { allowsJSONCall = header.isEmpty }
        }
        if !insideReasoning { json.consume(byte); publishJSON() }
        if outsideHeader.utf8.count < 512 { outsideHeader += String(decoding: [byte], as: UTF8.self) }
        if outsideHeader.hasSuffix("<|channel>thought") { insideReasoning = true; channel = .reasoning }
        if outsideHeader.hasSuffix("<|channel>final") { insideReasoning = false; channel = .answer }
    }

    /// A raw protocol opener can follow reasoning on its own line. A quoted
    /// mention, blockquote or fenced example stays in the reasoning channel.
    private func readReasoningLine(_ byte: UInt8) {
        defer { previousReasoningByte = byte }
        if byte == 0x0A {
            reasoningLineLead = true; fenceCandidate = nil; fenceLength = 0
            reasoningQuote = nil; escapedReasoningQuote = false; reasoningBlockquote = false
            return
        }
        if reasoningLineLead, byte == 0x3E { reasoningBlockquote = true }
        if let quote = reasoningQuote {
            if escapedReasoningQuote { escapedReasoningQuote = false }
            else if byte == 0x5C { escapedReasoningQuote = true }
            else if byte == quote { reasoningQuote = nil }
        } else if byte == 0x22 || byte == 0x60
            || (byte == 0x27 && (reasoningLineLead || previousReasoningByte == 0x20 || previousReasoningByte == 0x28)) {
            reasoningQuote = byte
        }
        if reasoningLineLead, byte == 0x60 || byte == 0x7E {
            if fenceCandidate != byte { fenceCandidate = byte; fenceLength = 0 }
            fenceLength += 1
            if fenceLength == 3 {
                if reasoningFence == nil { reasoningFence = byte }
                else if reasoningFence == byte { reasoningFence = nil }
                reasoningLineLead = false
            }
        } else if byte != 0x20 && byte != 0x09 && byte != 0x0D {
            reasoningLineLead = false
        }
    }

    /// An inline marker can be prose. Require the following JSON envelope to
    /// identify a tool before making it the active display channel.
    private func readInlineTool(_ byte: UInt8) -> Bool {
        if json.isActive || byte == 0x7B || byte == 0x5B {
            json.consume(byte)
            if let name = json.toolName {
                pendingInlineTool = false
                insideReasoning = false
                callTagOpen = true; structuralName = name
                channel = .tool(name); allowsJSONCall = true
                publishJSON()
            } else if !json.isActive { pendingInlineTool = false }
            return true
        }
        if byte == 0x20 || byte == 0x09 || byte == 0x0D || byte == 0x0A { return true }
        if byte != 0x3C { pendingInlineTool = false }
        return false
    }
    private func publishJSON() {
        if json.revision != jsonRevision { jsonRevision = json.revision; target = json.target; notePath(json.targetPath) }
        if allowsJSONCall, let name = json.toolName { channel = .tool(name) }
    }
    private func appendValue(_ byte: UInt8, literal: Bool = false) {
        // FunctionXMLToolCallPolicy drops one formatting newline immediately
        // after the parameter opener. CDATA and JSON retain literal newlines.
        if value?.isContent == true || valueIsArgument, isFirstXMLContentByte {
            isFirstXMLContentByte = false
            if !literal, byte == 10 { return }
        }
        if literal {
            flushEntity()
            appendValueByte(byte)
        } else if entity != nil {
            entity!.append(byte)
            if byte == 59 || entity!.count > 32 { flushEntity() }
        } else if byte == 38 { entity = [byte] }
        else { appendValueByte(byte) }
    }
    private func flushEntity() {
        guard let entity else { return }
        let raw = String(decoding: entity, as: UTF8.self)
        let numeric = raw.hasPrefix("&#x") ? UInt32(raw.dropFirst(3).dropLast(), radix: 16)
            : (raw.hasPrefix("&#") ? UInt32(raw.dropFirst(2).dropLast()) : nil)
        let decoded = ["&amp;": "&", "&quot;": "\"", "&apos;": "'", "&lt;": "<", "&gt;": ">"][raw]
            ?? numeric.flatMap(UnicodeScalar.init).map(String.init) ?? raw
        self.entity = nil
        for byte in decoded.utf8 { appendValueByte(byte) }
    }
    private func appendValueByte(_ byte: UInt8) {
        if value?.isContent == true { content.append(byte) }
        if valueIsArgument { callText.append(byte) }
        guard value?.isPath == true, !valueOverflow else { return }
        if valueBytes.count < 4096 { valueBytes.append(byte) } else { valueOverflow = true; valueBytes = [] }
    }
    private func completeTag(_ text: String) {
        let body = String(text.dropFirst().dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        if let current = value {
            if body == "/" + current.closing {
                flushEntity()
                if current.isPath, !valueOverflow, let string = String(bytes: valueBytes, encoding: .utf8) {
                    let decoded = valueHasCDATA ? string : ((try? JSONDecoder().decode(String.self, from: Data(string.utf8))) ?? string)
                    target = Self.filename(decoded); notePath(decoded); content.changed()
                }
                if valueIsArgument { callText.finish() }
                value = nil; valueBytes = []; valueOverflow = false; valueIsArgument = false
            } else if current.isPath || current.isContent || valueIsArgument { for byte in text.utf8 { appendValue(byte) } }
            return
        }
        let callTags: Set<String> = ["tool_call", "llmini_tool_call", "llmmini_tool_calls", "atem:function_calls",
            "minimax:tool_call", "|tool_call", "start_function_call", "longcat_tool_call"]
        let base = body.split(whereSeparator: { $0 == " " || $0 == "=" }).first.map(String.init) ?? body
        let isNamedFunction = body.hasPrefix("function=") || body.hasPrefix("atem:invoke ") || body.hasPrefix("invoke name=")
        if ["think", "ifm|think", "ifm|think_fast", "ifm|think_faster"].contains(body) {
            insideReasoning = true; channel = .reasoning
            reasoningLineLead = false; reasoningFence = nil; fenceCandidate = nil; fenceLength = 0
            reasoningQuote = nil; escapedReasoningQuote = false; pendingInlineTool = false
            reasoningBlockquote = false; previousReasoningByte = nil
        } else if ["/think", "/ifm|think", "/ifm|think_fast", "/ifm|think_faster", "channel|"].contains(body) {
            insideReasoning = false; pendingInlineTool = false; channel = .answer; outsideHeader = ""
        }
        if body == "|channel" { outsideHeader = "<|channel>" }
        if allowsToolCallsToEndReasoning, insideReasoning, tagOutsideReasoningQuote {
            if callTags.contains(base) {
                if tagStartsReasoningLine || Self.callName(in: text) != nil {
                    insideReasoning = false; pendingInlineTool = false
                } else {
                    json.reset(); jsonRevision = json.revision
                    pendingInlineTool = true
                }
            } else if pendingInlineTool {
                pendingInlineTool = false
                if isNamedFunction { insideReasoning = false }
            }
        }
        guard !insideReasoning else { return }
        if callTags.contains(base) || isNamedFunction {
            target = nil; targetPath = nil; content.reset(); callText.reset(); json.reset(); jsonRevision = json.revision; outsideHeader = ""
            channel = .tool(Self.callName(in: text)); allowsJSONCall = true
            callTagOpen = true; structuralName = Self.callName(in: text)
        }
        let specialClosings: Set<String> = ["tool_call|", "|tool_call_end|", "|tool_calls_section_end|", "end_function_call", "|im_end|"]
        if (body.hasPrefix("/") && callTags.contains(String(body.dropFirst()))) || specialClosings.contains(body) {
            target = nil; targetPath = nil; content.reset(); callText.reset(); channel = .answer; outsideHeader = ""
            callTagOpen = false; structuralName = nil
        }
        guard !body.hasPrefix("/"), !body.hasSuffix("/") else { return }
        let key: String
        let closing: String
        if body.hasPrefix("parameter=") {
            key = String(body.dropFirst("parameter=".count)).trimmingCharacters(in: CharacterSet(charactersIn: "\"' "))
            closing = "parameter"
        } else if base == "parameter" || base == "atem:parameter" {
            guard let match = Self.nameAttribute.firstMatch(in: body, range: NSRange(body.startIndex..., in: body)),
                  let range = Range(match.range(at: 1), in: body) else { return }
            key = String(body[range]); closing = base
        } else if Self.pathKeys.contains(body.lowercased()) || ["content", "text", "code", "body"].contains(body.lowercased()) {
            key = body; closing = body
        } else { return }
        value = (closing, Self.pathKeys.contains(key.lowercased()), StreamedFileTargetLexer.contentKeys.contains(key.lowercased()))
        if value?.isContent == true { content.begin() }
        isFirstXMLContentByte = true
        valueIsArgument = value?.isPath == false
        if valueIsArgument { callText.begin() }
        valueBytes = []; valueOverflow = false; valueHasCDATA = false; entity = nil
    }
    private static func callName(in header: String) -> String? {
        for regex in [callNameExpression, invokeNameExpression] {
            if let match = regex.firstMatch(in: header, range: NSRange(header.startIndex..., in: header)),
               let range = Range(match.range(at: 1), in: header) { return String(header[range]) }
        }
        return nil
    }
    private static let callNameExpression = try! NSRegularExpression(pattern: #"(?:function=|call:|assistant\s+to=)([A-Za-z_][A-Za-z0-9_.-]*)"#)
    private static let invokeNameExpression = try! NSRegularExpression(pattern: #"(?:atem:)?invoke\s+name=["']([A-Za-z_][A-Za-z0-9_.-]*)["']"#)
    private static let nameAttribute = try! NSRegularExpression(pattern: #"\bname=["']([^"']+)["']"#)
}

/// JSON and native bare-key/sentinel objects share the same structural key
/// tracking. Only keys in arguments/parameters/function/root frames qualify.
private final class StreamedTargetJSON {
    private enum Expect { case key, colon, value, comma }
    private struct Frame { var object: Bool; var acceptsPath: Bool; var envelope: Bool; var expect: Expect; var key: String? }
    private enum Purpose { case key, path, name, encoded, content, argument, discard }
    private let content: StreamedFileContent
    private let callText: StreamedCallText
    private var frames: [Frame] = []
    private var string = false
    private var gemma = false
    private var purpose = Purpose.discard
    private var escaped = false
    private var raw: [UInt8] = []
    private var overflow = false
    private var marker: [UInt8]?
    private var markerTail: [UInt8] = []
    private var bareKey: [UInt8]?
    private var unescaper = StreamedJSONUnescaper()
    private var nested: StreamedTargetJSON?
    private let depth: Int
    private var skippedDepth = 0
    private var skippedString = false
    private var skippedEscape = false
    private(set) var toolName: String?
    private(set) var target: String?
    private(set) var targetPath: String?
    private(set) var revision = 0
    /// Call objects begun in this JSON value: 1 for an object, one per member of a batch.
    private(set) var members = 0
    var isActive: Bool { !frames.isEmpty || string || marker != nil }
    init(depth: Int = 0, content: StreamedFileContent, callText: StreamedCallText) {
        self.depth = depth; self.content = content; self.callText = callText
    }
    func reset() {
        frames = []; string = false; marker = nil; bareKey = nil; nested = nil
        raw = []; markerTail = []; target = nil; targetPath = nil; toolName = nil; skippedDepth = 0; revision += 1
        members = 0
    }
    func consume(_ byte: UInt8) {
        if skippedDepth > 0 {
            if skippedString {
                if byte == 34, !skippedEscape { skippedString = false }
                if byte == 92, !skippedEscape { skippedEscape = true } else { skippedEscape = false }
            } else if byte == 34 { skippedString = true; skippedEscape = false }
            else if byte == 123 || byte == 91 { skippedDepth = min(Int.max - 1, skippedDepth) + 1 }
            else if byte == 125 || byte == 93 { skippedDepth -= 1 }
            return
        }
        if string {
            if gemma {
                markerTail.append(byte)
                let delimiter = Array(GemmaToolProtocol.stringMarker.utf8)
                if markerTail == delimiter { markerTail = []; finishString(); return }
                while !delimiter.starts(with: markerTail), !markerTail.isEmpty { stringByte(markerTail.removeFirst(), literal: true) }
            } else {
                if byte == 34, !escaped { finishString(); return }
                stringByte(byte, literal: false)
                if byte == 92, !escaped { escaped = true } else { escaped = false }
            }
            return
        }
        if var candidate = marker {
            candidate.append(byte)
            let delimiter = Array(GemmaToolProtocol.stringMarker.utf8)
            if candidate == delimiter { marker = nil; beginString(gemma: true); return }
            if delimiter.starts(with: candidate) { marker = candidate } else { marker = nil; markValue() }
            return
        }
        if bareKey != nil {
            if byte == 58 {
                let key = String(decoding: bareKey!, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                frames[frames.count - 1].key = key
                frames[frames.count - 1].expect = .value
                bareKey = nil
            } else if bareKey!.count < 128 { bareKey!.append(byte) }
            return
        }
        if frames.isEmpty {
            if byte == 123 || byte == 91 {
                target = nil; targetPath = nil; toolName = nil; content.reset(); callText.reset(); revision += 1
                members = byte == 123 ? 1 : 0
                frames.append(.init(object: byte == 123, acceptsPath: true, envelope: true, expect: byte == 123 ? .key : .value))
            }
            return
        }
        guard ![9, 10, 13, 32].contains(byte) else { return }
        if byte == 125 || byte == 93 {
            frames.removeLast(); return
        }
        let index = frames.count - 1
        switch frames[index].expect {
        case .key:
            if byte == 34 { beginString(gemma: false, key: true) }
            else if byte != 44 { bareKey = [byte] }
        case .colon:
            if byte == 58 { frames[index].expect = .value }
        case .comma:
            if byte == 44 { frames[index].expect = frames[index].object ? .key : .value; frames[index].key = nil }
        case .value:
            if byte == 34 { beginString(gemma: false) }
            else if byte == 60 { marker = [byte] }
            else if byte == 123 || byte == 91 {
                let parent = frames[index]
                markValue()
                guard frames.count < 64 else { skippedDepth = 1; skippedString = false; skippedEscape = false; return }
                if byte == 123, parent.envelope, !parent.object {
                    // Each batch member is a new call, including same-name
                    // siblings whose own path has not arrived yet.
                    target = nil; targetPath = nil; toolName = nil; content.reset(); callText.reset(); revision += 1
                    members += 1
                }
                let accepts = parent.acceptsPath && (!parent.object || ["arguments", "parameters", "function"].contains(parent.key ?? ""))
                frames.append(.init(object: byte == 123, acceptsPath: accepts,
                    envelope: parent.envelope && (!parent.object || parent.key == "function"), expect: byte == 123 ? .key : .value))
            } else { markValue() }
        }
    }
    private func markValue() { if !frames.isEmpty { frames[frames.count - 1].expect = .comma } }
    private func beginString(gemma: Bool, key: Bool = false) {
        self.gemma = gemma; string = true; escaped = false; raw = []; overflow = false; markerTail = []
        unescaper = StreamedJSONUnescaper(); nested = nil
        let frame = frames.last!
        if key { purpose = .key }
        else if frame.envelope, ["name", "tool", "function"].contains(frame.key ?? "") { purpose = .name }
        else if frame.acceptsPath, StreamedFileTargetLexer.pathKeys.contains((frame.key ?? "").lowercased()) { purpose = .path }
        else if frame.acceptsPath, ["arguments", "parameters"].contains(frame.key ?? ""), depth < 8 {
            purpose = .encoded; nested = StreamedTargetJSON(depth: depth + 1, content: content, callText: callText)
        } else if frame.acceptsPath, StreamedFileTargetLexer.contentKeys.contains(frame.key ?? "") {
            purpose = .content; content.begin(); callText.begin()
        } else if frame.acceptsPath, !["id", "type", "call_id"].contains(frame.key ?? "") { purpose = .argument; callText.begin()
        } else { purpose = .discard }
    }
    private func stringByte(_ byte: UInt8, literal: Bool) {
        switch purpose {
        case .key, .path, .name:
            let limit = purpose == .key ? 128 : 4096
            if !overflow, raw.count < limit { raw.append(byte) } else { overflow = true; raw = [] }
        case .encoded:
            for decoded in literal ? [byte] : unescaper.consume(byte) { nested?.consume(decoded) }
            if let found = nested?.target, found != target { target = found; targetPath = nested?.targetPath; content.changed(); revision += 1 }
        case .content:
            for decoded in literal ? [byte] : unescaper.consume(byte) { content.append(decoded); callText.append(decoded) }
        case .argument:
            for decoded in literal ? [byte] : unescaper.consume(byte) { callText.append(decoded) }
        case .discard: break
        }
    }
    private func finishString() {
        string = false
        if purpose == .argument || purpose == .content { callText.finish() }
        let decoded: String? = overflow ? nil : (gemma ? String(bytes: raw, encoding: .utf8)
            : try? JSONDecoder().decode(String.self, from: Data([34] + raw + [34])))
        if purpose == .key {
            frames[frames.count - 1].key = decoded
            frames[frames.count - 1].expect = .colon
        } else {
            if purpose == .name, let decoded, !decoded.isEmpty, decoded.utf8.count <= 128,
               decoded.utf8.allSatisfy({ (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || [95, 45, 46].contains($0) }) { toolName = decoded }
            if purpose == .path, let decoded, let found = StreamedFileTargetLexer.filename(decoded) { target = found; targetPath = decoded; content.changed(); revision += 1 }
            markValue()
        }
        raw = []; nested = nil
    }
}

/// Incremental JSON unescaping only for string-encoded argument objects. The
/// ordinary JSON decoder still validates completed keys/path strings.
private struct StreamedJSONUnescaper {
    private var escaped = false
    private var remaining = 0
    private var value: UInt32 = 0
    private var high: UInt32?
    private var invalid = false
    mutating func consume(_ byte: UInt8) -> [UInt8] {
        guard !invalid else { return [] }
        if remaining > 0 {
            let digit: UInt32
            switch byte {
            case 48...57: digit = UInt32(byte - 48)
            case 65...70: digit = UInt32(byte - 55)
            case 97...102: digit = UInt32(byte - 87)
            default: invalid = true; return []
            }
            value = value * 16 + digit; remaining -= 1
            guard remaining == 0 else { return [] }
            if (0xD800...0xDBFF).contains(value) { high = value; return [] }
            let scalar: UInt32
            if let high {
                guard (0xDC00...0xDFFF).contains(value) else { invalid = true; return [] }
                scalar = 0x10000 + (high - 0xD800) * 0x400 + value - 0xDC00
                self.high = nil
            } else { scalar = value }
            guard let unicode = UnicodeScalar(scalar) else { invalid = true; return [] }
            return Array(String(unicode).utf8)
        }
        if escaped {
            escaped = false
            if byte == 117 { remaining = 4; value = 0; return [] }
            let decoded: UInt8
            switch byte {
            case 34, 47, 92: decoded = byte
            case 98: decoded = 8
            case 102: decoded = 12
            case 110: decoded = 10
            case 114: decoded = 13
            case 116: decoded = 9
            default: invalid = true; return []
            }
            guard high == nil else { invalid = true; return [] }
            return [decoded]
        }
        if byte == 92 { escaped = true; return [] }
        guard high == nil, byte >= 32 else { invalid = true; return [] }
        return [byte]
    }
}

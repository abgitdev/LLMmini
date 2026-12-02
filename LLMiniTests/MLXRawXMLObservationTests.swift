import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest
@testable import LLMini

/// Test-target only. Decode never performs I/O, awaits, changes its return
/// value, or throws when this evidence budget is exhausted.
final class MLXRawXMLRecorder: @unchecked Sendable {
    static let maximumBytes = 4 * 1_024 * 1_024
    static let maximumObservations = 8_192

    struct Observation: Codable, Equatable {
        enum Kind: String, Codable { case eosTokenRead, decoded, incrementalDecoded, incrementalFinish }
        let ordinal: Int
        let kind: Kind
        let tokenIDs: [Int]
        let skipSpecialTokens: Bool
        let decodedUTF8: Data
    }
    struct Snapshot: Codable {
        let observations: [Observation]
        let chargedBytes: Int
        let byteLimit: Int
        let observationLimit: Int
        let incompleteReason: String?
    }

    private let lock = NSLock()
    private let byteLimit: Int
    private let observationLimit: Int
    private var observations: [Observation] = []
    private var chargedBytes = 0
    private var incompleteReason: String?

    init(byteLimit: Int = maximumBytes, observationLimit: Int = maximumObservations) {
        self.byteLimit = min(Self.maximumBytes, max(0, byteLimit))
        self.observationLimit = min(Self.maximumObservations, max(0, observationLimit))
    }

    func observe(_ event: MLXTokenizerObservation) {
        lock.lock()
        defer { lock.unlock() }
        guard incompleteReason == nil else { return }
        guard observations.count < observationLimit else {
            incompleteReason = "observation-limit"
            return
        }
        let ids: [Int], text: String, skip: Bool, kind: Observation.Kind
        switch event {
        case .eosTokenRead:
            ids = []; text = ""; skip = false; kind = .eosTokenRead
        case .decoded(let tokenIDs, let skipSpecialTokens, let value):
            ids = tokenIDs; text = value; skip = skipSpecialTokens; kind = .decoded
        case .incrementalDecoded(let token, let skipSpecialTokens, let value):
            ids = token.map { [$0] } ?? []; text = value; skip = skipSpecialTokens
            kind = token == nil ? .incrementalFinish : .incrementalDecoded
        }
        // Conservative charge includes compact JSON/base64 expansion and
        // per-record overhead. Check operands before multiplication/allocation.
        let textBytes = text.utf8.count
        guard ids.count <= byteLimit / 24, textBytes <= byteLimit / 2 else {
            incompleteReason = "byte-limit"
            return
        }
        let charge = 256 + ids.count * 24 + textBytes * 2
        guard charge <= byteLimit - chargedBytes else {
            incompleteReason = "byte-limit"
            return
        }
        observations.append(.init(ordinal: observations.count, kind: kind,
                                  tokenIDs: ids, skipSpecialTokens: skip,
                                  decodedUTF8: Data(text.utf8)))
        chargedBytes += charge
    }

    func snapshot() -> Snapshot {
        lock.lock()
        defer { lock.unlock() }
        return .init(observations: observations, chargedBytes: chargedBytes,
                     byteLimit: byteLimit, observationLimit: observationLimit,
                     incompleteReason: incompleteReason)
    }
}

/// A checked replay of the PINNED NaiveStreamingDetokenizer, not a second
/// decoder. Its returned prefixes cannot simply be concatenated. No text from
/// the task or the expected file is used to fill gaps or repair this evidence.
enum MLXRawXMLReconstruction {
    struct Pass {
        let index: Int
        var text = ""
    }
    struct Result {
        let passes: [Pass]
        let incompleteReasons: [String]
        var isComplete: Bool { incompleteReasons.isEmpty }
    }

    static func replay(_ snapshot: MLXRawXMLRecorder.Snapshot) -> Result {
        var passes: [Pass] = []
        var reasons = snapshot.incompleteReason.map { [$0] } ?? []
        var segmentTokens: [Int] = []
        var segment = ""
        var expectedBaseline: Int?
        for (offset, observation) in snapshot.observations.enumerated() {
            guard observation.ordinal == offset else {
                reasons.append("noncontiguous-observation-order"); break
            }
            if observation.kind == .eosTokenRead {
                guard expectedBaseline == nil else {
                    reasons.append("EOS-read-during-newline-baseline-reset"); break
                }
                passes.append(.init(index: passes.count))
                segmentTokens = []; segment = ""
                continue
            }
            guard !passes.isEmpty, !observation.skipSpecialTokens,
                  let decoded = String(data: observation.decodedUTF8, encoding: .utf8) else {
                reasons.append("decode-outside-pinned-observer-contract"); break
            }
            if observation.kind == .incrementalDecoded || observation.kind == .incrementalFinish {
                guard expectedBaseline == nil, observation.tokenIDs.count == (observation.kind == .incrementalFinish ? 0 : 1) else {
                    reasons.append("invalid-incremental-observation"); break
                }
                passes[passes.count - 1].text += decoded
                continue
            }
            if let token = expectedBaseline {
                guard observation.tokenIDs == [token] else {
                    reasons.append("invalid-newline-baseline-token"); break
                }
                segmentTokens = [token]
                segment = decoded
                expectedBaseline = nil
                continue
            }
            guard observation.tokenIDs.count == segmentTokens.count + 1,
                  observation.tokenIDs.dropLast().elementsEqual(segmentTokens),
                  decoded.hasPrefix(segment), decoded.count >= segment.count else {
                reasons.append("invalid-detokenizer-prefix-transition"); break
            }
            let delta = String(decoded.suffix(decoded.count - segment.count))
            segmentTokens = observation.tokenIDs
            // The actual detokenizer does not update its String baseline while
            // the next UTF-8 character is incomplete.
            if delta.last == "\u{fffd}" { continue }
            passes[passes.count - 1].text += delta
            if delta.hasSuffix("\n") {
                expectedBaseline = observation.tokenIDs.last
            } else {
                segment = decoded
            }
        }
        if expectedBaseline != nil { reasons.append("missing-newline-baseline-read") }
        if passes.isEmpty { reasons.append("no-generation-boundary-observed") }
        return .init(passes: passes, incompleteReasons: reasons)
    }
}

struct MLXRawXMLEvidence: Encodable {
    let evidenceKind = "test-only-pre-parser-observation-not-model-or-UI-acceptance"
    let interpretation = "XML outer newlines may be protocol padding. Counts and parser changes alone do not assign semantic fault to the model."
    let format: String
    let observationCount: Int
    let reconstructedPassCount: Int
    let incompleteReasons: [String]
    let candidates: [Candidate]

    struct Candidate: Encodable {
        let pass: Int
        let rawFunctionUTF8: Data
        let rawContentUTF8: Data
        let leadingLFCount: Int
        let trailingLFCount: Int
        let nativeParsedArguments: [String: JSONValue]
        let nativeContentUTF8: Data
        let parserChangedContentBytes: Bool
        let matchingDurableCallIDs: [UUID]
        var durableLinkVerified: Bool
    }

    static func make(snapshot: MLXRawXMLRecorder.Snapshot, format: String,
                     stopStrings: [String], schemaJSON: String?,
                     durableCalls: [AgentRuntime.ToolCall]) -> Self {
        let replay = MLXRawXMLReconstruction.replay(snapshot)
        var reasons = replay.incompleteReasons
        var candidates: [Candidate] = []
        if format != ToolCallFormat.xmlFunction.rawValue { reasons.append("not-native-XML-function-format") }
        let tools = schemas(schemaJSON)
        if tools == nil { reasons.append("frozen-tool-schema-unavailable") }
        // Never certify a prefix if observation loss or an unexpected decoder
        // transition could have changed the bytes preceding a function.
        if reasons.isEmpty, let tools {
            let parser = XMLFunctionParser(startTag: "<tool_call>", endTag: "</tool_call>")
            for pass in replay.passes {
                if stopStrings.contains(where: { !$0.isEmpty && pass.text.contains($0) }) {
                    reasons.append("stop-string-present-in-pass-\(pass.index)")
                    continue
                }
                let functions = matches(#"<function=([\s\S]*?)</function>"#, in: pass.text)
                guard functions.count < 65 else {
                    reasons.append("function-candidate-limit"); continue
                }
                for function in functions {
                    guard let native = parser.parse(content: function, tools: tools),
                          native.function.name == "write_file" else { continue }
                    guard candidates.count < 64 else {
                        reasons.append("write-candidate-limit"); break
                    }
                    // One exact, unambiguous canonical content parameter.
                    // Aliases/duplicates/malformed XML are retained in the
                    // observation tape but are not interpreted as proof.
                    let contents = captures(#"<parameter=content>([\s\S]*?)</parameter>"#, in: function)
                    guard contents.count == 1,
                          let nativeContent = native.function.arguments["content"]?.asString() else {
                        reasons.append("ambiguous-content-parameter"); continue
                    }
                    let raw = Data(contents[0].utf8)
                    let nativeBytes = Data(nativeContent.utf8)
                    let ids = durableCalls.filter {
                        $0.name == native.function.name && $0.arguments == native.function.arguments
                    }.map(\.id)
                    let matchingIDs = Array(Set(ids)).sorted { $0.uuidString < $1.uuidString }
                    if matchingIDs.isEmpty { reasons.append("native-write-has-no-matching-durable-call") }
                    if matchingIDs.count > 1 { reasons.append("native-write-matches-multiple-durable-calls") }
                    candidates.append(.init(
                        pass: pass.index, rawFunctionUTF8: Data(function.utf8), rawContentUTF8: raw,
                        leadingLFCount: raw.prefix(while: { $0 == 10 }).count,
                        trailingLFCount: raw.reversed().prefix(while: { $0 == 10 }).count,
                        nativeParsedArguments: native.function.arguments, nativeContentUTF8: nativeBytes,
                        parserChangedContentBytes: raw != nativeBytes,
                        matchingDurableCallIDs: matchingIDs, durableLinkVerified: matchingIDs.count == 1
                    ))
                }
            }
            if candidates.isEmpty { reasons.append("no-complete-canonical-write-file-observed") }
            // The reverse relation must also be unique: repeated XML examples
            // or calls with identical arguments cannot both certify one call.
            for index in candidates.indices where candidates[index].matchingDurableCallIDs.count == 1 {
                let id = candidates[index].matchingDurableCallIDs[0]
                if candidates.filter({ $0.matchingDurableCallIDs.contains(id) }).count > 1 {
                    candidates[index].durableLinkVerified = false
                    reasons.append("durable-call-matches-multiple-raw-writes")
                }
            }
        }
        // An omitted or uninterpretable raw candidate can also match an
        // otherwise unique durable call. A partial tape/analysis therefore
        // cannot certify any one-to-one link, even for a valid earlier prefix.
        if !reasons.isEmpty {
            for index in candidates.indices { candidates[index].durableLinkVerified = false }
        }
        return .init(format: format, observationCount: snapshot.observations.count,
                     reconstructedPassCount: replay.passes.count,
                     incompleteReasons: reasons, candidates: candidates)
    }

    private static func schemas(_ text: String?) -> [ToolSpec]? {
        guard let text, text.utf8.count <= 256 * 1_024,
              let values = try? JSONDecoder().decode([JSONValue].self, from: Data(text.utf8)) else { return nil }
        var result: [ToolSpec] = []
        for value in values {
            guard case .object(let dictionary) = value else { return nil }
            result.append(dictionary.mapValues(sendable))
        }
        return result
    }

    private static func sendable(_ value: JSONValue) -> any Sendable {
        switch value {
        case .null: NSNull()
        case .bool(let value): value
        case .int(let value): value
        case .double(let value): value
        case .string(let value): value
        case .array(let value): value.map(sendable)
        case .object(let value): value.mapValues(sendable)
        }
    }

    private static func matches(_ pattern: String, in text: String) -> [String] {
        guard let expression = try? NSRegularExpression(pattern: pattern) else { return [] }
        return expression.matches(in: text, range: NSRange(text.startIndex..., in: text)).prefix(65).compactMap {
            Range($0.range, in: text).map { String(text[$0]) }
        }
    }
    private static func captures(_ pattern: String, in text: String) -> [String] {
        guard let expression = try? NSRegularExpression(pattern: pattern) else { return [] }
        return expression.matches(in: text, range: NSRange(text.startIndex..., in: text)).prefix(2).compactMap {
            Range($0.range(at: 1), in: text).map { String(text[$0]) }
        }
    }
}

final class MLXRawXMLObservationTests: XCTestCase {
    func testForwardingReturnsExactValuesAndCallsBaseExactlyOnce() throws {
        let base = ObservationTokenizerSpy()
        let recorder = MLXRawXMLRecorder()
        let tokenizer = MLXObservingTokenizer(base: base, observe: { recorder.observe($0) })
        XCTAssertEqual(tokenizer.encode(text: "a\n", addSpecialTokens: false), [97, 10])
        XCTAssertEqual(tokenizer.decode(tokenIds: [97, 10], skipSpecialTokens: true), "a\n")
        XCTAssertEqual(tokenizer.convertTokenToId("eos"), 999)
        XCTAssertEqual(tokenizer.convertIdToToken(999), "eos")
        XCTAssertEqual(tokenizer.bosToken, "bos")
        XCTAssertEqual(tokenizer.eosToken, "eos")
        XCTAssertEqual(tokenizer.unknownToken, "unknown")
        XCTAssertEqual(try tokenizer.applyChatTemplate(messages: [["role": "user", "content": "x\n"]],
                                                     tools: [["name": "unchanged"]], additionalContext: ["flag": false]), [77])
        XCTAssertEqual(base.calls, ["encode:false:a\n", "decode:true:97,10", "token:eos", "id:999",
                                    "bos", "eos", "unknown", "template"])
        XCTAssertEqual(base.templateContent, "x\n")
        XCTAssertEqual(base.templateTool, "unchanged")
        XCTAssertEqual(base.templateFlag, false)
        XCTAssertEqual(recorder.snapshot().observations.count, 2)
    }

    func testRecorderCountBoundNeverChangesDecodedReturnValue() {
        let base = ObservationTokenizerSpy()
        let recorder = MLXRawXMLRecorder(observationLimit: 2)
        let tokenizer = MLXObservingTokenizer(base: base, observe: { recorder.observe($0) })
        _ = tokenizer.eosToken
        for _ in 0..<6 { XCTAssertEqual(tokenizer.decode(tokenIds: [65], skipSpecialTokens: false), "A") }
        let snapshot = recorder.snapshot()
        XCTAssertEqual(snapshot.observations.count, 2)
        XCTAssertEqual(snapshot.incompleteReason, "observation-limit")
        XCTAssertEqual(base.calls.filter { $0.hasPrefix("decode:") }.count, 6)
        XCTAssertFalse(MLXRawXMLReconstruction.replay(snapshot).isComplete)
    }

    func testRecorderByteBoundRetainsPrefixAndMarksIncomplete() throws {
        let recorder = MLXRawXMLRecorder(byteLimit: 600)
        recorder.observe(.eosTokenRead)
        recorder.observe(.decoded(tokenIDs: [1], skipSpecialTokens: false, text: "a"))
        recorder.observe(.decoded(tokenIDs: [1, 2], skipSpecialTokens: false, text: String(repeating: "x", count: 1_000)))
        let snapshot = recorder.snapshot()
        XCTAssertEqual(snapshot.observations.count, 2)
        XCTAssertEqual(snapshot.incompleteReason, "byte-limit")
        XCTAssertLessThanOrEqual(snapshot.chargedBytes, 600)
        XCTAssertLessThanOrEqual(try JSONEncoder().encode(snapshot).count, MLXRawXMLRecorder.maximumBytes)
    }

    func testPinnedReplayPreservesSplitTagsUnicodeAndNewlineBaselines() {
        let text = "<tool_call><function=write_file><parameter=content>é🐦\n\n</parameter></function></tool_call>"
        let recorder = MLXRawXMLRecorder()
        XCTAssertEqual(feed(text, into: recorder), text)
        let replay = MLXRawXMLReconstruction.replay(recorder.snapshot())
        XCTAssertTrue(replay.isComplete, replay.incompleteReasons.description)
        XCTAssertEqual(replay.passes.map(\.text), [text])
        XCTAssertTrue(recorder.snapshot().observations.contains {
            String(data: $0.decodedUTF8, encoding: .utf8)?.contains("\u{fffd}") == true
        }, "Fixture must exercise incomplete UTF-8 decoding")
    }

    func testPinnedReplaySeparatesNativePassesAndDoesNotDuplicateResetToken() {
        let recorder = MLXRawXMLRecorder()
        XCTAssertEqual(feed("first\n\n", into: recorder), "first\n\n")
        XCTAssertEqual(feed("second\nthird", into: recorder), "second\nthird")
        let replay = MLXRawXMLReconstruction.replay(recorder.snapshot())
        XCTAssertTrue(replay.isComplete, replay.incompleteReasons.description)
        XCTAssertEqual(replay.passes.map(\.text), ["first\n\n", "second\nthird"])
    }

    func testPinnedReplayRejectsMissingBoundarySkipAndInvalidPrefixes() {
        let scenarios: [[MLXTokenizerObservation]] = [
            [.decoded(tokenIDs: [1], skipSpecialTokens: false, text: "x")],
            [.eosTokenRead, .decoded(tokenIDs: [1], skipSpecialTokens: true, text: "x")],
            [.eosTokenRead, .decoded(tokenIDs: [1, 2], skipSpecialTokens: false, text: "x")],
            [.eosTokenRead, .decoded(tokenIDs: [1], skipSpecialTokens: false, text: "ab"),
             .decoded(tokenIDs: [1, 2], skipSpecialTokens: false, text: "xc")],
            [.eosTokenRead, .decoded(tokenIDs: [1], skipSpecialTokens: false, text: "\n")],
            [.eosTokenRead, .decoded(tokenIDs: [1], skipSpecialTokens: false, text: "\n"), .eosTokenRead],
            [.eosTokenRead, .decoded(tokenIDs: [1], skipSpecialTokens: false, text: "\n"),
             .decoded(tokenIDs: [2], skipSpecialTokens: false, text: "\n")],
        ]
        for events in scenarios {
            let recorder = MLXRawXMLRecorder()
            events.forEach(recorder.observe)
            XCTAssertFalse(MLXRawXMLReconstruction.replay(recorder.snapshot()).isComplete)
        }
    }

    func testRawZeroOneTwoLFAndPaddingCompareWithActualNativeParser() throws {
        let schema = try GGUFToolProtocol.promptMetadata(for: AgentToolbox.toolSpecs).schemaJSON
        for leading in 0...2 {
            for trailing in 0...2 {
                let raw = String(repeating: "\n", count: leading) + "let value = 1" + String(repeating: "\n", count: trailing)
                let expected = String(repeating: "\n", count: max(0, leading - 1)) + "let value = 1" + String(repeating: "\n", count: max(0, trailing - 1))
                let xml = function(content: raw)
                let recorder = MLXRawXMLRecorder()
                XCTAssertEqual(feed(xml, into: recorder), xml)
                let call = AgentRuntime.ToolCall(name: "write_file", arguments: ["path": .string("source.swift"), "content": .string(expected)])
                let evidence = MLXRawXMLEvidence.make(snapshot: recorder.snapshot(), format: "xml_function",
                                                     stopStrings: [], schemaJSON: schema, durableCalls: [call])
                XCTAssertTrue(evidence.incompleteReasons.isEmpty, evidence.incompleteReasons.description)
                let candidate = try XCTUnwrap(evidence.candidates.first)
                XCTAssertEqual(evidence.candidates.count, 1)
                XCTAssertEqual(candidate.leadingLFCount, leading)
                XCTAssertEqual(candidate.trailingLFCount, trailing)
                XCTAssertEqual(candidate.rawContentUTF8, Data(raw.utf8))
                XCTAssertEqual(candidate.nativeContentUTF8, Data(expected.utf8))
                XCTAssertEqual(candidate.matchingDurableCallIDs, [call.id])
                XCTAssertTrue(candidate.durableLinkVerified)
                XCTAssertEqual(candidate.parserChangedContentBytes, raw != expected)
            }
        }
    }

    func testEmptyContentAndDurableMismatchAreNotAutomaticallyRepaired() throws {
        let recorder = MLXRawXMLRecorder()
        _ = feed(function(content: ""), into: recorder)
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: ["path": .string("source.swift"), "content": .string("\n")])
        let evidence = MLXRawXMLEvidence.make(snapshot: recorder.snapshot(), format: "xml_function", stopStrings: [],
                                             schemaJSON: try GGUFToolProtocol.promptMetadata(for: AgentToolbox.toolSpecs).schemaJSON,
                                             durableCalls: [call])
        let candidate = try XCTUnwrap(evidence.candidates.first)
        XCTAssertTrue(candidate.rawContentUTF8.isEmpty)
        XCTAssertTrue(candidate.nativeContentUTF8.isEmpty)
        XCTAssertTrue(candidate.matchingDurableCallIDs.isEmpty)
        XCTAssertFalse(candidate.durableLinkVerified)
        XCTAssertTrue(evidence.incompleteReasons.contains("native-write-has-no-matching-durable-call"))
        XCTAssertEqual(call.arguments["content"]?.asString(), "\n")
    }

    func testRepeatedRawOrDurableCallsCannotClaimAUniqueEvidenceLink() throws {
        let schema = try GGUFToolProtocol.promptMetadata(for: AgentToolbox.toolSpecs).schemaJSON
        let arguments: [String: JSONValue] = ["path": .string("source.swift"), "content": .string("x")]
        let first = AgentRuntime.ToolCall(name: "write_file", arguments: arguments)
        let second = AgentRuntime.ToolCall(name: "write_file", arguments: arguments)
        let recorder = MLXRawXMLRecorder()
        _ = feed(function(content: "x\n"), into: recorder)
        let multipleDurable = MLXRawXMLEvidence.make(snapshot: recorder.snapshot(), format: "xml_function", stopStrings: [],
                                                     schemaJSON: schema, durableCalls: [first, second])
        XCTAssertTrue(multipleDurable.incompleteReasons.contains("native-write-matches-multiple-durable-calls"))
        XCTAssertEqual(multipleDurable.candidates.first?.matchingDurableCallIDs.count, 2)
        XCTAssertEqual(multipleDurable.candidates.first?.durableLinkVerified, false)
        _ = feed(function(content: "x\n"), into: recorder)
        let multipleRaw = MLXRawXMLEvidence.make(snapshot: recorder.snapshot(), format: "xml_function", stopStrings: [],
                                                 schemaJSON: schema, durableCalls: [first])
        XCTAssertEqual(multipleRaw.candidates.count, 2)
        XCTAssertTrue(multipleRaw.incompleteReasons.contains("durable-call-matches-multiple-raw-writes"))
        XCTAssertTrue(multipleRaw.candidates.allSatisfy { !$0.durableLinkVerified })
    }

    func testStopStringUnsupportedFormatAndMissingSchemaPreventCertification() throws {
        let recorder = MLXRawXMLRecorder()
        _ = feed(function(content: "STOP\n"), into: recorder)
        let schema = try GGUFToolProtocol.promptMetadata(for: AgentToolbox.toolSpecs).schemaJSON
        for (format, stops, selectedSchema) in [("xml_function", ["STOP"], Optional(schema)), ("json", [], Optional(schema)), ("xml_function", [], nil)] {
            let evidence = MLXRawXMLEvidence.make(snapshot: recorder.snapshot(), format: format, stopStrings: stops,
                                                 schemaJSON: selectedSchema, durableCalls: [])
            XCTAssertFalse(evidence.incompleteReasons.isEmpty)
            XCTAssertTrue(evidence.candidates.isEmpty)
        }
    }

    func testExcludedLaterCandidateInvalidatesEarlierUniqueDurableLink() throws {
        let schema = try GGUFToolProtocol.promptMetadata(for: AgentToolbox.toolSpecs).schemaJSON
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: [
            "path": .string("source.swift"), "content": .string("x"),
        ])
        let cases: [(String, [String], String)] = [
            (function(content: "first</parameter><parameter=content>second"), [], "ambiguous-content-parameter"),
            (function(content: "STOP\n"), ["STOP"], "stop-string-present-in-pass-1"),
        ]
        for (laterXML, stopStrings, reason) in cases {
            let recorder = MLXRawXMLRecorder()
            _ = feed(function(content: "x\n"), into: recorder)
            _ = feed(laterXML, into: recorder)
            let evidence = MLXRawXMLEvidence.make(snapshot: recorder.snapshot(), format: "xml_function",
                                                 stopStrings: stopStrings, schemaJSON: schema, durableCalls: [call])
            XCTAssertEqual(evidence.candidates.count, 1, "The valid prefix remains available for inspection")
            let earlier = try XCTUnwrap(evidence.candidates.first)
            XCTAssertEqual(earlier.matchingDurableCallIDs, [call.id])
            XCTAssertEqual(earlier.nativeContentUTF8, Data("x".utf8))
            XCTAssertTrue(evidence.incompleteReasons.contains(reason))
            XCTAssertFalse(earlier.durableLinkVerified, "Omitted later candidates prevent global one-to-one certification")
        }
    }

    @MainActor
    func testEngineObserverRequiresFreshEngineAndPreservesProcessor() async throws {
        let engine = LLMEngine()
        do { _ = try await engine._installTokenizerObserverForTesting { _ in }; XCTFail("Empty engine accepted") }
        catch {}
        let base = ObservationTokenizerSpy()
        let processor = ObservationNoGenerationProcessor()
        let container = MLXLMCommon.ModelContainer(context: .init(configuration: .init(id: "observer-fixture", toolCallFormat: .xmlFunction),
            model: ObservationNoGenerationModel(), processor: processor, tokenizer: base))
        let url = URL(fileURLWithPath: "/tmp/llmini-observer-synthetic-model")
        engine._installLoadedMetadataForTesting(DiscoveredModel(inspection: .init(canonicalURL: url, format: .mlxSafetensors,
            architecture: "nemotron_h", kind: .llm, capabilities: .unknown, weightLayout: .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true)), tokensPerSecond: 0)
        engine._installChatContainerForTesting(container)
        let recorder = MLXRawXMLRecorder()
        let setup = try await engine._installTokenizerObserverForTesting { recorder.observe($0) }
        XCTAssertEqual(setup.format, "xml_function")
        XCTAssertTrue(setup.stopStrings.isEmpty)
        let retainedProcessor = await container.processor
        XCTAssertTrue((retainedProcessor as? ObservationNoGenerationProcessor) === processor)
        let tokenizer = await container.tokenizer
        XCTAssertTrue(tokenizer is MLXObservingTokenizer)
        XCTAssertEqual(tokenizer.decode(tokenIds: [65, 10], skipSpecialTokens: false), "A\n")
        XCTAssertEqual(base.calls, ["decode:false:65,10"])
        do { _ = try await engine._installTokenizerObserverForTesting { _ in }; XCTFail("Duplicate observation accepted") }
        catch {}
        await engine.unload()
    }

    @MainActor
    func testRealPassObserverRefusesUnloadedMetadataAndSubstitutedEngines() async throws {
        let empty = LLMEngine()
        XCTAssertThrowsError(try empty._installRealMLXAgentPassObserverForTesting { _, _, _, _ in })
        let engine = makePreparedPassObserverEngine()
        // Even a concrete no-generation container with simulated continuity
        // cannot be presented as an observer of physical model inference.
        XCTAssertThrowsError(try engine._installRealMLXAgentPassObserverForTesting { _, _, _, _ in })
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in
            AsyncThrowingStream { $0.finish() }
        }
        XCTAssertThrowsError(try engine._installRealMLXAgentPassObserverForTesting { _, _, _, _ in })
        XCTAssertEqual(engine._generationStreamStartCountForTesting, 0)
        await engine.unload()
        XCTAssertThrowsError(try engine._installRealMLXAgentPassObserverForTesting { _, _, _, _ in })
    }

    @MainActor
    private func makePreparedPassObserverEngine() -> LLMEngine {
        // A concrete no-generation container tests observer admission only;
        // it does not claim a physical model load or an inference result.
        let engine = LLMEngine()
        let url = URL(fileURLWithPath: "/tmp/llmini-prepared-pass-observer-fixture")
        engine._installLoadedMetadataForTesting(DiscoveredModel(inspection: .init(canonicalURL: url,
            format: .mlxSafetensors, architecture: "nemotron_h", kind: .llm, capabilities: .unknown,
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true)), tokensPerSecond: 0)
        engine._installChatContainerForTesting(.init(context: .init(
            configuration: .init(id: "prepared-pass-observer-fixture"),
            model: ObservationNoGenerationModel(), processor: ObservationNoGenerationProcessor(),
            tokenizer: ObservationTokenizerSpy())))
        return engine
    }

    private func function(content: String) -> String {
        "<tool_call><function=write_file><parameter=path>source.swift</parameter><parameter=content>\(content)</parameter></function></tool_call>"
    }
    private func feed(_ text: String, into recorder: MLXRawXMLRecorder) -> String {
        let tokenizer = MLXObservingTokenizer(base: ObservationTokenizerSpy(), observe: { recorder.observe($0) })
        _ = tokenizer.eosToken
        var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        var output = ""
        for byte in text.utf8 {
            detokenizer.append(token: Int(byte))
            if let value = detokenizer.next() { output += value }
        }
        return output
    }
}

private final class ObservationTokenizerSpy: MLXLMCommon.Tokenizer, @unchecked Sendable {
    private let lock = NSLock()
    private var recordedCalls: [String] = []
    private(set) var templateContent: String?
    private(set) var templateTool: String?
    private(set) var templateFlag: Bool?
    var calls: [String] { lock.lock(); defer { lock.unlock() }; return recordedCalls }
    private func record(_ value: String) { lock.lock(); defer { lock.unlock() }; recordedCalls.append(value) }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        record("encode:\(addSpecialTokens):\(text)"); return text.utf8.map(Int.init)
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        record("decode:\(skipSpecialTokens):" + tokenIds.map(String.init).joined(separator: ","))
        return String(decoding: tokenIds.map { UInt8(truncatingIfNeeded: $0) }, as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? { record("token:\(token)"); return 999 }
    func convertIdToToken(_ id: Int) -> String? { record("id:\(id)"); return "eos" }
    var bosToken: String? { record("bos"); return "bos" }
    var eosToken: String? { record("eos"); return "eos" }
    var unknownToken: String? { record("unknown"); return "unknown" }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] {
        record("template")
        templateContent = messages.first?["content"] as? String
        templateTool = tools?.first?["name"] as? String
        templateFlag = additionalContext?["flag"] as? Bool
        return [77]
    }
}

private final class ObservationNoGenerationProcessor: UserInputProcessor, @unchecked Sendable {
    func prepare(input: UserInput) async throws -> LMInput {
        XCTFail("Observer fixtures must not prepare inference")
        throw CancellationError()
    }
}
private final class ObservationNoGenerationModel: Module, LanguageModel {
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult { throw CancellationError() }
    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray { XCTFail("Observer must not run a model"); return input }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
}

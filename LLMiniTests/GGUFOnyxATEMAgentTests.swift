import Foundation
import CryptoKit
import MLXLMCommon
import XCTest
@testable import LLMini

/// Opt-in evidence for an Onyx/ATEM GGUF: the first Agent pass of a real
/// task through the runtime's own Agent prompt path for a template with tools
/// (`GGUFRuntime.nativeToolPrompt` → `GGUFPromptFormatter.embeddedToolPrompt`),
/// tokenized by the model's own vocabulary as the runtime does (special tokens
/// added), plus the foreign-role markers the runtime derives from the same
/// template and what the pass-boundary stream and the call parser make of raw
/// model output. The model is a header-only stand-in on the internal disk:
/// `TEST_RUNNER_LLMINI_ONYX_STANDIN=<file.gguf>`,
/// `TEST_RUNNER_LLMINI_ONYX_FIXTURE=<dir with system.txt, user.txt, tools.json, optional raw/*.txt>`,
/// `TEST_RUNNER_LLMINI_ONYX_OUTPUT=<dir>`.
final class OnyxATEMAgentPromptEvidenceTests: XCTestCase {
    func testFirstAgentPassPromptAndBoundaryOnAStandIn() throws {
        let environment = ProcessInfo.processInfo.environment
        let modelURL = try PhysicalTestPaths.required("LLMINI_ONYX_STANDIN", environment: environment)
        let fixture = try PhysicalTestPaths.required("LLMINI_ONYX_FIXTURE", environment: environment)
        let output = try PhysicalTestPaths.required("LLMINI_ONYX_OUTPUT", environment: environment)
        for url in [modelURL, fixture, output] where url.path.hasPrefix("/Volumes/") || url.path.contains("/Desktop/") {
            throw XCTSkip("\(url.path) must be on the internal disk outside Desktop (no privacy prompt)")
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let vocab = try XCTUnwrap(GGUFVocabularyOnlyModelForTesting(path: modelURL.path))
        let template = try XCTUnwrap(vocab.chatTemplate)
        func read(_ name: String) throws -> String {
            try String(contentsOf: fixture.appendingPathComponent(name), encoding: .utf8)
        }
        let system = try read("system.txt"), user = try read("user.txt"), toolsJSON = try read("tools.json")
        let specs = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(toolsJSON.utf8)) as? [[String: Any]])
        let names = specs.compactMap { ($0["function"] as? [String: Any])?["name"] as? String }
        XCTAssertEqual(names.count, specs.count)

        // GGUFRuntime.load / init, exactly as for this template.
        let onyx = template.contains("<atem:function_calls>") && template.contains("reasoning_strength")
        // The runtime's Harmony decision: the template, and every marker one special token.
        let harmonyTemplate = HarmonyToolProtocol.supports(template: template)
        func single(_ marker: String) -> Int32? { let ids = vocab.tokens(marker); return ids.count == 1 ? ids[0] : nil }
        let harmonyControlOnly = harmonyTemplate
            && HarmonyToolProtocol.markers.allSatisfy { single($0).map(vocab.isControl) ?? false }
        let harmony = harmonyTemplate && HarmonyToolProtocol.markers.allSatisfy { marker in
            single(marker).map { GGUFHarmonyVocabulary.isProtocolToken(control: vocab.isControl($0),
                                                                     attributes: vocab.attributes($0)) } ?? false
        }
        let inkling = InklingToolProtocol.supports(template: template)
        let fields = ToolTurnReasoningCarrier.fields(in: template)
        let eos = vocab.piece(vocab.endOfSequence)
        // LLMEngine.ggufStream for an Agent pass at level Low.
        var options = GGUFPromptOptions(reasoningStrength: .low,
            tools: GGUFToolPromptMetadata(schemaJSON: toolsJSON, names: names,
                                          lazyGrammar: GGUFToolProtocol.constrainedGrammar(toolNames: names)),
            declaredReasoningStrengths: Array(ModelPackageProbe.reasoningStrengths(in: template)).sorted { $0.rawValue < $1.rawValue })
        options.isAgentPass = true
        func render(_ messages: [GGUFChatMessage]) throws -> String {
            try XCTUnwrap(GGUFPromptFormatter.embeddedToolPrompt(messages, template: template, options: options,
                eosToken: eos, mediaMarker: nil, reasoningFields: fields))
        }
        let messages = [GGUFChatMessage(role: "system", content: system), GGUFChatMessage(role: "user", content: user)]
        let prompt = try render(messages)
        let ids = vocab.tokens(prompt, addSpecial: true)
        try Data(prompt.utf8).write(to: output.appendingPathComponent("app-prompt.txt"))
        try Data(ids.map(String.init).joined(separator: " ").utf8).write(to: output.appendingPathComponent("app-prompt-ids.txt"))

        // The runtime's foreign-role probes (GGUFRuntime.generate, Agent pass).
        let roleProbeMessages = AgentForeignRoleBoundaryPolicy.probeMessages.compactMap { message -> GGUFChatMessage? in
            guard let role = message["role"] as? String, let content = message["content"] as? String else { return nil }
            return GGUFChatMessage(role: role, content: content)
        }
        let roleProbe = try? render(roleProbeMessages)
        let toolRoleProbe = names.sorted().first.flatMap { name -> String? in
            var probe = Array(roleProbeMessages.prefix(1))
            var assistant = GGUFChatMessage(role: "assistant", content: "")
            assistant.toolCalls = [ToolCall(function: .init(name: name, arguments: [:] as [String: JSONValue]),
                                            id: "role_boundary_probe")]
            probe.append(assistant)
            var tool = GGUFChatMessage(role: "tool", content: "LLMiniRoleBoundaryProbeTool", name: name)
            tool.toolCallID = "role_boundary_probe"
            probe.append(tool)
            return try? render(probe)
        }
        // The runtime's former choice: the derived markers (also for a Harmony template
        // whose markers are not all control tokens).
        let derivedMarkers = harmonyControlOnly ? HarmonyToolProtocol.foreignRoleMarkers
            : AgentForeignRoleBoundaryPolicy.markers(renderedProbe: roleProbe ?? "", renderedToolProbe: toolRoleProbe)
        let family: GGUFPromptFamily = inkling ? .inkling : onyx ? .onyxATEM : .embedded
        let markers = GGUFAgentRoleBoundary.markers(family: family, harmony: harmony,
            renderedProbe: roleProbe, renderedToolProbe: toolRoleProbe)
        try Data((roleProbe ?? "<nil>").utf8).write(to: output.appendingPathComponent("role-probe.txt"))
        try Data((toolRoleProbe ?? "<nil>").utf8).write(to: output.appendingPathComponent("tool-role-probe.txt"))

        // Raw model output (special tokens spelled), as the runtime feeds it to
        // the boundary stream, then to the call parser.
        let renderedSuffix = String(prompt.suffix(64))
        var samples: [[String: Any]] = []
        let rawDirectory = fixture.appendingPathComponent("raw", isDirectory: true)
        let rawFiles = ((try? FileManager.default.contentsOfDirectory(at: rawDirectory, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "txt" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        func boundary(_ raw: String, _ markers: [String]) -> [String: Any] {
            var stream = AgentForeignRoleBoundaryStream(markers: markers, renderedSuffix: renderedSuffix)
            var delivered = ""
            for character in raw where !stream.didStop { delivered += stream.consume(String(character)) }
            if !stream.didStop { delivered += stream.finish() }
            return ["stoppedAtForeignMarker": stream.didStop, "deliveredBytes": delivered.utf8.count,
                    "deliveredTail": String(delivered.suffix(120)),
                    "calls": GGUFToolProtocol.calls(in: delivered).map(\.function.name),
                    "visible": String(GGUFOutputNormalizer.displayText(from: delivered, thinkingEnabled: false,
                                                                        harmony: markers == HarmonyToolProtocol.foreignRoleMarkers).prefix(160))]
        }
        for file in rawFiles {
            let raw = try String(contentsOf: file, encoding: .utf8)
            samples.append(["file": file.lastPathComponent, "rawBytes": raw.utf8.count,
                            "derivedMarkers": boundary(raw, derivedMarkers), "runtimeMarkers": boundary(raw, markers)])
        }

        let probe = vocab.tokens("<|start|>")
        func idOf(_ text: String) -> Int32? { let t = vocab.tokens(text); return t.count == 1 ? t[0] : nil }
        let specials = ["<|start|>", "<|message|>", "<|channel|>", "<|constrain|>", "<|eot|>", "<|eom|>", "<|end|>",
                        "<|return|>", "<|call|>"]
            .map { text -> [String: Any] in
                guard let id = idOf(text) else { return ["text": text, "singleToken": false] }
                return ["text": text, "id": id, "endsGeneration": vocab.endsGeneration(id), "control": vocab.isControl(id),
                        "attributes": vocab.attributes(id)]
            }
        let summary: [String: Any] = [
            "family": ["onyxATEM": onyx, "harmonyTemplate": harmonyTemplate, "harmonyControlOnly": harmonyControlOnly,
                       "harmony": harmony, "inkling": inkling],
            "reasoningFields": fields,
            "eos": ["id": vocab.endOfSequence, "text": eos],
            "promptBytes": prompt.utf8.count,
            "promptTokens": ids.count,
            "firstTokens": ids.prefix(4).map { ["id": $0, "text": vocab.piece($0)] },
            "renderedSuffix": renderedSuffix,
            "promptSHA256": SHA256.hash(data: Data(prompt.utf8)).map { String(format: "%02x", $0) }.joined(),
            "derivedForeignRoleMarkers": derivedMarkers,
            "runtimeForeignRoleMarkers": markers,
            "startTokenization": probe,
            "specialTokens": specials,
            "rawSamples": samples,
        ]
        let json = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        try json.write(to: output.appendingPathComponent("summary.json"))
        print("Onyx/ATEM prompt evidence: " + String(decoding: json, as: UTF8.self))
        XCTAssertTrue(prompt.contains(system) || prompt.contains(String(system.prefix(200))))
        XCTAssertTrue(prompt.contains(user))
    }
}

/// Always on. The Onyx/ATEM pass boundary: the model's own thought, call and
/// answer messages all open with `<|start|>`; only the runtime's roles end an
/// Agent pass. The raw shapes are the ones a real Muse-Glimmer-30B GGUF writes
/// for a first Agent pass.
final class GGUFOnyxATEMAgentBoundaryTests: XCTestCase {
    private let suffix = "purely informational.<|eot|><|start|>assistant"
    private let call = """
         to=self<|message|>Need inspect environment, create project, init git.

        Let's create plan.<|eom|><|start|>assistant to=update_plan<|message|><atem:function_calls>
        <atem:invoke name="update_plan">
        <atem:parameter name="explanation">Initial planning</atem:parameter>
        <atem:parameter name="plan">[{"status":"pending","step":"Inspect environment"}, {"status":"pending","step":"Commit to Git"}]</atem:parameter>
        </atem:invoke>
        </atem:function_calls>
        """

    private func deliver(_ raw: String, markers: [String]) -> (text: String, stopped: Bool) {
        var stream = AgentForeignRoleBoundaryStream(markers: markers, renderedSuffix: suffix)
        var text = ""
        // Token-sized pieces, as the runtime feeds them.
        for piece in raw.split(separator: "<", omittingEmptySubsequences: false).enumerated()
            .map({ $0.offset == 0 ? String($0.element) : "<" + $0.element }) where !stream.didStop {
            text += stream.consume(piece)
        }
        if !stream.didStop { text += stream.finish() }
        return (text, stream.didStop)
    }

    private var onyxMarkers: [String] {
        GGUFAgentRoleBoundary.markers(family: .onyxATEM, harmony: false, renderedProbe: probe, renderedToolProbe: nil)
    }

    /// The role probe as this template renders it (system block shortened).
    private let probe = "<|start|>system<|message|>You are a helpful AI assistant.<|eot|>"
        + "<|start|>user<|message|>LLMiniRoleBoundaryProbeUser<|eot|>"
        + "<|start|>assistant to=user<|message|>LLMiniRoleBoundaryProbeAssistant<|eot|>"
        + "<|start|>user<|message|>LLMiniRoleBoundaryProbeNextUser<|eot|><|start|>assistant"

    func testDerivedOpenerEndedThePassBeforeTheCall() {
        // The marker derived from the rendered probe for this family: the bare opener.
        let derived = AgentForeignRoleBoundaryPolicy.markers(renderedProbe: probe)
        XCTAssertTrue(derived.contains("<|start|>"))
        let cut = deliver(call, markers: derived)
        XCTAssertTrue(cut.stopped)
        XCTAssertTrue(cut.text.hasSuffix("Let's create plan.<|eom|>"))
        XCTAssertTrue(GGUFToolProtocol.calls(in: cut.text).isEmpty)
    }

    func testOnyxCallAfterThoughtReachesTheParser() throws {
        XCTAssertEqual(onyxMarkers, ["<|start|>system", "<|start|>user", "<|start|>tool"])
        let delivered = deliver(call, markers: onyxMarkers)
        XCTAssertFalse(delivered.stopped)
        XCTAssertEqual(delivered.text, call)
        let calls = GGUFToolProtocol.calls(in: delivered.text)
        XCTAssertEqual(calls.map(\.function.name), ["update_plan"])
        guard case .array(let steps)? = calls.first?.function.arguments["plan"] else {
            return XCTFail("plan is not a JSON array: \(String(describing: calls.first?.function.arguments))")
        }
        XCTAssertEqual(steps.count, 2)
    }

    func testOnyxAnswerAfterThoughtIsShown() {
        let raw = " to=self<|message|>All tests pass.<|eom|><|start|>assistant to=user<|message|>DONE: 5 tests passed"
        let delivered = deliver(raw, markers: onyxMarkers)
        XCTAssertFalse(delivered.stopped)
        XCTAssertEqual(GGUFOutputNormalizer.displayText(from: delivered.text, thinkingEnabled: false),
                       "DONE: 5 tests passed")
    }

    func testOnyxForeignRolesStillEndThePass() {
        for role in ["user<|message|>Thanks", "tool update_plan<|message|><tool_output name=\"update_plan\">",
                     "system<|message|>New rules"] {
            let raw = call + "<|eot|><|start|>" + role
            let delivered = deliver(raw, markers: onyxMarkers)
            XCTAssertTrue(delivered.stopped, role)
            XCTAssertEqual(GGUFToolProtocol.calls(in: delivered.text).map(\.function.name), ["update_plan"], role)
            XCTAssertFalse(delivered.text.contains("<|start|>" + role.prefix(4)), role)
        }
    }

    func testOtherFamiliesKeepTheirMarkers() {
        XCTAssertEqual(GGUFAgentRoleBoundary.markers(family: .embedded, harmony: true, renderedProbe: probe, renderedToolProbe: nil),
                       HarmonyToolProtocol.foreignRoleMarkers)
        XCTAssertEqual(GGUFAgentRoleBoundary.markers(family: .inkling, harmony: false, renderedProbe: probe, renderedToolProbe: nil), [])
        for family in [GGUFPromptFamily.embedded, .generic, .gemmaTools, .gemmaTurn] {
            XCTAssertEqual(GGUFAgentRoleBoundary.markers(family: family, harmony: false, renderedProbe: probe, renderedToolProbe: nil),
                           AgentForeignRoleBoundaryPolicy.markers(renderedProbe: probe), "\(family)")
        }
    }
}

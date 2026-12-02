// DEBUG-only passive observation of actual prepared generation inputs.
import Foundation
import MLXLMCommon

#if DEBUG
struct RealCompactPreparedInputObservation: Codable, Sendable {
    enum Backend: String, Codable, Sendable { case mlx, gguf }
    let backend: Backend
    let ordinal: Int
    let preparedAt: Date
    let modelIdentifier: String
    let packageFingerprint: String
    let logicalInputJSON: Data
    let toolSchemaJSON: String
    let toolNames: [String]
    let preparedTokenIDs: [Int32]
    let preparedTokenShape: [Int]
    let formattedPromptUTF8: Data?
    let hasMedia: Bool
}

enum RealCompactPreparedInputError: Error, Equatable {
    case installationUnavailable, staleRegistration, invalidInput, captureBound
}

/// One registration is shared by the owning engine and the actual GGUF actor.
/// The callback is cleared immediately on lifecycle invalidation. No callback
/// may return replacement input, tokens, tools or output.
final class RealCompactPreparedInputRegistration: @unchecked Sendable {
    typealias Callback = @Sendable (RealCompactPreparedInputObservation) throws -> Void
    let backend: RealCompactPreparedInputObservation.Backend
    let modelIdentifier: String
    let packageFingerprint: String
    private let lock = NSLock()
    private var callback: Callback?
    private var ordinal = 0
    private var retainedByteCount = 0
    private var captureInFlight = false

    init(backend: RealCompactPreparedInputObservation.Backend, modelIdentifier: String,
         packageFingerprint: String, callback: @escaping Callback) throws {
        guard !modelIdentifier.isEmpty, modelIdentifier.utf8.count <= 4096,
              packageFingerprint.utf8.count == 64,
              packageFingerprint.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) })
        else { throw RealCompactPreparedInputError.installationUnavailable }
        self.backend = backend
        self.modelIdentifier = modelIdentifier
        self.packageFingerprint = packageFingerprint
        self.callback = callback
    }

    func invalidate() {
        lock.lock(); defer { lock.unlock() }
        callback = nil
    }

    func requireValid() throws {
        try Task.checkCancellation()
        lock.lock(); defer { lock.unlock() }
        guard callback != nil else { throw RealCompactPreparedInputError.staleRegistration }
    }

    func record(logicalInputJSON: Data, toolSchemaJSON: String, toolNames: [String],
                preparedTokenIDs: [Int32], preparedTokenShape: [Int],
                formattedPromptUTF8: Data?, hasMedia: Bool) throws {
        try Task.checkCancellation()
        lock.lock()
        guard let callback, !captureInFlight else {
            lock.unlock()
            throw RealCompactPreparedInputError.staleRegistration
        }
        let reservedOrdinal = ordinal + 1
        let previousBytes = retainedByteCount
        captureInFlight = true
        lock.unlock()
        do {
            guard !hasMedia, !preparedTokenIDs.isEmpty, preparedTokenIDs.count <= 32768,
                  !preparedTokenShape.isEmpty, preparedTokenShape.count <= 4,
                  preparedTokenShape.allSatisfy({ (1...32768).contains($0) }),
                  preparedTokenShape.reduce(1, *) == preparedTokenIDs.count,
                  logicalInputJSON.count <= 128 * 1024, toolSchemaJSON.utf8.count <= 256 * 1024,
                  (formattedPromptUTF8?.count ?? 0) <= 256 * 1024,
                  (backend == .mlx ? formattedPromptUTF8 == nil : formattedPromptUTF8 != nil),
                  let logical = try JSONSerialization.jsonObject(with: logicalInputJSON) as? [String: Any],
                  logical["systemPrompt"] is String,
                  let tools = try JSONSerialization.jsonObject(with: Data(toolSchemaJSON.utf8)) as? [[String: Any]],
                  let logicalTools = logical["tools"] as? [[String: Any]],
                  try JSONSerialization.data(withJSONObject: logicalTools, options: [.sortedKeys])
                    == JSONSerialization.data(withJSONObject: tools, options: [.sortedKeys]),
                  tools.compactMap({ ($0["function"] as? [String: Any])?["name"] as? String }) == toolNames,
                  tools.count == toolNames.count
            else { throw RealCompactPreparedInputError.invalidInput }
            let observation = RealCompactPreparedInputObservation(backend: backend, ordinal: reservedOrdinal,
                preparedAt: .now, modelIdentifier: modelIdentifier, packageFingerprint: packageFingerprint,
                logicalInputJSON: logicalInputJSON, toolSchemaJSON: toolSchemaJSON, toolNames: toolNames,
                preparedTokenIDs: preparedTokenIDs, preparedTokenShape: preparedTokenShape,
                formattedPromptUTF8: formattedPromptUTF8, hasMedia: hasMedia)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
            let bytes = try encoder.encode(observation).count
            guard reservedOrdinal <= 8, bytes <= 512 * 1024, previousBytes + bytes <= 4 * 1024 * 1024
            else { throw RealCompactPreparedInputError.captureBound }
            try requireValid()
            // Never call external code while holding the registration lock.
            // Re-entry is refused by captureInFlight; lifecycle invalidation
            // remains available while this bounded observer publishes evidence.
            try callback(observation)
            try Task.checkCancellation()
            lock.lock()
            guard self.callback != nil, captureInFlight, ordinal + 1 == reservedOrdinal else {
                captureInFlight = false
                lock.unlock()
                throw RealCompactPreparedInputError.staleRegistration
            }
            ordinal = reservedOrdinal
            retainedByteCount += bytes
            captureInFlight = false
            lock.unlock()
        } catch {
            // A failed recorder cannot silently resume at the same ordinal.
            lock.lock()
            self.callback = nil
            captureInFlight = false
            lock.unlock()
            throw error
        }
    }
}

enum RealCompactPreparedInputEncoding {
    static func canonicalJSON(_ value: [String: Any]) throws -> Data {
        guard JSONSerialization.isValidJSONObject(value) else { throw RealCompactPreparedInputError.invalidInput }
        let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .withoutEscapingSlashes])
        guard data.count <= 128 * 1024 else { throw RealCompactPreparedInputError.captureBound }
        return data
    }

    static func mlx(system: String, messages: [Chat.Message], schemaJSON: String,
                    additionalContext: [String: any Sendable]?, parameters p: GenerateParameters,
                    thinkingEnabled: Bool, reasoningStrength: ReasoningStrength) throws -> Data {
        guard messages.allSatisfy({ $0.images.isEmpty && $0.videos.isEmpty && $0.audios.isEmpty })
        else { throw RealCompactPreparedInputError.invalidInput }
        // This public pinned serializer reads the exact logical role/content
        // and tool metadata, including fileprivate tool-call storage. It does
        // not call a processor, template, tokenizer or model.
        let raw = DefaultMessageGenerator().generate(messages: messages).map { $0.mapValues { $0 as Any } }
        let parameters: [String: Any] = [
            "prefillStepSize": p.prefillStepSize as Any? ?? NSNull(), "maxTokens": p.maxTokens as Any? ?? NSNull(),
            "maxKVSize": p.maxKVSize as Any? ?? NSNull(), "kvBits": p.kvBits as Any? ?? NSNull(),
            "kvGroupSize": p.kvGroupSize, "quantizedKVStart": p.quantizedKVStart,
            "kvScheme": p.kvScheme as Any? ?? NSNull(), "temperature": p.temperature, "topP": p.topP,
            "topK": p.topK, "minP": p.minP, "seed": p.seed as Any? ?? NSNull(),
            "repetitionPenalty": p.repetitionPenalty as Any? ?? NSNull(), "repetitionContextSize": p.repetitionContextSize,
            "presencePenalty": p.presencePenalty as Any? ?? NSNull(), "presenceContextSize": p.presenceContextSize,
            "frequencyPenalty": p.frequencyPenalty as Any? ?? NSNull(), "frequencyContextSize": p.frequencyContextSize]
        return try canonicalJSON(["logicalSchemaVersion": 1, "systemPrompt": system, "messages": raw,
            "tools": JSONSerialization.jsonObject(with: Data(schemaJSON.utf8)),
            "additionalContext": additionalContext?.mapValues { $0 as Any } as Any? ?? NSNull(),
            "parameters": parameters, "thinkingEnabled": thinkingEnabled, "reasoningStrength": reasoningStrength.rawValue])
    }

    static func gguf(messages: [GGUFChatMessage], temperature: Float, topP: Float, topK: Int,
                     requestedOutputTokens: Int, actualOutputLimit: Int, options: GGUFPromptOptions) throws -> Data {
        guard messages.allSatisfy({ $0.mediaPaths.isEmpty && $0.mediaData.isEmpty })
        else { throw RealCompactPreparedInputError.invalidInput }
        let systems = messages.filter { $0.role == "system" }
        guard systems.count == 1 else { throw RealCompactPreparedInputError.invalidInput }
        let raw: [[String: Any]] = messages.map { ["role": $0.role, "content": $0.content,
            "name": $0.name as Any? ?? NSNull(), "recipient": $0.recipient as Any? ?? NSNull(),
            "mediaPaths": $0.mediaPaths, "mediaDataCount": $0.mediaData.count] }
        return try canonicalJSON(["logicalSchemaVersion": 1, "systemPrompt": systems[0].content, "messages": raw,
            "tools": JSONSerialization.jsonObject(with: Data((options.tools?.schemaJSON ?? "[]").utf8)),
            "toolPromptPresent": options.tools != nil,
            "toolGrammar": options.tools?.lazyGrammar as Any? ?? NSNull(),
            "temperature": temperature, "topP": topP, "topK": topK,
            "requestedOutputTokens": requestedOutputTokens, "actualOutputLimit": actualOutputLimit,
            "reasoningStrength": options.reasoningStrength.rawValue, "finalAnswerOnly": options.finalAnswerOnly,
            "declaredReasoningStrengths": options.declaredReasoningStrengths.map(\.rawValue), "cacheEpoch": options.cacheEpoch])
    }
}
#endif

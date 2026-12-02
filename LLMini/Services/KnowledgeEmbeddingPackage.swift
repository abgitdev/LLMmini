import Foundation
import CryptoKit
import Darwin

struct KnowledgeEmbeddingProfile: Codable, Equatable, Sendable {
    static let identifier = "e5-dense-384-mean-l2-v1"
    let modelType: String, paddingTokenID: Int, vocabularySize: Int, positionCount: Int
    let fingerprint: String
    var robertaPositions: Bool { modelType == "xlm-roberta" }
    static func parse(config: Data, pooling: Data) throws -> Self {
        struct Config: Decodable {
            let model_type: String, hidden_size: Int, num_hidden_layers: Int, num_attention_heads: Int
            let intermediate_size: Int, vocab_size: Int, max_position_embeddings: Int, pad_token_id: Int
            let type_vocab_size: Int
            enum SemanticKey: String, CodingKey {
                case hiddenAct = "hidden_act", positionType = "position_embedding_type"
                case isDecoder = "is_decoder", crossAttention = "add_cross_attention"
            }
            static func validateSemantics(_ decoder: Decoder) throws {
                let values = try decoder.container(keyedBy: SemanticKey.self)
                if values.contains(.hiddenAct) {
                    guard try values.decode(String.self, forKey: .hiddenAct) == "gelu" else { throw KnowledgeError.unsupported }
                }
                if values.contains(.positionType) {
                    guard try values.decode(String.self, forKey: .positionType) == "absolute" else { throw KnowledgeError.unsupported }
                }
                for key in [SemanticKey.isDecoder, .crossAttention] where values.contains(key) {
                    guard try values.decode(Bool.self, forKey: key) == false else { throw KnowledgeError.unsupported }
                }
            }
        }
        struct Pool: Decodable {
            let word_embedding_dimension: Int
            let pooling_mode_cls_token: Bool, pooling_mode_mean_tokens: Bool, pooling_mode_max_tokens: Bool
            // SentenceTransformers before last-token pooling omitted this key.
            // The semantic view below rejects explicit null/non-Bool/true.
            let pooling_mode_lasttoken: Bool?
            enum SemanticKey: String, CodingKey {
                case meanSqrtLength = "pooling_mode_mean_sqrt_len_tokens"
                case weightedMean = "pooling_mode_weightedmean_tokens"
                case lastToken = "pooling_mode_lasttoken"
            }
            static func validateSemantics(_ decoder: Decoder) throws {
                let values = try decoder.container(keyedBy: SemanticKey.self)
                for key in [SemanticKey.meanSqrtLength, .weightedMean, .lastToken] where values.contains(key) {
                    guard try values.decode(Bool.self, forKey: key) == false else { throw KnowledgeError.unsupported }
                }
            }
        }
        // Separate Decodable views preserve the structural config's synthesized
        // decoding while rejecting ignored semantic declarations before loading.
        struct ConfigSemantics: Decodable {
            init(from decoder: Decoder) throws { try Config.validateSemantics(decoder) }
        }
        struct PoolSemantics: Decodable {
            init(from decoder: Decoder) throws { try Pool.validateSemantics(decoder) }
        }
        guard config.count <= 65_536, pooling.count <= 16_384 else { throw KnowledgeError.bounds }
        _ = try JSONDecoder().decode(ConfigSemantics.self, from: config)
        _ = try JSONDecoder().decode(PoolSemantics.self, from: pooling)
        let c = try JSONDecoder().decode(Config.self, from: config), pool = try JSONDecoder().decode(Pool.self, from: pooling)
        guard ["bert", "xlm-roberta"].contains(c.model_type), c.hidden_size == 384,
              c.num_hidden_layers == 12, c.num_attention_heads == 12, c.intermediate_size == 1_536,
              (1...250_002).contains(c.vocab_size), c.vocab_size > c.pad_token_id, (1...2).contains(c.type_vocab_size),
              c.pad_token_id == (c.model_type == "xlm-roberta" ? 1 : 0),
              c.max_position_embeddings == (c.model_type == "xlm-roberta" ? 514 : 512),
              pool.word_embedding_dimension == 384, pool.pooling_mode_mean_tokens,
              !pool.pooling_mode_cls_token, !pool.pooling_mode_max_tokens, !(pool.pooling_mode_lasttoken ?? false) else { throw KnowledgeError.unsupported }
        return .init(modelType: c.model_type, paddingTokenID: c.pad_token_id, vocabularySize: c.vocab_size,
            positionCount: c.max_position_embeddings,
            fingerprint: KnowledgeHash.text(identifier + KnowledgeHash.data(config) + KnowledgeHash.data(pooling)))
    }
}
struct KnowledgeEmbeddingPackage: Codable, Equatable, Sendable {
    let root: KnowledgeRoot, profile: KnowledgeEmbeddingProfile, fingerprint: String, weightBytes: UInt64
    static func inspect(selectedURL: URL) throws -> Self {
        let root = KnowledgeRoot(selected: try WorkspaceRootValidator.validatedDirectory(selectedURL))
        let policy = try root.policy()
        let tree = try policy.enumerateRecursively(maximumEntries: 128, maximumDepth: 3, skipHidden: false, excludedDirectoryNames: [])
        guard !tree.isTruncated, tree.symbolicLinks.isEmpty, !tree.containsUnsupportedEntries else { throw KnowledgeError.unsupported }
        let bytes = try ModelPackageProbe.embeddingStructure(at: URL(fileURLWithPath: root.path))
        guard (1...2_147_483_648).contains(bytes) else { throw KnowledgeError.bounds }
        func metadata(_ path: String, _ cap: Int) throws -> Data {
            let file = try policy.readFile(at: path, maximumBytes: cap)
            guard !file.isTruncated else { throw KnowledgeError.bounds }; return file.data
        }
        let config = try metadata("config.json", 65_536), pool = try metadata("1_Pooling/config.json", 16_384)
        let profile = try KnowledgeEmbeddingProfile.parse(config: config, pooling: pool)
        var manifest: [String] = [profile.fingerprint]
        var total: UInt64 = 0
        for entry in tree.entries.sorted(by: { $0.relativePath < $1.relativePath }) where entry.kind == .file {
            guard let size = entry.byteCount, size >= 0, size <= 2_147_483_648 else { throw KnowledgeError.bounds }
            total += UInt64(size); guard total <= 2_300_000_000 else { throw KnowledgeError.bounds }
            let digest = try policy.withReadOnlyFileDescriptor(at: entry.relativePath) { descriptor in
                let before = try BoundedFileReader.identity(fileDescriptor: descriptor)
                var hash = SHA256(), count: Int64 = 0, buffer = [UInt8](repeating: 0, count: 65_536)
                while true {
                    try Task.checkCancellation()
                    let n = Darwin.read(descriptor, &buffer, buffer.count)
                    if n == 0 { break }
                    if n < 0 { if errno == EINTR { continue }; throw KnowledgeError.unavailable }
                    count += Int64(n); guard count <= size else { throw KnowledgeError.stale }
                    hash.update(data: Data(buffer.prefix(n)))
                }
                let after = try BoundedFileReader.identity(fileDescriptor: descriptor)
                guard count == size, before.matchesContents(of: after) else { throw KnowledgeError.stale }
                return hash.finalize().map { String(format: "%02x", $0) }.joined()
            }
            manifest.append(entry.relativePath + "\n" + String(size) + "\n" + digest)
        }
        guard KnowledgeRoot(selected: try WorkspaceRootValidator.validatedDirectory(URL(fileURLWithPath: root.path))) == root else { throw KnowledgeError.stale }
        return .init(root: root, profile: profile, fingerprint: KnowledgeHash.text(manifest.joined(separator: "\n")), weightBytes: UInt64(bytes))
    }
    func revalidate() throws {
        guard try Self.inspect(selectedURL: URL(fileURLWithPath: root.path)) == self else { throw KnowledgeError.stale }
    }
}

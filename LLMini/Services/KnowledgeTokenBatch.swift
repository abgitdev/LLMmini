import Foundation

struct KnowledgeTokenBatch: Equatable, Sendable {
    let width: Int, ids: [Int32], mask: [Float], positions: [Int32]
    init(rows: [[Int]], profile: KnowledgeEmbeddingProfile) throws {
        guard (1...KnowledgeLimits.maximumBatch).contains(rows.count),
              rows.allSatisfy({ !$0.isEmpty && $0.count <= KnowledgeLimits.maximumTokens && $0.allSatisfy({ $0 >= 0 && $0 < profile.vocabularySize }) }),
              let width = rows.map(\.count).max() else { throw KnowledgeError.bounds }
        var ids: [Int32] = [], mask: [Float] = [], positions: [Int32] = []
        for row in rows {
            ids += row.map(Int32.init) + Array(repeating: Int32(profile.paddingTokenID), count: width - row.count)
            mask += Array(repeating: 1, count: row.count) + Array(repeating: 0, count: width - row.count)
            var nonPadding = 0
            for column in 0..<width {
                if column < row.count, row[column] != profile.paddingTokenID { nonPadding += 1 }
                let position = profile.robertaPositions
                    ? (column < row.count && row[column] != profile.paddingTokenID ? nonPadding + profile.paddingTokenID : profile.paddingTokenID)
                    : column
                guard position < profile.positionCount else { throw KnowledgeError.bounds }
                positions.append(Int32(position))
            }
        }
        self.width = width; self.ids = ids; self.mask = mask; self.positions = positions
    }
}

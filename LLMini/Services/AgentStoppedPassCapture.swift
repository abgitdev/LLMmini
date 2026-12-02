import Foundation

/// The producer can outlive the cancelled consumer while it joins. Keep its
/// last bytes independently of parser buffering and main-actor presentation.
final class AgentStoppedPassCapture: @unchecked Sendable {
    static let maximumBytes = 64 * 1_024
    private let lock = NSLock()
    private var raw = Tail()
    private var fallback = Tail()
    private var displayText: String?

    func append(_ text: String) {
        lock.lock()
        defer { lock.unlock() }
        raw.append(text)
    }

    func appendFallback(_ text: String) {
        lock.lock()
        defer { lock.unlock() }
        fallback.append(text)
    }

    var snapshot: String {
        lock.lock()
        defer { lock.unlock() }
        return raw.count > 0 ? raw.text : fallback.text
    }

    func setDisplayText(_ text: String) {
        lock.lock()
        defer { lock.unlock() }
        displayText = Self.displaySuffix(text)
    }

    var displaySnapshot: String? {
        lock.lock()
        defer { lock.unlock() }
        return displayText
    }

    static func suffix(_ text: String) -> String {
        var tail = Tail()
        tail.append(text)
        return tail.text
    }

    static func displaySuffix(_ text: String) -> String {
        let retained = suffix(text)
        guard retained.utf8.count < text.utf8.count,
              !retained.contains("<think>"), !retained.contains("</think>"),
              let opening = text.range(of: "<think>", options: .backwards),
              text.range(of: "</think>", options: .backwards).map({ $0.lowerBound < opening.lowerBound }) ?? true
        else { return retained }
        // Keep a truncated reasoning tail in its original display channel.
        // Otherwise XML examples in that reasoning could become answer text.
        return "<think>" + retained
    }

    private struct Tail {
        private var bytes = [UInt8](repeating: 0, count: maximumBytes)
        private var next = 0
        private(set) var count = 0

        mutating func append(_ text: String) {
            for byte in text.utf8 {
                bytes[next] = byte
                next = (next + 1) % Self.capacity
                count = min(count + 1, Self.capacity)
            }
        }

        private static let capacity = AgentStoppedPassCapture.maximumBytes

        var text: String {
            let start = count == Self.capacity ? next : 0
            var retained = Array(bytes[start..<min(start + count, Self.capacity)])
            if start + count > Self.capacity {
                retained.append(contentsOf: bytes[..<(start + count - Self.capacity)])
            }
            // A byte bound may bisect a scalar. Drop only its continuation
            // bytes rather than manufacturing a replacement character.
            let wholeScalar = retained.drop(while: { $0 & 0xC0 == 0x80 })
            return String(decoding: wholeScalar, as: UTF8.self)
        }
    }
}

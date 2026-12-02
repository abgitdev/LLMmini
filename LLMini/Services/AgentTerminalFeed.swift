import Foundation
import Observation

/// Presentation-only command output. It never enters persistence or model history.
@Observable
@MainActor
final class AgentTerminalFeed {
    static let shared = AgentTerminalFeed()
    nonisolated static let maximumBytesPerChat = 1_024 * 1_024

    struct Command: Identifiable, Sendable {
        let id: UUID
        let prompt: String
        let output: String
        let status: String?
    }

    private(set) var revision: UInt64 = 0
    @ObservationIgnored private let storage = Storage()

    init() {
        storage.setNotification { [weak self] in self?.revision &+= 1 }
    }

    func snapshot(chatID: UUID) -> [Command] {
        _ = revision
        return storage.snapshot(chatID: chatID)
    }

    func recorder(chatID: UUID) -> Recorder {
        storage.recorder(chatID: chatID)
    }

    func erase(chatIDs: Set<UUID>) {
        storage.erase(chatIDs: chatIDs)
    }

    func eraseAll() {
        storage.eraseAll()
    }

    struct Recorder: Sendable {
        fileprivate let storage: Storage
        fileprivate let chatID: UUID
        fileprivate let generation: UUID

        func setChildLabel(id: UUID, label: String?) {
            storage.setChildLabel(chatID: chatID, generation: generation, id: id, label: label)
        }

        func begin(command: String, workingDirectory: String?, childID: UUID?) -> Session {
            let id = UUID()
            storage.begin(chatID: chatID, generation: generation, id: id, command: command,
                          workingDirectory: workingDirectory, childID: childID)
            return Session(recorder: self, id: id)
        }
    }

    struct Session: Sendable {
        fileprivate let recorder: Recorder
        fileprivate let id: UUID

        func append(_ data: Data) {
            recorder.storage.append(chatID: recorder.chatID, generation: recorder.generation,
                                    id: id, data: data)
        }

        func finish(status: String) {
            recorder.storage.finish(chatID: recorder.chatID, generation: recorder.generation,
                                    id: id, status: status)
        }
    }

    /// The runner calls stream observers from its drain queue. Keep capture
    /// synchronous and bounded there; only one UI invalidation may be queued.
    fileprivate final class Storage: @unchecked Sendable {
        private struct StoredCommand {
            let id: UUID
            let prompt: String
            var output = Data()
            var sanitizer = OutputSanitizer()
            var status: String?

            var byteCount: Int {
                prompt.utf8.count + output.count + (status?.utf8.count ?? 0) + 192
            }

            mutating func appendCleaned(_ data: Data, maximumBytes: Int) -> Bool {
                sanitizer.append(data, to: &output, maximumBytes: maximumBytes)
            }

            mutating func finishOutput() {
                sanitizer.finish(output: &output)
            }
        }

        /// Strip terminal controls as bytes arrive, retaining only constant-size
        /// parser state across chunks and the current line's offset.
        private struct OutputSanitizer {
            private enum EscapeState: Equatable {
                case text, escape, intermediate, csi, osc, oscEscape, controlString, stringEscape
            }

            private var state = EscapeState.text
            private var lineStart = 0
            private var pendingCarriageReturn = false

            mutating func append(_ data: Data, to output: inout Data, maximumBytes: Int) -> Bool {
                for byte in data {
                    if pendingCarriageReturn {
                        pendingCarriageReturn = false
                        if byte != 0x0a { output.count = lineStart }
                    }
                    switch state {
                    case .text:
                        switch byte {
                        case 0x1b:
                            state = .escape
                        case 0x0d:
                            // Wait for the next chunk if CR is its final byte:
                            // CRLF preserves the line; bare CR replaces it.
                            pendingCarriageReturn = true
                        case 0x0a, 0x09, 0x20...0x7e, 0x80...0xff:
                            guard output.count < maximumBytes else { return false }
                            output.append(byte)
                            if byte == 0x0a { lineStart = output.count }
                        default:
                            break
                        }
                    case .escape:
                        switch byte {
                        case 0x5b: state = .csi
                        case 0x5d: state = .osc
                        case 0x50, 0x58, 0x5e, 0x5f: state = .controlString
                        case 0x20...0x2f: state = .intermediate
                        case 0x1b: break
                        default: state = .text
                        }
                    case .intermediate, .csi:
                        if byte == 0x1b {
                            state = .escape
                        } else if byte == 0x18 || byte == 0x1a {
                            state = .text
                        } else if state == .csi ? (0x40...0x7e).contains(byte) : (0x30...0x7e).contains(byte) {
                            state = .text
                        }
                    case .osc:
                        if byte == 0x07 || byte == 0x18 || byte == 0x1a { state = .text }
                        else if byte == 0x1b { state = .oscEscape }
                    case .oscEscape:
                        if byte == 0x5c || byte == 0x07 || byte == 0x18 || byte == 0x1a { state = .text }
                        else if byte != 0x1b { state = .osc }
                    case .controlString:
                        if byte == 0x18 || byte == 0x1a { state = .text }
                        else if byte == 0x1b { state = .stringEscape }
                    case .stringEscape:
                        if byte == 0x5c || byte == 0x18 || byte == 0x1a { state = .text }
                        else if byte != 0x1b { state = .controlString }
                    }
                }
                return true
            }

            mutating func finish(output: inout Data) {
                if pendingCarriageReturn { output.count = lineStart }
                pendingCarriageReturn = false
                state = .text
            }
        }

        private final class ChatBuffer {
            let generation = UUID()
            var commands: [StoredCommand] = []
            var childLabels: [UUID: String] = [:]
            var byteCount = 0
        }

        private let lock = NSLock()
        private var chats: [UUID: ChatBuffer] = [:]
        private var notification: (@MainActor @Sendable () -> Void)?
        private var pendingNotificationID: UUID?
        private var pendingNotificationIsImmediate = false

        func setNotification(_ notification: @escaping @MainActor @Sendable () -> Void) {
            lock.lock(); defer { lock.unlock() }
            self.notification = notification
        }

        func recorder(chatID: UUID) -> Recorder {
            lock.lock(); defer { lock.unlock() }
            if chats[chatID] == nil { chats[chatID] = ChatBuffer() }
            return Recorder(storage: self, chatID: chatID, generation: chats[chatID]!.generation)
        }

        func snapshot(chatID: UUID) -> [Command] {
            lock.lock(); defer { lock.unlock() }
            return chats[chatID]?.commands.map {
                Command(id: $0.id, prompt: $0.prompt,
                        output: String(decoding: $0.output, as: UTF8.self), status: $0.status)
            } ?? []
        }

        func setChildLabel(chatID: UUID, generation: UUID, id: UUID, label: String?) {
            lock.lock(); defer { lock.unlock() }
            guard chats[chatID]?.generation == generation else { return }
            chats[chatID]?.childLabels[id] = label
        }

        func begin(chatID: UUID, generation: UUID, id: UUID, command: String,
                   workingDirectory: String?, childID: UUID?) {
            lock.lock()
            guard let chat = chats[chatID], chat.generation == generation else { lock.unlock(); return }
            let child = childID.map { "[\(chat.childLabels[$0] ?? $0.uuidString.lowercased())] " } ?? ""
            let directory = workingDirectory.flatMap { $0 == "." || $0.isEmpty ? nil : $0 }
                .map { "[\($0)] " } ?? ""
            let entry = StoredCommand(id: id, prompt: "\(child)\(directory)$ \(command)\n")
            chat.commands.append(entry)
            chat.byteCount += entry.byteCount
            trim(chat)
            invalidateWhileLocked()
            lock.unlock()
        }

        func append(chatID: UUID, generation: UUID, id: UUID, data: Data) {
            guard !data.isEmpty else { return }
            lock.lock()
            guard let chat = chats[chatID], chat.generation == generation,
                  let index = chat.commands.firstIndex(where: { $0.id == id }),
                  chat.commands[index].status == nil else { lock.unlock(); return }
            let oldOutputCount = chat.commands[index].output.count
            let maximumOutputBytes = AgentTerminalFeed.maximumBytesPerChat
                - (chat.commands[index].byteCount - oldOutputCount)
            let retained = chat.commands[index].appendCleaned(data, maximumBytes: maximumOutputBytes)
            chat.byteCount += chat.commands[index].output.count - oldOutputCount
            // Bound the cleaned output, including incomplete escape sequences
            // and progress lines that cross stream chunks.
            if !retained {
                // Retention is chronological: everything older than this
                // oversized command goes too, while newer commands survive.
                for _ in 0...index {
                    chat.byteCount -= chat.commands.removeFirst().byteCount
                }
            } else {
                trim(chat)
            }
            invalidateWhileLocked()
            lock.unlock()
        }

        func finish(chatID: UUID, generation: UUID, id: UUID, status: String) {
            lock.lock()
            guard let chat = chats[chatID], chat.generation == generation,
                  let index = chat.commands.firstIndex(where: { $0.id == id }),
                  chat.commands[index].status == nil else { lock.unlock(); return }
            let oldOutputCount = chat.commands[index].output.count
            chat.commands[index].finishOutput()
            chat.byteCount += chat.commands[index].output.count - oldOutputCount
            chat.commands[index].status = status
            chat.byteCount += status.utf8.count
            trim(chat)
            invalidateWhileLocked(immediately: true)
            lock.unlock()
        }

        func erase(chatIDs: Set<UUID>) {
            lock.lock()
            for id in chatIDs { chats.removeValue(forKey: id) }
            invalidateWhileLocked(immediately: true)
            lock.unlock()
        }

        func eraseAll() {
            lock.lock()
            chats.removeAll()
            invalidateWhileLocked(immediately: true)
            lock.unlock()
        }

        private func trim(_ chat: ChatBuffer) {
            while chat.byteCount > AgentTerminalFeed.maximumBytesPerChat, !chat.commands.isEmpty {
                chat.byteCount -= chat.commands.removeFirst().byteCount
            }
        }

        private func invalidateWhileLocked(immediately: Bool = false) {
            if pendingNotificationID != nil {
                guard immediately && !pendingNotificationIsImmediate else { return }
            }
            let id = UUID()
            pendingNotificationID = id
            pendingNotificationIsImmediate = immediately
            // Streaming refreshes are at most 10 Hz. Completion and erasure
            // promote a pending refresh without waiting for its deadline.
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(immediately ? 0 : 100)) { [weak self] in
                guard let self else { return }
                self.lock.lock()
                guard self.pendingNotificationID == id else { self.lock.unlock(); return }
                self.pendingNotificationID = nil
                self.pendingNotificationIsImmediate = false
                let notification = self.notification
                self.lock.unlock()
                notification?()
            }
        }
    }
}

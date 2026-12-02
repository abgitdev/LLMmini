import Darwin
import Foundation

/// Darwin returns variable-sized records, not a full Swift `dirent` value.
enum DarwinDirectoryEntry {
    private static let nameOffset = MemoryLayout<dirent>.offset(of: \.d_name)!
    private static let recordLengthOffset = MemoryLayout<dirent>.offset(of: \.d_reclen)!
    private static let nameLengthOffset = MemoryLayout<dirent>.offset(of: \.d_namlen)!
    private static let nameCapacity = MemoryLayout.size(ofValue: dirent().d_name)

    static func name(_ entry: UnsafePointer<dirent>, validatingUTF8: Bool = false) -> String? {
        // readdir guarantees the fixed header and d_reclen bytes. Read only
        // scalar fields before forming a buffer over that actual record.
        let raw = UnsafeRawPointer(entry)
        let length = Int(raw.loadUnaligned(fromByteOffset: recordLengthOffset, as: UInt16.self))
        guard length >= nameOffset + 1, length <= MemoryLayout<dirent>.size else { return nil }
        return name(in: UnsafeRawBufferPointer(start: raw, count: length), validatingUTF8: validatingUTF8)
    }

    static func name(in record: UnsafeRawBufferPointer, validatingUTF8: Bool = false) -> String? {
        guard record.count >= nameOffset + 1 else { return nil }
        let length = Int(record.loadUnaligned(fromByteOffset: recordLengthOffset, as: UInt16.self))
        let nameLength = Int(record.loadUnaligned(fromByteOffset: nameLengthOffset, as: UInt16.self))
        guard length <= record.count, length <= MemoryLayout<dirent>.size,
              length >= nameOffset + 1, nameLength > 0,
              nameLength < nameCapacity, nameLength < length - nameOffset,
              record[nameOffset + nameLength] == 0 else { return nil }
        let bytes = record[nameOffset..<(nameOffset + nameLength)]
        guard !bytes.contains(0) else { return nil }
        if validatingUTF8 { return String(bytes: bytes, encoding: .utf8) }
        return String(decoding: bytes, as: UTF8.self)
    }
}

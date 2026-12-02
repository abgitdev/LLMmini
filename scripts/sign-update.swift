import CryptoKit
import Darwin
import Foundation
import Security

// Usage is documented in release.py. Never print private key material, pass it
// as an argument, or write it to a file. Generation is an explicit finish step.
enum SigningFailure: Error { case arguments, keychain(OSStatus), key, size }
let service = "io.github.abgitdev.llmmini.release.ed25519.v1"
let account = "release-signing"
let maximum = 256 * 1_024 * 1_024

func loginKeychain() throws -> SecKeychain {
    var keychain: SecKeychain?
    let path = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Keychains/login.keychain-db").path
    let status = SecKeychainOpen(path, &keychain)
    guard status == errSecSuccess, let keychain else { throw SigningFailure.keychain(status) }
    return keychain
}
func readKey(_ keychain: SecKeychain) throws -> Curve25519.Signing.PrivateKey {
    let query: [CFString: Any] = [kSecClass: kSecClassGenericPassword, kSecAttrService: service,
        kSecAttrAccount: account, kSecMatchSearchList: [keychain], kSecReturnData: true, kSecMatchLimit: kSecMatchLimitOne]
    var result: CFTypeRef?
    let status = SecItemCopyMatching(query as CFDictionary, &result)
    guard status == errSecSuccess else { throw SigningFailure.keychain(status) }
    guard let data = result as? Data, data.count == 32 else { throw SigningFailure.key }
    return try Curve25519.Signing.PrivateKey(rawRepresentation: data)
}
func run() throws {
    let arguments = Array(CommandLine.arguments.dropFirst())
    guard let command = arguments.first else { throw SigningFailure.arguments }
    if command == "self-test", arguments.count == 1 {
        let key = Curve25519.Signing.PrivateKey(), bytes = Data("update fixture".utf8)
        let signature = try key.signature(for: bytes)
        guard key.publicKey.isValidSignature(signature, for: bytes),
              !key.publicKey.isValidSignature(signature, for: Data("changed fixture".utf8)) else { throw SigningFailure.key }
        print("Signing self-test passed")
        return
    }
    guard ["generate", "public-key", "sign"].contains(command), arguments.count == (command == "sign" ? 3 : 1) else { throw SigningFailure.arguments }
    let keychain = try loginKeychain()
    let key: Curve25519.Signing.PrivateKey
    if command == "generate" {
        let existing: Curve25519.Signing.PrivateKey?
        do { existing = try readKey(keychain) }
        catch SigningFailure.keychain(errSecItemNotFound) { existing = nil }
        if let existing { key = existing }
        else {
            key = Curve25519.Signing.PrivateKey()
            let attributes: [CFString: Any] = [kSecClass: kSecClassGenericPassword, kSecAttrService: service,
                kSecAttrAccount: account, kSecValueData: key.rawRepresentation, kSecUseKeychain: keychain,
                kSecAttrLabel: "LLMmini release signing"]
            let status = SecItemAdd(attributes as CFDictionary, nil)
            guard status == errSecSuccess else { throw SigningFailure.keychain(status) }
        }
    } else { key = try readKey(keychain) }
    if command == "sign" {
        let input = URL(fileURLWithPath: arguments[1]), output = URL(fileURLWithPath: arguments[2])
        let fd = open(input.path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
        guard fd >= 0 else { throw SigningFailure.size }; defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_size > 0, info.st_size <= maximum else { throw SigningFailure.size }
        let inputHandle = FileHandle(fileDescriptor: fd, closeOnDealloc: false)
        var data = Data()
        while data.count <= info.st_size {
            let chunk = try inputHandle.read(upToCount: min(65_536, Int(info.st_size) + 1 - data.count)) ?? Data()
            if chunk.isEmpty { break }; data.append(chunk)
        }
        var after = stat()
        guard fstat(fd, &after) == 0, after.st_size == info.st_size,
              after.st_mtimespec.tv_sec == info.st_mtimespec.tv_sec, after.st_mtimespec.tv_nsec == info.st_mtimespec.tv_nsec,
              after.st_ctimespec.tv_sec == info.st_ctimespec.tv_sec, after.st_ctimespec.tv_nsec == info.st_ctimespec.tv_nsec else { throw SigningFailure.size }
        guard data.count == info.st_size, data.count <= maximum else { throw SigningFailure.size }
        let signature = try key.signature(for: data)
        guard key.publicKey.isValidSignature(signature, for: data) else { throw SigningFailure.key }
        let destination = open(output.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0o644)
        guard destination >= 0 else { throw SigningFailure.arguments }; defer { close(destination) }
        try FileHandle(fileDescriptor: destination, closeOnDealloc: false).write(contentsOf: Data((signature.base64EncodedString() + "\n").utf8))
        guard fsync(destination) == 0 else { throw SigningFailure.size }
    } else { print(key.publicKey.rawRepresentation.base64EncodedString()) }
}
do { try run() }
catch {
    // OSStatus is useful for the finish step, never include a query/result/key.
    if case SigningFailure.keychain(let status) = error { fputs("Release signing Keychain operation failed (\(status)).\n", stderr) }
    else { fputs("Release signing failed. See release.py for usage.\n", stderr) }
    exit(1)
}

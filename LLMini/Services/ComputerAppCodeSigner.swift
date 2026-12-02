import Foundation
import Security

/// Who signed a piece of code: its signing identifier and team. Ad-hoc code
/// and Apple's own platform code carry no team.
struct ComputerAppCodeSigner: Equatable, Sendable {
    let identifier: String
    let team: String?

    /// The signer of the code the process `pid` runs now, when the kernel
    /// holds that code's dynamic signature valid. Nil for unsigned or invalid
    /// code and for any Security error.
    static func running(_ pid: pid_t) -> Self? {
        guard pid > 1 else { return nil }
        var code: SecCode?
        let attributes = [kSecGuestAttributePid as String: NSNumber(value: pid)] as CFDictionary
        guard SecCodeCopyGuestWithAttributes(nil, attributes, [], &code) == errSecSuccess, let code,
              SecCodeCheckValidity(code, [], nil) == errSecSuccess else { return nil }
        var staticCode: SecStaticCode?
        guard SecCodeCopyStaticCode(code, [], &staticCode) == errSecSuccess, let staticCode else { return nil }
        return read(staticCode)
    }

    /// The signer the bundle at `url` names, read from its signature without
    /// hashing the bundle's resources. Nil when it is unsigned or unreadable.
    static func bundle(_ url: URL) -> Self? {
        guard url.isFileURL else { return nil }
        var code: SecStaticCode?
        guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code else { return nil }
        return read(code)
    }

    private static func read(_ code: SecStaticCode) -> Self? {
        var info: CFDictionary?
        guard SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &info) == errSecSuccess,
              let fields = info as? [String: Any],
              let identifier = fields[kSecCodeInfoIdentifier as String] as? String,
              !identifier.isEmpty else { return nil }
        return .init(identifier: identifier, team: fields[kSecCodeInfoTeamIdentifier as String] as? String)
    }
}

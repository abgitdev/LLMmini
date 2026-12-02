// Development-only probe. It is never compiled into the application.
import Foundation

func require(_ condition: Bool, _ message: String) {
    if !condition {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(1)
    }
}

let environment = ProcessInfo.processInfo.environment
let expected = URL(fileURLWithPath: environment["HOME"]!).resolvingSymlinksInPath().path
let nonce = environment["PREFLIGHT_NONCE"]!
let manager = FileManager.default
let paths = [NSHomeDirectory(), manager.homeDirectoryForCurrentUser.path]
    + [FileManager.SearchPathDirectory.applicationSupportDirectory, .libraryDirectory,
       .cachesDirectory, .downloadsDirectory].flatMap {
        manager.urls(for: $0, in: .userDomainMask).map { $0.path }
    }
for path in paths {
    let canonical = URL(fileURLWithPath: path).resolvingSymlinksInPath().path
    require(canonical == expected || canonical.hasPrefix(expected + "/"), "Unisolated Foundation path: " + path)
}
require(Bundle.main.bundleIdentifier == environment["PREFLIGHT_BUNDLE_ID"]
        && Bundle.main.bundleIdentifier != "io.github.abgitdev.llmmini",
        "Probe must use the distinct development application domain")
let defaults = UserDefaults.standard
require(defaults.string(forKey: "releaseSmokeNonce") == nonce, "Missing process-only preferences")
require(defaults.stringArray(forKey: "modelLibraryRootPaths") == [], "Model roots must be empty")
require(defaults.dictionary(forKey: "modelLibrarySecurityScopedBookmarks")?.isEmpty == true, "Bookmarks must be empty")
require(!defaults.bool(forKey: "localLifecycleJournalEnabled"), "Journal must stay disabled")
let probeSuite = UserDefaults(suiteName: environment["PREFLIGHT_WRITE_TEST_SUITE"]!)!
probeSuite.set(nonce, forKey: "releaseSmokeWriteProbe")
require(!probeSuite.synchronize(), "Persistent preferences must be blocked")
print("Foundation paths and process-only preferences verified; persistent write blocked.")
print(paths.joined(separator: "\n"))

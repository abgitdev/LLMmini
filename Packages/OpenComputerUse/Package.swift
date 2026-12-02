// swift-tools-version: 6.2
import Foundation
import PackageDescription

let package = Package(
    name: "OpenComputerUse",
    platforms: [.macOS(.v14)],
    products: [.library(name: "OpenComputerUseKit", targets: ["OpenComputerUseKit"])],
    targets: [
        .target(name: "OpenComputerUseKit", resources: [.process("Resources")]),
        .testTarget(name: "OpenComputerUseKitTests", dependencies: ["OpenComputerUseKit"]),
    ]
)

// Do not embed the host checkout in shipped diagnostics or C/Metal __FILE__.
// Keep test targets and Debug source locations unchanged.
let releasePackageRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let releaseSourceRoot = releasePackageRoot.deletingLastPathComponent().deletingLastPathComponent()
var releasePathMaps = [(releaseSourceRoot.path, "Project"),
                       (releaseSourceRoot.appendingPathComponent(".local/builds").path, "Build"),
                       (releasePackageRoot.path, "Packages/OpenComputerUse")]
for key in ["DERIVED_DATA_DIR", "BUILD_DIR", "OBJROOT", "SYMROOT", "CLONED_SOURCE_PACKAGES_DIR_PATH"] {
    if let path = Context.environment[key], path.hasPrefix("/") {
        releasePathMaps.append((path, key == "CLONED_SOURCE_PACKAGES_DIR_PATH" ? "Dependencies" : "Build"))
    }
}
let releaseClangPathFlags = releasePathMaps.map { "-ffile-prefix-map=\($0.0)=\($0.1)" }
    + ["-ffile-compilation-dir=."]
let releaseSwiftPathFlags = releasePathMaps.flatMap { ["-file-prefix-map", "\($0.0)=\($0.1)"] }
    + ["-file-compilation-dir", ".", "-Xfrontend", "-prefix-serialized-debugging-options"]
for target in package.targets where target.type == .regular || target.type == .executable {
    target.cSettings = (target.cSettings ?? []) + [
        .unsafeFlags(releaseClangPathFlags, .when(platforms: [.macOS], configuration: .release))]
    target.cxxSettings = (target.cxxSettings ?? []) + [
        .unsafeFlags(releaseClangPathFlags, .when(platforms: [.macOS], configuration: .release))]
    target.swiftSettings = (target.swiftSettings ?? []) + [
        .unsafeFlags(releaseSwiftPathFlags, .when(platforms: [.macOS], configuration: .release))]
}

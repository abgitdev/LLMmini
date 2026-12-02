// swift-tools-version: 5.9

import Foundation
import PackageDescription

let package = Package(
    name: "LocalTokenizers",
    platforms: [.macOS(.v13)],
    products: [
        .library(name: "Tokenizers", targets: ["Tokenizers"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-jinja.git", from: "2.0.0"),
    ],
    targets: [
        .target(
            name: "Tokenizers",
            dependencies: [
                .product(name: "Jinja", package: "swift-jinja"),
            ]
        ),
    ]
)

// Do not embed the host checkout in shipped diagnostics or C/Metal __FILE__.
// Keep test targets and Debug source locations unchanged.
let releasePackageRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let releaseSourceRoot = releasePackageRoot.deletingLastPathComponent().deletingLastPathComponent()
var releasePathMaps = [(releaseSourceRoot.path, "Project"),
                       (releaseSourceRoot.appendingPathComponent(".local/builds").path, "Build"),
                       (releasePackageRoot.path, "Packages/LocalTokenizers")]
for key in ["DERIVED_DATA_DIR", "BUILD_DIR", "OBJROOT", "SYMROOT", "CLONED_SOURCE_PACKAGES_DIR_PATH"] {
    if let path = Context.environment[key], path.hasPrefix("/") {
        releasePathMaps.append((path, key == "CLONED_SOURCE_PACKAGES_DIR_PATH" ? "Dependencies" : "Build"))
    }
}
let releaseClangPathFlags = releasePathMaps.map { "-ffile-prefix-map=\($0.0)=\($0.1)" }
    + ["-ffile-compilation-dir=."]
let releaseSwiftPathFlags = releasePathMaps.flatMap { ["-file-prefix-map", "\($0.0)=\($0.1)"] }
    + ["-file-compilation-dir", ".", "-Xfrontend", "-prefix-serialized-debugging-options"] + ["-enable-upcoming-feature", "ConciseMagicFile"]
for target in package.targets where target.type == .regular || target.type == .executable {
    target.cSettings = (target.cSettings ?? []) + [
        .unsafeFlags(releaseClangPathFlags, .when(platforms: [.macOS], configuration: .release))]
    target.cxxSettings = (target.cxxSettings ?? []) + [
        .unsafeFlags(releaseClangPathFlags, .when(platforms: [.macOS], configuration: .release))]
    target.swiftSettings = (target.swiftSettings ?? []) + [
        .unsafeFlags(releaseSwiftPathFlags, .when(platforms: [.macOS], configuration: .release))]
}

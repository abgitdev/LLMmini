// swift-tools-version:5.9

import Foundation
import PackageDescription

#if os(Linux) || os(Windows)
let platformExcludes = ["Apple", "Mac", "iOS"]
#else
let platformExcludes: [String] = []
#endif

#if os(Windows)
let products: [Product] = [
    .executable(name: "SwiftTermFuzz", targets: ["SwiftTermFuzz"]),
    .library(
        name: "SwiftTerm",
        targets: ["SwiftTerm"]
    ),
]

let targets: [Target] = [
    .target(
        name: "SwiftTerm",
        dependencies: [],
        path: "Sources/SwiftTerm",
        exclude: platformExcludes + ["Mac/README.md"],
//        swiftSettings: [
//            .unsafeFlags(["-enforce-exclusivity=none"])
//        ]
    ),
    .executableTarget (
        name: "SwiftTermFuzz",
        dependencies: ["SwiftTerm"],
        path: "Sources/SwiftTermFuzz"
    ),
    .testTarget(
        name: "SwiftTermTests",
        dependencies: ["SwiftTerm"],
        path: "Tests/SwiftTermTests"
    )
]
#else
let products: [Product] = [
    .executable(name: "SwiftTermFuzz", targets: ["SwiftTermFuzz"]),
    .executable(name: "termcast", targets: ["Termcast"]),
    .library(
        name: "SwiftTerm",
        targets: ["SwiftTerm"]
    ),
]

let targets: [Target] = [
    .target(
        name: "SwiftTerm",
        //
        // We can not use Swift Subprocess, because there is no way of configuring the child process to
        // be a controlling terminal, as it is posix-spawn based.
//        dependencies: [
//            .product(name: "Subprocess", package: "swift-subprocess", condition: .when(platforms: [.macOS, .linux]))
//        ],
        path: "Sources/SwiftTerm",
        exclude: platformExcludes + ["Mac/README.md"],
//        swiftSettings: [
//            .unsafeFlags(["-enforce-exclusivity=none"])
//        ]
    ),
    .executableTarget (
        name: "SwiftTermFuzz",
        dependencies: ["SwiftTerm"],
        path: "Sources/SwiftTermFuzz"
    ),
    .executableTarget (
        name: "Termcast",
        dependencies: [
            "SwiftTerm",
            .product(name: "ArgumentParser", package: "swift-argument-parser")
        ],
        path: "Sources/Termcast"
    ),
    .testTarget(
        name: "SwiftTermTests",
        dependencies: ["SwiftTerm"],
        path: "Tests/SwiftTermTests"
    )
]
#endif

let package = Package(
    name: "SwiftTerm",
    platforms: [
        .iOS(.v13),
        .macOS(.v13),
        .tvOS(.v13),
        .visionOS(.v1)
    ],
    products: products,
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.0.0"),
//        .package(url: "https://github.com/swiftlang/swift-subprocess", revision: "426790f3f24afa60b418450da0afaa20a8b3bdd4")
    ],
    targets: targets,
    swiftLanguageVersions: [.v5]
)

// Do not embed the host checkout in shipped diagnostics or C/Metal __FILE__.
// Keep test targets and Debug source locations unchanged.
let releasePackageRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let releaseSourceRoot = releasePackageRoot.deletingLastPathComponent().deletingLastPathComponent()
var releasePathMaps = [(releaseSourceRoot.path, "Project"),
                       (releaseSourceRoot.appendingPathComponent(".local/builds").path, "Build"),
                       (releasePackageRoot.path, "Packages/SwiftTerm")]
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

// swift-tools-version: 6.1
// The swift-tools-version declares the minimum version of Swift required to build this package.

import Foundation
import PackageDescription

let package = Package(
    name: "mlx-swift-lm",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .tvOS(.v17),
        .visionOS(.v1),
    ],
    products: [
        .library(
            name: "MLXLLM",
            targets: ["MLXLLM"]),
        .library(
            name: "MLXVLM",
            targets: ["MLXVLM"]),
        .library(
            name: "MLXLMCommon",
            targets: ["MLXLMCommon"]),
        .library(
            name: "MLXEmbedders",
            targets: ["MLXEmbedders"]),
    ],
    dependencies: [
        .package(path: "../mlx-swift"),
    ],
    targets: [
        .target(
            name: "MLXLLM",
            dependencies: [
                "MLXLMCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            path: "Libraries/MLXLLM",
            exclude: [
                "README.md"
            ]
        ),
        .target(
            name: "MLXVLM",
            dependencies: [
                "MLXLMCommon",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            path: "Libraries/MLXVLM",
            exclude: [
                "README.md"
            ]
        ),
        .target(
            name: "MLXLMCommon",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ],
            path: "Libraries/MLXLMCommon",
            exclude: [
                "README.md"
            ]
        ),
        .target(
            name: "MLXEmbedders",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .target(name: "MLXLMCommon"),
            ],
            path: "Libraries/MLXEmbedders",
            exclude: [
                "README.md"
            ]
        ),
        .testTarget(
            name: "MLXLMTests",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
                "MLXLMCommon",
                "MLXLLM",
                "MLXVLM",
                "MLXEmbedders",
            ],
            path: "Tests/MLXLMTests",
            exclude: [
                "README.md"
            ],
            resources: [.process("Resources/1080p_30.mov"), .process("Resources/audio_only.mov")]
        ),
    ]
)

if Context.environment["MLX_SWIFT_BUILD_DOC"] == "1"
    || Context.environment["SPI_GENERATE_DOCS"] == "1"
{
    package.dependencies.append(
        .package(url: "https://github.com/apple/swift-docc-plugin", from: "1.3.0")
    )
}

// Do not embed the host checkout in shipped diagnostics or C/Metal __FILE__.
// Keep test targets and Debug source locations unchanged.
let releasePackageRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
let releaseSourceRoot = releasePackageRoot.deletingLastPathComponent().deletingLastPathComponent()
var releasePathMaps = [(releaseSourceRoot.path, "Project"),
                       (releaseSourceRoot.appendingPathComponent(".local/builds").path, "Build"),
                       (releasePackageRoot.path, "Packages/LocalMLXLM")]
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

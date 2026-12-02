// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Slug",
    products: [.library(name: "Slug", targets: ["Slug"])],
    targets: [.target(name: "Slug"), .testTarget(name: "SlugTests", dependencies: ["Slug"])]
)

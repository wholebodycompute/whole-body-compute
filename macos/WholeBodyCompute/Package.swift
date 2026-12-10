// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "WholeBodyCompute",
    platforms: [
        .macOS(.v13)
    ],
    products: [
        .library(name: "WholeBodyComputeCore", targets: ["WholeBodyComputeCore"]),
        .executable(name: "WholeBodyCompute", targets: ["WholeBodyCompute"])
    ],
    dependencies: [
        .package(url: "https://github.com/sparkle-project/Sparkle", from: "2.6.0")
    ],
    targets: [
        .target(
            name: "WholeBodyComputeCore",
            dependencies: [
                .product(name: "Sparkle", package: "Sparkle")
            ],
            path: "Sources/WholeBodyComputeCore",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("ScreenCaptureKit"),
                .linkedFramework("Security"),
                .linkedFramework("Speech"),
                .linkedFramework("WebKit"),
                .linkedFramework("Foundation")
            ]
        ),
        .executableTarget(
            name: "WholeBodyCompute",
            dependencies: ["WholeBodyComputeCore"],
            path: "Sources/WholeBodyCompute"
        ),
        .testTarget(
            name: "WholeBodyComputeTests",
            dependencies: ["WholeBodyComputeCore"],
            path: "Tests/WholeBodyComputeTests"
        )
    ]
)

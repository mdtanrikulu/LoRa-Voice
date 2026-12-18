// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LoRaVoiceTrial",
    platforms: [
        .iOS(.v16),
        .macOS(.v14),
    ],
    products: [
        // xtool builds the app from the one library product of the package.
        .library(
            name: "LoRaVoiceTrial",
            targets: ["LoRaVoiceTrial"]
        ),
    ],
    dependencies: [
        // Check 2: a package that comes as a compiled framework, not as source.
        .package(url: "https://github.com/moonshine-ai/moonshine-swift", exact: "0.1.6"),
    ],
    targets: [
        .target(
            name: "LoRaVoiceTrial",
            dependencies: [
                "TrialEngine",
                .product(name: "MoonshineVoice", package: "moonshine-swift"),
            ]
        ),
        // Check 1: C++ as the speech engine uses it.
        .target(
            name: "TrialEngine",
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]
        ),
    ],
    // Swift 5 rules, so that the trial tests the tools and not the strict
    // concurrency checks of Swift 6.
    swiftLanguageModes: [.v5],
    cxxLanguageStandard: .cxx17
)

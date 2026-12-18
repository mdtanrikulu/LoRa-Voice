// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LoRaVoiceCore",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "LoRaVoiceProtocol",
            targets: ["LoRaVoiceProtocol"]
        ),
    ],
    targets: [
        // The protocol of core/protocol.md. It uses nothing of Apple, so that it
        // builds and is tested on Linux as well.
        .target(
            name: "LoRaVoiceProtocol"
        ),
        .testTarget(
            name: "LoRaVoiceProtocolTests",
            dependencies: ["LoRaVoiceProtocol"]
        ),
    ]
)

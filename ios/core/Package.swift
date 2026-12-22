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
        .library(
            name: "LoRaVoiceRadio",
            targets: ["LoRaVoiceRadio"]
        ),
        .library(
            name: "LoRaVoiceNode",
            targets: ["LoRaVoiceNode"]
        ),
        .library(
            name: "LoRaVoiceListening",
            targets: ["LoRaVoiceListening"]
        ),
        .library(
            name: "LoRaVoiceSpeaking",
            targets: ["LoRaVoiceSpeaking"]
        ),
        .library(
            name: "LoRaVoiceModel",
            targets: ["LoRaVoiceModel"]
        ),
    ],
    // Nothing here uses anything that only Apple has, so that all of it builds and is
    // tested on Linux as well.
    targets: [
        // The protocol of core/protocol.md.
        .target(
            name: "LoRaVoiceProtocol"
        ),
        .testTarget(
            name: "LoRaVoiceProtocolTests",
            dependencies: ["LoRaVoiceProtocol"]
        ),
        // A Meshtastic radio, reduced to what LoRa-Voice needs.
        .target(
            name: "LoRaVoiceRadio",
            dependencies: ["LoRaVoiceProtocol"]
        ),
        .testTarget(
            name: "LoRaVoiceRadioTests",
            dependencies: ["LoRaVoiceRadio"],
            exclude: ["Fixtures"]
        ),
        // What connects ear, mouth and radio.
        .target(
            name: "LoRaVoiceNode",
            dependencies: ["LoRaVoiceProtocol", "LoRaVoiceRadio"]
        ),
        .testTarget(
            name: "LoRaVoiceNodeTests",
            dependencies: ["LoRaVoiceNode", "LoRaVoiceRadio", "LoRaVoiceProtocol"]
        ),
        // What goes on between the microphone and the recogniser of speech, without either.
        .target(
            name: "LoRaVoiceListening",
            dependencies: ["LoRaVoiceNode"]
        ),
        .testTarget(
            name: "LoRaVoiceListeningTests",
            dependencies: ["LoRaVoiceListening", "LoRaVoiceNode"]
        ),
        // What a message becomes before it is spoken.
        .target(
            name: "LoRaVoiceSpeaking"
        ),
        .testTarget(
            name: "LoRaVoiceSpeakingTests",
            dependencies: ["LoRaVoiceSpeaking"]
        ),
        // What the screens of the app show, without the screens.
        .target(
            name: "LoRaVoiceModel",
            dependencies: ["LoRaVoiceProtocol", "LoRaVoiceRadio", "LoRaVoiceNode", "LoRaVoiceSpeaking"]
        ),
        .testTarget(
            name: "LoRaVoiceModelTests",
            dependencies: ["LoRaVoiceModel", "LoRaVoiceNode", "LoRaVoiceRadio", "LoRaVoiceProtocol"]
        ),
    ]
)

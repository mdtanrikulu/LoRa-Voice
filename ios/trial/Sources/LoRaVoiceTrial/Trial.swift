// SPDX-License-Identifier: GPL-3.0-or-later
import Combine
import Foundation
import UIKit

/// The two checks that need nothing from the user.
final class Trial: ObservableObject {
    @Published private(set) var engine = Check()
    @Published private(set) var speech = Check()

    private var hasRun = false

    func run() {
        if hasRun {
            return
        }
        hasRun = true
        engine.state = .running
        speech.state = .running
        DispatchQueue.global(qos: .userInitiated).async {
            let engine = EngineCheck.run()
            DispatchQueue.main.async {
                self.engine = engine
            }
            let speech = SpeechCheck.run()
            DispatchQueue.main.async {
                self.speech = speech
            }
        }
    }
}

/// Everything that was found, as text to copy.
enum Report {
    static func text(engine: Check, speech: Check, radio: Check) -> String {
        var lines = ["LoRa-Voice trial 1"]
        lines.append("Device: \(EngineCheck.machine()), iOS \(UIDevice.current.systemVersion), \(memory()) of memory")
        lines.append("Built for: \(place()), \(processor()), \(build())")
        lines.append(contentsOf: part("1 C++", engine))
        lines.append(contentsOf: part("2 Moonshine", speech))
        lines.append(contentsOf: part("3 Bluetooth", radio))
        return lines.joined(separator: "\n")
    }

    private static func part(_ title: String, _ check: Check) -> [String] {
        return ["", "\(title): \(check.word)"] + check.lines.map { "  \($0)" }
    }

    private static func memory() -> String {
        let gigabytes = Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824
        return String(format: "%.1f GB", gigabytes)
    }

    private static func place() -> String {
        #if targetEnvironment(simulator)
        return "a simulator"
        #else
        return "a device"
        #endif
    }

    private static func processor() -> String {
        #if arch(arm64)
        return "arm64"
        #elseif arch(x86_64)
        return "x86_64"
        #else
        return "another processor"
        #endif
    }

    private static func build() -> String {
        #if DEBUG
        return "debug"
        #else
        return "release"
        #endif
    }
}

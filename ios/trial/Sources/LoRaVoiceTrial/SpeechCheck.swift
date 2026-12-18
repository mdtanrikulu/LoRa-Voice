// SPDX-License-Identifier: GPL-3.0-or-later
import Foundation
import MoonshineVoice

/// Check 2: Moonshine, which comes as a compiled framework inside a Swift package.
///
/// No model is on the device, so it is asked to load one that does not exist.
/// Its refusal comes out of the compiled framework: that it can be asked at all
/// shows that the framework was linked, packed into the app and loaded.
enum SpeechCheck {
    static func run() -> Check {
        let nowhere = FileManager.default.temporaryDirectory
            .appendingPathComponent("no-model-\(UUID().uuidString)")
            .path
        var lines = ["Header version \(Transcriber.moonshineHeaderVersion)"]
        do {
            let transcriber = try Transcriber(modelPath: nowhere, modelArch: .tiny)
            let version = transcriber.getVersion()
            lines.append("It loaded without a model, which was not expected. Version \(version)")
            return Check(state: .passed, lines: lines)
        } catch let error as MoonshineError {
            lines.append("The framework answered, as expected without a model:")
            lines.append("\(error)")
            return Check(state: .passed, lines: lines)
        } catch {
            lines.append("Another error than one of Moonshine: \(error)")
            return Check(state: .failed, lines: lines)
        }
    }
}

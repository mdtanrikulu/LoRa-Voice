// SPDX-License-Identifier: GPL-3.0-or-later
import Foundation
import TrialEngine

/// Check 1: C++ as the speech engine uses it, called from Swift through a C header.
enum EngineCheck {
    static func run() -> Check {
        let found = trial_engine_run(4)
        var lines: [String] = []
        var isPassed = true

        lines.append("C++ standard \(found.cxx_standard)")
        if found.cxx_standard < 201_703 {
            isPassed = false
        }

        var sums = "plain \(found.dot_plain)"
        var isEqual = found.dot_plain == found.dot_expected
        if found.uses_neon == 1 {
            sums += ", NEON \(found.dot_vector)"
            isEqual = isEqual && found.dot_vector == found.dot_expected
        }
        if found.uses_accelerate == 1 {
            sums += ", Accelerate \(found.dot_accelerate)"
            isEqual = isEqual && found.dot_accelerate == found.dot_expected
        }
        lines.append("Dot product: \(sums), expected \(found.dot_expected)")
        if !isEqual {
            isPassed = false
        }
        if found.uses_accelerate != 1 {
            lines.append("Accelerate was not built in")
            isPassed = false
        }

        let isSumRight = found.thread_sum == found.thread_sum_expected
        lines.append(
            "Threads: \(found.threads_ran) of \(found.threads_asked) ran, their sum is "
                + (isSumRight ? "right" : "wrong")
        )
        if !isSumRight || found.threads_ran != found.threads_asked {
            isPassed = false
        }

        // This says something about the device, not about the tools.
        lines.append(
            "Processor: dot product instructions \(word(found.has_dotprod)), "
                + "half precision \(word(found.has_fp16))"
        )
        if found.has_dotprod == 0 || found.has_fp16 == 0 {
            lines.append("The speech engine needs both: this device could not speak.")
        }

        return Check(state: isPassed ? .passed : .failed, lines: lines)
    }

    /// The model of the device, such as "iPhone14,5".
    static func machine() -> String {
        let size = 64
        var buffer = [CChar](repeating: 0, count: size)
        let length = Int(trial_engine_machine(&buffer, Int32(size)))
        if length < 1 || length >= size {
            return "unknown device"
        }
        let bytes = buffer[0..<length].map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static func word(_ flag: Int32) -> String {
        switch flag {
        case 1: return "yes"
        case 0: return "no"
        default: return "unknown"
        }
    }
}

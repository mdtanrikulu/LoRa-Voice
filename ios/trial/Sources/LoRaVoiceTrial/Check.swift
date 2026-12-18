// SPDX-License-Identifier: GPL-3.0-or-later
import Foundation

/// What one check found.
struct Check {
    enum State {
        case notRun
        case running
        case passed
        case failed
        /// It cannot be answered on this device, such as Bluetooth in a simulator.
        case notPossible
    }

    var state = State.notRun
    var lines: [String] = []

    var word: String {
        switch state {
        case .notRun: return "NOT RUN"
        case .running: return "RUNNING"
        case .passed: return "PASSED"
        case .failed: return "FAILED"
        case .notPossible: return "NOT POSSIBLE HERE"
        }
    }
}

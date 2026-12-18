// SPDX-License-Identifier: GPL-3.0-or-later
import SwiftUI
import UIKit

struct ContentView: View {
    @StateObject private var trial = Trial()
    @StateObject private var radio = RadioCheck()
    @State private var isCopied = false

    private var report: String {
        return Report.text(engine: trial.engine, speech: trial.speech, radio: radio.check)
    }

    var body: some View {
        NavigationStack {
            List {
                Section("1. C++ for the speech engine") {
                    CheckView(check: trial.engine)
                }
                Section("2. Moonshine, a compiled package") {
                    CheckView(check: trial.speech)
                }
                Section("3. Bluetooth and the radio") {
                    CheckView(check: radio.check)
                    Button(radio.isBusy ? "Stop" : "Look for radios") {
                        if radio.isBusy {
                            radio.stop()
                        } else {
                            radio.start()
                        }
                    }
                    ForEach(radio.radios) { found in
                        Button {
                            radio.connect(to: found.id)
                        } label: {
                            HStack {
                                Text(found.name)
                                Spacer()
                                Text("\(found.signal) dBm")
                                    .foregroundColor(.secondary)
                            }
                        }
                    }
                }
                Section("Report") {
                    Text(report)
                        .font(.system(.footnote, design: .monospaced))
                        .textSelection(.enabled)
                    Button(isCopied ? "Copied" : "Copy the report") {
                        UIPasteboard.general.string = report
                        isCopied = true
                    }
                }
            }
            .navigationTitle("LoRa-Voice trial")
        }
        .onAppear {
            trial.run()
        }
    }
}

/// One check: its result as a word, and what it noted.
struct CheckView: View {
    let check: Check

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(check.word)
                .font(.headline)
                .foregroundColor(color)
            ForEach(Array(check.lines.enumerated()), id: \.offset) { line in
                Text(line.element)
                    .font(.footnote)
            }
        }
        .padding(.vertical, 2)
    }

    private var color: Color {
        switch check.state {
        case .passed: return .green
        case .failed: return .red
        case .running: return .orange
        case .notRun, .notPossible: return .secondary
        }
    }
}

import LoRaVoiceModel
import SwiftUI
import UniformTypeIdentifiers

/// The name of a language in the language of the phone.
func languageName(_ code: String) -> String {
    let name = Locale.current.localizedString(forLanguageCode: code) ?? code
    return name.prefix(1).uppercased() + name.dropFirst()
}

/// Gets the models, as a step of the setup.
struct ModelsView: View {
    @ObservedObject var screen: Screen
    let onContinue: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        StepPage {
            EmptyView()
        } content: {
            if let radio = model.chosen {
                RadioCard(name: Texts.name(of: radio))
            }
            StepBars(active: 1)
            TitleBlock(
                title: "Get the models",
                text: "Speech recognition and voices need model files. Download them once, "
                    + "or choose files that you copied to this phone."
            )
            LanguageRow(screen: screen)
            ModelsBlock(screen: screen, canDelete: false)
            if !model.hasModels {
                HStack(spacing: 10) {
                    Icon(.wifi, size: 22, color: palette.quiet)
                    Text("Use Wi-Fi if you pay for mobile data.")
                        .lettering(.body.with(size: 15), palette.quiet)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        } buttons: {
            if model.download.isActive {
                BrandButton("Cancel the download", kind: .plain) { model.cancelDownload() }
            } else if model.hasModels {
                BrandButton("Continue", action: onContinue)
            } else {
                BrandButton(Texts.download(bytes: missing), isEnabled: missing > 0 && !model.taking.isActive) {
                    model.downloadModels()
                }
                ChooseFilesButton(screen: screen)
            }
            if !model.hasModels {
                TextLink("Not now", action: onContinue)
            }
        }
    }

    private var missing: Int64 {
        screen.model.missingModels.reduce(0) { $0 + $1.size }
    }
}

/// The radio of the step before, as something that is done.
private struct RadioCard: View {
    let name: String
    @Environment(\.palette) private var palette

    var body: some View {
        HStack(spacing: 12) {
            Badge(icon: .radio, back: Brand.hollow, tint: Brand.sun, size: 48)
            VStack(alignment: .leading, spacing: 0) {
                Text(name).lettering(.label.with(size: 17), .white)
                Text("Radio tested").lettering(.small, Brand.softOnDark)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Badge(icon: .check, back: Brand.lamp, tint: Brand.ink, size: 30)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(cardShape.fill(palette.isDark ? palette.soft : Brand.ink))
        .accessibilityElement(children: .combine)
    }
}

/// Says which language the user speaks, and lets them change it. Each language has its own recognition model.
struct LanguageRow: View {
    @ObservedObject var screen: Screen
    @State private var isChoosing = false
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 0) {
                    Text("Language you speak").lettering(.small, palette.quiet)
                    Text(languageName(model.language)).lettering(.label, palette.ink)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityElement(children: .combine)
                TextLink(isChoosing ? "Close" : "Change", isWide: false) { isChoosing.toggle() }
            }
            if isChoosing {
                Text(
                    "Each language has its own speech recognition. "
                        + "The language is also used to read out numbers in messages."
                )
                .lettering(.small, palette.quiet)
                VStack(spacing: 8) {
                    // Read here and not inside the loop: see `SharingChoice`.
                    let language = model.language
                    ForEach(model.hearingModels, id: \.language) { hearing in
                        ChoiceRow(languageName(hearing.language), isSelected: hearing.language == language) {
                            model.setLanguage(hearing.language)
                            isChoosing = false
                        }
                    }
                }
            }
        }
    }
}

/// A model as a line of the list: what it is called, how large it is and whether it is there.
private struct ModelLine: Identifiable {
    let name: String
    let model: SpeechModel
    let isInstalled: Bool
    /// Whether this phone can use it at all.
    var isUsable = true

    var id: String {
        model.name
    }
}

/// The models that are needed and, where models can be deleted, the others that are installed, and how getting
/// them goes.
struct ModelsBlock: View {
    @ObservedObject var screen: Screen
    let canDelete: Bool
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let isBusy = model.download.isActive || model.taking.isActive
        VStack(alignment: .leading, spacing: 12) {
            VStack(spacing: 0) {
                ForEach(Array(shown.enumerated()), id: \.element.id) { index, shown in
                    if index > 0 {
                        line
                    }
                    ModelRow(line: shown, canDelete: canDelete && !isBusy) { model.deleteModel(shown.model) }
                }
                if case .active(let percent, let total) = model.download {
                    line
                    DownloadProgress(percent: percent, total: total)
                }
            }
            .padding(.horizontal, 14)
            .overlay {
                noteShape.strokeBorder(palette.line, lineWidth: 2)
            }
            if case .failed(let problem) = model.download {
                remark(Texts.problem(problem), isBad: true)
            }
            // What came of files that the user chose.
            if model.taking.isActive {
                remark("Checking files", isBad: false)
            }
            if model.taking.installed > 0 {
                remark(Texts.installed(files: model.taking.installed), isBad: false)
            }
            if model.taking.notRecognised > 0 {
                remark(Texts.notRecognised(files: model.taking.notRecognised), isBad: true)
            }
            if let problem = model.taking.problem {
                remark(Texts.problem(problem), isBad: true)
            }
        }
    }

    private func remark(_ text: String, isBad: Bool) -> some View {
        Text(text)
            .lettering(.small.with(weight: 700), isBad ? palette.bad : palette.ink)
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var shown: [ModelLine] {
        let model = screen.model
        func line(_ status: ModelStatus) -> ModelLine {
            ModelLine(
                name: Texts.hearing(language: languageName(status.model.language)), model: status.model,
                isInstalled: status.isInstalled
            )
        }
        var lines = model.hearing.map { [line($0)] } ?? []
        if let voice = model.voiceModel {
            lines.append(
                ModelLine(
                    name: Texts.voiceModel, model: voice, isInstalled: model.isVoiceModelInstalled,
                    isUsable: model.isVoiceModelUsable
                )
            )
        }
        if canDelete {
            lines += model.models.filter { $0.isInstalled && $0.id != model.hearing?.id }.map(line)
        }
        return lines
    }

    private var line: some View {
        Rectangle().fill(palette.line).frame(height: 1)
    }
}

/// Gets what is missing for the language that is chosen, where that is not what the large button does.
struct ModelsButtons: View {
    @ObservedObject var screen: Screen
    @Environment(\.palette) private var palette

    var body: some View {
        let model = screen.model
        let missing = model.missingModels.reduce(Int64(0)) { $0 + $1.size }
        if model.download.isActive {
            BrandButton("Cancel the download", kind: .plain) { model.cancelDownload() }
        } else if missing > 0 {
            BrandButton(Texts.download(bytes: missing), isEnabled: !model.taking.isActive) { model.downloadModels() }
            Text("Use Wi-Fi if you pay for mobile data.").lettering(.small, palette.quiet)
        }
        ChooseFilesButton(screen: screen)
    }
}

/// Lets the user choose model files that are on the phone already: copied to it, or received from somebody.
/// Which model a file belongs to is told by what is in it, whatever it is called.
struct ChooseFilesButton: View {
    @ObservedObject var screen: Screen
    @State private var isChoosing = false

    var body: some View {
        let model = screen.model
        BrandButton("Choose files", kind: .plain, isEnabled: !model.download.isActive && !model.taking.isActive) {
            isChoosing = true
        }
        .fileImporter(isPresented: $isChoosing, allowedContentTypes: [.data], allowsMultipleSelection: true) { result in
            if case .success(let files) = result {
                model.takeFiles(files)
            }
        }
    }
}

private struct ModelRow: View {
    let line: ModelLine
    let canDelete: Bool
    let onDelete: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 0) {
                Text(line.name).lettering(.label, palette.ink)
                Text(Texts.size(bytes: line.model.size))
                    .lettering(.mono.with(size: 14, weight: 500), palette.quiet)
                if !line.isUsable {
                    Text("This phone cannot use it").lettering(.small, palette.bad)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityElement(children: .combine)
            if line.isInstalled, canDelete {
                TextLink("Delete", isWide: false, action: onDelete)
            } else if line.isInstalled {
                HStack(spacing: 6) {
                    Icon(.check, size: 18, color: palette.good)
                    Text("Installed").lettering(.small.with(weight: 700), palette.good)
                }
                .accessibilityElement(children: .combine)
            }
        }
        .padding(.vertical, 14)
    }
}

/// How far the download is, in large numbers: it takes minutes, and people look at it from across the table.
private struct DownloadProgress: View {
    let percent: Int
    let total: Int64
    @Environment(\.palette) private var palette

    var body: some View {
        VStack(spacing: 10) {
            HStack(alignment: .bottom) {
                Text(Texts.progress(percent: percent, total: total))
                    .lettering(.mono.with(size: 14, weight: 500), palette.quiet)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Text(Texts.percent(percent)).lettering(.title.with(size: 26), palette.ink)
            }
            GeometryReader { proxy in
                let done: CGFloat = proxy.size.width * CGFloat(percent) / 100
                ZStack(alignment: .leading) {
                    Capsule().fill(palette.track)
                    Capsule().fill(Brand.teal).frame(width: done)
                }
            }
            .frame(height: 12)
        }
        .padding(.vertical, 14)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Texts.downloading(percent: percent))
    }
}

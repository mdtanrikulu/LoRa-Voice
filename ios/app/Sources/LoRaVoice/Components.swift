import LoRaVoiceModel
import SwiftUI

/// The smallest height of anything to press.
let touchTarget: CGFloat = 48

/// Nothing is wider than this, so that lines stay readable on a wide screen.
let pageWidth: CGFloat = 560

let buttonShape = RoundedRectangle(cornerRadius: 12)
let cardShape = RoundedRectangle(cornerRadius: 18)
let noteShape = RoundedRectangle(cornerRadius: 14)

extension View {
    /// On the dark surface, by day as well, with a strip in the colour of every other page behind the clock: the
    /// phone writes the time in a colour that goes with those.
    func onDeep(_ palette: Palette) -> some View {
        environment(\.palette, palette.onDeep)
            .safeAreaInset(edge: .top, spacing: 0) {
                Color.clear.frame(height: 0).background(palette.ground)
            }
    }

    /// A surface as the website has them: filled, with an edge if it has one, and the same shape once more a
    /// little lower as its shadow, without any blur.
    func surface<S: InsettableShape>(
        _ shape: S, fill: Color, edge: Color? = nil, edgeWidth: CGFloat = 2, shadow: Color? = nil, drop: CGFloat = 4
    ) -> some View {
        background {
            ZStack {
                if let shadow {
                    shape.fill(shadow).offset(y: drop)
                }
                shape.fill(fill)
                if let edge {
                    shape.strokeBorder(edge, lineWidth: edgeWidth)
                }
            }
        }
        .contentShape(shape)
    }

    /// As wide as it is given room for, up to the width of a page, and in the middle of what is left.
    func pageWide() -> some View {
        frame(maxWidth: pageWidth).frame(maxWidth: .infinity)
    }
}

/// A rectangle whose corners are rounded each by its own measure, for the bubbles of the conversation.
struct Bubble: InsettableShape {
    var topLeft: CGFloat
    var topRight: CGFloat
    var bottomRight: CGFloat
    var bottomLeft: CGFloat
    private var inset: CGFloat = 0

    init(topLeft: CGFloat, topRight: CGFloat, bottomRight: CGFloat, bottomLeft: CGFloat) {
        self.topLeft = topLeft
        self.topRight = topRight
        self.bottomRight = bottomRight
        self.bottomLeft = bottomLeft
    }

    func path(in rect: CGRect) -> Path {
        let box = rect.insetBy(dx: inset, dy: inset)
        func corner(_ radius: CGFloat) -> CGFloat {
            min(max(0, radius - inset), min(box.width, box.height) / 2)
        }
        let first = corner(topLeft), second = corner(topRight), third = corner(bottomRight), fourth = corner(bottomLeft)
        var path = Path()
        path.move(to: CGPoint(x: box.minX + first, y: box.minY))
        path.addLine(to: CGPoint(x: box.maxX - second, y: box.minY))
        path.addArc(
            tangent1End: CGPoint(x: box.maxX, y: box.minY), tangent2End: CGPoint(x: box.maxX, y: box.minY + second),
            radius: second
        )
        path.addLine(to: CGPoint(x: box.maxX, y: box.maxY - third))
        path.addArc(
            tangent1End: CGPoint(x: box.maxX, y: box.maxY), tangent2End: CGPoint(x: box.maxX - third, y: box.maxY),
            radius: third
        )
        path.addLine(to: CGPoint(x: box.minX + fourth, y: box.maxY))
        path.addArc(
            tangent1End: CGPoint(x: box.minX, y: box.maxY), tangent2End: CGPoint(x: box.minX, y: box.maxY - fourth),
            radius: fourth
        )
        path.addLine(to: CGPoint(x: box.minX, y: box.minY + first))
        path.addArc(
            tangent1End: CGPoint(x: box.minX, y: box.minY), tangent2End: CGPoint(x: box.minX + first, y: box.minY),
            radius: first
        )
        path.closeSubpath()
        return path
    }

    func inset(by amount: CGFloat) -> Bubble {
        var smaller = self
        smaller.inset += amount
        return smaller
    }
}

/// Shows that something is pressed, and nothing else: the look of a button is its own.
struct Pressable: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label.opacity(configuration.isPressed ? 0.7 : 1)
    }
}

enum ButtonKind {
    /// The one thing to do next.
    case main

    /// The same, on the hills.
    case sun

    /// Something else that can be done.
    case plain
}

/// A button with the corners and the weight of the website.
struct BrandButton: View {
    let text: String
    var kind = ButtonKind.main
    var isEnabled = true
    let action: () -> Void
    @Environment(\.palette) private var palette

    init(_ text: String, kind: ButtonKind = .main, isEnabled: Bool = true, action: @escaping () -> Void) {
        self.text = text
        self.kind = kind
        self.isEnabled = isEnabled
        self.action = action
    }

    private var colors: (back: Color, front: Color, edge: Color) {
        switch kind {
        case .main: return (palette.main, palette.onMain, palette.main)
        case .sun: return (Brand.sun, Brand.ink, Brand.sun)
        case .plain: return (Color.clear, palette.ink, palette.ink)
        }
    }

    var body: some View {
        Button(action: action) {
            Text(text)
                .lettering(.button, colors.front)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 18)
                .padding(.vertical, 8)
                .frame(maxWidth: .infinity, minHeight: 52)
                .surface(buttonShape, fill: colors.back, edge: colors.edge)
        }
        .buttonStyle(Pressable())
        .disabled(!isEnabled)
        .opacity(isEnabled ? 1 : 0.45)
    }
}

/// Something to press that looks like a link, for the way around the main button.
struct TextLink: View {
    let text: String
    /// As wide as there is room, and not only as wide as its text.
    let isWide: Bool
    let action: () -> Void
    @Environment(\.palette) private var palette

    init(_ text: String, isWide: Bool = true, action: @escaping () -> Void) {
        self.text = text
        self.isWide = isWide
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            Text(text)
                .lettering(.button.with(size: Lettering.body.size), palette.ink)
                .multilineTextAlignment(.center)
                .padding(.horizontal, 12)
                .frame(maxWidth: isWide ? .infinity : nil, minHeight: touchTarget)
                .contentShape(buttonShape)
        }
        .buttonStyle(Pressable())
    }
}

/// A round button with a picture. Its label is what a screen reader says.
struct RoundButton: View {
    let icon: Pictures.Icon
    let label: String
    var size: CGFloat = 56
    var back: Color?
    var tint: Color?
    var isEnabled = true
    let action: () -> Void
    @Environment(\.palette) private var palette

    var body: some View {
        Button(action: action) {
            Icon(icon, size: 26, color: tint ?? palette.ink)
                .frame(width: size, height: size)
                .surface(Circle(), fill: back ?? palette.card, shadow: palette.shadow)
        }
        .buttonStyle(Pressable())
        .disabled(!isEnabled)
        .opacity(isEnabled ? 1 : 0.6)
        .accessibilityLabel(label)
    }
}

/// A picture in a circle, as a sign and not to press.
struct Badge: View {
    let icon: Pictures.Icon
    let back: Color
    let tint: Color
    var size: CGFloat = 40

    var body: some View {
        Icon(icon, size: size * 0.55, color: tint)
            .frame(width: size, height: size)
            .background(Circle().fill(back))
    }
}

/// The three steps of the setup. Shown as bars, and read out as one sentence.
struct StepBars: View {
    let active: Int
    @Environment(\.palette) private var palette

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            ForEach(Array(Texts.steps.enumerated()), id: \.offset) { index, name in
                VStack(alignment: .leading, spacing: 8) {
                    Rectangle()
                        .fill(index < active ? Brand.teal : index == active ? palette.activeStep : palette.line)
                        .frame(height: 6)
                    Text("\(index + 1) \(name)")
                        .lettering(.small.with(weight: 800), index > active ? palette.quiet : palette.ink)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Texts.step(active))
    }
}

/// A large title and what it means, at the head of a screen.
struct TitleBlock: View {
    let title: String
    var text: String?
    @Environment(\.palette) private var palette

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .lettering(.title, palette.ink)
                .accessibilityAddTraits(.isHeader)
            if let text {
                Text(text).lettering(.body, palette.quiet)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Something to know before going on, set apart by its background.
struct Note: View {
    let icon: Pictures.Icon
    let text: String
    @Environment(\.palette) private var palette

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Icon(icon, color: palette.ink)
            Text(text)
                .lettering(.body.with(size: Lettering.small.size), palette.ink)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(noteShape.fill(palette.soft))
    }
}

/// A step of the setup or a screen like one: a picture at the top, text that scrolls if it has to, and buttons
/// that stay at the bottom.
struct StepPage<Picture: View, Content: View, Buttons: View>: View {
    private let scene: Picture
    private let content: Content
    private let buttons: Buttons
    @Environment(\.palette) private var palette

    /// - Parameter scene: the picture. Its background reaches up behind the clock.
    init(
        @ViewBuilder scene: () -> Picture, @ViewBuilder content: () -> Content, @ViewBuilder buttons: () -> Buttons
    ) {
        self.scene = scene()
        self.content = content()
        self.buttons = buttons()
    }

    var body: some View {
        VStack(spacing: 0) {
            scene
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    content
                }
                .padding(EdgeInsets(top: 20, leading: 20, bottom: 12, trailing: 20))
                .pageWide()
            }
            VStack(spacing: 6) {
                buttons
            }
            .padding(EdgeInsets(top: 0, leading: 20, bottom: 16, trailing: 20))
            .pageWide()
        }
        .background(palette.ground.ignoresSafeArea())
    }
}

/// A scrolling page with a title and a way back. For the people and the settings.
struct Page<Content: View>: View {
    private let title: String
    private let onBack: () -> Void
    private let content: Content
    @Environment(\.palette) private var palette

    init(_ title: String, onBack: @escaping () -> Void, @ViewBuilder content: () -> Content) {
        self.title = title
        self.onBack = onBack
        self.content = content()
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 4) {
                Button(action: onBack) {
                    Icon(.back, color: palette.ink)
                        .frame(width: touchTarget, height: touchTarget)
                        .contentShape(Circle())
                }
                .buttonStyle(Pressable())
                .accessibilityLabel("Back")
                Text(title)
                    .lettering(.title.with(size: 24), palette.ink)
                    .accessibilityAddTraits(.isHeader)
                Spacer(minLength: 0)
            }
            .padding(EdgeInsets(top: 8, leading: 8, bottom: 0, trailing: 20))
            .pageWide()
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    content
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 12)
                .pageWide()
            }
        }
        .background(palette.ground.ignoresSafeArea())
    }
}

struct SectionTitle: View {
    let text: String
    @Environment(\.palette) private var palette

    init(_ text: String) {
        self.text = text
    }

    var body: some View {
        Text(text)
            .lettering(.heading.with(size: Lettering.button.size, weight: 800), palette.ink)
            .padding(.top, 12)
            .accessibilityAddTraits(.isHeader)
    }
}

/// A mark that is filled with a tick when something is chosen: round for one of several, square for something
/// that is on or off.
private struct ChoiceMark: View {
    let isChosen: Bool
    var isRound = true
    @Environment(\.palette) private var palette

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: isRound ? 13 : 7)
        ZStack {
            if isChosen {
                shape.fill(palette.main)
                Icon(.check, size: 16, color: palette.onMain)
            } else {
                shape.strokeBorder(palette.quiet, lineWidth: 2)
            }
        }
        .frame(width: 26, height: 26)
    }
}

/// Something that can be on or off. The whole row can be pressed.
struct CheckRow: View {
    private let text: String
    private let isChecked: Bool
    private let onChange: (Bool) -> Void
    @Environment(\.palette) private var palette

    init(_ text: String, isChecked: Bool, onChange: @escaping (Bool) -> Void) {
        self.text = text
        self.isChecked = isChecked
        self.onChange = onChange
    }

    var body: some View {
        Button {
            onChange(!isChecked)
        } label: {
            HStack(spacing: 12) {
                ChoiceMark(isChosen: isChecked, isRound: false)
                Text(text)
                    .lettering(.body.with(size: Lettering.small.size, weight: 600), palette.ink)
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.vertical, 6)
            .frame(minHeight: touchTarget)
            .contentShape(buttonShape)
        }
        .buttonStyle(Pressable())
        .accessibilityAddTraits(isChecked ? .isSelected : [])
    }
}

/// One of several options. The whole row can be pressed, and stands out when it is chosen.
struct ChoiceRow<Leading: View>: View {
    private let text: String
    private let detail: String?
    private let isSelected: Bool
    private let isEnabled: Bool
    private let leading: Leading
    private let onSelect: () -> Void
    @Environment(\.palette) private var palette

    init(
        _ text: String, detail: String? = nil, isSelected: Bool, isEnabled: Bool = true,
        @ViewBuilder leading: () -> Leading, onSelect: @escaping () -> Void
    ) {
        self.text = text
        self.detail = detail
        self.isSelected = isSelected
        self.isEnabled = isEnabled
        self.leading = leading()
        self.onSelect = onSelect
    }

    var body: some View {
        Button(action: onSelect) {
            HStack(spacing: 12) {
                leading
                VStack(alignment: .leading, spacing: 0) {
                    Text(text).lettering(.label, palette.ink)
                    if let detail, !detail.isEmpty {
                        Text(detail).lettering(.small, palette.quiet)
                    }
                }
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)
                ChoiceMark(isChosen: isSelected)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .frame(minHeight: 52)
            .surface(
                buttonShape, fill: isSelected ? palette.soft : .clear, edge: isSelected ? palette.main : palette.line
            )
        }
        .buttonStyle(Pressable())
        .disabled(!isEnabled)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }
}

extension ChoiceRow where Leading == EmptyView {
    init(
        _ text: String, detail: String? = nil, isSelected: Bool, isEnabled: Bool = true,
        onSelect: @escaping () -> Void
    ) {
        self.init(
            text, detail: detail, isSelected: isSelected, isEnabled: isEnabled, leading: { EmptyView() },
            onSelect: onSelect
        )
    }
}

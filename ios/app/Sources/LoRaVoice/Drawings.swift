import LoRaVoiceModel
import SwiftUI

// The pictures of the website, drawn here from the same numbers. They say nothing to a screen reader: what they
// show is always written next to them.

extension Path {
    /// An outline from the numbers of a picture.
    init(steps: [PathStep]) {
        self.init()
        for step in steps {
            switch step {
            case .move(let point):
                move(to: CGPoint(x: point.x, y: point.y))
            case .line(let point):
                addLine(to: CGPoint(x: point.x, y: point.y))
            case .curve(let point, let control1, let control2):
                addCurve(
                    to: CGPoint(x: point.x, y: point.y),
                    control1: CGPoint(x: control1.x, y: control1.y),
                    control2: CGPoint(x: control2.x, y: control2.y)
                )
            case .close:
                closeSubpath()
            }
        }
    }

    fileprivate init(circleAt centre: CGPoint, radius: CGFloat) {
        self.init(ellipseIn: CGRect(x: centre.x - radius, y: centre.y - radius, width: 2 * radius, height: 2 * radius))
    }

    fileprivate init(from start: CGPoint, to end: CGPoint) {
        self.init()
        move(to: start)
        addLine(to: end)
    }
}

/// Stretches a drawing by one measure across and another one down, and moves it.
private func fit(across: CGFloat, down: CGFloat, left: CGFloat = 0, top: CGFloat = 0) -> CGAffineTransform {
    CGAffineTransform(a: across, b: 0, c: 0, d: down, tx: left, ty: top)
}

private func roundLine(_ width: CGFloat) -> StrokeStyle {
    StrokeStyle(lineWidth: width, lineCap: .round)
}

extension GraphicsContext {
    fileprivate func draw(_ hills: Pictures.Hills, _ palette: Palette, _ transform: CGAffineTransform) {
        drawFar(hills, palette, transform)
        drawNear(hills, palette, transform)
    }

    fileprivate func drawFar(_ hills: Pictures.Hills, _ palette: Palette, _ transform: CGAffineTransform) {
        fill(Path(steps: hills.far).applying(transform), with: .color(palette.far))
        fill(Path(steps: hills.light).applying(transform), with: .color(palette.farLight))
    }

    fileprivate func drawNear(_ hills: Pictures.Hills, _ palette: Palette, _ transform: CGAffineTransform) {
        fill(Path(steps: hills.mid).applying(transform), with: .color(palette.mid))
        fill(Path(steps: hills.near).applying(transform), with: .color(palette.near))
    }
}

/// Goes from 0 to 1 again and again, or stays at `still` if the user asked the phone for less motion.
struct Loop<Content: View>: View {
    private let seconds: Double
    private let still: Double
    private let content: (Double) -> Content
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(seconds: Double, still: Double = 0, @ViewBuilder content: @escaping (Double) -> Content) {
        self.seconds = seconds
        self.still = still
        self.content = content
    }

    var body: some View {
        if reduceMotion {
            content(still)
        } else {
            TimelineView(.animation) { timeline in
                content(timeline.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: seconds) / seconds)
            }
        }
    }
}

/// The mark: five bars on a square with round corners.
struct Mark: View {
    let size: CGFloat
    var back = Brand.ink
    var bars = Brand.sun

    var body: some View {
        Canvas { context, canvas in
            let unit = canvas.width / 32
            let square = Path(roundedRect: CGRect(origin: .zero, size: canvas), cornerRadius: 7 * unit)
            context.fill(square, with: .color(back))
            for bar in Pictures.markBars {
                let line = Path(
                    from: CGPoint(x: bar.x * unit, y: bar.top * unit),
                    to: CGPoint(x: bar.x * unit, y: bar.bottom * unit)
                )
                context.stroke(line, with: .color(bars), style: roundLine(3 * unit))
            }
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

/// One of the small pictures on buttons and next to text.
struct Icon: View {
    let picture: Pictures.Icon
    let size: CGFloat
    let color: Color

    init(_ picture: Pictures.Icon, size: CGFloat = 24, color: Color) {
        self.picture = picture
        self.size = size
        self.color = color
    }

    var body: some View {
        Canvas { context, canvas in
            let unit = canvas.width / 24
            let outline = Path(steps: picture.steps).applying(fit(across: unit, down: unit))
            if picture.isFilled {
                context.fill(outline, with: .color(color))
            } else {
                let style = StrokeStyle(lineWidth: picture.lineWidth * unit, lineCap: .round, lineJoin: .round)
                context.stroke(outline, with: .color(color), style: style)
            }
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

/// The hills behind the talk button, stretched over the size it is given.
struct Hills: View {
    @Environment(\.palette) private var palette

    var body: some View {
        Canvas { context, canvas in
            context.draw(Pictures.talkHills, palette, fit(across: canvas.width / 390, down: canvas.height / 330))
        }
        .accessibilityHidden(true)
    }
}

/// Two radios on the hills with a dotted line between them, under the sun. Drawn for 390 by 400, at the bottom of
/// the size it is given and as wide as it. On a wide screen the hills are stretched, and the things on them are
/// not.
struct WelcomeScene: View {
    @Environment(\.palette) private var palette

    var body: some View {
        Canvas { context, canvas in
            let wide: CGFloat = canvas.width / 390
            let share = CGFloat(Pictures.welcomeSceneShare)
            let unit: CGFloat = min(wide, canvas.height * share / 400)
            let top: CGFloat = canvas.height - 400 * unit
            func place(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
                CGPoint(x: x * wide, y: top + y * unit)
            }
            let scene = fit(across: wide, down: unit, top: top)

            context.fill(Path(circleAt: place(286, 120), radius: 66 * unit), with: .color(palette.disc))
            let dots = StrokeStyle(lineWidth: 3 * unit, lineCap: .round, dash: [2 * unit, 10 * unit])
            context.stroke(Path(steps: Pictures.welcomeArc).applying(scene), with: .color(.white), style: dots)
            context.drawFar(Pictures.welcomeHills, palette, scene)
            for foot in [place(62, 168), place(332, 146)] {
                let antenna = Path(from: foot, to: CGPoint(x: foot.x, y: foot.y - 34 * unit))
                context.stroke(antenna, with: .color(Brand.ink), style: roundLine(5 * unit))
                let body = CGRect(x: foot.x - 9 * unit, y: foot.y - 6 * unit, width: 18 * unit, height: 30 * unit)
                context.fill(Path(roundedRect: body, cornerRadius: 4 * unit), with: .color(Brand.ink))
            }
            context.drawNear(Pictures.welcomeHills, palette, scene)
        }
        .accessibilityHidden(true)
    }
}

/// A radio in front of the hills. One unit of the drawing is one point, and its ground is the bottom of the size
/// it is given. While it is searching, rings go out from its antenna.
struct RadioScene: View {
    let lamp: Color
    let isSearching: Bool
    @Environment(\.palette) private var palette

    var body: some View {
        if isSearching {
            Loop(seconds: 1.6, still: 0.4) { pulse in
                picture(pulse: pulse)
            }
        } else {
            picture(pulse: nil)
        }
    }

    private func picture(pulse: Double?) -> some View {
        Canvas { context, canvas in
            let top = canvas.height - 290
            context.draw(Pictures.radioHills, palette, fit(across: canvas.width / 390, down: 1, top: top))
            // The radio stands in the middle, however wide the hills are.
            let left = canvas.width / 2 - 195
            func place(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
                CGPoint(x: left + x, y: top + y)
            }
            if let pulse {
                let later: Double = (pulse + 0.3).truncatingRemainder(dividingBy: 1)
                for phase in [pulse, later] {
                    let radius = CGFloat(78 * (0.5 + 0.75 * phase))
                    let strength: Double = 0.9 * (1 - phase)
                    let ring = Path(circleAt: place(195, 118), radius: radius)
                    context.stroke(ring, with: .color(Color.white.opacity(strength)), lineWidth: 3)
                }
            }
            let antenna = Path(from: place(195, 150), to: place(195, 96))
            context.stroke(antenna, with: .color(Brand.ink), style: roundLine(7))
            let body = CGRect(origin: place(170, 146), size: CGSize(width: 50, height: 84))
            context.fill(Path(roundedRect: body, cornerRadius: 9), with: .color(Brand.ink))
            let window = CGRect(origin: place(178, 156), size: CGSize(width: 34, height: 24))
            context.fill(Path(roundedRect: window, cornerRadius: 3), with: .color(Color(hex: 0xCFE9E4)))
            context.fill(Path(circleAt: place(195, 196), radius: 6), with: .color(lamp))
        }
        .accessibilityHidden(true)
    }
}

/// A voice as a picture: one stroke around a circle for each value, longer for larger values, as on the website.
/// It is drawn for a square of 200 units.
struct VoicePrint: View {
    /// Values from 0 to 15, as a voice profile gives them. They are personal.
    let levels: [Int]
    let color: Color
    /// How many strokes to draw. Fewer than there are values shows their means, for small pictures.
    var strokes: Int?
    /// Where the strokes start, and how far the largest value goes beyond the middle one.
    var base: CGFloat = 58
    var reach: CGFloat = 38
    var width: CGFloat = 1.9
    /// The colour of the middle, or nil to leave it out.
    var hollow: Color? = Brand.hollow

    var body: some View {
        Canvas { context, canvas in
            draw(in: context, size: canvas)
        }
        .accessibilityHidden(true)
    }

    // Every step says its type: left to itself, the compiler takes too long over sums like these.
    private func draw(in context: GraphicsContext, size: CGSize) {
        let unit: CGFloat = min(size.width, size.height) / 200
        let centre = CGPoint(x: size.width / 2, y: size.height / 2)
        if let hollow {
            context.fill(Path(circleAt: centre, radius: 30 * unit), with: .color(hollow))
        }
        let count: Int = strokes ?? levels.count
        guard !levels.isEmpty, count > 0 else {
            return
        }
        let group: Int = max(1, levels.count / count)
        let style = roundLine(width * unit)
        let start: CGFloat = base * unit
        for index in 0..<count {
            let first: Int = min(index * group, levels.count - 1)
            let values = levels[first..<min(first + group, levels.count)]
            let sum: Int = values.reduce(0, +)
            let value: CGFloat = CGFloat(sum) / CGFloat(values.count)
            // From the top, clockwise.
            let turn: CGFloat = CGFloat(index) / CGFloat(count)
            let angle: CGFloat = (turn - 0.25) * 2 * CGFloat.pi
            let across: CGFloat = cos(angle)
            let down: CGFloat = sin(angle)
            let tip: CGFloat = (base + (value / 7.5 - 1) * reach) * unit
            let stroke = Path(
                from: CGPoint(x: centre.x + across * start, y: centre.y + down * start),
                to: CGPoint(x: centre.x + across * tip, y: centre.y + down * tip)
            )
            context.stroke(stroke, with: .color(color), style: style)
        }
    }
}

/// A stroke around a circle for each tenth of a second, as long as it was loud. While the voice is being made
/// the strokes are all long, and light goes round them.
struct RecordingRing: View {
    let heard: [Float]
    let isComputing: Bool
    /// The part of the circle that is lit, or nil for as much as was heard.
    let share: Double?

    var body: some View {
        Canvas { context, canvas in
            draw(in: context, size: canvas)
        }
        .accessibilityHidden(true)
    }

    // Every step says its type: left to itself, the compiler takes too long over sums like these.
    private func draw(in context: GraphicsContext, size: CGSize) {
        let count: Int = VoiceRecording.ringSize
        let unit: CGFloat = min(size.width, size.height) / 200
        let centre = CGPoint(x: size.width / 2, y: size.height / 2)
        context.fill(Path(circleAt: centre, radius: 30 * unit), with: .color(Brand.hollow))
        let lit: Double = (share ?? Double(heard.count) / Double(count)) * Double(count)
        let base: CGFloat = 62
        let reach: CGFloat = 34
        let style = roundLine(2.4 * unit)
        let start: CGFloat = base * unit
        for index in 0..<count {
            // Speech seldom fills a third of what the microphone can take.
            let loudness: CGFloat? = index < heard.count ? CGFloat(min(heard[index] * 3, 1)) : nil
            let silent: CGFloat = isComputing ? 1 : 0
            let level: CGFloat = 8.5 + 6.5 * (loudness ?? silent)
            let turn: CGFloat = CGFloat(index) / CGFloat(count)
            let angle: CGFloat = (turn - 0.25) * 2 * CGFloat.pi
            let across: CGFloat = cos(angle)
            let down: CGFloat = sin(angle)
            let tip: CGFloat = (base + (level / 7.5 - 1) * reach) * unit
            let stroke = Path(
                from: CGPoint(x: centre.x + across * start, y: centre.y + down * start),
                to: CGPoint(x: centre.x + across * tip, y: centre.y + down * tip)
            )
            let color: Color = Double(index) < lit ? Brand.sun : Brand.lineOnDark
            context.stroke(stroke, with: .color(color), style: style)
        }
    }
}

/// A small round picture of a voice, to tell speakers apart at a glance.
struct VoiceAvatar: View {
    let levels: [Int]
    let color: Color
    let size: CGFloat
    var back = Brand.ink

    var body: some View {
        VoicePrint(levels: levels, color: color, strokes: 28, base: 46, reach: 80, width: 10, hollow: nil)
            .frame(width: size - 4, height: size - 4)
            .frame(width: size, height: size)
            .background(Circle().fill(back))
    }
}

/// Bars like a sound wave. The first ones are full, the others faint. They show no real sound.
struct WaveBars: View {
    let color: Color
    /// How many of the bars are full.
    let played: Int

    var body: some View {
        Canvas { context, canvas in
            let gap: CGFloat = 2
            let count = CGFloat(Pictures.wave.count)
            let width = (canvas.width - gap * (count - 1)) / count
            for (index, percent) in Pictures.wave.enumerated() {
                let height = canvas.height * CGFloat(percent) / 100
                let bar = CGRect(
                    x: CGFloat(index) * (width + gap), y: (canvas.height - height) / 2, width: width, height: height
                )
                let strength = index < played ? 1 : 0.3
                context.fill(Path(roundedRect: bar, cornerRadius: 2), with: .color(color.opacity(strength)))
            }
        }
        .accessibilityHidden(true)
    }
}

/// Five bars that rise with what the microphone hears, from 0 to 1.
struct LevelBars: View {
    let level: Double
    let color: Color

    var body: some View {
        Canvas { context, canvas in
            let shares: [CGFloat] = [0.6, 0.9, 1, 0.8, 0.55]
            let width: CGFloat = 4
            let gap = (canvas.width - width * CGFloat(shares.count)) / CGFloat(shares.count - 1)
            // Speech is seldom louder than a third of what the microphone can take.
            let loudness = CGFloat(min(max(level * 3, 0), 1))
            for (index, share) in shares.enumerated() {
                let height = canvas.height * (0.2 + 0.8 * loudness * share)
                let bar = CGRect(
                    x: CGFloat(index) * (width + gap), y: (canvas.height - height) / 2, width: width, height: height
                )
                context.fill(Path(roundedRect: bar, cornerRadius: width / 2), with: .color(color))
            }
        }
        .accessibilityHidden(true)
    }
}

/// How strong a radio is received, as four bars of which some are full.
struct SignalBars: View {
    let strength: Int
    @Environment(\.palette) private var palette

    var body: some View {
        Canvas { context, canvas in
            let unit = canvas.width / 24
            for index in 0..<4 {
                let step = CGFloat(index)
                let bar = CGRect(
                    x: (3 + step * 5) * unit, y: (17 - step * 4) * unit, width: 3 * unit, height: (4 + step * 4) * unit
                )
                let color = index < strength ? palette.ink : palette.line
                context.fill(Path(roundedRect: bar, cornerRadius: unit), with: .color(color))
            }
        }
        .frame(width: 28, height: 28)
        .accessibilityHidden(true)
    }
}

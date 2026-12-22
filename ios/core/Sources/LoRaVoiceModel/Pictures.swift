/// The pictures of the app as numbers: the same ones that the website and the Android app draw from. A picture
/// says nothing to a screen reader, so what it shows is always written next to it.
public enum Pictures {
    /// Hills in up to four layers, the farthest first.
    public struct Hills: Sendable {
        public let far: [PathStep]
        /// The side of the highest peak that the sun shines on.
        public let light: [PathStep]
        public let mid: [PathStep]
        public let near: [PathStep]

        init(far: String, light: String? = nil, mid: String, near: String? = nil) {
            self.far = Pictures.steps(far)
            self.light = light.map(Pictures.steps) ?? []
            self.mid = Pictures.steps(mid)
            self.near = near.map(Pictures.steps) ?? []
        }
    }

    /// The hills behind the talk button, drawn for 390 by 330.
    public static let talkHills = Hills(
        far: "M0 96 60 52 104 80 170 20 232 84 292 46 340 86 390 60V330H0Z",
        light: "M170 20 232 84 196 70 182 50Z",
        mid: "M0 138C60 100 120 104 190 142S320 176 390 128V330H0Z",
        near: "M0 176C70 146 140 158 205 198S330 214 390 176V330H0Z"
    )

    /// The hills of the welcome, drawn for 390 by 400.
    public static let welcomeHills = Hills(
        far: "M0 206 62 160 104 190 170 128 232 194 292 154 340 196 390 170V400H0Z",
        light: "M170 128 232 194 196 180 182 160Z",
        mid: "M0 248C60 210 120 214 190 252S320 286 390 238V400H0Z",
        near: "M0 286C70 256 140 268 205 308S330 324 390 286V400H0Z"
    )

    /// The dotted line between the two radios of the welcome.
    public static let welcomeArc = steps("M62 176C140 70 250 70 332 150")

    /// The picture of the welcome takes at most this share of the height it is given.
    public static let welcomeSceneShare = 0.55

    /// The hills behind the radio of the setup, drawn for 390 by 290.
    public static let radioHills = Hills(
        far: "M0 232 70 196 120 220 190 170 250 224 310 190 390 226V290H0Z",
        mid: "M0 262C80 232 150 240 215 268S330 280 390 252V290H0Z"
    )

    /// A bar of the mark: where it stands, and from where to where it goes, on a square of 32.
    public struct Bar: Equatable, Sendable {
        public let x: Double
        public let top: Double
        public let bottom: Double
    }

    /// The mark: five bars on a square of 32 with round corners.
    public static let markBars = [
        Bar(x: 6, top: 13, bottom: 19),
        Bar(x: 11, top: 8, bottom: 24),
        Bar(x: 16, top: 11, bottom: 21),
        Bar(x: 21, top: 6, bottom: 26),
        Bar(x: 26, top: 13, bottom: 19),
    ]

    /// Bars like a sound wave, each as a share of the height in percent. They show no real sound.
    public static let wave = [
        30, 55, 80, 60, 90, 45, 70, 95, 50, 35, 75, 85, 40, 65, 90, 55, 30, 70, 45, 80, 60, 35, 85, 50, 70, 40, 60, 30,
    ]

    /// The small pictures on buttons and next to text, each drawn on a square of 24.
    public enum Icon: CaseIterable, Sendable {
        case again
        case arrow
        case back
        case check
        case key
        case keyboard
        case lock
        case lockOpen
        case mic
        case micOff
        case people
        case play
        case radio
        case reply
        case send
        case stop
        case tune
        case warning
        case wifi

        var data: String {
            switch self {
            case .again:
                return "M4,12 a8,8 0 0 1 14,-5 l2,2 M20,5 v4 h-4 M20,12 a8,8 0 0 1 -14,5 l-2,-2 M4,19 v-4 h4"
            case .arrow:
                return "M5,12 h14 M13,6 l6,6 -6,6"
            case .back:
                return "M20,12 H4 M10,6 L4,12 L10,18"
            case .check:
                return "M5,12 l5,5 9,-10"
            case .key:
                return "M4,15 a4,4 0 1 0 8,0 a4,4 0 1 0 -8,0 z M11,12 l9,-9 M16,7 l3,3"
            case .keyboard:
                return "M5,6 h14 a2,2 0 0 1 2,2 v8 a2,2 0 0 1 -2,2 h-14 a2,2 0 0 1 -2,-2 v-8 a2,2 0 0 1 2,-2 z "
                    + "M7,10 h0.1 M11,10 h0.1 M15,10 h0.1 M8,14 h8"
            case .lock:
                return "M7,11 h10 a2,2 0 0 1 2,2 v5 a2,2 0 0 1 -2,2 h-10 a2,2 0 0 1 -2,-2 v-5 a2,2 0 0 1 2,-2 z "
                    + "M8,11 V8 a4,4 0 0 1 8,0 v3"
            case .lockOpen:
                return "M7,11 h10 a2,2 0 0 1 2,2 v5 a2,2 0 0 1 -2,2 h-10 a2,2 0 0 1 -2,-2 v-5 a2,2 0 0 1 2,-2 z "
                    + "M8,11 V8 a4,4 0 0 1 8,0"
            case .mic:
                return "M12,3 h0 a3,3 0 0 1 3,3 v5 a3,3 0 0 1 -3,3 h-0 a3,3 0 0 1 -3,-3 v-5 a3,3 0 0 1 3,-3 z "
                    + "M5,11 a7,7 0 0 0 14,0 M12,18 v3"
            case .micOff:
                return "M12,3 h0 a3,3 0 0 1 3,3 v5 a3,3 0 0 1 -3,3 h-0 a3,3 0 0 1 -3,-3 v-5 a3,3 0 0 1 3,-3 z "
                    + "M5,11 a7,7 0 0 0 14,0 M12,18 v3 M4,4 l16,16"
            case .people:
                return "M6,8 a3,3 0 1 0 6,0 a3,3 0 1 0 -6,0 z M3,19 v-1 a4,4 0 0 1 4,-4 h4 a4,4 0 0 1 4,4 v1 "
                    + "M16,5.2 a3,3 0 0 1 0,5.6 M18,14.2 a4,4 0 0 1 3,3.8 v1"
            case .play:
                return "M8,5 l11,7 -11,7 z"
            case .radio:
                return "M9,9 h6 a2,2 0 0 1 2,2 v8 a2,2 0 0 1 -2,2 h-6 a2,2 0 0 1 -2,-2 v-8 a2,2 0 0 1 2,-2 z "
                    + "M12,9 V3 M10,13 h4"
            case .reply:
                return "M10,7 L5,12 L10,17 M5,12 h9 a5,5 0 0 1 5,5 v1"
            case .send:
                return "M3,4 L22,12 L3,20 V14 L15,12 L3,10 Z"
            case .stop:
                return "M9,7 h6 a2,2 0 0 1 2,2 v6 a2,2 0 0 1 -2,2 h-6 a2,2 0 0 1 -2,-2 v-6 a2,2 0 0 1 2,-2 z"
            case .tune:
                return "M4,7 h10 M18,7 h2 M4,17 h2 M10,17 h10 M14,7 a2,2 0 1 0 4,0 a2,2 0 1 0 -4,0 z "
                    + "M6,17 a2,2 0 1 0 4,0 a2,2 0 1 0 -4,0 z"
            case .warning:
                return "M12,4 l9,16 H3 z M12,10 v4 M12,17 h0.1"
            case .wifi:
                return "M3,9 a13,13 0 0 1 18,0 M6.5,12.5 a8,8 0 0 1 11,0 M10,16 a3,3 0 0 1 4,0 M12,19.5 h0.1"
            }
        }

        /// Filled, and not drawn as a line.
        public var isFilled: Bool {
            self == .send || self == .play || self == .stop
        }

        /// How wide its line is, on the square of 24.
        public var lineWidth: Double {
            self == .check ? 3 : 2
        }

        public var steps: [PathStep] {
            Icon.outlines[self] ?? []
        }

        private static let outlines = Dictionary(uniqueKeysWithValues: allCases.map { ($0, Pictures.steps($0.data)) })
    }

    /// The outline of one of the pictures above. They are written here and not read from anywhere, so one that
    /// cannot be understood is a mistake in this file, which the tests find.
    static func steps(_ data: String) -> [PathStep] {
        PathData.parse(data) ?? []
    }
}

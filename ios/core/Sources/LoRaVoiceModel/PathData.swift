import Foundation

/// A point of a drawing, in the units of that drawing.
public struct PathPoint: Equatable, Sendable {
    public let x: Double
    public let y: Double

    public init(_ x: Double, _ y: Double) {
        self.x = x
        self.y = y
    }
}

/// One step of an outline.
public enum PathStep: Equatable, Sendable {
    /// Begins a new part at this point.
    case move(PathPoint)
    case line(PathPoint)
    /// A cubic curve to a point, bent towards two others on the way.
    case curve(PathPoint, control1: PathPoint, control2: PathPoint)
    /// Back to where the part began.
    case close
}

/// Reads outlines as the website and the Android app write them: the path data of SVG. The pictures of the app
/// are kept in that form, so that all three draw from the same numbers.
///
/// It knows the commands that those pictures use: M, L, H, V, C, S, A and Z, in capitals for places on the
/// drawing and in small letters for distances from where the pen is. Arcs become curves.
public enum PathData {
    /// The steps of an outline, or nil if the text is not path data that this understands.
    public static func parse(_ data: String) -> [PathStep]? {
        var reader = Reader(data)
        var steps: [PathStep] = []
        var pen = PathPoint(0, 0)
        var start = pen
        // The second control point of the curve before, which a smooth curve mirrors.
        var lastControl: PathPoint?
        var command: Character?

        while true {
            reader.skipSeparators()
            if reader.isAtEnd {
                return steps
            }
            if let letter = reader.letter() {
                command = letter
                if letter == "Z" || letter == "z" {
                    steps.append(.close)
                    pen = start
                    lastControl = nil
                    // Numbers may not follow without a new command.
                    command = nil
                    continue
                }
            }
            guard let now = command, steps.isEmpty ? (now == "M" || now == "m") : true else {
                return nil
            }
            let isRelative = now.isLowercase
            func place(_ x: Double, _ y: Double) -> PathPoint {
                isRelative ? PathPoint(pen.x + x, pen.y + y) : PathPoint(x, y)
            }
            var control: PathPoint?

            switch now {
            case "M", "m":
                guard let x = reader.number(), let y = reader.number() else {
                    return nil
                }
                pen = place(x, y)
                start = pen
                steps.append(.move(pen))
                // More pairs after a move are lines.
                command = isRelative ? "l" : "L"
            case "L", "l":
                guard let x = reader.number(), let y = reader.number() else {
                    return nil
                }
                pen = place(x, y)
                steps.append(.line(pen))
            case "H", "h":
                guard let x = reader.number() else {
                    return nil
                }
                pen = PathPoint(isRelative ? pen.x + x : x, pen.y)
                steps.append(.line(pen))
            case "V", "v":
                guard let y = reader.number() else {
                    return nil
                }
                pen = PathPoint(pen.x, isRelative ? pen.y + y : y)
                steps.append(.line(pen))
            case "C", "c":
                guard let numbers = reader.numbers(6) else {
                    return nil
                }
                let first = place(numbers[0], numbers[1])
                let second = place(numbers[2], numbers[3])
                pen = place(numbers[4], numbers[5])
                steps.append(.curve(pen, control1: first, control2: second))
                control = second
            case "S", "s":
                guard let numbers = reader.numbers(4) else {
                    return nil
                }
                let first = lastControl.map { PathPoint(2 * pen.x - $0.x, 2 * pen.y - $0.y) } ?? pen
                let second = place(numbers[0], numbers[1])
                pen = place(numbers[2], numbers[3])
                steps.append(.curve(pen, control1: first, control2: second))
                control = second
            case "A", "a":
                guard let radii = reader.numbers(3), let isLarge = reader.flag(), let isClockwise = reader.flag(),
                      let x = reader.number(), let y = reader.number()
                else {
                    return nil
                }
                let end = place(x, y)
                steps += arc(
                    from: pen, to: end, radiusX: radii[0], radiusY: radii[1], turn: radii[2],
                    isLarge: isLarge, isClockwise: isClockwise
                )
                pen = end
            default:
                return nil
            }
            lastControl = control
        }
    }

    /// An arc of an ellipse as curves, the way the SVG specification describes it (appendix B.2.4 of version 2).
    private static func arc(
        from: PathPoint, to: PathPoint, radiusX: Double, radiusY: Double, turn: Double, isLarge: Bool,
        isClockwise: Bool
    ) -> [PathStep] {
        if from == to {
            return []
        }
        var radiusX = abs(radiusX)
        var radiusY = abs(radiusY)
        if radiusX == 0 || radiusY == 0 {
            return [.line(to)]
        }
        let angle = turn * .pi / 180
        let (sine, cosine) = (sin(angle), cos(angle))
        // The start as seen from the middle between the two ends, in the axes of the ellipse.
        let halfX = (from.x - to.x) / 2
        let halfY = (from.y - to.y) / 2
        let startX = cosine * halfX + sine * halfY
        let startY = -sine * halfX + cosine * halfY
        // An ellipse that is too small to reach both ends is made as large as it has to be.
        let reach = startX * startX / (radiusX * radiusX) + startY * startY / (radiusY * radiusY)
        if reach > 1 {
            radiusX *= reach.squareRoot()
            radiusY *= reach.squareRoot()
        }
        let squares = radiusX * radiusX * startY * startY + radiusY * radiusY * startX * startX
        let room = max(0, radiusX * radiusX * radiusY * radiusY - squares) / squares
        let side = (isLarge == isClockwise ? -1.0 : 1.0) * room.squareRoot()
        let centreX = side * radiusX * startY / radiusY
        let centreY = -side * radiusY * startX / radiusX

        func direction(_ x: Double, _ y: Double) -> Double {
            atan2(y, x)
        }
        let first = direction((startX - centreX) / radiusX, (startY - centreY) / radiusY)
        var sweep = direction((-startX - centreX) / radiusX, (-startY - centreY) / radiusY) - first
        if isClockwise, sweep < 0 {
            sweep += 2 * .pi
        } else if !isClockwise, sweep > 0 {
            sweep -= 2 * .pi
        }
        let middleX = (from.x + to.x) / 2
        let middleY = (from.y + to.y) / 2
        /// A point given on the circle of radius one, on the ellipse where it lies in the drawing.
        func onEllipse(_ x: Double, _ y: Double) -> PathPoint {
            let alongX = radiusX * x + centreX
            let alongY = radiusY * y + centreY
            return PathPoint(cosine * alongX - sine * alongY + middleX, sine * alongX + cosine * alongY + middleY)
        }

        // A curve follows a quarter of a circle closely, and less of one more closely still.
        let parts = max(1, Int((abs(sweep) / (.pi / 2)).rounded(.up)))
        let part = sweep / Double(parts)
        let handle = 4.0 / 3.0 * tan(part / 4)
        var steps: [PathStep] = []
        for index in 0..<parts {
            let begin = first + Double(index) * part
            let end = begin + part
            let control1 = onEllipse(cos(begin) - handle * sin(begin), sin(begin) + handle * cos(begin))
            let control2 = onEllipse(cos(end) + handle * sin(end), sin(end) - handle * cos(end))
            // The last part ends where the arc was told to end, without the error of the arithmetic.
            let point = index == parts - 1 ? to : onEllipse(cos(end), sin(end))
            steps.append(.curve(point, control1: control1, control2: control2))
        }
        return steps
    }

    private struct Reader {
        private let text: [UInt8]
        private var position = 0

        init(_ text: String) {
            self.text = Array(text.utf8)
        }

        var isAtEnd: Bool {
            position >= text.count
        }

        private var next: UInt8? {
            isAtEnd ? nil : text[position]
        }

        private static func isDigit(_ byte: UInt8?) -> Bool {
            byte.map { $0 >= UInt8(ascii: "0") && $0 <= UInt8(ascii: "9") } ?? false
        }

        mutating func skipSeparators() {
            while let byte = next, byte == UInt8(ascii: " ") || byte == UInt8(ascii: ",") || byte == 0x0A
                || byte == 0x0D || byte == 0x09
            {
                position += 1
            }
        }

        /// The letter at this place, if there is one.
        mutating func letter() -> Character? {
            guard let byte = next,
                  (byte >= UInt8(ascii: "A") && byte <= UInt8(ascii: "Z"))
                  || (byte >= UInt8(ascii: "a") && byte <= UInt8(ascii: "z"))
            else {
                return nil
            }
            position += 1
            return Character(UnicodeScalar(byte))
        }

        mutating func number() -> Double? {
            skipSeparators()
            let begin = position
            if next == UInt8(ascii: "-") || next == UInt8(ascii: "+") {
                position += 1
            }
            var digits = 0
            while Reader.isDigit(next) {
                position += 1
                digits += 1
            }
            if next == UInt8(ascii: ".") {
                position += 1
                while Reader.isDigit(next) {
                    position += 1
                    digits += 1
                }
            }
            guard digits > 0 else {
                position = begin
                return nil
            }
            return Double(String(decoding: text[begin..<position], as: UTF8.self))
        }

        mutating func numbers(_ count: Int) -> [Double]? {
            var found: [Double] = []
            for _ in 0..<count {
                guard let value = number() else {
                    return nil
                }
                found.append(value)
            }
            return found
        }

        /// One of the two yes-or-no signs of an arc: a single 0 or 1, which may stand right before the next number.
        mutating func flag() -> Bool? {
            skipSeparators()
            guard let byte = next, byte == UInt8(ascii: "0") || byte == UInt8(ascii: "1") else {
                return nil
            }
            position += 1
            return byte == UInt8(ascii: "1")
        }
    }
}

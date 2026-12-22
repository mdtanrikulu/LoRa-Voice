@testable import LoRaVoiceModel
import XCTest

final class PicturesTests: XCTestCase {
    private func point(_ x: Double, _ y: Double) -> PathPoint {
        PathPoint(x, y)
    }

    /// The end of a step, which is where the next one begins.
    private func end(_ step: PathStep) -> PathPoint? {
        switch step {
        case .move(let point), .line(let point), .curve(let point, _, _): return point
        case .close: return nil
        }
    }

    private func assertNear(
        _ got: PathPoint?, _ wanted: PathPoint, _ slack: Double = 1e-9, file: StaticString = #filePath,
        line: UInt = #line
    ) {
        guard let got else {
            return XCTFail("no point", file: file, line: line)
        }
        XCTAssertEqual(got.x, wanted.x, accuracy: slack, file: file, line: line)
        XCTAssertEqual(got.y, wanted.y, accuracy: slack, file: file, line: line)
    }

    func testLinesAreReadWithAndWithoutTheirLetter() {
        // The far hills: pairs after a move are lines, and V and H go straight down and across.
        XCTAssertEqual(
            PathData.parse("M0 96 60 52 104 80V330H0Z"),
            [
                .move(point(0, 96)), .line(point(60, 52)), .line(point(104, 80)), .line(point(104, 330)),
                .line(point(0, 330)), .close,
            ]
        )
        // Small letters count from where the pen is, and commas are as good as spaces.
        XCTAssertEqual(
            PathData.parse("M5,12 l5,5 9,-10"),
            [.move(point(5, 12)), .line(point(10, 17)), .line(point(19, 7))]
        )
        XCTAssertEqual(
            PathData.parse("m5,12 5,5 M20,12 H4 v-4 h-0.5"),
            [
                .move(point(5, 12)), .line(point(10, 17)), .move(point(20, 12)), .line(point(4, 12)),
                .line(point(4, 8)), .line(point(3.5, 8)),
            ]
        )
        // After closing, the pen is back where the part began.
        XCTAssertEqual(
            PathData.parse("M12,4 l9,16 H3 z l1,1"),
            [
                .move(point(12, 4)), .line(point(21, 20)), .line(point(3, 20)), .close, .line(point(13, 5)),
            ]
        )
        XCTAssertEqual(PathData.parse(""), [])
        XCTAssertEqual(PathData.parse("  \n"), [])
    }

    func testCurvesAreReadAndSmoothOnesMirrorTheCurveBefore() {
        XCTAssertEqual(
            PathData.parse("M0 138C60 100 120 104 190 142S320 176 390 128"),
            [
                .move(point(0, 138)),
                .curve(point(190, 142), control1: point(60, 100), control2: point(120, 104)),
                // The first control point is the second one of the curve before, on the other side of the pen.
                .curve(point(390, 128), control1: point(260, 180), control2: point(320, 176)),
            ]
        )
        XCTAssertEqual(
            PathData.parse("M10 10c10 0 10 10 20 10s10 10 20 10"),
            [
                .move(point(10, 10)),
                .curve(point(30, 20), control1: point(20, 10), control2: point(20, 20)),
                .curve(point(50, 30), control1: point(40, 20), control2: point(40, 30)),
            ]
        )
        // Without a curve before, there is nothing to mirror.
        XCTAssertEqual(
            PathData.parse("M10 10S20 30 40 40"),
            [.move(point(10, 10)), .curve(point(40, 40), control1: point(10, 10), control2: point(20, 30))]
        )
    }

    func testArcsBecomeCurvesThatStayOnTheCircle() throws {
        // A quarter of a circle of radius 2 around (19, 8), as in the corner of the keyboard.
        let quarter = try XCTUnwrap(PathData.parse("M19,6 a2,2 0 0 1 2,2"))
        XCTAssertEqual(quarter.count, 2)
        guard case .curve(let to, let control1, let control2) = quarter[1] else {
            return XCTFail("no curve")
        }
        XCTAssertEqual(to, point(21, 8))
        let handle = 2 * 4.0 / 3.0 * tan(Double.pi / 8)
        assertNear(control1, point(19 + handle, 6))
        assertNear(control2, point(21, 8 - handle))

        // A whole circle in two halves, as in the head of the people: every part ends on the circle.
        let circle = try XCTUnwrap(PathData.parse("M6,8 a3,3 0 1 0 6,0 a3,3 0 1 0 -6,0 z"))
        XCTAssertEqual(circle.count, 6)
        XCTAssertEqual(circle.last, .close)
        for step in circle.dropLast() {
            let at = try XCTUnwrap(end(step))
            XCTAssertEqual(((at.x - 9) * (at.x - 9) + (at.y - 8) * (at.y - 8)).squareRoot(), 3, accuracy: 1e-9)
        }
        // Against the clock from the left end, the pen passes below the middle first, where y is larger.
        assertNear(end(circle[1]), point(9, 11))
        assertNear(end(circle[2]), point(12, 8))
        assertNear(end(circle[3]), point(9, 5))
        assertNear(end(circle[4]), point(6, 8))

        // The large way round and the short one, with and against the clock, end at the same place.
        for flags in ["0 0", "0 1", "1 0", "1 1"] {
            let arc = try XCTUnwrap(PathData.parse("M0,0 A5,5 0 \(flags) 5,5"), flags)
            XCTAssertEqual(end(arc[arc.count - 1]), point(5, 5), flags)
            XCTAssertEqual(arc.count - 1, flags.hasPrefix("1") ? 3 : 1, flags)
        }
        // With the clock the short way is around (0, 5), against it around (5, 0).
        let with = try XCTUnwrap(PathData.parse("M0,0 A5,5 0 0 1 5,5"))
        guard case .curve(_, let first, _) = with[1] else {
            return XCTFail("no curve")
        }
        XCTAssertGreaterThan(first.x, 0)
        XCTAssertEqual(first.y, 0, accuracy: 1e-9)

        // The two signs of an arc may stand without a space, and the number after them as well.
        XCTAssertEqual(PathData.parse("M0,0 a5,5 0 015,5"), PathData.parse("M0,0 a5,5 0 0 1 5,5"))
        // An arc that is too small to reach its end is made larger: here to half a circle around the middle.
        let wide = try XCTUnwrap(PathData.parse("M0,0 A1,1 0 0 1 10,0"))
        XCTAssertEqual(wide.count, 3)
        assertNear(end(wide[1]), point(5, -5))
        // An arc to where the pen is draws nothing, and one without a radius is a line.
        XCTAssertEqual(PathData.parse("M3,3 a2,2 0 0 1 0,0"), [.move(point(3, 3))])
        XCTAssertEqual(PathData.parse("M3,3 a0,2 0 0 1 4,4"), [.move(point(3, 3)), .line(point(7, 7))])
        // A turned ellipse still ends where it is told to.
        let turned = try XCTUnwrap(PathData.parse("M0,0 A4,2 30 1 1 3,1"))
        XCTAssertEqual(end(turned[turned.count - 1]), point(3, 1))
    }

    func testWhatIsNoOutlineIsNotDrawn() {
        // A drawing begins with a move.
        XCTAssertNil(PathData.parse("L5 5"))
        XCTAssertNil(PathData.parse("5 5"))
        // A command that lacks numbers, or has a sign that is none.
        XCTAssertNil(PathData.parse("M5"))
        XCTAssertNil(PathData.parse("M5 5 L6"))
        XCTAssertNil(PathData.parse("M5 5 C1 2 3 4 5"))
        XCTAssertNil(PathData.parse("M5 5 A2 2 0 2 0 6 6"))
        XCTAssertNil(PathData.parse("M5 5 H"))
        XCTAssertNil(PathData.parse("M5 5 L6 x"))
        // Commands that the pictures of the app do not use.
        XCTAssertNil(PathData.parse("M5 5 Q6 6 7 7"))
        // Numbers after closing belong to no command.
        XCTAssertNil(PathData.parse("M5 5 L6 6 Z 7 7"))
    }

    func testEveryPictureOfTheAppIsAnOutline() throws {
        for icon in Pictures.Icon.allCases {
            let steps = try XCTUnwrap(PathData.parse(icon.data), "\(icon)")
            XCTAssertFalse(steps.isEmpty, "\(icon)")
            XCTAssertEqual(icon.steps, steps, "\(icon)")
            // Every icon is drawn on a square of 24, with room for the width of its line.
            for step in steps {
                guard let at = end(step) else {
                    continue
                }
                XCTAssertTrue((1...23).contains(at.x) && (1...23).contains(at.y), "\(icon) leaves its square")
            }
        }
        XCTAssertEqual(Pictures.Icon.allCases.filter(\.isFilled), [.play, .send, .stop])
        XCTAssertEqual(Pictures.Icon.check.lineWidth, 3)
        XCTAssertEqual(Pictures.Icon.mic.lineWidth, 2)

        for (hills, size) in [(Pictures.talkHills, 330.0), (Pictures.welcomeHills, 400.0), (Pictures.radioHills, 290.0)] {
            for layer in [hills.far, hills.mid] + [hills.light, hills.near].filter({ !$0.isEmpty }) {
                XCTAssertEqual(layer.last, .close)
                for step in layer {
                    guard let at = end(step) else {
                        continue
                    }
                    XCTAssertTrue((0...390).contains(at.x) && (0...size).contains(at.y))
                }
            }
            // The hills stand on the lower edge, from one side to the other.
            XCTAssertTrue(hills.far.contains(.line(PathPoint(390, size))))
            XCTAssertTrue(hills.far.contains(.line(PathPoint(0, size))))
        }
        XCTAssertFalse(Pictures.talkHills.light.isEmpty)
        XCTAssertFalse(Pictures.talkHills.near.isEmpty)
        XCTAssertTrue(Pictures.radioHills.light.isEmpty)
        XCTAssertTrue(Pictures.radioHills.near.isEmpty)
        XCTAssertEqual(Pictures.welcomeArc.count, 2)

        XCTAssertEqual(Pictures.wave.count, 28)
        XCTAssertTrue(Pictures.wave.allSatisfy { (1...100).contains($0) })
        XCTAssertEqual(Pictures.markBars.map(\.x), [6, 11, 16, 21, 26])
        XCTAssertTrue(Pictures.markBars.allSatisfy { $0.top < $0.bottom && $0.top + $0.bottom == 32 })
    }
}

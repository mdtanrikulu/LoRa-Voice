import LoRaVoiceModel
import SwiftUI
import UIKit

/// How far from the middle of the button, in its widths, the finger has to go to lock the microphone on.
private let lockDistance: CGFloat = 0.75

/// The button of a walkie-talkie: the microphone is on while it is held down. Sliding the finger off it towards
/// the lock keeps the microphone on. Who cannot hold a button, or uses a screen reader, gets the lock by pressing
/// once.
struct TalkButton: View {
    let mode: TalkMode
    let size: CGFloat
    /// What the button does now, which is its name for a screen reader.
    let title: String
    let onHold: (Bool) -> Void
    let onHandsFree: (Bool) -> Void
    /// Asks for the microphone, while the app may not use it.
    let onAllow: () -> Void

    /// A finger is on the button. It ends by itself when the touch is taken away, for example because the radio
    /// got lost while talking.
    @GestureState private var isDown = false
    /// The first movement of this touch has been seen.
    @State private var isTouched = false
    /// The finger that is on the button holds it to talk.
    @State private var isHolding = false
    /// This touch is one press, and holds nothing.
    @State private var isPress = false
    @State private var hasLocked = false
    @Environment(\.palette) private var palette
    @Environment(\.layoutDirection) private var layoutDirection

    var body: some View {
        let isLive = mode.isLive
        let isOff = mode == .waiting
        Icon(
            isOff || mode == .noMicrophone ? .micOff : .mic,
            size: size * 0.41,
            color: isLive || isOff || palette.isDark ? Brand.ink : Brand.sun
        )
        .frame(width: size, height: size)
        .surface(
            Circle(),
            fill: isLive ? .white : isOff ? Brand.grey : palette.main,
            edge: isLive ? palette.main : .white,
            edgeWidth: 7,
            shadow: Color(hex: 0x0B2B33, opacity: 0.4),
            drop: 8
        )
        .background {
            if isLive {
                Rings(size: size)
            }
        }
        .gesture(touch, including: isOff ? .subviews : .all)
        .onChange(of: isDown) { isDown in
            // Also when the touch is taken away without ending.
            if !isDown {
                release()
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityAddTraits(.isButton)
        .accessibilityAction {
            // What one press does, which for the modes that are held is the way of a screen reader.
            switch mode {
            case .idle, .answer: onHandsFree(true)
            case .handsFree: onHandsFree(false)
            case .noMicrophone: onAllow()
            case .held, .waiting: break
            }
        }
    }

    private var touch: some Gesture {
        DragGesture(minimumDistance: 0)
            .updating($isDown) { _, isDown, _ in
                isDown = true
            }
            .onChanged { finger in
                if !isTouched {
                    isTouched = true
                    isPress = !mode.canHold
                    if mode.canHold {
                        isHolding = true
                        thump()
                        onHold(true)
                    }
                }
                // The lock is where the text ends: on the right for most languages.
                let offCentre = (finger.location.x - size / 2) * (layoutDirection == .rightToLeft ? -1 : 1)
                if isHolding, !hasLocked, offCentre > size * lockDistance {
                    hasLocked = true
                    thump()
                    onHandsFree(true)
                }
            }
            .onEnded { _ in
                release()
                guard isPress else {
                    return
                }
                isPress = false
                switch mode {
                case .handsFree: onHandsFree(false)
                case .noMicrophone: onAllow()
                case .idle, .answer, .held, .waiting: break
                }
            }
    }

    /// The finger is off the button, however that came about.
    private func release() {
        isTouched = false
        hasLocked = false
        if isHolding {
            isHolding = false
            onHold(false)
        }
    }

    private func thump() {
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
    }
}

/// Two rings that go out from the button while the microphone is on.
private struct Rings: View {
    let size: CGFloat

    var body: some View {
        Loop(seconds: 1.4, still: 0.3) { turn in
            Canvas { context, canvas in
                let rings: [(reach: CGFloat, strength: Double, delay: Double)] = [(12, 0.9, 0), (26, 0.5, 0.68)]
                for ring in rings {
                    let phase: Double = (turn + ring.delay).truncatingRemainder(dividingBy: 1)
                    let growth = CGFloat(0.86 + 0.2 * phase)
                    let radius: CGFloat = (size / 2 + ring.reach) * growth
                    let around = CGRect(
                        x: canvas.width / 2 - radius, y: canvas.height / 2 - radius, width: 2 * radius,
                        height: 2 * radius
                    )
                    let strength: Double = ring.strength * (1 - phase)
                    context.stroke(Path(ellipseIn: around), with: .color(Color.white.opacity(strength)), lineWidth: 4)
                }
            }
        }
        // The rings go beyond the button.
        .frame(width: size + 80, height: size + 80)
        .accessibilityHidden(true)
    }
}

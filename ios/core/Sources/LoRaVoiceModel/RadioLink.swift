import Foundation
import LoRaVoiceProtocol

/// A radio that Bluetooth found nearby.
public struct FoundRadio: Equatable, Identifiable, Sendable {
    /// How this phone names the radio. Another phone has another id for the same radio.
    public let id: UUID
    /// The name that the radio advertises, which anybody can choose, or nil if it has none.
    public let name: String?
    /// How strong its signal is, in dBm: nearer to 0 is stronger.
    public let signal: Int

    /// What Bluetooth gives as the signal of a radio when it cannot tell.
    public static let unknownSignal = 127

    public init(id: UUID, name: String?, signal: Int) {
        self.id = id
        self.name = name
        self.signal = signal
    }

    /// How well the radio is received, from 1 to 4, or 0 if the phone could not tell.
    public var strength: Int {
        if signal >= 0 {
            return 0
        } else if signal >= -65 {
            return 4
        } else if signal >= -75 {
            return 3
        }
        return signal >= -85 ? 2 : 1
    }
}

public enum BluetoothState: Equatable, Sendable {
    /// The phone has not said yet.
    case unknown
    case on
    case off
    /// The user did not allow the app to use Bluetooth.
    case notAllowed
    /// This device has none.
    case missing
}

/// What the Bluetooth side reports.
public enum LinkEvent: Equatable, Sendable {
    case bluetooth(BluetoothState)

    /// A radio was found, or found again with another signal.
    case found(FoundRadio)

    /// The radio takes what is written, and what it sends arrives.
    case up

    /// The connection was lost. The link sets it up again by itself, and reports ``up`` when it has.
    case down

    /// The radio cannot be reached before the user does something: it is unknown to this phone, or the pairing
    /// was refused.
    case failed

    /// One message, as the radio handed it over.
    case received([UInt8])
}

/// The Bluetooth side of the app, as ``AppModel`` uses it. Everything happens on the main thread.
public protocol RadioLink: AnyObject {
    /// Takes what the link reports. Set once, before anything else is asked of the link.
    var report: ((LinkEvent) -> Void)? { get set }

    /// Looks for radios until ``stopScan()``, and reports each with ``LinkEvent/found(_:)``.
    func startScan()

    func stopScan()

    /// Connects to a radio and keeps the connection up for as long as it can, until ``close()``.
    func connect(to radio: UUID)

    /// Drops the connection and sets it up again.
    func restart()

    /// Drops the connection and leaves it at that.
    func close()

    /// Writes one message to the radio. Messages arrive in the order in which they were written.
    func write(_ bytes: [UInt8])
}

/// The radio that the user chose.
public struct SavedRadio: Equatable, Sendable {
    public let id: UUID
    public let name: String?

    public init(id: UUID, name: String?) {
        self.id = id
        self.name = name
    }
}

/// What the app remembers from one start to the next.
public protocol SettingsStore: AnyObject {
    var radio: SavedRadio? { get set }

    /// The channel of the radio to send and receive on. 0 until the user chooses another.
    var channel: Int { get set }

    /// The user has been through the setup.
    var isOnboarded: Bool { get set }

    /// The ISO 639 code of the language that the user speaks, or nil before one was chosen.
    var language: String? { get set }

    /// Whom the user gives their voice to. Nobody, until they say otherwise.
    var sharing: SharingMode { get set }

    /// The nodes that the user chose to give their voice to.
    var chosenNodes: Set<NodeId> { get set }
}

/// Settings in the place that the phone gives every app for them.
public final class StoredSettings: SettingsStore {
    private let defaults: UserDefaults

    public init(_ defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    public var radio: SavedRadio? {
        get {
            guard let id = defaults.string(forKey: "radio.id").flatMap(UUID.init(uuidString:)) else {
                return nil
            }
            return SavedRadio(id: id, name: defaults.string(forKey: "radio.name"))
        }
        set {
            if let newValue {
                defaults.set(newValue.id.uuidString, forKey: "radio.id")
                defaults.set(newValue.name, forKey: "radio.name")
            } else {
                defaults.removeObject(forKey: "radio.id")
                defaults.removeObject(forKey: "radio.name")
            }
        }
    }

    public var channel: Int {
        get { defaults.integer(forKey: "channel") }
        set { defaults.set(newValue, forKey: "channel") }
    }

    public var isOnboarded: Bool {
        get { defaults.bool(forKey: "onboarded") }
        set { defaults.set(newValue, forKey: "onboarded") }
    }

    public var language: String? {
        get { defaults.string(forKey: "language") }
        set { defaults.set(newValue, forKey: "language") }
    }

    public var sharing: SharingMode {
        // Whatever cannot be read must never turn into sharing.
        get { defaults.string(forKey: "sharing").flatMap(SharingMode.init(rawValue:)) ?? .nobody }
        set { defaults.set(newValue.rawValue, forKey: "sharing") }
    }

    public var chosenNodes: Set<NodeId> {
        get { Set((defaults.stringArray(forKey: "sharing.chosen") ?? []).compactMap(NodeId.parse)) }
        set { defaults.set(newValue.map(\.description).sorted(), forKey: "sharing.chosen") }
    }
}

/// Calls back at a time, for a state machine that wants to be woken.
public protocol Waker: AnyObject {
    /// Milliseconds on a clock that does not go backwards.
    var now: Int64 { get }

    /// Calls `fire` once when the time has come, on the main thread. Every call replaces the one before, and nil
    /// only cancels it.
    func wake(at time: Int64?, _ fire: @escaping () -> Void)
}

private struct MainThreadCall: @unchecked Sendable {
    let fire: () -> Void
}

/// A ``Waker`` on the main queue of the app.
public final class MainQueueWaker: Waker {
    private var pending: DispatchWorkItem?

    public init() {}

    public var now: Int64 {
        Int64(DispatchTime.now().uptimeNanoseconds / 1_000_000)
    }

    public func wake(at time: Int64?, _ fire: @escaping () -> Void) {
        pending?.cancel()
        pending = nil
        guard let time else {
            return
        }
        // The call is made on the main thread, where it came from. Dispatch cannot know that, and on some systems
        // it only takes what may be passed between threads.
        let call = MainThreadCall(fire: fire)
        let item = DispatchWorkItem { call.fire() }
        pending = item
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(Int(max(0, time - now))), execute: item)
    }
}

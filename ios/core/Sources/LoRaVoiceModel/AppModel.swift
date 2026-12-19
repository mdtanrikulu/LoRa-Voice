import Foundation
import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio

/// What the screens of the app show and what the user can do, with nothing of the screens themselves: it joins
/// the ``Station`` to Bluetooth, to the clock and to the settings.
///
/// Everything happens on the main thread. ``onChange`` is called after anything changed that a screen may show.
///
/// This first version neither listens nor speaks: messages are typed and read.
public final class AppModel {
    private let link: RadioLink
    private let settings: SettingsStore
    private let waker: Waker
    private let station: Station
    /// Whether the app has asked the link to connect to the chosen radio.
    private var isConnecting = false

    public var onChange: (() -> Void)?

    public private(set) var bluetooth = BluetoothState.unknown
    public private(set) var isLooking = false
    /// The radios that were found since the app began to look, the strongest first.
    public private(set) var found: [FoundRadio] = []
    /// The radio that the user chose, or nil before they have.
    public private(set) var chosen: SavedRadio?

    public init(link: RadioLink, settings: SettingsStore, waker: Waker, neutralVoice: VoiceProfile) {
        self.link = link
        self.settings = settings
        self.waker = waker
        station = Station(neutralVoice: neutralVoice, canListen: false, prepare: nil)
        chosen = settings.radio
        link.report = { [weak self] in self?.reported($0) }
    }

    // MARK: - What there is to show

    public var radio: RadioState {
        station.radio
    }

    public var nodes: [NodeId: RadioNode] {
        station.nodes
    }

    public var messages: [ChatMessage] {
        station.messages
    }

    /// The node that the user talks to alone, or nil if they talk to everyone.
    public var target: NodeId? {
        station.target
    }

    /// The channel in use, if the radio has told about it.
    public var channel: RadioChannel? {
        guard case .connected(_, let channels, _) = radio else {
            return nil
        }
        return channels.first { $0.index == station.channel }
    }

    public var isLicensed: Bool {
        if case .connected(_, _, true) = radio {
            return true
        }
        return false
    }

    /// The nodes that the user can talk to alone, the ones heard last first.
    public var people: [RadioNode] {
        People.list(nodes, target: target)
    }

    /// What becomes of words for the node that the user talks to, or nil if they talk to everyone.
    public var privacy: Privacy? {
        target.map { People.privacy(of: $0, nodes: nodes, isLicensed: isLicensed) }
    }

    /// One line on the state of the connection, or nil when all is well.
    public var status: String? {
        Texts.status(radio, bluetooth: bluetooth)
    }

    /// False while a message would go nowhere.
    public var canSend: Bool {
        radio.localNode != nil && privacy != .noKey
    }

    // MARK: - What the user does

    /// Begins to look for radios. The list starts empty.
    public func lookForRadios() {
        found = []
        isLooking = true
        if bluetooth == .on {
            link.startScan()
        }
        onChange?()
    }

    public func stopLooking() {
        guard isLooking else {
            return
        }
        isLooking = false
        link.stopScan()
        onChange?()
    }

    /// The user chose a radio. The app uses it from now on, also after it was closed.
    public func choose(_ radio: FoundRadio) {
        stopLooking()
        if isConnecting {
            link.close()
            isConnecting = false
        }
        chosen = SavedRadio(id: radio.id, name: radio.name)
        settings.radio = chosen
        connect()
    }

    /// Lets go of the radio, so that another one can be chosen.
    public func forgetRadio() {
        chosen = nil
        settings.radio = nil
        isConnecting = false
        // The station asks for the connection to be closed, if there is one.
        tell(.disconnect)
    }

    /// Tries again after the radio could not be reached.
    public func tryAgain() {
        isConnecting = false
        connect()
    }

    public func send(_ text: String) {
        tell(.send(text))
    }

    /// Talks to one node alone from now on, or to everyone again with nil.
    public func talk(to node: NodeId?) {
        tell(.talkTo(node))
    }

    // MARK: - What happens

    private func connect() {
        guard let chosen, bluetooth == .on, !isConnecting else {
            onChange?()
            return
        }
        isConnecting = true
        tell(.connect)
        link.connect(to: chosen.id)
    }

    private func reported(_ event: LinkEvent) {
        switch event {
        case .bluetooth(let state):
            let wasOn = bluetooth == .on
            bluetooth = state
            if state == .on {
                if isLooking {
                    link.startScan()
                }
                connect()
            } else if wasOn, isConnecting {
                // Nothing reaches the radio any more, and nothing will before Bluetooth is back.
                isConnecting = false
                link.close()
                tell(.linkFailed)
            }
            onChange?()
        case .found(let radio):
            found.removeAll { $0.id == radio.id }
            found.append(radio)
            found.sort { ($0.signal, $1.id.uuidString) > ($1.signal, $0.id.uuidString) }
            onChange?()
        case .up:
            tell(.linkUp)
        case .down:
            tell(.linkDown)
        case .failed:
            isConnecting = false
            tell(.linkFailed)
        case .received(let bytes):
            tell(.fromRadio(bytes))
        }
    }

    private func tell(_ event: Station.Event) {
        for effect in station.handle(event, nowMillis: waker.now) {
            switch effect {
            case .toRadio(let bytes):
                link.write(bytes)
            case .restartLink:
                link.restart()
            case .closeLink:
                isConnecting = false
                link.close()
            case .listen, .wantMicrophone, .speak, .stopSpeaking:
                // This version has neither an ear nor a mouth, and the station knows it.
                break
            }
        }
        waker.wake(at: station.wakeAt) { [weak self] in self?.tell(.wake) }
        onChange?()
    }
}

import Foundation
import LoRaVoiceNode
import LoRaVoiceProtocol
import LoRaVoiceRadio

/// What came of trying a radio out.
public enum RadioTrial: Equatable, Sendable {
    case idle

    case connecting(FoundRadio)

    /// The radio answered and is the radio of the app from now on.
    case works(FoundRadio)

    case fails(FoundRadio, RadioProblem)
}

/// What the screens of the app show and what the user can do, with nothing of the screens themselves: it joins
/// the ``Station`` to Bluetooth, to the clock and to the settings.
///
/// Everything happens on the main thread. ``onChange`` is called after anything changed that a screen may show.
///
/// This version neither listens nor speaks: messages are typed and read.
public final class AppModel {
    private let link: RadioLink
    private let settings: SettingsStore
    private let waker: Waker
    private let station: Station
    /// The radio that the link was asked to connect to, or nil if it was asked for none.
    private var linked: UUID?
    /// What the radio last told of other nodes, and which radio that was.
    private var remembered: [NodeId: RadioNode] = [:]
    private var rememberedOf: UUID?

    public var onChange: (() -> Void)?

    public private(set) var bluetooth = BluetoothState.unknown
    public private(set) var isLooking = false
    /// The radios that were found since the app began to look, the strongest first.
    public private(set) var found: [FoundRadio] = []
    /// The radio of the app, or nil before one has answered.
    public private(set) var chosen: SavedRadio?
    /// The radio that is being tried out, and what came of it.
    public private(set) var trial = RadioTrial.idle
    /// The user has been through the setup.
    public private(set) var isOnboarded: Bool

    public init(link: RadioLink, settings: SettingsStore, waker: Waker, neutralVoice: VoiceProfile) {
        self.link = link
        self.settings = settings
        self.waker = waker
        station = Station(neutralVoice: neutralVoice, canListen: false, prepare: nil)
        station.channel = min(max(settings.channel, 0), MeshClient.maxChannelIndex)
        chosen = settings.radio
        isOnboarded = settings.isOnboarded
        link.report = { [weak self] in self?.reported($0) }
    }

    // MARK: - What there is to show

    public var radio: RadioState {
        station.radio
    }

    /// The other nodes as the radio knows them. A radio that is not connected knows nobody, and the names of
    /// those who wrote should stay, so these are the ones it knew last.
    public var nodes: [NodeId: RadioNode] {
        station.nodes.isEmpty ? remembered : station.nodes
    }

    public var messages: [ChatMessage] {
        station.messages
    }

    /// The messages with a notice where the voice of a node arrived, oldest first.
    public var feed: [FeedItem] {
        Feed.items(station.messages, voices: station.voices)
    }

    /// The voices of others that the app knows.
    public var voices: [NodeId: KnownVoice] {
        station.voices
    }

    public var sound: SoundState {
        station.sound
    }

    public var talk: TalkState {
        station.talk
    }

    public var canListen: Bool {
        station.canListen
    }

    public var canSpeak: Bool {
        station.canSpeak
    }

    /// What the large button does now.
    public var talkMode: TalkMode {
        TalkMode(radio: station.radio, canListen: station.canListen, talk: station.talk, sound: station.sound)
    }

    /// The node that the user talks to alone, or nil if they talk to everyone.
    public var target: NodeId? {
        station.target
    }

    /// The number of the channel in use.
    public var channelIndex: Int {
        station.channel
    }

    /// The channels of the connected radio. None if there is none.
    public var channels: [RadioChannel] {
        if case .connected(_, let channels, _) = radio {
            return channels
        }
        return []
    }

    /// The channel in use, if the radio has told about it.
    public var channel: RadioChannel? {
        channels.first { $0.index == station.channel }
    }

    /// The channel as it is called in a sentence.
    public var channelName: String {
        Texts.channel(channel, index: station.channel)
    }

    /// How a node is called: by the name it gave itself, or by its number if it gave none.
    public func name(of node: NodeId) -> String {
        Texts.name(of: nodes[node], id: node)
    }

    /// Who hears what the user says next.
    public var audience: String {
        Texts.audience(target: target.map(name(of:)), privacy: privacy, channel: channelName)
    }

    public var isConnected: Bool {
        radio.localNode != nil
    }

    public var isLicensed: Bool {
        if case .connected(_, _, true) = radio {
            return true
        }
        return false
    }

    /// The radio of the app cannot be reached now, which is more than not being connected yet.
    public var isRadioLost: Bool {
        guard chosen != nil else {
            return false
        }
        switch bluetooth {
        case .off, .notAllowed, .missing: return true
        case .unknown, .on: break
        }
        switch radio {
        case .reconnecting, .failed: return true
        case .disconnected, .connecting, .connected: return false
        }
    }

    /// The radio of the app, while the app is connected to it.
    public var radioInUse: SavedRadio? {
        isConnected && linked == chosen?.id ? chosen : nil
    }

    /// The radios to choose from: the one that the app is connected to, which a search does not find because a
    /// radio stops showing itself once it is connected, and after it those that were found.
    public var nearby: [FoundRadio] {
        guard let inUse = radioInUse else {
            return found
        }
        let own = FoundRadio(id: inUse.id, name: inUse.name, signal: FoundRadio.unknownSignal)
        return [own] + found.filter { $0.id != inUse.id }
    }

    /// The nodes that the user can talk to alone, the ones heard last first.
    public var people: [RadioNode] {
        People.list(nodes, target: target)
    }

    /// What becomes of words for the node that the user talks to, or nil if they talk to everyone.
    public var privacy: Privacy? {
        target.map { People.privacy(of: $0, nodes: nodes, isLicensed: isLicensed) }
    }

    // MARK: - What the user does

    /// Begins to look for radios. The list starts empty, unless the ones that were found are to stay until they
    /// are found again.
    public func lookForRadios(keepingFound: Bool = false) {
        if !keepingFound {
            found = []
        }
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

    /// Tries a radio out, and makes it the radio of the app if it answers. ``trial`` says how it goes. The radio
    /// that the app has is let go of meanwhile, since the phone talks to one radio at a time.
    public func tryOut(_ radio: FoundRadio) {
        // Looking while connecting slows the connection down.
        stopLooking()
        guard bluetooth == .on else {
            trial = .fails(radio, .unreachable)
            onChange?()
            return
        }
        trial = .connecting(radio)
        follow()
        followTrial()
        onChange?()
    }

    /// Gives up on a trial, or puts its outcome away. The app goes back to the radio that it has. Without a
    /// trial this does nothing, so a screen can call it whenever it is left.
    public func endTrial() {
        guard trial != .idle else {
            return
        }
        trial = .idle
        if chosen == nil {
            // What became of a radio that is not kept is of no interest any more.
            tell(.disconnect)
        }
        follow()
        onChange?()
    }

    /// Tries the radio of the app again after it could not be reached.
    public func tryAgain() {
        follow()
        onChange?()
    }

    /// The setup is done, and the app starts with the conversation from now on.
    public func finishSetup() {
        isOnboarded = true
        settings.isOnboarded = true
        onChange?()
    }

    /// Sends and receives on this channel of the radio from now on.
    public func useChannel(_ index: Int) {
        guard (0...MeshClient.maxChannelIndex).contains(index) else {
            return
        }
        station.channel = index
        settings.channel = index
        onChange?()
    }

    public func send(_ text: String) {
        tell(.send(text))
    }

    /// Talks to one node alone from now on, or to everyone again with nil.
    public func talk(to node: NodeId?) {
        tell(.talkTo(node))
    }

    /// The user holds the talk button down, or lets it go.
    public func setTalking(_ isHeld: Bool) {
        tell(.talking(isHeld))
    }

    /// Keeps the microphone on without the button, or ends that.
    public func setHandsFree(_ isOn: Bool) {
        tell(.handsFree(isOn))
    }

    /// Speaks a message of somebody else once more.
    public func speakAgain(_ id: Int) {
        tell(.speakAgain(id: id))
    }

    // MARK: - What happens

    /// The radio that the app wants to be connected to now.
    private var wanted: UUID? {
        switch trial {
        case .idle: return chosen?.id
        case .connecting(let radio), .works(let radio): return radio.id
        case .fails: return nil
        }
    }

    /// Makes the connection follow what is wanted. Without Bluetooth nothing is asked for.
    private func follow() {
        let wanted = self.wanted
        if linked != nil, linked != wanted {
            tell(.disconnect)
        }
        guard let wanted, linked == nil, bluetooth == .on else {
            return
        }
        if rememberedOf != wanted {
            remembered = [:]
            rememberedOf = wanted
        }
        linked = wanted
        tell(.connect)
        link.connect(to: wanted)
    }

    /// Notes what came of the trial, if one is under way.
    private func followTrial() {
        guard case .connecting(let radio) = trial else {
            return
        }
        switch station.radio {
        case .connected:
            chosen = SavedRadio(id: radio.id, name: radio.name)
            settings.radio = chosen
            trial = .works(radio)
        case .failed(let problem):
            trial = .fails(radio, problem)
        case .disconnected, .connecting, .reconnecting:
            break
        }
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
                follow()
            } else if wasOn, linked != nil {
                // Nothing reaches the radio any more, and nothing will before Bluetooth is back.
                linked = nil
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
            linked = nil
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
                linked = nil
                link.close()
            case .listen, .wantMicrophone, .speak, .stopSpeaking:
                // This version has neither an ear nor a mouth, and the station knows it.
                break
            }
        }
        if !station.nodes.isEmpty {
            remembered = station.nodes
        }
        waker.wake(at: station.wakeAt) { [weak self] in self?.tell(.wake) }
        followTrial()
        onChange?()
    }
}

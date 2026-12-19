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
/// the ``Station`` to Bluetooth, to the clock, to the settings, to the microphone and to the models.
///
/// Everything happens on the main thread. ``onChange`` is called after anything changed that a screen may show.
///
/// This version listens and does not speak: what the user says is sent as text, and messages are read.
public final class AppModel {
    private let link: RadioLink
    private let settings: SettingsStore
    private let waker: Waker
    private let ear: Ear
    private let shelf: ModelShelf
    private let station: Station
    /// The radio that the link was asked to connect to, or nil if it was asked for none.
    private var linked: UUID?
    /// What the radio last told of other nodes, and which radio that was.
    private var remembered: [NodeId: RadioNode] = [:]
    private var rememberedOf: UUID?
    /// The station asked to listen, and has not been told that listening ended.
    private var isListeningAsked = false
    private var isMicrophoneWanted = false
    /// The ear was asked to listen, and has neither failed nor been stopped since.
    private var isEarOn = false
    /// The names of the models that are on this phone.
    private var installed: Set<String> = []
    /// What is to be told to the station, in order.
    private var waiting: [Station.Event] = []
    private var isTelling = false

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
    /// The speech recognition models that the app works with, one for every language.
    public let hearingModels: [HearingModel]
    /// The ISO 639 code of the language that the user speaks.
    public private(set) var language: String
    public private(set) var microphone: MicrophoneAccess
    /// How getting the models goes.
    public private(set) var download = DownloadState.idle

    /// - Parameters:
    ///   - hearing: the speech recognition models that the app works with.
    ///   - phoneLanguages: what the phone is set to, the preferred language first. Until the user says otherwise,
    ///     they are taken to speak the first of them that there is a model for.
    public init(
        link: RadioLink, settings: SettingsStore, waker: Waker, ear: Ear, shelf: ModelShelf,
        neutralVoice: VoiceProfile, hearing: [HearingModel], phoneLanguages: [String] = []
    ) {
        self.link = link
        self.settings = settings
        self.waker = waker
        self.ear = ear
        self.shelf = shelf
        // The station may always listen. Whether the user allows it is seen to here, where it can change.
        station = Station(neutralVoice: neutralVoice, canListen: true, prepare: nil)
        station.channel = min(max(settings.channel, 0), MeshClient.maxChannelIndex)
        chosen = settings.radio
        isOnboarded = settings.isOnboarded
        hearingModels = hearing
        let saved = settings.language.flatMap { code in hearing.contains { $0.language == code } ? code : nil }
        language = saved ?? HearingModel.language(for: phoneLanguages, among: hearing)
        microphone = ear.access
        link.report = { [weak self] in self?.reported($0) }
        ear.report = { [weak self] in self?.reported($0) }
        shelf.report = { [weak self] in self?.reported($0) }
        lookAtShelf()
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
        var sound = station.sound
        // The station learns that the model is missing when it asks to listen, and that it is there only when
        // the microphone goes on. The screen should not ask for a model that has arrived meanwhile.
        if sound.problem == .hearingModelMissing, hasModels {
            sound.problem = nil
        }
        return sound
    }

    public var talk: TalkState {
        station.talk
    }

    /// The user can speak instead of typing: the app may use the microphone.
    public var canListen: Bool {
        microphone == .allowed
    }

    public var canSpeak: Bool {
        station.canSpeak
    }

    /// What the large button does now.
    public var talkMode: TalkMode {
        TalkMode(radio: station.radio, canListen: canListen, talk: station.talk, sound: station.sound)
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

    /// The speech recognition of every language, and whether it is on this phone.
    public var models: [ModelStatus] {
        hearingModels.map { ModelStatus(model: $0, isInstalled: installed.contains($0.name)) }
    }

    /// The speech recognition for the language that the user speaks.
    public var hearing: ModelStatus? {
        HearingModel.model(for: language, among: hearingModels).map {
            ModelStatus(model: $0, isInstalled: installed.contains($0.name))
        }
    }

    /// What the app needs with the language that is chosen, and does not have.
    public var missingModels: [HearingModel] {
        hearing.map { $0.isInstalled ? [] : [$0.model] } ?? []
    }

    /// Everything that the app needs to hear the user is on this phone.
    public var hasModels: Bool {
        hearing?.isInstalled == true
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

    /// The user speaks this language from now on. Each language has its own speech recognition.
    public func setLanguage(_ code: String) {
        guard code != language, hearingModels.contains(where: { $0.language == code }) else {
            return
        }
        language = code
        settings.language = code
        if isEarOn {
            // The ear listens with the model of the other language.
            stopEar()
            listen()
        }
        onChange?()
    }

    /// Downloads the models that are missing for the language that is chosen.
    public func downloadModels() {
        let missing = missingModels
        guard !missing.isEmpty, !download.isActive else {
            return
        }
        // The shelf says how far it is in a moment. Until then a second press finds the download under way.
        download = .active(percent: 0, total: missing.reduce(0) { $0 + $1.size })
        shelf.download(missing)
        onChange?()
    }

    public func cancelDownload() {
        if download.isActive {
            shelf.cancelDownload()
        }
    }

    /// Deletes a model, to make room or to get it anew. Not while models are being downloaded.
    public func deleteModel(_ model: HearingModel) {
        guard !download.isActive else {
            return
        }
        shelf.delete(model)
        lookAtShelf()
        if isEarOn, !hasModels {
            // The ear listens with what is no longer there.
            stopEar()
            listen()
        }
        onChange?()
    }

    /// The app is on the screen, or no longer. While it is not, the microphone is off: the phone takes it away
    /// from an app that nobody looks at, and what was said so far is better sent than lost.
    public func setOnScreen(_ isOnScreen: Bool) {
        tell(.paused(!isOnScreen))
    }

    /// Asks the user for the microphone. The phone asks once: after a no, it is changed in the settings of the
    /// phone, and this does nothing.
    public func allowMicrophone() {
        if microphone == .notAsked {
            ear.askForAccess()
        }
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

    private func reported(_ event: EarEvent) {
        switch event {
        case .access(let access):
            microphone = access
            listen()
            onChange?()
        case .microphone(let isOn):
            if isEarOn {
                tell(.microphone(isOn: isOn))
            }
        case .heard(let speech):
            if isEarOn {
                tell(.heard(speech))
            }
        case .failed:
            guard isEarOn else {
                return
            }
            isEarOn = false
            isListeningAsked = false
            tell(.listeningEnded(.failed))
        }
    }

    private func reported(_ state: DownloadState) {
        download = state
        if !state.isActive {
            lookAtShelf()
        }
        onChange?()
    }

    private func lookAtShelf() {
        installed = Set(hearingModels.filter { shelf.isInstalled($0) }.map(\.name))
    }

    /// Has the ear do what the station asked for, if the user allows it and the model is there.
    private func listen() {
        guard isListeningAsked, !isEarOn, microphone == .allowed else {
            return
        }
        guard let hearing, hearing.isInstalled else {
            isListeningAsked = false
            tell(.listeningEnded(.modelMissing))
            return
        }
        isEarOn = true
        ear.listen(with: hearing.model, in: shelf.directory(of: hearing.model), microphoneWanted: isMicrophoneWanted)
    }

    /// Takes the ear off what it listens with, and tells the station what the ear would have told it.
    private func stopEar() {
        ear.stop()
        isEarOn = false
        if let heard = station.sound.heard {
            // What was said so far is completed, as it is when the microphone goes off.
            tell(.heard(.final(heard)))
        }
        if station.sound.isListening {
            tell(.microphone(isOn: false))
        }
    }

    private func tell(_ event: Station.Event) {
        waiting.append(event)
        guard !isTelling else {
            // The station is being told something else. What that leads to is done first.
            return
        }
        isTelling = true
        while !waiting.isEmpty {
            for effect in station.handle(waiting.removeFirst(), nowMillis: waker.now) {
                perform(effect)
            }
        }
        isTelling = false
        if !station.nodes.isEmpty {
            remembered = station.nodes
        }
        waker.wake(at: station.wakeAt) { [weak self] in self?.tell(.wake) }
        followTrial()
        onChange?()
    }

    private func perform(_ effect: Station.Effect) {
        switch effect {
        case .toRadio(let bytes):
            link.write(bytes)
        case .restartLink:
            link.restart()
        case .closeLink:
            linked = nil
            link.close()
        case .listen(let isWanted):
            isListeningAsked = true
            isMicrophoneWanted = isWanted
            if isEarOn {
                ear.wantMicrophone(isWanted)
            } else {
                listen()
            }
        case .wantMicrophone(let isWanted):
            isMicrophoneWanted = isWanted
            if isEarOn {
                ear.wantMicrophone(isWanted)
            }
        case .speak, .stopSpeaking:
            // This version has no mouth, and the station knows it.
            break
        }
    }
}

import Foundation
import LoRaVoiceModel
import LoRaVoiceNode
import LoRaVoiceProtocol
@testable import LoRaVoiceRadio
import XCTest

let annId = NodeId(0x0A0A_0A0A)
let bobId = NodeId(0x1111_1111)
let carolId = NodeId(0x2222_2222)

func testVoice(_ seed: Int) -> VoiceProfile {
    let embedding = (0..<192).map { Float(sin(Double($0) * 0.1 + Double(seed))) }
    return VoiceProfile.encode(modelId: VoiceModels.zonos3Mini, embedding: embedding)!
}

/// Bluetooth as a test plays it: it notes what the app asks for, and reports what the test says.
final class FakeLink: RadioLink {
    enum Asked: Equatable {
        case startScan
        case stopScan
        case connect(UUID)
        case restart
        case close
    }

    var report: ((LinkEvent) -> Void)?
    private(set) var asked: [Asked] = []
    /// What was written to the radio, in order.
    private(set) var written: [MeshWire.ToRadio] = []

    func startScan() {
        asked.append(.startScan)
    }

    func stopScan() {
        asked.append(.stopScan)
    }

    func connect(to radio: UUID) {
        asked.append(.connect(radio))
    }

    func restart() {
        asked.append(.restart)
    }

    func close() {
        asked.append(.close)
    }

    func write(_ bytes: [UInt8]) {
        guard let message = MeshWire.ToRadio.parse(bytes) else {
            return XCTFail("the app wrote what is no message")
        }
        written.append(message)
    }

    func clear() {
        asked = []
        written = []
    }

    /// The packets that the app wrote since the last ``clear()``.
    var packets: [MeshWire.MeshPacket] {
        written.compactMap { message in
            if case .packet(let packet) = message {
                return packet
            }
            return nil
        }
    }
}

final class FakeSettings: SettingsStore {
    var radio: SavedRadio?
    var channel = 0
    var isOnboarded = false
    var language: String?
}

/// The microphone and the speech recognition as a test plays them.
final class FakeEar: Ear {
    enum Asked: Equatable {
        case access
        case listen(String, URL, microphoneWanted: Bool)
        case wantMicrophone(Bool)
        case stop
    }

    var report: ((EarEvent) -> Void)?
    var access: MicrophoneAccess
    private(set) var asked: [Asked] = []

    init(access: MicrophoneAccess) {
        self.access = access
    }

    func askForAccess() {
        asked.append(.access)
    }

    func listen(with model: HearingModel, in directory: URL, microphoneWanted: Bool) {
        asked.append(.listen(model.name, directory, microphoneWanted: microphoneWanted))
    }

    func wantMicrophone(_ isWanted: Bool) {
        asked.append(.wantMicrophone(isWanted))
    }

    func stop() {
        asked.append(.stop)
    }

    func clear() {
        asked = []
    }

    /// The user answers the question of the phone.
    func answer(_ access: MicrophoneAccess) {
        self.access = access
        report?(.access(access))
    }
}

/// The model files as a test plays them.
final class FakeShelf: ModelShelf {
    enum Asked: Equatable {
        case download([String])
        case cancel
        case delete(String)
    }

    var report: ((DownloadState) -> Void)?
    /// The names of the models that are there.
    var installed: Set<String>
    private(set) var asked: [Asked] = []

    init(installed: Set<String>) {
        self.installed = installed
    }

    func isInstalled(_ model: HearingModel) -> Bool {
        installed.contains(model.name)
    }

    func directory(of model: HearingModel) -> URL {
        URL(fileURLWithPath: "/models/\(model.name)", isDirectory: true)
    }

    func download(_ models: [HearingModel]) {
        asked.append(.download(models.map(\.name)))
    }

    func cancelDownload() {
        asked.append(.cancel)
        report?(.idle)
    }

    func delete(_ model: HearingModel) {
        asked.append(.delete(model.name))
        installed.remove(model.name)
    }

    func clear() {
        asked = []
    }
}

/// A speech recognition model with one small file.
func testHearing(_ language: String, size: Int64 = 1_000) -> HearingModel {
    let file = ModelFile(
        name: "model.ort", url: URL(string: "https://models.example/\(language)/model.ort")!, size: size,
        sha256: String(repeating: "0", count: 64)
    )
    return HearingModel(language: language, name: "hearing-\(language)", sizeClass: .small, files: [file])
}

/// Time that passes only when a test says so.
final class FakeWaker: Waker {
    private(set) var now: Int64 = 5_000
    private var pending: (time: Int64, fire: () -> Void)?

    func wake(at time: Int64?, _ fire: @escaping () -> Void) {
        pending = time.map { ($0, fire) }
    }

    func advance(by delay: Int64) {
        let end = now + delay
        while let next = pending, next.time <= end {
            now = max(now, next.time)
            pending = nil
            next.fire()
        }
        now = end
    }
}

/// An app model with everything around it, and a radio that the test plays.
final class Desk {
    static let radioId = UUID(uuidString: "11111111-2222-3333-4444-555555555555")!

    static let hearing = [testHearing("en"), testHearing("de", size: 3_000), testHearing("ja", size: 500)]

    let link = FakeLink()
    let settings: FakeSettings
    let waker = FakeWaker()
    let ear: FakeEar
    let shelf: FakeShelf
    private(set) lazy var model = AppModel(
        link: link, settings: settings, waker: waker, ear: ear, shelf: shelf, neutralVoice: testVoice(0),
        hearing: Desk.hearing, phoneLanguages: phoneLanguages
    )
    private let phoneLanguages: [String]
    private(set) var changes = 0

    /// - Parameters:
    ///   - settings: what an app before this one left behind, if there was one.
    ///   - microphone: whether the user allows the microphone.
    ///   - installed: the languages whose speech recognition is on the phone.
    init(
        saved: SavedRadio? = nil, bluetooth: BluetoothState? = .on, settings: FakeSettings = FakeSettings(),
        microphone: MicrophoneAccess = .allowed, installed: [String] = ["en"], phoneLanguages: [String] = []
    ) {
        self.settings = settings
        self.phoneLanguages = phoneLanguages
        ear = FakeEar(access: microphone)
        shelf = FakeShelf(installed: Set(installed.map { "hearing-\($0)" }))
        if let saved {
            settings.radio = saved
        }
        model.onChange = { [unowned self] in changes += 1 }
        if let bluetooth {
            link.report?(.bluetooth(bluetooth))
        }
    }

    func feed(_ message: MeshWire.FromRadio) {
        link.report?(.received(message.bytes))
    }

    static let radio = FoundRadio(id: radioId, name: "Ann's radio", signal: -50)

    /// The user tries the radio out, unless the app has one already, the radio answers as it should, and the
    /// user goes on. Bob is the other node that it knows.
    func connect(firmware: String = "2.7.11.ee68575", isLicensed: Bool = false, bobHasKey: Bool = true) {
        if model.chosen == nil {
            model.lookForRadios()
            link.report?(.found(Desk.radio))
            model.tryOut(model.found[0])
        }
        link.report?(.up)
        answer(firmware: firmware, isLicensed: isLicensed, bobHasKey: bobHasKey)
        model.endTrial()
    }

    func answer(firmware: String = "2.7.11.ee68575", isLicensed: Bool = false, bobHasKey: Bool = true) {
        feed(.myInfo(nodeNumber: annId.raw))
        feed(.nodeInfo(MeshWire.NodeInfo(number: annId.raw, user: MeshWire.User(longName: "Ann", isLicensed: isLicensed))))
        feed(.metadata(firmwareVersion: firmware))
        feed(.channel(MeshWire.Channel(index: 0, role: .primary)))
        feed(.channel(MeshWire.Channel(index: 1, name: "friends", role: .secondary)))
        feed(.configComplete(69420))
        waker.advance(by: 2 * MeshClient.settleTime)
        let key = bobHasKey ? [UInt8](repeating: 7, count: 32) : []
        let bob = MeshWire.User(longName: "Bob", publicKey: key)
        feed(.nodeInfo(MeshWire.NodeInfo(number: bobId.raw, user: bob, lastHeard: 1_800_000_000, hopsAway: 1)))
        feed(.configComplete(69421))
    }

    func text(_ text: String, from: NodeId, id: UInt32 = 77) -> MeshWire.FromRadio {
        var packet = MeshWire.MeshPacket()
        packet.from = from.raw
        packet.to = MeshWire.broadcast
        packet.id = id
        packet.decoded = MeshWire.Data(port: MeshWire.Port.textMessage, payload: Array(text.utf8))
        return .packet(packet)
    }

    func routing(_ error: UInt32, from: NodeId, for id: UInt32) -> MeshWire.FromRadio {
        var packet = MeshWire.MeshPacket()
        packet.from = from.raw
        packet.to = annId.raw
        packet.id = 99
        packet.decoded = MeshWire.Data(
            port: MeshWire.Port.routing,
            payload: MeshWire.Routing.error(error).bytes,
            requestId: id
        )
        return .packet(packet)
    }
}

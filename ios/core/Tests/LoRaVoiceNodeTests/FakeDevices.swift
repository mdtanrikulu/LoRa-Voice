import LoRaVoiceNode
import LoRaVoiceProtocol
@testable import LoRaVoiceRadio
import XCTest

/// The air between simulated radios. They hear each other unless `isLost` says otherwise.
final class FakeAir {
    struct Sent {
        let at: Int64
        let packet: MeshWire.MeshPacket
    }

    let world: World
    let airtime: Int64 = 1_000
    /// How long a radio goes on trying before it gives up on a packet that nobody confirms.
    let patience: Int64 = 8_000
    var devices: [FakeDevice] = []
    /// Keeps everyone alive for as long as the air, also those that a test does not look at again.
    var posts: [Post] = []
    /// Every packet that was on the air, with the time at which it began.
    private(set) var sent: [Sent] = []
    var isLost: (_ from: UInt32, _ to: UInt32) -> Bool = { _, _ in false }
    private var lastId: UInt32 = 0xA000_0000

    init(world: World) {
        self.world = world
    }

    /// The texts that were on the air, in order.
    var texts: [Sent] {
        sent.filter { $0.packet.decoded?.port == MeshWire.Port.textMessage }
    }

    func transmit(_ packet: MeshWire.MeshPacket, from sender: FakeDevice) {
        sent.append(Sent(at: world.now, packet: packet))
        world.after(airtime) { [self] in arrive(packet, from: sender) }
    }

    private func arrive(_ packet: MeshWire.MeshPacket, from sender: FakeDevice) {
        let hearers = devices.filter { $0 !== sender && !isLost(sender.number, $0.number) }
        var heard = packet
        heard.rxTime = 1_800_000_000 + UInt32(world.now / 1_000)
        heard.hopStart = packet.hopLimit

        guard packet.to != MeshWire.broadcast else {
            hearers.forEach { $0.send(.packet(heard)) }
            // A radio that hears another one pass its packet on takes that as a confirmation.
            if hearers.isEmpty {
                world.after(patience) { [self] in answer(packet, to: sender, from: sender, error: 5) }
            } else {
                answer(packet, to: sender, from: sender, error: 0)
            }
            return
        }

        let receiver = hearers.first { $0.number == packet.to }
        if hearers.contains(where: { $0 !== receiver }) {
            answer(packet, to: sender, from: sender, error: 0)
        } else if receiver == nil {
            world.after(patience) { [self] in answer(packet, to: sender, from: sender, error: 5) }
        }
        guard let receiver else {
            return
        }
        // A radio encrypts for one node alone if it has the key of that node, and that node needs the key of the
        // sender to read it.
        let isForOneAlone = sender.knowsKey(of: receiver)
        if isForOneAlone, !receiver.knowsKey(of: sender) {
            heard.decoded = nil
            receiver.send(.packet(heard))
            world.after(airtime) { [self] in answer(packet, to: sender, from: receiver, error: 35) }
            return
        }
        heard.pkiEncrypted = isForOneAlone
        if isForOneAlone {
            heard.channel = 0
        }
        receiver.send(.packet(heard))
        world.after(airtime) { [self] in answer(packet, to: sender, from: receiver, error: 0) }
    }

    /// News of a packet for the phone of the radio that sent it.
    private func answer(_ packet: MeshWire.MeshPacket, to sender: FakeDevice, from: FakeDevice, error: UInt32) {
        guard packet.wantAck, from === sender || !isLost(from.number, sender.number) else {
            return
        }
        lastId += 1
        var news = MeshWire.MeshPacket()
        news.from = from.number
        news.to = sender.number
        news.id = lastId
        news.decoded = MeshWire.Data(
            port: MeshWire.Port.routing,
            payload: MeshWire.Routing.error(error).bytes,
            requestId: packet.id
        )
        sender.send(.packet(news))
    }
}

/// A radio as a phone sees it: it tells about itself when asked, and takes packets for the air.
final class FakeDevice {
    let number: UInt32
    let name: String
    private let air: FakeAir
    var firmware = "2.7.11.ee68575"
    /// The key of this radio, or nil for one with firmware that has none.
    var key: [UInt8]?
    /// Nodes whose key this radio has not learned.
    var withoutKeyOf: Set<UInt32> = []
    /// Takes what the radio sends to the phone, or nil while no phone is connected.
    var toPhone: (([UInt8]) -> Void)?
    private var waiting: [MeshWire.MeshPacket] = []
    private var lastTextAt: Int64?

    init(number: UInt32, name: String, air: FakeAir) {
        self.number = number
        self.name = name
        self.air = air
        key = (0..<32).map { UInt8(truncatingIfNeeded: number &+ $0) }
        air.devices.append(self)
    }

    func knowsKey(of other: FakeDevice) -> Bool {
        key != nil && other.key != nil && !withoutKeyOf.contains(other.number)
    }

    func fromPhone(_ bytes: [UInt8]) {
        guard let message = MeshWire.ToRadio.parse(bytes) else {
            return XCTFail("the phone wrote what is no message")
        }
        switch message {
        case .wantConfig(let nonce):
            let own = MeshWire.NodeInfo(number: number, user: MeshWire.User(longName: name, publicKey: key ?? []))
            if nonce != 69421 {
                send(.myInfo(nodeNumber: number))
                send(.nodeInfo(own))
                send(.metadata(firmwareVersion: firmware))
                send(.channel(MeshWire.Channel(index: 0, role: .primary)))
                send(.channel(MeshWire.Channel(index: 1, name: "friends", role: .secondary)))
                send(.channel(MeshWire.Channel(index: 2, role: .disabled)))
                send(.config(hopLimit: 3))
            }
            if nonce != 69420 {
                send(.nodeInfo(own))
                for other in air.devices where other !== self {
                    let user = MeshWire.User(longName: other.name, publicKey: knowsKey(of: other) ? other.key! : [])
                    send(.nodeInfo(MeshWire.NodeInfo(number: other.number, user: user, hopsAway: 0)))
                }
            }
            send(.configComplete(nonce))
            if nonce != 69421 {
                // What arrived while no phone was there.
                let packets = waiting
                waiting = []
                packets.forEach { send(.packet($0)) }
            }
        case .heartbeat(let nonce):
            XCTAssertNotEqual(nonce, 1, "this heartbeat makes a radio announce itself on the air")
            send(.queueStatus(MeshWire.QueueStatus(result: 0, packetId: 0)))
        case .packet(var packet):
            XCTAssertEqual(packet.from, 0, "the radio fills in who sends")
            XCTAssertNotEqual(packet.id, 0)
            if packet.decoded?.port == MeshWire.Port.textMessage {
                let now = air.world.now
                if let lastTextAt {
                    XCTAssertGreaterThanOrEqual(now - lastTextAt, 2_000, "firmware refuses texts this close together")
                }
                lastTextAt = now
                XCTAssertLessThanOrEqual(packet.decoded?.payload.count ?? 0, 200)
            }
            packet.from = number
            send(.queueStatus(MeshWire.QueueStatus(result: 0, packetId: packet.id)))
            air.transmit(packet, from: self)
        case .disconnect:
            break
        }
    }

    /// Sends to the phone. A packet waits for the next phone if there is none.
    func send(_ message: MeshWire.FromRadio) {
        if let toPhone {
            toPhone(message.bytes)
        } else if case .packet(let packet) = message {
            waiting.append(packet)
        }
    }
}

/// A station with all that it needs, in virtual time: a radio, an ear and a mouth.
final class Post {
    let id: NodeId
    private(set) var device: FakeDevice
    let ear: FakeEar
    let mouth: FakeMouth
    let station: Station
    private let world: World
    private var wake = 0
    /// Counts the connections, so that what an old one still delivers is dropped.
    private var link = 0
    private(set) var isLinked = false
    /// Everything that the station asked for, in order.
    private(set) var effects: [Station.Effect] = []

    init(
        _ air: FakeAir,
        _ id: NodeId,
        name: String,
        voice: VoiceProfile? = nil,
        sharing: Sharing = .nobody,
        neutral: VoiceProfile = testVoice(0)
    ) {
        world = air.world
        self.id = id
        device = FakeDevice(number: id.raw, name: name, air: air)
        ear = FakeEar(world: world)
        let mouth = FakeMouth(world: world, millisPerMessage: 1_000)
        self.mouth = mouth
        var dice = Dice(UInt64(id.raw))
        station = Station(
            neutralVoice: neutral,
            canListen: true,
            prepare: { try mouth.prepare($0) },
            jitter: { $0.lowerBound + dice.roll($0.upperBound - $0.lowerBound + 1) },
            firstPacketId: id.raw &* 31 | 1
        )
        ear.tell = { [unowned self] in tell(Station.Event($0)) }
        mouth.tell = { [unowned self] in tell(Station.Event($0)) }
        air.posts.append(self)
        tell(.handsFree(true))
        world.after { [self] in tell(.sharedVoice(SharedVoice(profile: voice, sharing: sharing))) }
    }

    /// The user chooses the radio, and Bluetooth reaches it half a second later.
    func connect() {
        tell(.connect)
        world.after(500) { [self] in linkUp() }
    }

    /// The user chooses another radio.
    func choose(_ other: FakeDevice) {
        dropLink()
        device = other
        connect()
    }

    func linkUp() {
        link += 1
        let number = link
        isLinked = true
        device.toPhone = { [unowned self] bytes in
            world.after { [self] in
                if number == link, isLinked {
                    tell(.fromRadio(bytes))
                }
            }
        }
        tell(.linkUp)
    }

    /// Bluetooth loses the radio.
    func loseLink() {
        dropLink()
        tell(.linkDown)
    }

    private func dropLink() {
        isLinked = false
        device.toPhone = nil
    }

    /// Hands an event to the station at once, and does what the station asks for.
    func tell(_ event: Station.Event) {
        for effect in station.handle(event, nowMillis: world.now) {
            effects.append(effect)
            switch effect {
            case .toRadio(let bytes):
                XCTAssertTrue(isLinked, "written to a radio that is not there")
                let number = link
                world.after { [self] in
                    if number == link, isLinked {
                        device.fromPhone(bytes)
                    }
                }
            case .restartLink:
                dropLink()
                world.after(500) { [self] in linkUp() }
            case .closeLink:
                dropLink()
            case .listen(let microphoneWanted):
                ear.listen(microphoneWanted: microphoneWanted)
            case .wantMicrophone(let isWanted):
                ear.wantMicrophone(isWanted)
            case .speak(let utterance, let text, let voice):
                mouth.speak(utterance: utterance, text: text, voice: voice)
            case .stopSpeaking(let utterance):
                mouth.stop(utterance: utterance)
            }
        }
        wake += 1
        guard let time = station.wakeAt else {
            return
        }
        XCTAssertGreaterThan(time, world.now, "a station that wants to be woken now would never rest")
        let number = wake
        world.at(time) { [self] in
            if number == wake {
                tell(.wake)
            }
        }
    }
}

extension Station.Event {
    /// What an ear or a mouth reports to a node, as a station takes it.
    init(_ event: NodeEvent) {
        switch event {
        case .microphone(let isOn): self = .microphone(isOn: isOn)
        case .heard(let speech): self = .heard(speech)
        case .listeningEnded(let end): self = .listeningEnded(end)
        case .spoken(let utterance, let result): self = .spoken(utterance: utterance, result)
        default: preconditionFailure("neither an ear nor a mouth reports \(event)")
        }
    }
}

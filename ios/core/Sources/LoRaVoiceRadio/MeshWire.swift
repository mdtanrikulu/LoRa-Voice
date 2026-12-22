/// The messages between a phone and a Meshtastic radio, reduced to the fields that LoRa-Voice uses.
///
/// Field numbers are those of `meshtastic/mesh.proto`, `channel.proto` and `config.proto` in
/// github.com/meshtastic/protobufs. The tests compare with bytes from Meshtastic's own library.
enum MeshWire {
    static let broadcast: UInt32 = 0xFFFF_FFFF

    enum Port {
        static let textMessage: UInt32 = 1
        static let nodeInfo: UInt32 = 4
        static let routing: UInt32 = 5
        /// The port that LoRa-Voice shares with other applications (section 2 of the specification).
        static let privateApp: UInt32 = 256
    }

    /// What a phone writes to a radio.
    enum ToRadio: Equatable {
        case packet(MeshPacket)
        case wantConfig(UInt32)
        case disconnect
        case heartbeat(nonce: UInt32)

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            switch self {
            case .packet(let packet):
                writer.message(1, packet.bytes)
            case .wantConfig(let id):
                writer.varint(3, UInt64(id))
            case .disconnect:
                writer.varint(4, 1)
            case .heartbeat(let nonce):
                var heartbeat = Proto.Writer()
                heartbeat.number(1, nonce)
                writer.message(7, heartbeat.bytes)
            }
            return writer.bytes
        }

        /// Nil for bytes that are no message, and for one of a kind that is not listed here.
        static func parse(_ bytes: [UInt8]) -> ToRadio? {
            try? read(bytes)
        }

        private static func read(_ bytes: [UInt8]) throws -> ToRadio? {
            var reader = Proto.Reader(bytes)
            var result: ToRadio?
            while let (number, value) = try reader.next() {
                switch (number, value) {
                case (1, .bytes(let packet)): result = .packet(try MeshPacket(packet))
                case (3, .varint): result = value.uint32.map(ToRadio.wantConfig)
                case (4, .varint): result = .disconnect
                case (7, .bytes(let heartbeat)):
                    result = .heartbeat(nonce: try Proto.field(1, of: heartbeat)?.uint32 ?? 0)
                default: break
                }
            }
            return result
        }
    }

    /// What a radio hands to a phone.
    enum FromRadio: Equatable {
        case packet(MeshPacket)
        case myInfo(nodeNumber: UInt32)
        case nodeInfo(NodeInfo)
        /// A part of the configuration, with the number of hops if it is the part about LoRa.
        case config(hopLimit: UInt32?)
        case configComplete(UInt32)
        case rebooted
        case channel(Channel)
        case queueStatus(QueueStatus)
        case metadata(firmwareVersion: String)
        /// Something that LoRa-Voice has no use for.
        case other

        /// Nil for bytes that are no message.
        static func parse(_ bytes: [UInt8]) -> FromRadio? {
            try? read(bytes)
        }

        private static func read(_ bytes: [UInt8]) throws -> FromRadio {
            var reader = Proto.Reader(bytes)
            var result = FromRadio.other
            while let (number, value) = try reader.next() {
                switch (number, value) {
                case (2, .bytes(let packet)): result = .packet(try MeshPacket(packet))
                case (3, .bytes(let info)): result = .myInfo(nodeNumber: try Proto.field(1, of: info)?.uint32 ?? 0)
                case (4, .bytes(let info)): result = .nodeInfo(try NodeInfo(info))
                case (5, .bytes(let config)): result = .config(hopLimit: try hopLimit(config))
                case (7, .varint): result = .configComplete(value.uint32 ?? 0)
                case (8, .varint): result = value.bool == true ? .rebooted : .other
                case (10, .bytes(let channel)): result = .channel(try Channel(channel))
                case (11, .bytes(let status)): result = .queueStatus(try QueueStatus(status))
                case (13, .bytes(let metadata)):
                    result = .metadata(firmwareVersion: try Proto.field(1, of: metadata)?.string ?? "")
                default: break
                }
            }
            return result
        }

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            switch self {
            case .packet(let packet):
                writer.message(2, packet.bytes)
            case .myInfo(let nodeNumber):
                var info = Proto.Writer()
                info.number(1, nodeNumber)
                writer.message(3, info.bytes)
            case .nodeInfo(let info):
                writer.message(4, info.bytes)
            case .config(let hopLimit):
                var config = Proto.Writer()
                if let hopLimit {
                    var lora = Proto.Writer()
                    lora.number(8, hopLimit)
                    config.message(6, lora.bytes)
                }
                writer.message(5, config.bytes)
            case .configComplete(let id):
                writer.varint(7, UInt64(id))
            case .rebooted:
                writer.varint(8, 1)
            case .channel(let channel):
                writer.message(10, channel.bytes)
            case .queueStatus(let status):
                writer.message(11, status.bytes)
            case .metadata(let firmwareVersion):
                var metadata = Proto.Writer()
                metadata.string(1, firmwareVersion)
                writer.message(13, metadata.bytes)
            case .other:
                break
            }
            return writer.bytes
        }

        /// Nil unless this part of the configuration is the one about LoRa.
        private static func hopLimit(_ config: [UInt8]) throws -> UInt32? {
            guard let lora = try Proto.field(6, of: config)?.bytes else {
                return nil
            }
            return try Proto.field(8, of: lora)?.uint32 ?? 0
        }
    }

    struct MeshPacket: Equatable {
        /// 0 in a packet that a phone writes: the radio fills in its own number.
        var from: UInt32 = 0
        var to: UInt32 = 0
        var channel: UInt32 = 0
        /// Nil for a packet that the radio could not decrypt.
        var decoded: Data?
        var id: UInt32 = 0
        /// When the radio received it, in seconds since 1970 by its own clock, or 0 if it does not know the time.
        var rxTime: UInt32 = 0
        var hopLimit: UInt32 = 0
        var wantAck = false
        var hopStart: UInt32 = 0
        /// It was encrypted for this node alone, with its public key.
        var pkiEncrypted = false

        init() {}

        init(_ bytes: [UInt8]) throws {
            var reader = Proto.Reader(bytes)
            while let (number, value) = try reader.next() {
                switch (number, value) {
                case (1, .fixed32(let value)): from = value
                case (2, .fixed32(let value)): to = value
                case (3, .varint): channel = value.uint32 ?? 0
                case (4, .bytes(let data)): decoded = try Data(data)
                case (5, .bytes): decoded = nil
                case (6, .fixed32(let value)): id = value
                case (7, .fixed32(let value)): rxTime = value
                case (9, .varint): hopLimit = value.uint32 ?? 0
                case (10, .varint): wantAck = value.bool ?? false
                case (15, .varint): hopStart = value.uint32 ?? 0
                case (17, .varint): pkiEncrypted = value.bool ?? false
                default: break
                }
            }
        }

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            writer.fixed32(1, from)
            writer.fixed32(2, to)
            writer.number(3, channel)
            if let decoded {
                writer.message(4, decoded.bytes)
            }
            writer.fixed32(6, id)
            writer.fixed32(7, rxTime)
            writer.number(9, hopLimit)
            writer.bool(10, wantAck)
            writer.number(15, hopStart)
            writer.bool(17, pkiEncrypted)
            return writer.bytes
        }
    }

    struct Data: Equatable {
        var port: UInt32 = 0
        var payload: [UInt8] = []
        /// The id of the packet that this one answers, or 0.
        var requestId: UInt32 = 0
        /// Not 0 in a reaction, which is an emoji stuck to an earlier message.
        var emoji: UInt32 = 0
        /// Flags that firmware from 2.5 on sets, or nil in a packet of older firmware. Only whether it is there
        /// is of interest: such a packet also says truly with how many hops it began.
        var bitfield: UInt32?

        init(port: UInt32, payload: [UInt8], requestId: UInt32 = 0, emoji: UInt32 = 0, bitfield: UInt32? = nil) {
            self.port = port
            self.payload = payload
            self.requestId = requestId
            self.emoji = emoji
            self.bitfield = bitfield
        }

        init(_ bytes: [UInt8]) throws {
            var reader = Proto.Reader(bytes)
            while let (number, value) = try reader.next() {
                switch (number, value) {
                case (1, .varint): port = value.uint32 ?? 0
                case (2, .bytes(let value)): payload = value
                case (6, .fixed32(let value)): requestId = value
                case (8, .fixed32(let value)): emoji = value
                case (9, .varint): bitfield = value.uint32
                default: break
                }
            }
        }

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            writer.number(1, port)
            writer.bytes(2, payload)
            writer.fixed32(6, requestId)
            writer.fixed32(8, emoji)
            if let bitfield {
                writer.varint(9, UInt64(bitfield))
            }
            return writer.bytes
        }
    }

    /// The payload of a packet on the routing port: what became of a packet that this node sent.
    enum Routing: Equatable {
        /// 0 if the packet arrived, or the reason why it did not.
        case error(UInt32)
        /// A search for a route or the answer to one, which is no news of a message.
        case route

        /// Reasons that mean that a key is missing: at the receiver the key of this radio, or the other way round.
        static let keyErrors: Set<UInt32> = [34, 35, 39]

        /// Nil for bytes that are no such message, and for one that says nothing.
        static func parse(_ bytes: [UInt8]) -> Routing? {
            (try? read(bytes)) ?? nil
        }

        private static func read(_ bytes: [UInt8]) throws -> Routing? {
            var reader = Proto.Reader(bytes)
            var result: Routing?
            while let (number, value) = try reader.next() {
                switch (number, value) {
                case (1, .bytes), (2, .bytes): result = .route
                case (3, .varint): result = .error(value.uint32 ?? 0)
                default: break
                }
            }
            return result
        }

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            switch self {
            case .error(let reason): writer.varint(3, UInt64(reason))
            case .route: writer.message(2, [])
            }
            return writer.bytes
        }
    }

    struct User: Equatable {
        var longName = ""
        var isLicensed = false
        var publicKey: [UInt8] = []
        /// Nil if the node does not say.
        var isUnmessagable: Bool?

        init(longName: String = "", isLicensed: Bool = false, publicKey: [UInt8] = [], isUnmessagable: Bool? = nil) {
            self.longName = longName
            self.isLicensed = isLicensed
            self.publicKey = publicKey
            self.isUnmessagable = isUnmessagable
        }

        init(_ bytes: [UInt8]) throws {
            var reader = Proto.Reader(bytes)
            while let (number, value) = try reader.next() {
                switch (number, value) {
                // A name that is not text is no name.
                case (2, .bytes): longName = value.string ?? ""
                case (6, .varint): isLicensed = value.bool ?? false
                case (8, .bytes(let value)): publicKey = value
                case (9, .varint): isUnmessagable = value.bool
                default: break
                }
            }
        }

        static func parse(_ bytes: [UInt8]) -> User? {
            try? User(bytes)
        }

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            writer.string(2, longName)
            writer.bool(6, isLicensed)
            writer.bytes(8, publicKey)
            if let isUnmessagable {
                writer.varint(9, isUnmessagable ? 1 : 0)
            }
            return writer.bytes
        }
    }

    struct NodeInfo: Equatable {
        var number: UInt32 = 0
        var user: User?
        /// In seconds since 1970 by the clock of the radio, or 0.
        var lastHeard: UInt32 = 0
        /// Nil if the radio does not know.
        var hopsAway: UInt32?
        var isIgnored = false

        init(
            number: UInt32,
            user: User? = nil,
            lastHeard: UInt32 = 0,
            hopsAway: UInt32? = nil,
            isIgnored: Bool = false
        ) {
            self.number = number
            self.user = user
            self.lastHeard = lastHeard
            self.hopsAway = hopsAway
            self.isIgnored = isIgnored
        }

        init(_ bytes: [UInt8]) throws {
            var reader = Proto.Reader(bytes)
            while let (number, value) = try reader.next() {
                switch (number, value) {
                case (1, .varint): self.number = value.uint32 ?? 0
                case (2, .bytes(let user)): self.user = try User(user)
                case (5, .fixed32(let value)): lastHeard = value
                case (9, .varint): hopsAway = value.uint32
                case (11, .varint): isIgnored = value.bool ?? false
                default: break
                }
            }
        }

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            writer.number(1, number)
            if let user {
                writer.message(2, user.bytes)
            }
            writer.fixed32(5, lastHeard)
            if let hopsAway {
                writer.varint(9, UInt64(hopsAway))
            }
            writer.bool(11, isIgnored)
            return writer.bytes
        }
    }

    struct Channel: Equatable {
        enum Role: UInt32 {
            case disabled = 0
            case primary = 1
            case secondary = 2
        }

        var index: UInt32 = 0
        var name = ""
        /// A role that this code does not know counts as disabled.
        var role = Role.disabled

        init(index: UInt32, name: String = "", role: Role) {
            self.index = index
            self.name = name
            self.role = role
        }

        init(_ bytes: [UInt8]) throws {
            var reader = Proto.Reader(bytes)
            while let (number, value) = try reader.next() {
                switch (number, value) {
                case (1, .varint): index = value.uint32 ?? 0
                case (2, .bytes(let settings)): name = try Proto.field(3, of: settings)?.string ?? ""
                case (3, .varint): role = value.uint32.flatMap(Role.init) ?? .disabled
                default: break
                }
            }
        }

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            writer.number(1, index)
            var settings = Proto.Writer()
            settings.string(3, name)
            writer.message(2, settings.bytes)
            writer.number(3, role.rawValue)
            return writer.bytes
        }
    }

    /// What the radio did with a packet that the phone wrote.
    struct QueueStatus: Equatable {
        /// 0 if the radio took it. See ``isTaken``.
        var result: Int32 = 0
        /// The id of that packet, or 0 in the answer to a heartbeat.
        var packetId: UInt32 = 0

        /// The radio took the packet. 35 says that it dealt with it without sending anything.
        var isTaken: Bool {
            result == 0 || result == 35
        }

        init(result: Int32, packetId: UInt32) {
            self.result = result
            self.packetId = packetId
        }

        init(_ bytes: [UInt8]) throws {
            var reader = Proto.Reader(bytes)
            while let (number, value) = try reader.next() {
                switch (number, value) {
                case (1, .varint): result = Int32(bitPattern: value.uint32 ?? 0)
                case (4, .varint): packetId = value.uint32 ?? 0
                default: break
                }
            }
        }

        var bytes: [UInt8] {
            var writer = Proto.Writer()
            writer.signed(1, result)
            writer.number(4, packetId)
            return writer.bytes
        }
    }
}

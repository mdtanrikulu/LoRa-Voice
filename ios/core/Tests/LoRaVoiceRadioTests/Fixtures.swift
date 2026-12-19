import Foundation
import LoRaVoiceProtocol
@testable import LoRaVoiceRadio
import XCTest

let ann: UInt32 = 0x0A0A_0A0A
let bob: UInt32 = 0x1111_1111
let carol: UInt32 = 0x2222_2222
let annsKey = [UInt8](1...32)
let bobsKey = [UInt8](101...132)

/// A profile request of LoRa-Voice: model 1, no profile known.
let profileRequest = ControlPacket.profileRequest(ProfileRequest(modelId: 1, knownProfileId: 0)).bytes

/// Messages as Meshtastic's own library for Python encodes them, made by `tools/make_radio_fixtures.py`.
struct Fixtures {
    let fromRadio: [String: [UInt8]]
    let toRadio: [String: [UInt8]]

    static let all: Fixtures = {
        let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/meshtastic.json")
        do {
            let object = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any]
            return Fixtures(
                fromRadio: bytes(object?["from_radio"]),
                toRadio: bytes(object?["to_radio"])
            )
        } catch {
            fatalError("cannot read \(file.path): \(error)")
        }
    }()

    private static func bytes(_ value: Any?) -> [String: [UInt8]] {
        guard let hex = value as? [String: String], !hex.isEmpty else {
            fatalError("the fixtures lack a part")
        }
        return hex.mapValues { text in
            stride(from: 0, to: text.count, by: 2).map { offset in
                let start = text.index(text.startIndex, offsetBy: offset)
                return UInt8(text[start..<text.index(start, offsetBy: 2)], radix: 16)!
            }
        }
    }

    /// A message from the radio by its name in the fixtures.
    func frame(_ name: String, file: StaticString = #filePath, line: UInt = #line) -> [UInt8] {
        guard let bytes = fromRadio[name] else {
            XCTFail("no fixture called \(name)", file: file, line: line)
            return []
        }
        return bytes
    }
}

func packet(
    from: UInt32 = 0,
    to: UInt32,
    channel: UInt32 = 0,
    port: UInt32,
    payload: [UInt8],
    requestId: UInt32 = 0,
    emoji: UInt32 = 0,
    bitfield: UInt32? = nil,
    id: UInt32,
    rxTime: UInt32 = 0,
    hopLimit: UInt32 = 0,
    wantAck: Bool = false,
    hopStart: UInt32 = 0,
    pkiEncrypted: Bool = false
) -> MeshWire.MeshPacket {
    var packet = MeshWire.MeshPacket()
    packet.from = from
    packet.to = to
    packet.channel = channel
    packet.decoded = MeshWire.Data(
        port: port,
        payload: payload,
        requestId: requestId,
        emoji: emoji,
        bitfield: bitfield
    )
    packet.id = id
    packet.rxTime = rxTime
    packet.hopLimit = hopLimit
    packet.wantAck = wantAck
    packet.hopStart = hopStart
    packet.pkiEncrypted = pkiEncrypted
    return packet
}

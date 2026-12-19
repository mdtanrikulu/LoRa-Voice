/// The wire format of Protocol Buffers, as far as the messages of a Meshtastic radio need it.
///
/// Reading is strict about what it reads and tolerant about what it does not know: a field with an unknown number
/// is skipped, as the format intends, and anything malformed fails.
enum Proto {
    struct Malformed: Error {}

    enum Value {
        case varint(UInt64)
        case fixed32(UInt32)
        case fixed64(UInt64)
        case bytes([UInt8])

        var uint32: UInt32? {
            switch self {
            // A number of 32 bits is cut off like this by every implementation, also a negative int32, which
            // takes ten bytes on the wire.
            case .varint(let value): return UInt32(truncatingIfNeeded: value)
            case .fixed32(let value): return value
            default: return nil
            }
        }

        var bool: Bool? {
            if case .varint(let value) = self {
                return value != 0
            }
            return nil
        }

        var bytes: [UInt8]? {
            if case .bytes(let value) = self {
                return value
            }
            return nil
        }

        /// Nil unless it is valid UTF-8.
        var string: String? {
            bytes.flatMap { bytes in
                // Decoding repairs what is wrong, so text that encodes to other bytes was not valid.
                // `String(validating:as:)` says the same, but only from iOS 18 on.
                let text = String(decoding: bytes, as: UTF8.self)
                return text.utf8.elementsEqual(bytes) ? text : nil
            }
        }
    }

    struct Reader {
        private let bytes: [UInt8]
        private var position = 0

        init(_ bytes: [UInt8]) {
            self.bytes = bytes
        }

        /// The next field, or nil at the end.
        mutating func next() throws -> (number: Int, value: Value)? {
            guard position < bytes.count else {
                return nil
            }
            let key = try varint()
            guard key >> 3 >= 1, key >> 3 <= 0x1FFF_FFFF else {
                throw Malformed()
            }
            let number = Int(key >> 3)
            switch key & 7 {
            case 0:
                return (number, .varint(try varint()))
            case 1:
                return (number, .fixed64(try fixed(8)))
            case 2:
                let length = try varint()
                guard length <= UInt64(bytes.count - position) else {
                    throw Malformed()
                }
                let end = position + Int(length)
                defer { position = end }
                return (number, .bytes(Array(bytes[position..<end])))
            case 5:
                return (number, .fixed32(UInt32(try fixed(4))))
            default:
                // Groups, which nothing has used for many years, and wire types that do not exist.
                throw Malformed()
            }
        }

        private mutating func varint() throws -> UInt64 {
            var value: UInt64 = 0
            for shift in stride(from: 0, to: 70, by: 7) {
                guard position < bytes.count else {
                    throw Malformed()
                }
                let byte = bytes[position]
                position += 1
                // The tenth byte has room for one bit only.
                guard shift < 63 || byte <= 1 else {
                    throw Malformed()
                }
                value |= UInt64(byte & 0x7F) << UInt64(shift)
                if byte & 0x80 == 0 {
                    return value
                }
            }
            throw Malformed()
        }

        private mutating func fixed(_ size: Int) throws -> UInt64 {
            guard bytes.count - position >= size else {
                throw Malformed()
            }
            var value: UInt64 = 0
            for index in 0..<size {
                value |= UInt64(bytes[position + index]) << UInt64(8 * index)
            }
            position += size
            return value
        }
    }

    /// The value of one field of a message. If the field is there more than once, the last one counts.
    static func field(_ wanted: Int, of bytes: [UInt8]) throws -> Value? {
        var reader = Reader(bytes)
        var found: Value?
        while let (number, value) = try reader.next() {
            if number == wanted {
                found = value
            }
        }
        return found
    }

    /// Writes fields. Whoever uses it writes them in the order of their numbers and leaves out what has its
    /// default value, as other implementations do, so that the same message always has the same bytes.
    struct Writer {
        private(set) var bytes: [UInt8] = []

        mutating func varint(_ number: Int, _ value: UInt64) {
            key(number, 0)
            raw(value)
        }

        /// A number that is left out when it is zero.
        mutating func number(_ number: Int, _ value: UInt32) {
            if value != 0 {
                varint(number, UInt64(value))
            }
        }

        /// An int32, which is extended to 64 bits on the wire when it is negative.
        mutating func signed(_ number: Int, _ value: Int32) {
            if value != 0 {
                varint(number, UInt64(bitPattern: Int64(value)))
            }
        }

        mutating func bool(_ number: Int, _ value: Bool) {
            if value {
                varint(number, 1)
            }
        }

        mutating func fixed32(_ number: Int, _ value: UInt32) {
            guard value != 0 else {
                return
            }
            key(number, 5)
            for shift in stride(from: 0, to: 32, by: 8) {
                bytes.append(UInt8(truncatingIfNeeded: value >> UInt32(shift)))
            }
        }

        /// Bytes or text that are left out when they are empty.
        mutating func bytes(_ number: Int, _ value: [UInt8]) {
            if !value.isEmpty {
                message(number, value)
            }
        }

        mutating func string(_ number: Int, _ value: String) {
            bytes(number, Array(value.utf8))
        }

        /// A message inside this one, which is written even when it is empty: that it is there says something.
        mutating func message(_ number: Int, _ value: [UInt8]) {
            key(number, 2)
            raw(UInt64(value.count))
            bytes.append(contentsOf: value)
        }

        private mutating func key(_ number: Int, _ type: UInt64) {
            raw(UInt64(number) << 3 | type)
        }

        private mutating func raw(_ value: UInt64) {
            var rest = value
            while rest >= 0x80 {
                bytes.append(UInt8(rest & 0x7F) | 0x80)
                rest >>= 7
            }
            bytes.append(UInt8(rest))
        }
    }
}

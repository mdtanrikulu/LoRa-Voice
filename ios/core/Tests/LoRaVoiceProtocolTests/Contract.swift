// SPDX-License-Identifier: GPL-3.0-or-later
import Foundation

/// Access to the files in `core/`, which define the protocol for every implementation.
enum Contract {
    struct Malformed: Error, CustomStringConvertible {
        let description: String
    }

    static func load(_ name: String) throws -> [String: Any] {
        let directory: URL
        if let path = ProcessInfo.processInfo.environment["LORAVOICE_CORE"] {
            directory = URL(fileURLWithPath: path)
        } else {
            // ios/core/Tests/LoRaVoiceProtocolTests/Contract.swift is five levels below the root.
            var root = URL(fileURLWithPath: #filePath)
            for _ in 0..<5 {
                root.deleteLastPathComponent()
            }
            directory = root.appendingPathComponent("core")
        }
        let data = try Data(contentsOf: directory.appendingPathComponent(name))
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw Malformed(description: "\(name) is not an object")
        }
        return object
    }
}

extension Dictionary where Key == String, Value == Any {
    func value(_ key: String) throws -> Any {
        guard let value = self[key] else {
            throw Contract.Malformed(description: "no \(key)")
        }
        return value
    }

    func objects(_ key: String) throws -> [[String: Any]] {
        guard let objects = try value(key) as? [[String: Any]] else {
            throw Contract.Malformed(description: "\(key) is not a list of objects")
        }
        return objects
    }

    func object(_ key: String) throws -> [String: Any] {
        guard let object = try value(key) as? [String: Any] else {
            throw Contract.Malformed(description: "\(key) is not an object")
        }
        return object
    }

    func array(_ key: String) throws -> [Any] {
        guard let array = try value(key) as? [Any] else {
            throw Contract.Malformed(description: "\(key) is not a list")
        }
        return array
    }

    func string(_ key: String) throws -> String {
        guard let string = try value(key) as? String else {
            throw Contract.Malformed(description: "\(key) is not text")
        }
        return string
    }

    func strings(_ key: String) throws -> [String] {
        guard let strings = try value(key) as? [String] else {
            throw Contract.Malformed(description: "\(key) is not a list of texts")
        }
        return strings
    }

    func integer(_ key: String) throws -> Int64 {
        try Contract.integer(value(key), key)
    }

    func integers(_ key: String) throws -> [Int64] {
        try array(key).map { try Contract.integer($0, key) }
    }

    func hex(_ key: String) throws -> [UInt8] {
        try Contract.bytes(hex: string(key))
    }

    /// Numbers of 32 bits, the lowest byte first.
    func floats(_ key: String) throws -> [Float] {
        let bytes = try hex(key)
        guard bytes.count % 4 == 0 else {
            throw Contract.Malformed(description: "\(key) is not a list of 32-bit numbers")
        }
        return stride(from: 0, to: bytes.count, by: 4).map { offset in
            let bits = UInt32(bytes[offset])
                | UInt32(bytes[offset + 1]) << 8
                | UInt32(bytes[offset + 2]) << 16
                | UInt32(bytes[offset + 3]) << 24
            return Float(bitPattern: bits)
        }
    }

    /// Seconds in the file, milliseconds here. A time has at most three decimals.
    func millis(_ key: String) throws -> Int64 {
        guard let seconds = (try value(key) as? NSNumber)?.doubleValue else {
            throw Contract.Malformed(description: "\(key) is not a number")
        }
        let millis = (seconds * 1000).rounded()
        guard abs(seconds * 1000 - millis) < 0.001 else {
            throw Contract.Malformed(description: "\(key) has more than three decimals")
        }
        return Int64(millis)
    }
}

extension Contract {
    static func integer(_ value: Any, _ what: String) throws -> Int64 {
        guard let number = value as? NSNumber, Double(number.int64Value) == number.doubleValue else {
            throw Malformed(description: "\(what) is not a whole number")
        }
        return number.int64Value
    }

    static func bytes(hex: String) throws -> [UInt8] {
        let digits = Array(hex.utf8)
        guard digits.count % 2 == 0 else {
            throw Malformed(description: "an odd number of hex digits")
        }
        return try stride(from: 0, to: digits.count, by: 2).map { offset in
            guard let byte = UInt8(String(decoding: digits[offset..<offset + 2], as: UTF8.self), radix: 16) else {
                throw Malformed(description: "not hex")
            }
            return byte
        }
    }

    static func hex(_ bytes: [UInt8]) -> String {
        bytes.map { byte in
            let digits = String(byte, radix: 16)
            return digits.count == 1 ? "0" + digits : digits
        }.joined()
    }
}

/// Random numbers that are the same on every run.
struct Seeded: RandomNumberGenerator {
    private var state: UInt64

    init(_ seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        return value ^ (value >> 31)
    }
}

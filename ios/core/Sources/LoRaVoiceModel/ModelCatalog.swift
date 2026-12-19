import Foundation

/// A file that has to be exactly this one.
public struct ModelFile: Equatable, Sendable, Decodable {
    /// The name of the file on the phone.
    public let name: String
    public let url: URL
    /// In bytes.
    public let size: Int64
    /// The checksum of the content, in lower-case hexadecimal.
    public let sha256: String

    public init(name: String, url: URL, size: Int64, sha256: String) {
        self.name = name
        self.url = url
        self.size = size
        self.sha256 = sha256
    }
}

/// A set of files that work together. Its name is also the name of their directory.
public protocol SpeechModel: Sendable {
    var name: String { get }
    var files: [ModelFile] { get }
}

extension SpeechModel {
    /// In bytes.
    public var size: Int64 {
        files.reduce(0) { $0 + $1.size }
    }
}

/// The sizes of Moonshine's streaming models.
public enum HearingSize: String, Sendable, Decodable {
    case tiny = "TINY"
    case small = "SMALL"
    case medium = "MEDIUM"
}

/// The list of models is not one that the app can work with.
public struct CatalogError: Error, Equatable {
    public let reason: String
}

/// A speech recognition model.
public struct HearingModel: SpeechModel, Equatable, Decodable {
    /// The ISO 639 code of the language that it recognises.
    public let language: String
    public let name: String
    public let sizeClass: HearingSize
    public let files: [ModelFile]

    public init(language: String, name: String, sizeClass: HearingSize, files: [ModelFile]) {
        self.language = language
        self.name = name
        self.sizeClass = sizeClass
        self.files = files
    }

    private enum CodingKeys: String, CodingKey {
        case language
        case name
        case sizeClass = "size_class"
        case files
    }

    /// Reads `hearing-models.json`, the list of the speech recognition models that this version of the app works
    /// with. The names in it become names of files, and what is downloaded has to be what it describes, so a list
    /// that is not in order is refused as a whole.
    public static func list(from json: Data) throws -> [HearingModel] {
        let models = try JSONDecoder().decode([HearingModel].self, from: json)
        guard !models.isEmpty else {
            throw CatalogError(reason: "there is no model")
        }
        guard Set(models.map(\.language)).count == models.count, Set(models.map(\.name)).count == models.count else {
            throw CatalogError(reason: "a language or a name is there twice")
        }
        for model in models {
            guard isPlain(model.name), !model.language.isEmpty, !model.files.isEmpty else {
                throw CatalogError(reason: "\(model.name) is not in order")
            }
            guard Set(model.files.map(\.name)).count == model.files.count else {
                throw CatalogError(reason: "\(model.name) has a file twice")
            }
            for file in model.files {
                let isChecksum = file.sha256.utf8.count == 64 && file.sha256.utf8.allSatisfy(isLowerHex)
                // A name that ends like a file on its way would be taken for one.
                guard
                    isPlain(file.name), !file.name.hasSuffix(ModelStore.partSuffix), file.size > 0, isChecksum,
                    file.url.scheme == "https", file.url.host?.isEmpty == false
                else {
                    throw CatalogError(reason: "\(file.name) of \(model.name) is not in order")
                }
            }
        }
        return models
    }

    /// The model for a language, or the first one if there is none for it.
    public static func model(for language: String, among models: [HearingModel]) -> HearingModel? {
        models.first { $0.language == language } ?? models.first
    }

    /// The language to begin with: the first of the languages of the phone that there is a model for, or English.
    ///
    /// - Parameter phoneLanguages: what the phone is set to, the preferred one first, such as `de-CH` or `zh-Hans`.
    public static func language(for phoneLanguages: [String], among models: [HearingModel]) -> String {
        let known = Set(models.map(\.language))
        for language in phoneLanguages {
            let code = language.prefix { $0 != "-" && $0 != "_" }.lowercased()
            if known.contains(code) {
                return code
            }
        }
        return known.contains("en") ? "en" : models.first?.language ?? "en"
    }

    /// A name that is one part of a path and cannot lead out of its directory.
    private static func isPlain(_ name: String) -> Bool {
        let allowed = name.utf8.allSatisfy { byte in
            isLowerHex(byte) || (UInt8(ascii: "g")...UInt8(ascii: "z")).contains(byte)
                || (UInt8(ascii: "A")...UInt8(ascii: "Z")).contains(byte)
                || byte == UInt8(ascii: "-") || byte == UInt8(ascii: "_") || byte == UInt8(ascii: ".")
        }
        return allowed && !name.isEmpty && !name.hasPrefix(".")
    }

    private static func isLowerHex(_ byte: UInt8) -> Bool {
        (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(byte) || (UInt8(ascii: "a")...UInt8(ascii: "f")).contains(byte)
    }
}

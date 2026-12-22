import Foundation
@testable import LoRaVoiceModel
import XCTest

/// A checksum that is quick to follow: not SHA-256, which the phone brings along and this package does not.
func testChecksum(_ content: Data) -> String {
    var sum: UInt64 = 0xcbf2_9ce4_8422_2325
    for byte in content {
        sum = (sum ^ UInt64(byte)) &* 0x0000_0100_0000_01b3
    }
    return String(repeating: String(format: "%016llx", sum), count: 4)
}

func testContent(_ count: Int, seed: UInt8) -> Data {
    Data((0..<count).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ Int(seed)) })
}

/// A model whose files are what the test says, and a directory of its own to keep them in.
final class Shelf {
    let root: URL
    private(set) var contents: [URL: Data] = [:]
    let free = Free()

    final class Free: @unchecked Sendable {
        var bytes: Int64 = 10_000_000_000
    }

    init() {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("loravoice-\(UUID().uuidString)")
    }

    deinit {
        try? FileManager.default.removeItem(at: root)
    }

    var store: ModelStore {
        let free = self.free
        return ModelStore(root: root, freeSpace: { _ in free.bytes }) { file in
            testChecksum(try Data(contentsOf: file))
        }
    }

    func model(_ name: String, files: [(name: String, content: Data)]) -> HearingModel {
        let files = files.map { file -> ModelFile in
            let url = URL(string: "https://models.example/\(name)/\(file.name)")!
            contents[url] = file.content
            return ModelFile(name: file.name, url: url, size: Int64(file.content.count), sha256: testChecksum(file.content))
        }
        return HearingModel(language: "en", name: name, sizeClass: .small, files: files)
    }

    func read(_ file: ModelFile, of model: HearingModel) -> Data? {
        try? Data(contentsOf: store.location(of: file, in: model))
    }

    /// The names of the files in the directory of a model.
    func names(in model: HearingModel) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: store.directory(of: model).path)) ?? []).sorted()
    }
}

final class ModelCatalogTests: XCTestCase {
    private var ios: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func entry(
        language: String = "en", name: String = "small-en", file: String = "encoder.ort",
        url: String = "https://models.example/encoder.ort", size: Int = 10,
        sha256: String = String(repeating: "ab", count: 32)
    ) -> String {
        """
        {"language": "\(language)", "name": "\(name)", "size_class": "SMALL", "files": [
          {"name": "\(file)", "url": "\(url)", "size": \(size), "sha256": "\(sha256)"}]}
        """
    }

    private func list(_ entries: String...) throws -> [HearingModel] {
        try HearingModel.list(from: Data("[\(entries.joined(separator: ","))]".utf8))
    }

    func testTheListOfTheAppIsInOrderAndTheOneOfTheAndroidApp() throws {
        let file = ios.appendingPathComponent("app/Resources/hearing-models.json")
        let models = try HearingModel.list(from: Data(contentsOf: file))
        XCTAssertEqual(models.map(\.language), ["en", "de", "es", "ja", "ar", "zh", "vi", "tl"])
        XCTAssertEqual(models[0].name, "small-streaming-en")
        XCTAssertEqual(models[0].sizeClass, .small)
        XCTAssertEqual(models[4].sizeClass, .tiny)
        XCTAssertEqual(models[0].files.count, 8)
        XCTAssertEqual(models[0].size, 142_465_862)
        XCTAssertTrue(models.allSatisfy { model in model.files.allSatisfy { $0.url.host == "download.moonshine.ai" } })

        let android = ios.deletingLastPathComponent()
            .appendingPathComponent("android/app/src/main/assets/hearing-models.json")
        XCTAssertEqual(try Data(contentsOf: file), try Data(contentsOf: android))
    }

    func testAListIsReadAsItIsWritten() throws {
        let models = try list(entry(), entry(language: "de", name: "tiny-de").replacingOccurrences(of: "SMALL", with: "TINY"))
        let file = ModelFile(
            name: "encoder.ort", url: URL(string: "https://models.example/encoder.ort")!, size: 10,
            sha256: String(repeating: "ab", count: 32)
        )
        XCTAssertEqual(models, [
            HearingModel(language: "en", name: "small-en", sizeClass: .small, files: [file]),
            HearingModel(language: "de", name: "tiny-de", sizeClass: .tiny, files: [file]),
        ])
        XCTAssertEqual(try list(entry().replacingOccurrences(of: "SMALL", with: "MEDIUM"))[0].sizeClass, .medium)
    }

    func testAListThatIsNotInOrderIsRefusedAsAWhole() {
        let bad: [(String, [String])] = [
            ("no model", []),
            ("a language twice", [entry(), entry(name: "other")]),
            ("a name twice", [entry(), entry(language: "de")]),
            ("no language", [entry(language: "")]),
            ("a name that leads elsewhere", [entry(name: "../en")]),
            ("a name with a directory", [entry(name: "a/b")]),
            ("a hidden name", [entry(name: ".en")]),
            ("no name", [entry(name: "")]),
            ("a file that leads elsewhere", [entry(file: "../encoder.ort")]),
            ("a file with a directory", [entry(file: "a/encoder.ort")]),
            ("a file that looks half downloaded", [entry(file: "encoder.ort.part")]),
            ("a file without a name", [entry(file: "")]),
            ("a file with a space", [entry(file: "enc oder.ort")]),
            ("an empty file", [entry(size: 0)]),
            ("a negative size", [entry(size: -1)]),
            ("a short checksum", [entry(sha256: String(repeating: "ab", count: 31))]),
            ("a long checksum", [entry(sha256: String(repeating: "ab", count: 33))]),
            ("a checksum in capitals", [entry(sha256: String(repeating: "AB", count: 32))]),
            ("a checksum that is no number", [entry(sha256: String(repeating: "xy", count: 32))]),
            ("no encryption", [entry(url: "http://models.example/encoder.ort")]),
            ("a file on the phone", [entry(url: "file:///encoder.ort")]),
            ("no server", [entry(url: "https:///encoder.ort")]),
            ("an unknown size class", [entry().replacingOccurrences(of: "SMALL", with: "HUGE")]),
            ("no files", [#"{"language": "en", "name": "small-en", "size_class": "SMALL", "files": []}"#]),
        ]
        for (what, entries) in bad {
            XCTAssertThrowsError(try HearingModel.list(from: Data("[\(entries.joined(separator: ","))]".utf8)), what)
        }
        XCTAssertThrowsError(try HearingModel.list(from: Data("{}".utf8)))
        // One bad entry spoils the list.
        XCTAssertThrowsError(try list(entry(), entry(language: "de", name: "small-de", size: 0)))
        // A file twice in one model would be written twice.
        let twice = entry().replacingOccurrences(of: "]}", with: #",{"name":"encoder.ort","url":"https://models.example/e","size":1,"sha256":"\#(String(repeating: "ab", count: 32))"}]}"#)
        XCTAssertThrowsError(try list(twice))
    }

    func testTheModelAndTheLanguageToBeginWith() {
        let models = Desk.hearing
        XCTAssertEqual(HearingModel.model(for: "de", among: models), models[1])
        // A language without a model gets the first one.
        XCTAssertEqual(HearingModel.model(for: "fr", among: models), models[0])
        XCTAssertNil(HearingModel.model(for: "en", among: []))

        XCTAssertEqual(HearingModel.language(for: ["de-CH"], among: models), "de")
        XCTAssertEqual(HearingModel.language(for: ["DE_at"], among: models), "de")
        XCTAssertEqual(HearingModel.language(for: ["fr", "ja-JP", "de"], among: models), "ja")
        XCTAssertEqual(HearingModel.language(for: ["fr"], among: models), "en")
        XCTAssertEqual(HearingModel.language(for: [], among: models), "en")
        // "den" is no dialect of "de".
        XCTAssertEqual(HearingModel.language(for: ["den"], among: models), "en")
        XCTAssertEqual(HearingModel.language(for: ["fr"], among: [models[1], models[2]]), "de")
        // English wherever it stands in the list.
        XCTAssertEqual(HearingModel.language(for: ["fr"], among: [models[1], models[0]]), "en")
        XCTAssertEqual(HearingModel.language(for: ["fr"], among: []), "en")
        XCTAssertEqual(models[1].size, 3_000)
    }
}

final class ModelStoreTests: XCTestCase {
    private let shelf = Shelf()
    private lazy var store = shelf.store
    private lazy var model = shelf.model("small-en", files: [
        ("encoder.ort", testContent(300, seed: 1)), ("tokenizer.bin", testContent(50, seed: 2)),
    ])

    private func arrive(_ content: Data, as file: ModelFile) throws -> URL {
        let part = try store.part(of: file, in: model)
        try content.write(to: part)
        return part
    }

    func testAFileGetsItsNameWhenItIsWhatTheListDescribes() throws {
        XCTAssertFalse(store.isInstalled(model))
        XCTAssertEqual(store.missing(of: model), model.files)
        XCTAssertEqual(store.directory(of: model), shelf.root.appendingPathComponent("small-en", isDirectory: true))

        let part = try arrive(testContent(300, seed: 1), as: model.files[0])
        XCTAssertEqual(part.lastPathComponent, "encoder.ort.part")
        // A file on its way is not there yet.
        XCTAssertEqual(store.missing(of: model), model.files)
        try store.accept(part, as: model.files[0], in: model)
        XCTAssertEqual(store.missing(of: model), [model.files[1]])
        XCTAssertFalse(store.isInstalled(model))
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort"])
        XCTAssertEqual(shelf.read(model.files[0], of: model), testContent(300, seed: 1))

        try store.accept(try arrive(testContent(50, seed: 2), as: model.files[1]), as: model.files[1], in: model)
        XCTAssertTrue(store.isInstalled(model))
        XCTAssertEqual(store.missing(of: model), [])
    }

    func testAFileThatIsNotWhatTheListDescribesIsDeleted() throws {
        // The right size and the wrong content.
        var part = try arrive(testContent(300, seed: 9), as: model.files[0])
        XCTAssertThrowsError(try store.accept(part, as: model.files[0], in: model)) {
            XCTAssertEqual($0 as? InstallProblem, .wrongContent)
        }
        XCTAssertEqual(shelf.names(in: model), [])
        // The content of another file of the list, whose checksum is a good one.
        part = try arrive(testContent(50, seed: 2), as: model.files[0])
        XCTAssertThrowsError(try store.accept(part, as: model.files[0], in: model)) {
            XCTAssertEqual($0 as? InstallProblem, .wrongContent)
        }
        XCTAssertEqual(shelf.names(in: model), [])
        // A file that is not there cannot be read.
        XCTAssertThrowsError(try store.accept(part, as: model.files[0], in: model)) {
            XCTAssertEqual($0 as? InstallProblem, .storage)
        }
    }

    func testAFileOfAnotherSizeIsMissingAndIsReplaced() throws {
        try FileManager.default.createDirectory(at: store.directory(of: model), withIntermediateDirectories: true)
        try testContent(299, seed: 1).write(to: store.location(of: model.files[0], in: model))
        XCTAssertEqual(store.missing(of: model), model.files)
        try store.accept(try arrive(testContent(300, seed: 1), as: model.files[0]), as: model.files[0], in: model)
        XCTAssertEqual(shelf.read(model.files[0], of: model), testContent(300, seed: 1))
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort"])
        // Too much is as wrong as too little.
        try testContent(301, seed: 1).write(to: store.location(of: model.files[0], in: model))
        XCTAssertEqual(store.missing(of: model), model.files)
    }

    func testTheSizeCountsAsWellAsTheChecksum() throws {
        // A checksum that says yes to everything, as a broken one would.
        let wanted = model.files[0].sha256
        let trusting = ModelStore(root: shelf.root, freeSpace: { _ in 0 }) { _ in wanted }
        let part = try arrive(testContent(299, seed: 1), as: model.files[0])
        XCTAssertThrowsError(try trusting.accept(part, as: model.files[0], in: model)) {
            XCTAssertEqual($0 as? InstallProblem, .wrongContent)
        }
        XCTAssertEqual(shelf.names(in: model), [])
    }

    func testAModelIsDeletedWithWhatIsHalfThere() throws {
        // Deleting what is not there is no failure.
        try store.delete(model)
        try store.accept(try arrive(testContent(300, seed: 1), as: model.files[0]), as: model.files[0], in: model)
        _ = try arrive(testContent(20, seed: 2), as: model.files[1])
        let other = shelf.model("small-de", files: [("encoder.ort", testContent(10, seed: 3))])
        try store.accept(try store.part(of: other.files[0], in: other).also { try testContent(10, seed: 3).write(to: $0) }, as: other.files[0], in: other)
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort", "tokenizer.bin.part"])

        try store.delete(model)
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.directory(of: model).path))
        XCTAssertEqual(store.missing(of: model), model.files)
        // Other models stay.
        XCTAssertTrue(store.isInstalled(other))
    }

    func testRoomIsLeftOnThePhone() throws {
        shelf.free.bytes = ModelStore.spaceToLeave + 1_000
        try store.requireSpace(for: 1_000)
        XCTAssertThrowsError(try store.requireSpace(for: 1_001)) {
            XCTAssertEqual($0 as? InstallProblem, .noSpace)
        }
        shelf.free.bytes = 0
        XCTAssertThrowsError(try store.requireSpace(for: 0))
        XCTAssertEqual(ModelStore.spaceToLeave, 104_857_600)
    }

    func testThePhoneIsAskedForSizesAndRoom() throws {
        XCTAssertEqual(ModelStore.size(of: shelf.root.appendingPathComponent("nothing")), 0)
        let part = try arrive(testContent(1_234, seed: 5), as: model.files[0])
        XCTAssertEqual(ModelStore.size(of: part), 1_234)
        XCTAssertGreaterThan(ModelStore.freeSpace(in: shelf.root), 0)
        XCTAssertEqual(ModelStore.freeSpace(in: shelf.root.appendingPathComponent("no/such/place")), 0)
        // Without being told otherwise, the store asks the phone.
        let real = ModelStore(root: shelf.root) { _ in "" }
        try real.requireSpace(for: 0)
        XCTAssertThrowsError(try real.requireSpace(for: Int64.max / 2))
    }
}

private extension URL {
    func also(_ action: (URL) throws -> Void) rethrows -> URL {
        try action(self)
        return self
    }
}

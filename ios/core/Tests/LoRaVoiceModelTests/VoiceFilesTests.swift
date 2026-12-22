import Foundation
@testable import LoRaVoiceModel
import LoRaVoiceProtocol
import XCTest

/// The files about voices: the registry of the model, files that the user chose, the user's own voice and who
/// may have it.
final class VoiceFilesTests: XCTestCase {
    private let repository = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent()

    // MARK: - The registry

    func testTheRegistryOfTheAppIsTheOneOfTheSpecification() throws {
        let app = try Data(contentsOf: repository.appendingPathComponent("ios/app/Resources/models.json"))
        XCTAssertEqual(app, try Data(contentsOf: repository.appendingPathComponent("core/models.json")))

        let model = try VoiceModel.read(from: app)
        XCTAssertEqual(model.id, VoiceModels.zonos3Mini)
        XCTAssertEqual(model.name, "zonos3-mini")
        XCTAssertEqual(model.neutralVoice, Models.neutralVoice)
        XCTAssertEqual(model.files.map(\.name), ["backbone-ptq-out8.gguf", "zac-keep2-q8.gguf", "spk-encoder.gguf"])
        XCTAssertEqual(model.backbone.name, "backbone-ptq-out8.gguf")
        XCTAssertEqual(model.decoder.name, "zac-keep2-q8.gguf")
        XCTAssertEqual(model.speakerEncoder.name, "spk-encoder.gguf")
        XCTAssertEqual(model.size, 867_482_368)
        XCTAssertTrue(model.files.allSatisfy { $0.url.scheme == "https" })
    }

    private func registry(
        id: Int = 1, roles: [String] = ["backbone", "decoder", "speaker-encoder"], neutral: String? = nil,
        size: Int = 10
    ) -> Data {
        let files = roles.enumerated().map { index, role in
            """
            {"role": "\(role)", "name": "file\(index).gguf", "url": "https://models.example/file\(index).gguf",
             "size": \(size), "sha256": "\(String(repeating: "ab", count: 32))"}
            """
        }
        let voice = neutral ?? testVoice(0).bytes.map { String(format: "%02x", $0) }.joined()
        return Data(
            """
            {"models": [{"id": \(id), "name": "model", "neutral_voice": {"packet_hex": "\(voice)"},
             "files": [\(files.joined(separator: ","))]}]}
            """.utf8)
    }

    func testARegistryThatIsNotInOrderIsRefusedAsAWhole() throws {
        let model = try VoiceModel.read(from: registry())
        XCTAssertEqual(model.neutralVoice, testVoice(0))
        XCTAssertEqual(model.files.map(\.role), ["backbone", "decoder", "speaker-encoder"])
        XCTAssertEqual(model.speakerEncoder.name, "file2.gguf")

        // Another model than the one this version of the app speaks with.
        XCTAssertThrowsError(try VoiceModel.read(from: registry(id: 2)))
        // A file is missing, or there are two for one thing.
        XCTAssertThrowsError(try VoiceModel.read(from: registry(roles: ["backbone", "decoder"])))
        XCTAssertThrowsError(try VoiceModel.read(from: registry(roles: ["backbone", "decoder", "decoder"])))
        XCTAssertThrowsError(
            try VoiceModel.read(from: registry(roles: ["backbone", "backbone", "decoder", "speaker-encoder"])))
        // The neutral voice is no voice, or one of another model.
        XCTAssertThrowsError(try VoiceModel.read(from: registry(neutral: "zz")))
        XCTAssertThrowsError(try VoiceModel.read(from: registry(neutral: "abc")))
        XCTAssertThrowsError(try VoiceModel.read(from: registry(neutral: "")))
        let other = try XCTUnwrap(VoiceProfile.encode(modelId: 2, embedding: [Float](repeating: 0.1, count: 192)))
        let hex = other.bytes.map { String(format: "%02x", $0) }.joined()
        XCTAssertThrowsError(try VoiceModel.read(from: registry(neutral: hex)))
        // What holds for the files of every model holds here.
        XCTAssertThrowsError(try VoiceModel.read(from: registry(size: 0)))
        XCTAssertThrowsError(try VoiceModel.read(from: Data("{}".utf8)))
    }

    // MARK: - Files that the user chose

    private func chosen(_ content: Data, named name: String, in shelf: Shelf) throws -> URL {
        let directory = shelf.root.appendingPathComponent("downloads")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appendingPathComponent(name)
        try content.write(to: file)
        return file
    }

    func testAFileThatTheUserChoseIsKnownByWhatIsInItAndNotByItsName() throws {
        let shelf = Shelf()
        let first = shelf.model("first", files: [("a.bin", testContent(1_000, seed: 1)), ("b.bin", testContent(2_000, seed: 2))])
        let second = shelf.model("second", files: [("c.bin", testContent(1_000, seed: 3))])
        let models: [SpeechModel] = [first, second]

        let renamed = try chosen(testContent(2_000, seed: 2), named: "download (1).gguf", in: shelf)
        XCTAssertTrue(try shelf.store.take(renamed, among: models))
        XCTAssertEqual(shelf.read(first.files[1], of: first), testContent(2_000, seed: 2))
        XCTAssertFalse(shelf.store.isInstalled(first))
        // What the user chose stays theirs.
        XCTAssertEqual(try Data(contentsOf: renamed), testContent(2_000, seed: 2))

        // Two files of one size are told apart by their checksums.
        let other = try chosen(testContent(1_000, seed: 3), named: "a.bin", in: shelf)
        XCTAssertTrue(try shelf.store.take(other, among: models))
        XCTAssertTrue(shelf.store.isInstalled(second))
        XCTAssertEqual(shelf.names(in: first), ["b.bin"])

        let last = try chosen(testContent(1_000, seed: 1), named: "x", in: shelf)
        XCTAssertTrue(try shelf.store.take(last, among: models))
        XCTAssertTrue(shelf.store.isInstalled(first))
    }

    func testAFileThatBelongsToNoModelIsLeftAloneAndNothingOfItStays() throws {
        let shelf = Shelf()
        let model = shelf.model("first", files: [("a.bin", testContent(1_000, seed: 1))])
        let wrong = try chosen(testContent(1_000, seed: 9), named: "a.bin", in: shelf)
        XCTAssertFalse(try shelf.store.take(wrong, among: [model]))
        let small = try chosen(testContent(10, seed: 1), named: "b.bin", in: shelf)
        XCTAssertFalse(try shelf.store.take(small, among: [model]))
        let missing = shelf.root.appendingPathComponent("downloads/none.bin")
        XCTAssertFalse(try shelf.store.take(missing, among: [model]))
        XCTAssertFalse(try shelf.store.take(wrong, among: []))
        XCTAssertEqual(shelf.names(in: model), [])
        let left = try FileManager.default.contentsOfDirectory(atPath: shelf.root.path).sorted()
        XCTAssertEqual(left.filter { $0 != "downloads" && $0 != "first" }, [])
    }

    func testAChosenFileTakesThePlaceOfWhatWasThereAndNeedsRoom() throws {
        let shelf = Shelf()
        let model = shelf.model("first", files: [("a.bin", testContent(1_000, seed: 1))])
        let place = shelf.store.location(of: model.files[0], in: model)
        try FileManager.default.createDirectory(at: place.deletingLastPathComponent(), withIntermediateDirectories: true)
        try testContent(400, seed: 5).write(to: place)
        let file = try chosen(testContent(1_000, seed: 1), named: "a", in: shelf)

        shelf.free.bytes = 0
        XCTAssertThrowsError(try shelf.store.take(file, among: [model])) { error in
            XCTAssertEqual(error as? InstallProblem, .noSpace)
        }
        XCTAssertFalse(shelf.store.isInstalled(model))

        shelf.free.bytes = 10_000_000_000
        XCTAssertTrue(try shelf.store.take(file, among: [model]))
        XCTAssertTrue(shelf.store.isInstalled(model))
        XCTAssertEqual(shelf.read(model.files[0], of: model), testContent(1_000, seed: 1))
    }

    // MARK: - The user's own voice

    func testTheVoiceOfTheUserIsKeptInAFile() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("loravoice-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("voice/own.profile")
        XCTAssertNil(FileVoiceStore(file: file).load())
        // Deleting what is not there is no failure.
        XCTAssertNoThrow(try FileVoiceStore(file: file).delete())

        try FileVoiceStore(file: file).save(testVoice(5))
        XCTAssertEqual(FileVoiceStore(file: file).load(), testVoice(5))
        // The packet as it goes over the radio, and nothing else.
        XCTAssertEqual([UInt8](try Data(contentsOf: file)), testVoice(5).bytes)
        try FileVoiceStore(file: file).save(testVoice(6))
        XCTAssertEqual(FileVoiceStore(file: file).load(), testVoice(6))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: file.deletingLastPathComponent().path), ["own.profile"])

        // What is no voice is none.
        try Data([1, 2, 3]).write(to: file)
        XCTAssertNil(FileVoiceStore(file: file).load())

        try FileVoiceStore(file: file).delete()
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
        XCTAssertNil(FileVoiceStore(file: file).load())
    }

    func testAVoiceThatCannotBeStoredSaysSo() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("loravoice-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // A file where the directory of the voice would be.
        try Data([0]).write(to: directory.appendingPathComponent("voice"))
        let store = FileVoiceStore(file: directory.appendingPathComponent("voice/own.profile"))
        XCTAssertThrowsError(try store.save(testVoice(5)))
        XCTAssertNil(store.load())
    }

    // MARK: - Who may have it

    func testWhoMayHaveTheVoiceOutlivesTheAppAndBeginsAsNobody() {
        let suite = "loravoice.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertEqual(StoredSettings(defaults).sharing, .nobody)
        XCTAssertEqual(StoredSettings(defaults).chosenNodes, [])

        for mode in SharingMode.allCases {
            StoredSettings(defaults).sharing = mode
            XCTAssertEqual(StoredSettings(defaults).sharing, mode)
        }
        StoredSettings(defaults).chosenNodes = [bobId, carolId]
        XCTAssertEqual(StoredSettings(defaults).chosenNodes, [bobId, carolId])
        StoredSettings(defaults).chosenNodes = []
        XCTAssertEqual(StoredSettings(defaults).chosenNodes, [])

        // Whatever cannot be read never turns into sharing.
        defaults.set("EVERYONE", forKey: "sharing")
        XCTAssertEqual(StoredSettings(defaults).sharing, .nobody)
        defaults.set(true, forKey: "sharing")
        XCTAssertEqual(StoredSettings(defaults).sharing, .nobody)
        defaults.set(["!11111111", "somebody", "", "^all"], forKey: "sharing.chosen")
        XCTAssertEqual(StoredSettings(defaults).chosenNodes, [bobId])
    }
}

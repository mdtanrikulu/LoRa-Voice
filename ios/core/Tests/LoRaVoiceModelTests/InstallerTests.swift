import Foundation
@testable import LoRaVoiceModel
import XCTest

/// A server as a test plays it. It answers at once, in pieces, unless it is told to wait.
private final class FakeFetcher: Fetcher {
    struct Request: Equatable {
        let url: URL
        let offset: Int64
    }

    var contents: [URL: Data] = [:]
    /// Sends files from the byte that was asked for. A server that does not sends them from the beginning.
    var continues = true
    /// Ends after so many bytes of a file without having sent everything, as a lost connection does.
    var breaksAfter: Int?
    /// Says that everything was sent, whatever was sent.
    var claimsToBeComplete = false
    /// Does not answer before the test says so.
    var isWaiting = false
    private(set) var requests: [Request] = []
    private(set) var cancelled = 0
    private var pending: (request: Request, report: (FetchEvent) -> Void)?

    func fetch(_ url: URL, from offset: Int64, _ report: @escaping (FetchEvent) -> Void) {
        let request = Request(url: url, offset: offset)
        requests.append(request)
        pending = (request, report)
        if !isWaiting {
            answer()
        }
    }

    func cancel() {
        cancelled += 1
        pending = nil
    }

    /// Sends what was asked for, as far as the server is told to.
    func answer() {
        guard let (request, report) = pending else {
            return
        }
        pending = nil
        guard let content = contents[request.url] else {
            return report(.ended(isComplete: false))
        }
        let start = continues ? Int(request.offset) : 0
        report(.began(isContinued: continues && request.offset > 0))
        let end = min(content.count, start + (breaksAfter ?? content.count))
        var sent = start
        while sent < end {
            let count = min(7, end - sent)
            report(.bytes(content.subdata(in: sent..<sent + count)))
            sent += count
        }
        report(.ended(isComplete: end == content.count || claimsToBeComplete))
    }

    /// Sends the beginning of what was asked for, and goes on waiting.
    func send(_ bytes: Data) -> ((FetchEvent) -> Void)? {
        guard let (_, report) = pending else {
            return nil
        }
        report(.began(isContinued: false))
        report(.bytes(bytes))
        return report
    }
}

final class InstallerTests: XCTestCase {
    private let shelf = Shelf()
    private let fetcher = FakeFetcher()
    private lazy var store = shelf.store
    private lazy var installer = Installer(store: store, fetcher: fetcher)
    private lazy var model = shelf.model("small-en", files: [
        ("encoder.ort", testContent(300, seed: 1)), ("tokenizer.bin", testContent(100, seed: 2)),
    ])
    private var states: [DownloadState] = []

    private var encoder: ModelFile { model.files[0] }
    private var tokenizer: ModelFile { model.files[1] }

    override func setUp() {
        installer.onState = { [unowned self] in states.append($0) }
        _ = model
        fetcher.contents = shelf.contents
    }

    private func percents() -> [Int] {
        states.compactMap { state in
            if case .active(let percent, _) = state {
                return percent
            }
            return nil
        }
    }

    func testAModelIsDownloadedFileAfterFile() {
        installer.start([model])
        XCTAssertEqual(fetcher.requests, [.init(url: encoder.url, offset: 0), .init(url: tokenizer.url, offset: 0)])
        XCTAssertTrue(store.isInstalled(model))
        XCTAssertEqual(shelf.read(encoder, of: model), testContent(300, seed: 1))
        XCTAssertEqual(shelf.read(tokenizer, of: model), testContent(100, seed: 2))
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort", "tokenizer.bin"])

        // It says how far it is once for every percent, and ends with nothing to do.
        XCTAssertEqual(states.first, .active(percent: 0, total: 400))
        XCTAssertEqual(states.last, .idle)
        XCTAssertEqual(installer.state, .idle)
        XCTAssertEqual(percents(), percents().sorted())
        XCTAssertEqual(Set(percents()).count, percents().count)
        XCTAssertEqual(percents().last, 100)
        XCTAssertGreaterThan(percents().count, 50)
        XCTAssertEqual(states.filter { $0 == .idle }.count, 1)
    }

    func testADownloadThatBreaksOffIsContinuedWhereItStopped() {
        fetcher.breaksAfter = 120
        installer.start([model])
        XCTAssertEqual(states.last, .failed(.network))
        XCTAssertEqual(installer.state, .failed(.network))
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort.part"])
        XCTAssertEqual(percents().last, 30)

        fetcher.breaksAfter = nil
        states = []
        installer.start([model])
        XCTAssertEqual(fetcher.requests[1], .init(url: encoder.url, offset: 120))
        XCTAssertEqual(fetcher.requests.count, 3)
        XCTAssertTrue(store.isInstalled(model))
        XCTAssertEqual(shelf.read(encoder, of: model), testContent(300, seed: 1))
        // What was there counts from the beginning.
        XCTAssertEqual(percents().first, 0)
        XCTAssertEqual(percents()[1], 31)
        XCTAssertEqual(states.last, .idle)
    }

    func testAServerThatBeginsAnewIsFollowed() {
        fetcher.breaksAfter = 120
        installer.start([model])
        fetcher.breaksAfter = nil
        fetcher.continues = false
        installer.start([model])
        XCTAssertEqual(fetcher.requests[1], .init(url: encoder.url, offset: 120))
        XCTAssertTrue(store.isInstalled(model))
        XCTAssertEqual(shelf.read(encoder, of: model), testContent(300, seed: 1))
    }

    func testAServerThatBeginsAnewAndBreaksOffLeavesOnlyWhatItSent() throws {
        fetcher.breaksAfter = 120
        installer.start([model])
        // It begins anew and gets less far than before. What was there before is of no use behind that.
        fetcher.continues = false
        fetcher.breaksAfter = 40
        installer.start([model])
        XCTAssertEqual(states.last, .failed(.network))
        let part = try store.part(of: encoder, in: model)
        XCTAssertEqual(try Data(contentsOf: part), testContent(300, seed: 1).prefix(40))

        fetcher.continues = true
        fetcher.breaksAfter = nil
        installer.start([model])
        XCTAssertEqual(fetcher.requests[2], .init(url: encoder.url, offset: 40))
        XCTAssertTrue(store.isInstalled(model))
        XCTAssertEqual(shelf.read(encoder, of: model), testContent(300, seed: 1))
    }

    func testADownloadThatEndedBadlyIsNotBelievedAndCostsNothingToTryAgain() {
        // Everything arrives, and then the connection fails.
        fetcher.isWaiting = true
        installer.start([model])
        let report = fetcher.send(testContent(300, seed: 1))
        report?(.ended(isComplete: false))
        XCTAssertEqual(states.last, .failed(.network))
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort.part"])

        // The file is whole, so it is not asked for again.
        fetcher.isWaiting = false
        installer.start([model])
        XCTAssertEqual(fetcher.requests.map(\.url), [encoder.url, tokenizer.url])
        XCTAssertTrue(store.isInstalled(model))
    }

    func testWhatIsThereIsNotDownloadedAgain() throws {
        // The second file is there, and all of the first has arrived without getting its name.
        installer.start([model])
        let encoderFile = store.location(of: encoder, in: model)
        try FileManager.default.moveItem(at: encoderFile, to: try store.part(of: encoder, in: model))
        fetcher.contents = [:]
        states = []
        installer.start([model])
        XCTAssertEqual(fetcher.requests.count, 2)
        XCTAssertTrue(store.isInstalled(model))
        XCTAssertEqual(states, [.active(percent: 25, total: 400), .active(percent: 100, total: 400), .idle])

        // With everything there, nothing is asked of any server.
        states = []
        installer.start([model])
        XCTAssertEqual(fetcher.requests.count, 2)
        XCTAssertEqual(states, [.active(percent: 100, total: 400), .idle])
    }

    func testSeveralModelsAreOneDownload() {
        let other = shelf.model("small-de", files: [("encoder.ort", testContent(600, seed: 3))])
        fetcher.contents = shelf.contents
        installer.start([model, other])
        XCTAssertTrue(store.isInstalled(model))
        XCTAssertTrue(store.isInstalled(other))
        XCTAssertEqual(states.first, .active(percent: 0, total: 1_000))
        XCTAssertEqual(percents().last, 100)
        XCTAssertEqual(percents(), percents().sorted())
    }

    func testAWrongFileIsDeletedAndSaidSo() {
        fetcher.contents[encoder.url] = testContent(300, seed: 7)
        installer.start([model])
        XCTAssertEqual(states.last, .failed(.wrongContent))
        XCTAssertEqual(shelf.names(in: model), [])
        // Nothing else was asked for after it.
        XCTAssertEqual(fetcher.requests.count, 1)

        fetcher.contents = shelf.contents
        installer.start([model])
        XCTAssertEqual(fetcher.requests[1], .init(url: encoder.url, offset: 0))
        XCTAssertTrue(store.isInstalled(model))
    }

    func testAServerThatSendsTooLittleOrTooMuchIsNotBelieved() {
        // Too little, and the server says that this is all.
        fetcher.breaksAfter = 299
        fetcher.claimsToBeComplete = true
        installer.start([model])
        XCTAssertEqual(states.last, .failed(.network))
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort.part"])

        // Too much: what is beyond the size of the file is not written.
        fetcher.breaksAfter = nil
        fetcher.contents[encoder.url] = testContent(300, seed: 1) + testContent(500, seed: 4)
        fetcher.continues = false
        installer.start([model])
        XCTAssertTrue(store.isInstalled(model))
        XCTAssertEqual(shelf.read(encoder, of: model), testContent(300, seed: 1))
        XCTAssertEqual(percents().max(), 100)
    }

    func testAServerThatDoesNotHaveTheFileIsANetworkProblem() {
        fetcher.contents = [:]
        installer.start([model])
        XCTAssertEqual(states, [.active(percent: 0, total: 400), .failed(.network)])
        XCTAssertEqual(shelf.names(in: model), [])
    }

    func testWithoutRoomNothingIsAskedFor() {
        shelf.free.bytes = ModelStore.spaceToLeave + 299
        installer.start([model])
        XCTAssertEqual(states.last, .failed(.noSpace))
        XCTAssertEqual(fetcher.requests, [])

        // What is there already needs no room.
        shelf.free.bytes = 10_000_000_000
        fetcher.breaksAfter = 200
        installer.start([model])
        shelf.free.bytes = ModelStore.spaceToLeave + 100
        fetcher.breaksAfter = nil
        installer.start([model])
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort", "tokenizer.bin"])
    }

    func testADownloadIsCancelledAndWhatArrivedIsKept() throws {
        // There is nothing to cancel yet.
        installer.cancel()
        XCTAssertEqual(states, [])
        XCTAssertEqual(fetcher.cancelled, 0)

        fetcher.isWaiting = true
        installer.start([model])
        // While it goes on, asking again does nothing.
        installer.start([model])
        XCTAssertEqual(fetcher.requests.count, 1)
        let late = try XCTUnwrap(fetcher.send(testContent(300, seed: 1).prefix(40)))
        XCTAssertEqual(states.last, .active(percent: 10, total: 400))

        installer.cancel()
        XCTAssertEqual(fetcher.cancelled, 1)
        XCTAssertEqual(states.last, .idle)
        XCTAssertEqual(shelf.names(in: model), ["encoder.ort.part"])
        // What a server still sends after that changes nothing.
        late(.bytes(testContent(10, seed: 0)))
        late(.ended(isComplete: true))
        XCTAssertEqual(states.last, .idle)
        let part = try store.part(of: encoder, in: model)
        XCTAssertEqual(ModelStore.size(of: part), 40)

        fetcher.isWaiting = false
        installer.start([model])
        XCTAssertEqual(fetcher.requests[1], .init(url: encoder.url, offset: 40))
        XCTAssertTrue(store.isInstalled(model))
    }

    func testBytesBeforeAnAnswerAreNotWritten() {
        // A fetcher that reports bytes without saying how the server answered cannot be followed.
        final class Hasty: Fetcher {
            var report: ((FetchEvent) -> Void)?
            var cancelled = 0
            func fetch(_ url: URL, from offset: Int64, _ report: @escaping (FetchEvent) -> Void) {
                self.report = report
            }
            func cancel() {
                cancelled += 1
            }
        }
        let hasty = Hasty()
        let installer = Installer(store: store, fetcher: hasty)
        var last: DownloadState?
        installer.onState = { last = $0 }
        installer.start([model])
        hasty.report?(.bytes(testContent(10, seed: 1)))
        XCTAssertEqual(last, .failed(.network))
        XCTAssertEqual(hasty.cancelled, 1)
    }

    func testProblemsWithFilesAreStorageOrTheLackOfIt() {
        XCTAssertEqual(Installer.problem(of: InstallProblem.wrongContent), .wrongContent)
        XCTAssertEqual(Installer.problem(of: CocoaError(.fileWriteOutOfSpace)), .noSpace)
        XCTAssertEqual(Installer.problem(of: POSIXError(.ENOSPC)), .noSpace)
        XCTAssertEqual(Installer.problem(of: CocoaError(.fileWriteNoPermission)), .storage)
        XCTAssertEqual(Installer.problem(of: POSIXError(.EIO)), .storage)
        XCTAssertTrue(DownloadState.active(percent: 3, total: 9).isActive)
        XCTAssertFalse(DownloadState.idle.isActive)
        XCTAssertFalse(DownloadState.failed(.network).isActive)
    }
}

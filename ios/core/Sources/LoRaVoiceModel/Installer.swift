import Foundation

/// How getting the models goes.
public enum DownloadState: Equatable, Sendable {
    /// Nothing is being downloaded: nothing was asked for, it is done, or it was cancelled.
    case idle

    /// - Parameters:
    ///   - percent: how much is there of the models that are being downloaded.
    ///   - total: their size in bytes.
    case active(percent: Int, total: Int64)

    case failed(InstallProblem)

    public var isActive: Bool {
        if case .active = self {
            return true
        }
        return false
    }
}

/// What comes of asking a server for a file.
public enum FetchEvent: Equatable, Sendable {
    /// The server answers. It sends the file from the byte that was asked for, or from its beginning.
    case began(isContinued: Bool)

    case bytes(Data)

    /// Nothing more comes: the server has sent everything, or the network or the server failed.
    case ended(isComplete: Bool)
}

/// Asks servers for files. One at a time.
public protocol Fetcher: AnyObject {
    /// Asks for the content of `url` from the byte `offset` on, and reports what comes of it on the thread that it
    /// was asked on, ending with ``FetchEvent/ended(isComplete:)``.
    func fetch(_ url: URL, from offset: Int64, _ report: @escaping (FetchEvent) -> Void)

    /// Gives up what was asked for. Nothing is reported of it any more.
    func cancel()
}

/// Downloads models into a ``ModelStore``, file after file, and continues where an earlier attempt stopped.
///
/// It is used from one thread, and the ``Fetcher`` reports on that thread.
public final class Installer {
    private struct Wanted {
        let model: SpeechModel
        let file: ModelFile
    }

    private let store: ModelStore
    private let fetcher: Fetcher
    private var wanted: [Wanted] = []
    /// The bytes of the models in hand, and how many of them are files that are complete.
    private var total: Int64 = 0
    private var complete: Int64 = 0
    private var percent = -1
    /// The file that is being written, and how much of it is there.
    private var output: FileHandle?
    private var written: Int64 = 0

    public private(set) var state = DownloadState.idle

    /// Called whenever ``state`` changed, on the thread of the installer.
    public var onState: ((DownloadState) -> Void)?

    public init(store: ModelStore, fetcher: Fetcher) {
        self.store = store
        self.fetcher = fetcher
    }

    /// Downloads what is missing of these models. While that goes on, asking again does nothing.
    public func start(_ models: [SpeechModel]) {
        guard !state.isActive else {
            return
        }
        wanted = models.flatMap { model in store.missing(of: model).map { Wanted(model: model, file: $0) } }
        total = models.reduce(0) { $0 + $1.size }
        complete = total - wanted.reduce(0) { $0 + $1.file.size }
        percent = -1
        progress(0)
        next()
    }

    /// Stops downloading. What has arrived is kept for the next time.
    public func cancel() {
        guard state.isActive else {
            return
        }
        fetcher.cancel()
        close()
        wanted = []
        publish(.idle)
    }

    private func next() {
        guard let current = wanted.first else {
            return publish(.idle)
        }
        do {
            let part = try store.part(of: current.file, in: current.model)
            let present = ModelStore.size(of: part)
            guard present < current.file.size else {
                // Everything arrived before, and then the app was closed.
                return try finish(current, part)
            }
            try store.requireSpace(for: current.file.size - present)
            written = present
            fetcher.fetch(current.file.url, from: present) { [weak self] event in
                self?.fetched(event, current, part)
            }
        } catch {
            fail(error)
        }
    }

    private func fetched(_ event: FetchEvent, _ current: Wanted, _ part: URL) {
        guard state.isActive else {
            return
        }
        do {
            switch event {
            case .began(let isContinued):
                try open(part, isContinued: isContinued)
            case .bytes(let bytes):
                guard let output else {
                    throw InstallProblem.network
                }
                // A server that sends more than the file has does not fill the phone with it.
                let count = min(Int64(bytes.count), current.file.size - written)
                try output.write(contentsOf: bytes.prefix(Int(count)))
                written += count
                progress(written)
            case .ended(let isComplete):
                try output?.synchronize()
                close()
                guard isComplete, written >= current.file.size else {
                    throw InstallProblem.network
                }
                try finish(current, part)
            }
        } catch {
            fetcher.cancel()
            fail(error)
        }
    }

    private func open(_ part: URL, isContinued: Bool) throws {
        close()
        if !FileManager.default.fileExists(atPath: part.path) {
            // Whether that worked shows when the file is opened.
            _ = FileManager.default.createFile(atPath: part.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: part)
        output = handle
        if isContinued {
            written = Int64(try handle.seekToEnd())
        } else {
            // The server begins anew, so what is there is of no use.
            try handle.truncate(atOffset: 0)
            written = 0
        }
    }

    private func finish(_ current: Wanted, _ part: URL) throws {
        try store.accept(part, as: current.file, in: current.model)
        complete += current.file.size
        wanted.removeFirst()
        progress(0)
        next()
    }

    private func close() {
        try? output?.close()
        output = nil
    }

    /// Tells how far it is, once for every percent.
    private func progress(_ ofCurrent: Int64) {
        let now = total > 0 ? Int((complete + ofCurrent) * 100 / total) : 100
        if now != percent {
            percent = now
            publish(.active(percent: now, total: total))
        }
    }

    private func fail(_ error: Error) {
        close()
        wanted = []
        publish(.failed(Self.problem(of: error)))
    }

    /// Whatever goes wrong with a file that is not one of the named problems is the storage, or the lack of it.
    static func problem(of error: Error) -> InstallProblem {
        if let problem = error as? InstallProblem {
            return problem
        }
        let isFull = (error as? CocoaError)?.code == .fileWriteOutOfSpace || (error as? POSIXError)?.code == .ENOSPC
        return isFull ? .noSpace : .storage
    }

    private func publish(_ state: DownloadState) {
        self.state = state
        onState?(state)
    }
}

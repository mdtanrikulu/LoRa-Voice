import CryptoKit
import Foundation
import LoRaVoiceModel

#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// The model files of this phone, and the way to get them.
///
/// Writing and checking files and talking to servers happen on a queue of their own. How a download goes, and
/// what came of files that the user chose, is reported on the main thread.
final class PhoneModels: ModelShelf {
    var report: ((DownloadState) -> Void)?
    var reportTaking: ((TakingState) -> Void)?

    private let store: ModelStore
    private let installer: Installer
    private let queue = DispatchQueue(label: "com.loravoice.models", qos: .utility)

    init() {
        store = ModelStore(root: PhoneModels.root) { file in
            try PhoneModels.sha256(of: file)
        }
        installer = Installer(store: store, fetcher: HttpsFetcher(queue: queue))
        installer.onState = { [weak self] state in
            DispatchQueue.main.async {
                self?.report?(state)
            }
        }
    }

    func isInstalled(_ model: SpeechModel) -> Bool {
        store.isInstalled(model)
    }

    func directory(of model: SpeechModel) -> URL {
        store.directory(of: model)
    }

    func download(_ models: [SpeechModel]) {
        queue.async {
            self.installer.start(models)
        }
    }

    func take(_ files: [URL], for models: [SpeechModel]) {
        queue.async {
            var state = TakingState(isActive: true)
            for file in files {
                // What the user chose in the files of the phone is the app's to read only between these two.
                let isScoped = file.startAccessingSecurityScopedResource()
                do {
                    if try self.store.take(file, among: models) {
                        state.installed += 1
                    } else {
                        state.notRecognised += 1
                    }
                } catch {
                    state.problem = error as? InstallProblem ?? .storage
                }
                if isScoped {
                    file.stopAccessingSecurityScopedResource()
                }
                self.tell(state)
            }
            state.isActive = false
            self.tell(state)
        }
    }

    private func tell(_ state: TakingState) {
        DispatchQueue.main.async {
            self.reportTaking?(state)
        }
    }

    func cancelDownload() {
        queue.async {
            self.installer.cancel()
        }
    }

    func delete(_ model: SpeechModel) {
        try? store.delete(model)
    }

    /// Where the models are: with the files of the app that the user does not see. They can be downloaded again,
    /// so a backup is no place for them.
    private static let root: URL = {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        var directory = support.appendingPathComponent("models", isDirectory: true)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? directory.setResourceValues(values)
        return directory
    }()

    /// The SHA-256 of a file, in lower-case hexadecimal.
    private static func sha256(of file: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var hash = SHA256()
        while let piece = try handle.read(upToCount: 1 << 20), !piece.isEmpty {
            hash.update(data: piece)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

/// Asks servers for files over HTTPS. It is used on one queue, and the phone calls it back on that queue, which
/// is what makes it safe to hand to the phone.
private final class HttpsFetcher: NSObject, Fetcher, URLSessionDataDelegate, @unchecked Sendable {
    private let queue: DispatchQueue
    private lazy var session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 30
        configuration.urlCache = nil
        let callbacks = OperationQueue()
        callbacks.underlyingQueue = queue
        callbacks.maxConcurrentOperationCount = 1
        return URLSession(configuration: configuration, delegate: self, delegateQueue: callbacks)
    }()
    private var task: URLSessionDataTask?
    private var offset: Int64 = 0
    private var report: ((FetchEvent) -> Void)?

    init(queue: DispatchQueue) {
        self.queue = queue
    }

    func fetch(_ url: URL, from offset: Int64, _ report: @escaping (FetchEvent) -> Void) {
        cancel()
        guard url.scheme == "https" else {
            return report(.ended(isComplete: false))
        }
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        // The size and the checksum are those of the file as it is, and not of a compressed one.
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if offset > 0 {
            request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range")
        }
        self.report = report
        self.offset = offset
        let task = session.dataTask(with: request)
        self.task = task
        task.resume()
    }

    func cancel() {
        report = nil
        task?.cancel()
        task = nil
    }

    private func end(isComplete: Bool) {
        let report = self.report
        self.report = nil
        task = nil
        report?(.ended(isComplete: isComplete))
    }

    func urlSession(
        _ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        guard dataTask === task else {
            return completionHandler(.cancel)
        }
        // 200 is all of the file. 206 is a part of it, which is of use if it begins where the file on the phone
        // ends.
        let answer = response as? HTTPURLResponse
        let isContinued = answer?.statusCode == 206
        let range = answer?.value(forHTTPHeaderField: "Content-Range") ?? ""
        guard answer?.statusCode == 200 || (isContinued && range.hasPrefix("bytes \(offset)-")) else {
            completionHandler(.cancel)
            return end(isComplete: false)
        }
        report?(.began(isContinued: isContinued))
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        if dataTask === task {
            report?(.bytes(data))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if task === self.task {
            end(isComplete: error == nil)
        }
    }

    func urlSession(
        _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void
    ) {
        // Only to where the connection is encrypted as well.
        completionHandler(request.url?.scheme == "https" ? request : nil)
    }
}

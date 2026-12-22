import Foundation

/// Why a model could not be installed.
public enum InstallProblem: Error, Equatable, Sendable {
    case noSpace

    /// The network or the server failed. What has arrived is kept, and the next attempt continues there.
    case network

    /// The content is not what the list of models describes. It has been deleted.
    case wrongContent

    /// A file could not be read or written.
    case storage
}

/// Where models live on the phone. A file gets its final name only after its size and checksum were found to be
/// right, so a file with that name is good.
///
/// It keeps nothing in memory, and can be asked from any thread. Only one thread at a time may change the files
/// of a model.
public struct ModelStore: Sendable {
    /// What the name of a file ends with while it is on its way.
    static let partSuffix = ".part"

    /// A completely full phone misbehaves.
    static let spaceToLeave: Int64 = 100 * 1024 * 1024

    public let root: URL
    private let freeSpace: @Sendable (URL) -> Int64
    private let checksum: @Sendable (URL) throws -> String

    /// - Parameters:
    ///   - root: the directory of the models. It is created when it is needed.
    ///   - freeSpace: the bytes that can still be written to a directory.
    ///   - checksum: the SHA-256 of the content of a file, in lower-case hexadecimal.
    public init(
        root: URL,
        freeSpace: @escaping @Sendable (URL) -> Int64 = ModelStore.freeSpace,
        checksum: @escaping @Sendable (URL) throws -> String
    ) {
        self.root = root
        self.freeSpace = freeSpace
        self.checksum = checksum
    }

    public func directory(of model: SpeechModel) -> URL {
        root.appendingPathComponent(model.name, isDirectory: true)
    }

    public func location(of file: ModelFile, in model: SpeechModel) -> URL {
        directory(of: model).appendingPathComponent(file.name)
    }

    /// The files of a model that are not there, or not what they should be.
    public func missing(of model: SpeechModel) -> [ModelFile] {
        model.files.filter { Self.size(of: location(of: $0, in: model)) != $0.size }
    }

    public func isInstalled(_ model: SpeechModel) -> Bool {
        missing(of: model).isEmpty
    }

    /// Deletes a model and everything half downloaded of it.
    public func delete(_ model: SpeechModel) throws {
        let directory = directory(of: model)
        guard FileManager.default.fileExists(atPath: directory.path) else {
            return
        }
        do {
            try FileManager.default.removeItem(at: directory)
        } catch {
            throw InstallProblem.storage
        }
    }

    /// Copies a file that the user chose and keeps it if it is a file of one of these models. Its size and its
    /// checksum tell which one, since browsers and messengers change names. Returns whether it was one.
    public func take(_ file: URL, among models: [SpeechModel]) throws -> Bool {
        let size = Self.size(of: file)
        let sameSize = models.flatMap { model in model.files.filter { $0.size == size }.map { (model, $0) } }
        guard !sameSize.isEmpty else {
            // Nothing of that size is wanted, which is known without copying it.
            return false
        }
        try requireSpace(for: size)
        let part = root.appendingPathComponent("import" + Self.partSuffix)
        try? FileManager.default.removeItem(at: part)
        let found: String
        do {
            try FileManager.default.copyItem(at: file, to: part)
            found = try checksum(part)
        } catch {
            try? FileManager.default.removeItem(at: part)
            throw InstallProblem.storage
        }
        guard let (model, known) = sameSize.first(where: { $0.1.sha256 == found }) else {
            try? FileManager.default.removeItem(at: part)
            return false
        }
        let place = location(of: known, in: model)
        do {
            try FileManager.default.createDirectory(at: directory(of: model), withIntermediateDirectories: true)
            // A file of another size may be in its place. Within the directory of the models, moving is one step.
            try? FileManager.default.removeItem(at: place)
            try FileManager.default.moveItem(at: part, to: place)
        } catch {
            try? FileManager.default.removeItem(at: part)
            throw InstallProblem.storage
        }
        return true
    }

    // MARK: - For whoever installs

    /// Where a file is while it is on its way, in a directory that is there.
    func part(of file: ModelFile, in model: SpeechModel) throws -> URL {
        do {
            try FileManager.default.createDirectory(at: directory(of: model), withIntermediateDirectories: true)
        } catch {
            throw InstallProblem.storage
        }
        return directory(of: model).appendingPathComponent(file.name + Self.partSuffix)
    }

    func requireSpace(for bytes: Int64) throws {
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        if freeSpace(root) < bytes + Self.spaceToLeave {
            throw InstallProblem.noSpace
        }
    }

    /// Gives a file that has arrived its name, if it is what the list of models describes. If it is not, it is
    /// deleted.
    func accept(_ part: URL, as file: ModelFile, in model: SpeechModel) throws {
        let found: String
        do {
            found = try checksum(part)
        } catch {
            throw InstallProblem.storage
        }
        guard Self.size(of: part) == file.size, found == file.sha256 else {
            try? FileManager.default.removeItem(at: part)
            throw InstallProblem.wrongContent
        }
        let place = location(of: file, in: model)
        do {
            // A file of another size may be in its place. Within one directory, moving is one step.
            try? FileManager.default.removeItem(at: place)
            try FileManager.default.moveItem(at: part, to: place)
        } catch {
            throw InstallProblem.storage
        }
    }

    /// The size of a file in bytes, or 0 if there is none.
    static func size(of file: URL) -> Int64 {
        let attributes = try? FileManager.default.attributesOfItem(atPath: file.path)
        return (attributes?[.size] as? NSNumber)?.int64Value ?? 0
    }

    /// The bytes that can still be written to a directory, or 0 if the phone does not tell.
    public static func freeSpace(in directory: URL) -> Int64 {
        let attributes = try? FileManager.default.attributesOfFileSystem(forPath: directory.path)
        return (attributes?[.systemFreeSize] as? NSNumber)?.int64Value ?? 0
    }
}

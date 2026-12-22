import Foundation

/// A thread that does one thing after another, for the calls of the engine: they block for seconds, and the
/// engine needs more room on the stack than the threads that a phone hands out by itself have.
///
/// The thread ends when nobody holds the worker any more, after what was handed in.
public final class Worker: @unchecked Sendable {
    /// What the worker and its thread share. The thread holds this and not the worker, which could not end
    /// otherwise.
    private final class Queue {
        let condition = NSCondition()
        var jobs: [() -> Void] = []
        var isEnding = false
    }

    private let queue = Queue()

    /// - Parameter stackSize: in bytes. The threads of an iPhone get half a megabyte unless told otherwise.
    public init(name: String, stackSize: Int = 4 << 20) {
        let thread = Thread { [queue] in
            while true {
                queue.condition.lock()
                while queue.jobs.isEmpty, !queue.isEnding {
                    queue.condition.wait()
                }
                guard !queue.jobs.isEmpty else {
                    queue.condition.unlock()
                    return
                }
                let job = queue.jobs.removeFirst()
                queue.condition.unlock()
                job()
            }
        }
        thread.name = name
        thread.stackSize = stackSize
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    deinit {
        queue.condition.lock()
        queue.isEnding = true
        queue.condition.signal()
        queue.condition.unlock()
    }

    /// Does this after everything that was handed in before.
    public func run(_ job: @escaping () -> Void) {
        queue.condition.lock()
        queue.jobs.append(job)
        queue.condition.signal()
        queue.condition.unlock()
    }
}

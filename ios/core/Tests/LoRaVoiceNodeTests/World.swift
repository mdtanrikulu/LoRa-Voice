/// Virtual time for tests: nothing happens unless a test lets time pass, and everything happens in a fixed order.
final class World {
    private struct Task {
        let at: Int64
        let number: Int
        let run: () -> Void
    }

    private(set) var now: Int64 = 0
    private var tasks: [Task] = []
    private var lastTask = 0

    /// Runs something after a delay, or as soon as time is given if there is none.
    func after(_ delay: Int64 = 0, _ run: @escaping () -> Void) {
        at(now + delay, run)
    }

    func at(_ time: Int64, _ run: @escaping () -> Void) {
        lastTask += 1
        tasks.append(Task(at: max(time, now), number: lastTask, run: run))
    }

    /// Runs what is due now, and what that leads to at once.
    func settle() {
        run { $0 <= self.now }
    }

    /// Lets time pass, and runs what is due before the end of it. What is due at the end itself waits for
    /// ``settle()`` or more time.
    func advance(by delay: Int64) {
        let end = now + delay
        run { $0 < end }
        now = end
    }

    private func run(_ isDue: (Int64) -> Bool) {
        while true {
            let due = tasks.indices.filter { isDue(tasks[$0].at) }
            guard let next = due.min(by: { (tasks[$0].at, tasks[$0].number) < (tasks[$1].at, tasks[$1].number) }) else {
                return
            }
            let task = tasks.remove(at: next)
            now = max(now, task.at)
            task.run()
        }
    }
}

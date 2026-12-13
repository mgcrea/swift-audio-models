import Foundation

/// Where MLX work waits while the GPU is unavailable: an iOS app in the background, which
/// Metal refuses and MLX cannot survive (a failed command buffer throws a C++ exception from
/// Metal's completion handler, outside any MLX call, and terminates the process). Every MLX
/// product here calls it between submissions.
package enum GPUGate {
  /// Throws when the work is cancelled, and waits while `gpuAvailable` is false, checking
  /// every `interval`. It blocks `MLXQueue` while it waits, which is the point: no other MLX
  /// work may run then either. Nil means always available (a Mac, or an app with no
  /// background mode).
  ///
  /// `cancelled` is how work run by `MLXQueue.run` learns of a cancellation: that work runs
  /// in a dispatch block, outside any task, where `Task.checkCancellation()` never throws.
  /// Nil checks the current task, which is right on an actor running on the queue.
  package static func wait(
    until gpuAvailable: (@Sendable () -> Bool)?, every interval: TimeInterval = 0.25,
    cancelled: CancellationFlag? = nil
  ) throws {
    func check() throws {
      if let cancelled {
        if cancelled.isSet { throw CancellationError() }
      } else {
        try Task.checkCancellation()
      }
    }
    try check()
    guard let gpuAvailable else { return }
    while !gpuAvailable() {
      Thread.sleep(forTimeInterval: interval)
      try check()
    }
  }
}

/// A cancellation that crosses from a task into a dispatch block: `MLXQueue.run(cancellable:)`
/// sets it when the awaiting task is cancelled, and the block reads it at each `GPUGate`.
package final class CancellationFlag: @unchecked Sendable {
  private let lock = NSLock()
  private var value = false

  package init() {}

  package var isSet: Bool { lock.withLock { value } }

  package func set() { lock.withLock { value = true } }
}

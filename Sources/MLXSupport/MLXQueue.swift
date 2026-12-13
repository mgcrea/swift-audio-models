import Foundation

/// The one serial queue every MLX operation in the process runs on, whichever product starts
/// it: the speech synthesizer's and the Cohere engine's actors take it as their executor.
///
/// mlx-swift 0.31.6 can deadlock a compiled function against `eval` when two tasks run MLX at
/// once (#461), so a queue per product would not do: a transcription beside a synthesis, or
/// one loading beside another's run, would run MLX at once.
package enum MLXQueue {
  package static let queue = DispatchSerialQueue(label: "swift-audio-models.MLX")

  /// Runs `work` on the queue, for MLX work that happens before an actor exists.
  package static func run<T>(_ work: @escaping @Sendable () throws -> sending T) async throws -> T {
    try await withCheckedThrowingContinuation { continuation in
      queue.async {
        do { continuation.resume(returning: try work()) } catch {
          continuation.resume(throwing: error)
        }
      }
    }
  }

  /// Runs `work` on the queue with a flag set when the awaiting task is cancelled, for work
  /// that waits at `GPUGate`: a dispatch block cannot see the task's cancellation otherwise.
  package static func run<T>(
    cancellable work: @escaping @Sendable (CancellationFlag) throws -> sending T
  ) async throws -> T {
    let flag = CancellationFlag()
    return try await withTaskCancellationHandler {
      try await run { try work(flag) }
    } onCancel: {
      flag.set()
    }
  }
}

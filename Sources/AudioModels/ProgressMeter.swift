import Foundation

/// Turns an SDK's fractions into bytes of the whole download, for an `SDKFetcher` to report.
/// One install may make several SDK calls (FluidAudio's ASR loader makes one per model), each
/// reporting from zero again, so the bar never goes back: the installer shows what this
/// reports, as it comes. Package access: each SDK's fetcher uses it, no app does.
package final class ProgressMeter: @unchecked Sendable {
  private let total: Int64
  private let onReport: @Sendable (_ received: Int64, _ total: Int64) -> Void
  /// Held across `onReport` too, so reports from an SDK's several queues reach the installer
  /// in order.
  private let lock = NSLock()
  private var received: Int64 = 0

  package init(
    total: Int64, report: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void
  ) {
    self.total = total
    self.onReport = report
  }

  package func report(_ fraction: Double) {
    let clamped = fraction.isFinite ? min(max(fraction, 0), 1) : 0
    lock.withLock {
      received = max(received, Int64(clamped * Double(total)))
      onReport(received, total)
    }
  }

  /// The last report, once the download is done: the whole of it.
  package func finish() {
    lock.withLock {
      received = total
      onReport(total, total)
    }
  }
}

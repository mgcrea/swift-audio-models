import Foundation

/// The one threshold of Cadence's `PipelineTuning` an engine here reads. 16 kHz mono Float32
/// is 64 KB a second, so an hour of it is 230 MB resident and three hours 690 MB, and a
/// diarizer may hold its own copy at the same time.
enum PipelineTuning {
  /// Above this, Parakeet streams the file from disk instead of loading it whole.
  static let diskBackedThreshold: TimeInterval = 10 * 60
}

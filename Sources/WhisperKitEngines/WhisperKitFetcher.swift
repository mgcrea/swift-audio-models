import AudioModels
import Foundation
import WhisperKit

/// Downloads Whisper with WhisperKit's own Hub client, at the entry's pinned commits, into the
/// folder the installer stages. The folder is a Hub download base to WhisperKit: each
/// repository lands in it as `models/<owner>/<repo>`, the layout its loaders search, so the
/// engine loads from there without a download.
///
/// Not `WhisperKit.download`, which takes no revision and reads `main`, where the files can
/// change under a shipped app.
public struct WhisperKitFetcher: SDKFetcher {
  /// The key an app registers this fetcher under, and the Whisper entry's `SDKSource.sdk`.
  public static let sdk = "whisperkit"

  public init() {}

  /// The variant's folder from the model repository, then the tokenizer's three files from
  /// OpenAI's. Progress is the model snapshot's fraction of the whole: the tokenizer, under
  /// 3 MB, lands at its end.
  public func fetch(
    _ source: SDKSource, into folder: URL,
    progress: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void
  ) async throws {
    guard WhisperModel.isWhisper(source) else {
      throw ModelInstallError.notDownloadable(source.pins[0].repo)
    }
    let hub = HubApiWrapper(downloadBase: folder)
    let meter = ProgressMeter(total: source.bytes, report: progress)
    let model = source.pins[0]
    let tokenizer = source.pins[1]
    _ = try await hub.snapshot(
      from: HubApiWrapper.Repo(id: model.repo, type: .models), revision: model.revision,
      matching: ["\(WhisperModel.variant)/*"]
    ) { meter.report($0.fractionCompleted) }
    try Task.checkCancellation()
    _ = try await hub.snapshot(
      from: HubApiWrapper.Repo(id: tokenizer.repo, type: .models), revision: tokenizer.revision,
      matching: WhisperModel.tokenizerFiles)
    try Task.checkCancellation()
    meter.finish()
  }

  /// The three compiled models and the tokenizer. Without `tokenizer.json` where WhisperKit
  /// looks, its loader downloads one from the Hub, from `main`, inside the first
  /// transcription, whatever `download` says.
  public func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    Self.isComplete(source, at: folder)
  }

  /// The same, without a fetcher, for the engine's check before it loads.
  static func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    guard WhisperModel.isWhisper(source) else { return false }
    let files = FileManager.default
    let variant = folder.appending(path: WhisperModel.variantPath, directoryHint: .isDirectory)
    let tokenizer = folder.appending(path: "\(WhisperModel.tokenizerPath)/tokenizer.json")
    return WhisperModel.compiledModels.allSatisfy {
      files.fileExists(atPath: variant.appending(path: $0).path)
    } && files.fileExists(atPath: tokenizer.path)
  }
}

/// Turns the Hub's fractions into bytes of the whole download, and never goes back: the
/// installer shows what this reports, as it comes. FluidAudioEngines' meter, mirrored rather
/// than shared, since neither product links the other.
final class ProgressMeter: @unchecked Sendable {
  private let total: Int64
  private let onReport: @Sendable (_ received: Int64, _ total: Int64) -> Void
  /// Held across `onReport` too, so reports from the Hub's queues reach the installer in
  /// order.
  private let lock = NSLock()
  private var received: Int64 = 0

  init(total: Int64, report: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void) {
    self.total = total
    self.onReport = report
  }

  func report(_ fraction: Double) {
    let clamped = fraction.isFinite ? min(max(fraction, 0), 1) : 0
    lock.withLock {
      received = max(received, Int64(clamped * Double(total)))
      onReport(received, total)
    }
  }

  /// The last report, once the download is done: the whole of it.
  func finish() {
    lock.withLock {
      received = total
      onReport(total, total)
    }
  }
}

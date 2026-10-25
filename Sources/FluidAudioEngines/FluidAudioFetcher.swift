import AudioModels
import FluidAudio
import Foundation

/// Has FluidAudio download one of its models, at the entry's pinned commit, into the folder the
/// installer stages. The folder is a models root to FluidAudio: each model lands in it under
/// FluidAudio's own folder name, with the markers its loaders read, so the engines load it from
/// there without a download.
public struct FluidAudioFetcher: SDKFetcher {
  /// The key an app registers this fetcher under, and every FluidAudio entry's `SDKSource.sdk`.
  public static let sdk = "fluidaudio"

  /// FluidAudio's overrides are one unguarded dictionary for the whole process; fetchers made
  /// on several threads at once take turns writing it.
  private static let pinning = NSLock()

  /// Pins every FluidAudio repository to its entry's commit, for the whole process: FluidAudio
  /// downloads from `main` otherwise, where the files can change under a shipped app. Overrides
  /// the app set for other repositories are kept.
  ///
  /// Writes only a pin that is not there yet. FluidAudio reads the overrides without a lock on
  /// every hub load, so a write while another model loads is a data race; once the first
  /// fetcher has pinned them, making another writes nothing.
  public init() {
    Self.pinning.withLock {
      for pin in FluidAudioModel.entries.flatMap({ $0.sdk?.pins ?? [] })
      where ModelRegistry.revisionOverrides[pin.repo] != pin.revision {
        ModelRegistry.revisionOverrides[pin.repo] = pin.revision
      }
    }
  }

  /// Cadence's install, into `folder` rather than a models root of the app's. Each loader is
  /// the SDK's only entry point that downloads exactly this model and writes the markers
  /// `isComplete` reads; the diarizers' also load the models, which are discarded here.
  public func fetch(
    _ source: SDKSource, into folder: URL,
    progress: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void
  ) async throws {
    guard let model = FluidAudioModel.of(source) else {
      throw ModelInstallError.notDownloadable(source.pins[0].repo)
    }
    let meter = ProgressMeter(total: source.bytes, report: progress)
    let handler: ProgressHandler = { meter.report($0.fractionCompleted) }
    switch model {
    case .asr(let version, let precision):
      // The ASR loader takes the model's own folder, which must carry FluidAudio's name: it
      // looks for the files beside it, in the folder of that name.
      try await AsrModels.download(
        to: folder.appending(path: model.folderName, directoryHint: .isDirectory),
        version: version, encoderPrecision: precision, progressHandler: handler)
    case .pyannote:
      // Takes the models root and appends the repository's folder itself.
      _ = try await OfflineDiarizerModels.load(from: folder, progressHandler: handler)
    case .nemotron(let config):
      _ = try await Nemotron3Models.loadFromHuggingFace(
        config: config, cacheDirectory: folder, progressHandler: handler)
    }
    try Task.checkCancellation()
    meter.finish()
  }

  /// Cadence's `isInstalled`, at `folder`: what each loader needs to run without downloading
  /// again, markers included, since a loader that finds a marker wrong deletes the folder and
  /// downloads it again inside the first transcription, with no progress shown.
  public func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    Self.isComplete(source, at: folder)
  }

  /// The same, without a fetcher: making one writes FluidAudio's overrides, which an engine
  /// checking its folder must not do while another engine loads.
  static func isComplete(_ source: SDKSource, at folder: URL) -> Bool {
    guard let model = FluidAudioModel.of(source) else { return false }
    let directory = folder.appending(path: model.folderName, directoryHint: .isDirectory)
    switch model {
    case .asr(let version, let precision):
      return AsrModels.modelsExist(at: directory, version: version, encoderPrecision: precision)
    case .pyannote:
      // FluidAudio's list, which has `plda-parameters.json` beside the four compiled models:
      // the loader reads it last, after compiling them all.
      return Self.matchesRevision(at: directory, revision: source.pins[0].revision)
        && ModelNames.OfflineDiarizer.requiredModels.allSatisfy {
          FileManager.default.fileExists(atPath: directory.appending(path: $0).path)
        }
    case .nemotron(let config):
      return Self.nemotronIsCurrent(at: directory, config: config)
    }
  }

  /// Whether the folder was filled from `revision`. This mirrors FluidAudio's internal
  /// `ModelCache.matchesRevision`, marker name included: its loader deletes and downloads
  /// again a folder of a pinned repository whose marker is missing or names another commit.
  static func matchesRevision(at directory: URL, revision: String) -> Bool {
    let marker = directory.appending(path: ".fluidaudio-revision")
    guard let data = try? Data(contentsOf: marker) else { return revision == "main" }
    let stored = String(decoding: data, as: UTF8.self)
      .trimmingCharacters(in: .whitespacesAndNewlines)
    return stored == revision
  }

  /// The preset's bundle, the assets it reads, and the weights marker. The marker is the one
  /// that matters: FluidAudio writes it last, once a download is complete, and its loader
  /// deletes the whole folder when the marker is missing or names another checkpoint.
  static func nemotronIsCurrent(at directory: URL, config: Nemotron3Config) -> Bool {
    let files = FileManager.default
    let marker = directory.appending(path: ModelNames.Nemotron3.weightsVersionFile)
    let stored = (try? String(contentsOf: marker, encoding: .utf8))?
      .trimmingCharacters(in: .whitespacesAndNewlines)
    guard stored == ModelNames.Nemotron3.weightsVersion else { return false }
    let bundle = directory.appending(path: "\(config.hubSubdirectory)/\(config.modelFileName)")
    var assets = [ModelNames.Nemotron3.silenceEmbeddingFile]
    if config.splitGraph { assets.append(ModelNames.Nemotron3.preEncodeProjectionFile) }
    return files.fileExists(atPath: bundle.appending(path: "coremldata.bin").path)
      && assets.allSatisfy { files.fileExists(atPath: directory.appending(path: $0).path) }
  }
}

/// Turns FluidAudio's fractions into bytes of the whole download. One install makes several
/// FluidAudio calls (one per ASR model, two for the diarizer), each reporting from zero again,
/// so the bar never goes back: the installer shows what this reports, as it comes.
final class ProgressMeter: @unchecked Sendable {
  private let total: Int64
  private let onReport: @Sendable (_ received: Int64, _ total: Int64) -> Void
  /// Held across `onReport` too, so reports from FluidAudio's several queues reach the
  /// installer in order.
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

import AudioModels
import FluidAudio
import Foundation
import SpeechTranscription

/// pyannote Community-1 speaker diarization via FluidAudio's offline (VBx) pipeline, the
/// batch-quality path. Copied from Cadence's CadenceEngines at 3edbb15, loading only.
///
/// The concurrency shape here is not the obvious one, and the obvious ones do not compile.
/// `OfflineDiarizerManager` is a non-`Sendable` `final class` whose `process` is
/// `nonisolated async`. That combination means:
///
/// - A plain `actor` fails: calling a `nonisolated async` method on actor-isolated
///   non-`Sendable` state *sends* the receiver out of the actor, which Swift 6 rejects as a
///   data race.
/// - A `DispatchQueue` as the isolation domain fails too, and would be wrong anyway: `process`
///   is already `async`, so the SDK owns its own threading and there is no blocking call to
///   keep off the cooperative pool.
///
/// So the actor owns the *lifecycle* (one prepare, serialized), and the calls into the SDK
/// happen from `nonisolated` helpers where no isolation boundary is crossed at all.
/// `ManagerBox` carries the manager across that hop.
public actor FluidDiarizerEngine: DiarizationEngine {

  public nonisolated let descriptor: EngineDescriptor

  private let entry: ModelEntry
  private let speakerCount: SpeakerCountHint
  private let threshold: Double?
  private let folder: URL
  private var box: ManagerBox?

  /// Sound because the actor hands this out one caller at a time and the manager is written
  /// once, during `prepare()`. FluidAudio makes the same bet internally: its own `models`
  /// field is `nonisolated(unsafe)` with the same write-once justification.
  private struct ManagerBox: @unchecked Sendable {
    let manager: OfflineDiarizerManager
  }

  /// `folder` is the installed folder, a FluidAudio models root. `speakerCount` and
  /// `threshold` are baked into the pipeline's configuration here, so an engine serves one
  /// hint: a request's own `speakerCount` is not read.
  public init(
    entry: ModelEntry, folder: URL, speakerCount: SpeakerCountHint = .automatic,
    threshold: Double? = nil, descriptor: EngineDescriptor? = nil
  ) throws {
    guard case .pyannote? = FluidAudioModel.of(entry) else {
      throw FluidAudioEngineError.wrongModel(entry.id)
    }
    self.descriptor = descriptor ?? EngineDescriptor(entry: entry)
    self.entry = entry
    self.speakerCount = speakerCount
    self.threshold = threshold
    self.folder = folder
  }

  /// Loads the models from `folder`, after checking every file and the revision marker are
  /// there, which rules out a download of anything missing.
  ///
  /// It does not rule out every download. A folder whose files are all present but fail to
  /// load in Core ML (truncated, or corrupted on disk) is purged and downloaded again by
  /// FluidAudio's hub loader, its corrupted-cache path: the one way this engine can reach the
  /// network.
  public func prepare() async throws {
    _ = try await prepared()
  }

  public func diarize(_ request: DiarizationRequest) async throws -> DiarizationOutput {
    let box = try await prepared()

    let started = Date()
    let progress = request.progress
    let callback: @Sendable (Int, Int) -> Void = { done, total in
      guard total > 0 else { return }
      progress(Double(done) / Double(total))
    }

    let result = try await Self.process(box, audio: request.audio, callback: callback)
    progress(1)

    return DiarizationOutput(
      turns: FluidTypeBridge.turns(result.segments),
      speakerCentroids: result.speakerDatabase ?? [:],
      processingTime: Date().timeIntervalSince(started),
      descriptor: descriptor
    )
  }

  /// The manager, loaded on first use. Explicitly, and not left to `process(_ url:)`'s
  /// self-preparation, which would download the models in the middle of what the user
  /// believes is transcription, with no progress shown and no way to cancel it. Not
  /// `prepareModels(directory:)` either: on a failed load it deletes the folder and
  /// downloads it again.
  private func prepared() async throws -> ManagerBox {
    if let box { return box }
    try FluidAudioFolder.requireInstalled(entry, in: folder)
    let box = ManagerBox(
      manager: OfflineDiarizerManager(config: Self.config(for: speakerCount, threshold: threshold))
    )
    try await Self.loadModels(box, root: folder)
    self.box = box
    return box
  }

  // MARK: - Nonisolated SDK calls

  /// `load(from:)` takes the models root and finds the repository's folder in it itself.
  private nonisolated static func loadModels(_ box: ManagerBox, root: URL) async throws {
    let models = try await OfflineDiarizerModels.load(from: root)
    box.manager.initialize(models: models)
  }

  private nonisolated static func process(
    _ box: ManagerBox,
    audio: SpeechTranscription.AudioSource,
    callback: @escaping @Sendable (Int, Int) -> Void
  ) async throws -> DiarizationResult {
    switch audio {
    case .file(let url):
      try await box.manager.process(url, progressCallback: callback)
    case .samples(let samples, _):
      try await box.manager.process(audio: samples, progressCallback: callback)
    }
  }

  /// - Note: `.between` is mapped for completeness, but on FluidAudio 0.15.5 it did not do
  ///   what its name says: the result was always `max`, whatever `min` held, because the
  ///   constraint check compares against VBx's nominal component count rather than the
  ///   speaker count the pipeline goes on to report. `.exactly` is the only hint that
  ///   behaves.
  private static func config(for hint: SpeakerCountHint, threshold: Double?)
    -> OfflineDiarizerConfig
  {
    var config: OfflineDiarizerConfig =
      switch hint {
      case .automatic: .default
      case .exactly(let n): .default.withSpeakers(exactly: n)
      case .between(let min, let max): .default.withSpeakers(min: min, max: max)
      }
    if let threshold {
      config.clustering.threshold = threshold
    }
    return config
  }
}

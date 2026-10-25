import AudioModels
import FluidAudio
import Foundation
import SpeechTranscription

/// NVIDIA Nemotron 3 Diarization via FluidAudio's Core ML port: an end-to-end model that
/// emits per-frame activity for up to eight speakers, so two voices can be active at once,
/// which the clustering pipeline in `FluidDiarizerEngine` cannot express. Copied from
/// Cadence's CadenceEngines at 3edbb15, loading only, in the preset its entry names.
///
/// What it gives up against pyannote:
///
/// - `speakerCentroids` is always empty. The model has no speaker embeddings.
/// - `speakerCount` is ignored. The model has eight fixed output slots and no clustering step
///   for a hint to constrain; a recording with more than eight voices loses the rest.
/// - Its download is 200 MB against pyannote's 22 MB.
///
/// `Nemotron3Diarizer` is a non-`Sendable` class with a synchronous `processComplete`, so
/// unlike `FluidDiarizerEngine` there is no `async` SDK call to hop out of the actor for: the
/// actor owns it and calls it directly. The call blocks the actor for the whole file, which at
/// several hundred times real time is under ten seconds for an hour, and reports no progress.
public actor NemotronDiarizerEngine: DiarizationEngine {

  public nonisolated let descriptor: EngineDescriptor

  private let entry: ModelEntry
  private let config: Nemotron3Config
  private let folder: URL
  private var diarizer: Nemotron3Diarizer?

  /// `folder` is the installed folder, a FluidAudio models root.
  public init(entry: ModelEntry, folder: URL, descriptor: EngineDescriptor? = nil) throws {
    guard case .nemotron(let config)? = FluidAudioModel.of(entry) else {
      throw FluidAudioEngineError.wrongModel(entry.id)
    }
    self.descriptor = descriptor ?? EngineDescriptor(entry: entry)
    self.entry = entry
    self.config = config
    self.folder = folder
  }

  public func prepare() async throws {
    _ = try await prepared()
  }

  public func diarize(_ request: DiarizationRequest) async throws -> DiarizationOutput {
    let diarizer = try await prepared()

    let samples = try Self.samples(for: request.audio)
    let started = Date()
    let (probabilities, frameCount) = try diarizer.processComplete(samples)
    let segments = Nemotron3Diarizer.segments(
      probabilities: probabilities, frameCount: frameCount,
      numSpeakers: config.numSpeakers, frameSeconds: config.outputFrameSeconds
    )
    request.progress(1)

    return DiarizationOutput(
      turns: segments.map {
        DiarizedTurn(
          speakerKey: "S\($0.speakerIndex + 1)",
          start: TimeInterval($0.startSeconds),
          end: TimeInterval($0.endSeconds)
        )
      },
      processingTime: Date().timeIntervalSince(started),
      descriptor: descriptor
    )
  }

  /// The diarizer, loaded on first use. `loadFromHuggingFace` is the only loader that reads
  /// FluidAudio's hub layout (the preset's bundle in a subfolder, the assets at the root); on
  /// a folder whose bundle, assets and weights marker are all in place it loads without the
  /// network, which `requireInstalled` makes sure of first.
  private func prepared() async throws -> Nemotron3Diarizer {
    if let diarizer { return diarizer }
    try FluidAudioFolder.requireInstalled(entry, in: folder)
    let models = try await Nemotron3Models.loadFromHuggingFace(
      config: config, cacheDirectory: folder)
    let diarizer = Nemotron3Diarizer(config: config, models: models)
    self.diarizer = diarizer
    return diarizer
  }

  /// The model wants 16 kHz mono. Samples already in memory are resampled only when they say
  /// they are at another rate.
  private static func samples(for audio: SpeechTranscription.AudioSource) throws -> [Float] {
    switch audio {
    case .file(let url):
      return try AudioConverter().resampleAudioFile(url)
    case .samples(let samples, let rate) where rate > 0 && rate != 16_000:
      return try AudioConverter().resample(samples, from: Double(rate))
    case .samples(let samples, _):
      return samples
    }
  }
}

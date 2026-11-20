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
/// - The model has no speaker embeddings. Given pyannote's folder (`voiceFolder`), the engine
///   measures each speaker's voice itself with pyannote's embedding model, over the spans where
///   they talk alone (`SoloSpans`), so `speakerCentroids` are in the space pyannote's are.
///   Without it, or for a speaker who never talks alone for a second, there is none.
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
  private let voiceFolder: URL?
  private var diarizer: Nemotron3Diarizer?
  private var embedder: SpanVoiceEmbedder?
  private var embedderFailed = false

  /// `folder` is the installed folder, a FluidAudio models root. `voiceFolder` is where
  /// `ModelEntry.pyannoteDiarizer` is installed, if it is: its embedding model measures the
  /// speakers' voices.
  public init(
    entry: ModelEntry, folder: URL, voiceFolder: URL? = nil, descriptor: EngineDescriptor? = nil
  ) throws {
    guard case .nemotron(let config)? = FluidAudioModel.of(entry) else {
      throw FluidAudioEngineError.wrongModel(entry.id)
    }
    self.descriptor = descriptor ?? EngineDescriptor(entry: entry)
    self.entry = entry
    self.config = config
    self.folder = folder
    self.voiceFolder = voiceFolder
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
    let turns = segments.map {
      DiarizedTurn(
        speakerKey: "S\($0.speakerIndex + 1)",
        start: TimeInterval($0.startSeconds),
        end: TimeInterval($0.endSeconds)
      )
    }
    // A cancelled job has no use for up to 160 more predictions.
    let voices =
      Task.isCancelled
      ? [:] : await voiceEmbedder()?.voices(samples, spans: SoloSpans.spans(in: turns)) ?? [:]
    request.progress(1)

    return DiarizationOutput(
      turns: turns,
      speakerCentroids: voices,
      processingTime: Date().timeIntervalSince(started),
      descriptor: descriptor
    )
  }

  /// pyannote's embedding model, loaded on first use, or nil when there is no `voiceFolder`
  /// or it fails to load. Never a reason to fail the diarization: the turns are the job, and
  /// the voices are what the speaker library can do with them on top.
  ///
  /// A folder that is not complete is asked about again on the next file, since that check
  /// reads only the disk and pyannote may have been downloaded since. A load that fails on a
  /// complete folder is not retried by this engine: FluidAudio's loader answers a folder that
  /// will not load by deleting it and downloading it again, and doing that inside every
  /// Nemotron job, unseen, is worse than a library without these voices. A new engine, at the
  /// next launch or on another folder, tries again.
  private func voiceEmbedder() async -> SpanVoiceEmbedder? {
    if let embedder { return embedder }
    guard !embedderFailed, let voiceFolder,
      FluidAudioFolder.isInstalled(.pyannoteDiarizer, in: voiceFolder)
    else { return nil }
    guard let models = try? await OfflineDiarizerModels.load(from: voiceFolder),
      let embedder = try? SpanVoiceEmbedder(models: models)
    else {
      embedderFailed = true
      return nil
    }
    self.embedder = embedder
    return embedder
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

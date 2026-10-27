import AVFoundation
import AudioModels
import CoreML
import FluidAudio
import Foundation
import SpeechTranscription

/// NVIDIA Parakeet TDT via FluidAudio, running on the Neural Engine. Copied from Cadence's
/// CadenceEngines at 3edbb15, loading only: the model comes from an installed folder and is
/// never downloaded here.
public actor ParakeetEngine: TranscriptionEngine {

  public nonisolated let descriptor: EngineDescriptor

  private let entry: ModelEntry
  private let model: FluidAudioModel
  private let version: AsrModelVersion
  private let precision: ParakeetEncoderPrecision
  private let languages: Set<LanguageCode>
  private let folder: URL
  private let manager: AsrManager
  private var loaded = false

  /// `folder` is the installed folder, a FluidAudio models root: the installer's
  /// `installed(for:)`, or a `FluidAudioFolder`. The entry says which Parakeet it is.
  public init(entry: ModelEntry, folder: URL, descriptor: EngineDescriptor? = nil) throws {
    guard let model = FluidAudioModel.of(entry), case .asr(let version, let precision) = model
    else { throw FluidAudioEngineError.wrongModel(entry.id) }
    self.descriptor = descriptor ?? EngineDescriptor(entry: entry)
    self.entry = entry
    self.model = model
    self.version = version
    self.precision = precision
    self.languages = Self.languages(of: version)
    self.folder = folder

    // `melChunkContext` prepends one encoder frame of mel context to every non-first chunk.
    // It fixes all-blank predictions at chunk boundaries on long English audio, but on the v3
    // multilingual model that same shift drags the SOS-primed TDT decoder back to its
    // English-biased prior: FluidAudio issue #594, which shows up as long non-English
    // recordings silently drifting into English partway through. Off for the whole v3
    // family, on everywhere else.
    //
    // The family, not `.v3`: Ultra is v3 re-trained, with the same decoder and the same
    // failure. Keyed to `.v3` alone it would get the context and nothing would say so.
    // Measured on 337 minutes of stitched LibriSpeech, the context on raises v3's long-form
    // WER from 2.89 % to 3.24 %, so it is no help on English either.
    self.manager = AsrManager(config: Self.config(for: version))
  }

  /// The languages a version transcribes, which detection keeps to when the caller expects
  /// none. v2 is English only; the package's other three Parakeets are the v3 family, trained
  /// on v3's 25 languages.
  static func languages(of version: AsrModelVersion) -> Set<LanguageCode> {
    version == .v2 ? [.english] : LanguageCode.parakeetV3
  }

  /// The decoder configuration for one model version. Separate so the v3-family rule above
  /// is testable without building a manager.
  static func config(for version: AsrModelVersion) -> ASRConfig {
    ASRConfig(melChunkContext: !version.isV3Family)
  }

  public func prepare() async throws {
    guard !loaded else { return }
    try FluidAudioFolder.requireInstalled(entry, in: folder)
    // `loadLocal` takes the model's own folder, under FluidAudio's name for it, and reads
    // only what is there: unlike `downloadAndLoad`, a missing file fails here rather than
    // being fetched.
    let directory = folder.appending(path: model.folderName, directoryHint: .isDirectory)
    let models = try AsrModels.loadLocal(
      from: directory, version: version, encoderPrecision: precision)
    try await manager.loadModels(models)
    loaded = true
  }

  public func transcribe(_ request: TranscriptionRequest) async throws -> TranscriptionOutput {
    try await prepare()

    // A fresh decoder state per file. Reusing one across a batch bleeds the tail context of
    // file N into the head of file N+1: the failure looks like the second recording opening
    // mid-sentence in the first one's voice, and it only appears once you process more than
    // one file.
    var state = TdtDecoderState.make(decoderLayers: await manager.decoderLayerCount)

    // Acquire the stream BEFORE starting transcription. The getter is an `async` property on
    // the actor, so taking it afterwards races the run and silently drops every tick until
    // the consumer attaches.
    let stream = await manager.transcriptionProgressStream
    let progress = request.progress
    let pump = Task {
      for try await fraction in stream { progress(fraction) }
    }
    defer { pump.cancel() }

    let language =
      FluidTypeBridge.language(request.languageHint)
      ?? FluidTypeBridge.scriptFilter(for: request.expectedLanguages)
    let result: ASRResult

    switch request.audio {
    case .file(let url):
      // Above the threshold, stream from disk. An hour of 16 kHz mono Float32 is 230 MB
      // resident and a three-hour file is 690 MB, doubled if diarization is holding its own
      // copy at the same time.
      if try Self.duration(of: url) > PipelineTuning.diskBackedThreshold {
        result = try await manager.transcribeDiskBacked(
          url, decoderState: &state, language: language)
      } else {
        result = try await manager.transcribe(url, decoderState: &state, language: language)
      }
    case .samples(let samples, _):
      result = try await manager.transcribe(samples, decoderState: &state, language: language)
    }

    progress(1)

    let words = FluidTypeBridge.words(fromTokens: result.tokenTimings)

    return TranscriptionOutput(
      text: result.text,
      words: words,
      segments: FluidTypeBridge.words(fromRawTokens: result.tokenTimings),
      confidence: result.confidence,
      audioDuration: Self.duration(of: request.audio, result: result, words: words),
      processingTime: result.processingTime,
      detectedLanguage: LanguageDetection.resolved(
        hint: request.languageHint, text: result.text, expected: request.expectedLanguages,
        supported: languages),
      descriptor: descriptor
    )
  }

  /// `ASRResult.duration` cannot be trusted.
  ///
  /// FluidAudio 0.15.5 returned 0 from the file-based paths on any audio long enough to be
  /// chunked (>15 s), while returning correct word timings, so the field is wrong exactly
  /// when the recording is long enough to matter. Reading the container header is cheap and
  /// authoritative; the word extent is the last resort and is never zero when there is
  /// anything to show.
  private static func duration(
    of audio: SpeechTranscription.AudioSource,
    result: ASRResult,
    words: [TimedWord]
  ) -> TimeInterval {
    switch audio {
    case .file(let url):
      if let measured = try? duration(of: url), measured > 0 { return measured }
    case .samples(let samples, let sampleRate) where sampleRate > 0:
      return TimeInterval(samples.count) / TimeInterval(sampleRate)
    case .samples:
      break
    }
    if result.duration > 0 { return result.duration }
    return words.last?.end ?? 0
  }

  /// Duration without decoding the file. `AVAudioFile` reads only the header.
  static func duration(of url: URL) throws -> TimeInterval {
    let file = try AVAudioFile(forReading: url)
    guard file.processingFormat.sampleRate > 0 else { return 0 }
    return Double(file.length) / file.processingFormat.sampleRate
  }
}

extension ParakeetEngine {

  /// Whether Parakeet can be kept to `languages`, which it can only do when every one of them
  /// is a language FluidAudio knows and they all share a script.
  ///
  /// Keeping Parakeet to a set of languages drops decoder candidates in other scripts and
  /// nothing more (see `TranscriptionRequest.expectedLanguages`), so French and English can be
  /// kept off Cyrillic but French and Russian cannot be kept to at all: the filter would erase
  /// one of them, and the engine leaves decoding free instead. Ask before offering the choice,
  /// so a mixed set does not look kept when it is not. An empty set is false: there is nothing
  /// to keep to.
  public static func canKeep(to languages: Set<LanguageCode>) -> Bool {
    FluidTypeBridge.scriptFilter(for: languages) != nil
  }
}

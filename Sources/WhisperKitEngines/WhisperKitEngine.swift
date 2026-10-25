import AVFoundation
import AudioModels
import Foundation
import SpeechTranscription
import WhisperKit

/// OpenAI Whisper via WhisperKit, running on the Neural Engine. Copied from Cadence's
/// CadenceEngines at 3edbb15, loading only: the model comes from an installed folder and is
/// never downloaded here.
public actor WhisperKitEngine: TranscriptionEngine {

  public nonisolated let descriptor: EngineDescriptor

  private let entry: ModelEntry
  private let source: SDKSource
  private let folder: URL
  private var whisperKit: WhisperKit?

  /// `folder` is the installed folder, a Hub download base: the installer's
  /// `installed(for:)`.
  public init(entry: ModelEntry, folder: URL, descriptor: EngineDescriptor? = nil) throws {
    guard let source = entry.sdk, WhisperModel.isWhisper(source) else {
      throw WhisperKitEngineError.wrongModel(entry.id)
    }
    self.descriptor =
      descriptor
      ?? EngineDescriptor(engineID: entry.id, modelID: entry.id, displayName: entry.displayName)
    self.entry = entry
    self.source = source
    self.folder = folder
  }

  /// Loads the model from `folder`, after checking every file the fetcher installs is there,
  /// tokenizer included, which rules out a download of anything missing.
  ///
  /// It does not rule out every download. A tokenizer file that is there but does not parse
  /// (truncated, or corrupted on disk) makes WhisperKit's `ModelUtilities.loadTokenizer` give
  /// up on the local copy and download the tokenizer from the Hub, from `main` rather than
  /// the pinned commit: the one way this engine can reach the network.
  public func prepare() async throws {
    guard whisperKit == nil else { return }
    // Before WhisperKit is built: its tokenizer loader downloads the tokenizer from the Hub,
    // from `main`, whatever `download` says, when a file it reads is missing.
    guard WhisperKitFetcher.isComplete(source, at: folder) else {
      throw WhisperKitEngineError.notInstalled(entry.displayName)
    }
    whisperKit = try await WhisperKit(Self.config(in: folder))
  }

  /// Everything from `folder`. `modelFolder` is the variant the fetcher downloaded, which
  /// WhisperKit then loads without looking for it; `tokenizerFolder` is the same folder, where
  /// it finds the tokenizer at `models/openai/whisper-large-v3`. `downloadBase` is set too, so
  /// nothing falls back to `Documents/huggingface`.
  static func config(in folder: URL) -> WhisperKitConfig {
    WhisperKitConfig(
      model: WhisperModel.variant,
      downloadBase: folder,
      modelFolder: folder.appending(path: WhisperModel.variantPath).path(percentEncoded: false),
      tokenizerFolder: folder,
      verbose: false,
      logLevel: .error,
      load: true,
      download: false
    )
  }

  public func transcribe(_ request: TranscriptionRequest) async throws -> TranscriptionOutput {
    try await prepare()
    guard let whisperKit else { throw WhisperKitEngineError.notLoaded }

    let started = Date()
    let samples = try Self.samples(for: request.audio)

    // Duration from the container where there is one. WhisperKit reports `inputAudioSeconds`
    // honestly, but the container is still the better source, and it is what the sample
    // count would otherwise have to approximate.
    let duration = Self.duration(of: request.audio, sampleCount: samples.count)

    // Segment discovery is the only fractional progress WhisperKit offers.
    // `TranscriptionCallback` carries decoded text and a window id but no denominator,
    // whereas a segment's `end` is absolute seconds into the recording, so the honest
    // fraction is how far through the audio the last confirmed segment reaches.
    let progress = request.progress
    let segmentCallback: SegmentDiscoveryCallback = { segments in
      guard duration > 0, let furthest = segments.map(\.end).max() else { return }
      progress(Double(furthest) / duration)
    }

    let results = try await whisperKit.transcribe(
      audioArray: samples,
      decodeOptions: try Self.decodeOptions(for: request.languageHint),
      segmentCallback: segmentCallback
    )
    progress(1)

    let merged = TranscriptionUtilities.mergeTranscriptionResults(results)

    return TranscriptionOutput(
      text: merged.text.trimmingCharacters(in: .whitespacesAndNewlines),
      words: Self.words(merged.allWords),
      segments: Self.segments(merged.segments),
      confidence: Self.confidence(merged.allWords),
      audioDuration: duration,
      processingTime: Date().timeIntervalSince(started),
      detectedLanguage: LanguageCode(merged.language),
      descriptor: descriptor
    )
  }

  // MARK: - Decoding

  /// Word timings are off by default, and so is language detection.
  ///
  /// Both defaults are silent rather than loud. `wordTimestamps: false` returns segments with
  /// `words == nil`, which leaves a caller aligning speakers nothing to join on and collapses
  /// the whole transcript into one speakerless turn: correct-looking text with no timings and
  /// no speakers.
  ///
  /// The language default is worse. `DecodingOptions` derives `detectLanguage` from
  /// `!usePrefillPrompt`, and `usePrefillPrompt` defaults to true, so a nil language means no
  /// detection, and the decoder then falls back to `Constants.defaultLanguageCode`, which is
  /// "en". Left alone, every hintless recording would be transcribed as though it were
  /// English, silently, including the 99 other languages this model is there to offer.
  /// Detection is therefore requested explicitly.
  static func decodeOptions(for hint: LanguageCode?) throws -> DecodingOptions {
    if let hint {
      return DecodingOptions(
        language: try language(hint),
        usePrefillPrompt: true,
        detectLanguage: false,
        wordTimestamps: true
      )
    }
    return DecodingOptions(
      language: nil,
      usePrefillPrompt: true,
      detectLanguage: true,
      wordTimestamps: true
    )
  }

  /// Every language code the SDK's decoder accepts.
  ///
  /// `Constants.languages` maps 112 English names onto 100 codes ("burmese" and "myanmar"
  /// both mean "my"), so the values, deduplicated, are the real vocabulary. The decoder
  /// interpolates the code straight into a special token (`<|en|>`), which means an unknown
  /// code does not throw: it produces a token that does not exist and quietly degrades the
  /// transcript.
  static let supportedLanguageCodes: Set<String> = Set(Constants.languages.values)

  /// The code the decoder takes for `code`. Cadence's `WhisperCatalogMapping.language`.
  static func language(_ code: LanguageCode) throws -> String {
    guard supportedLanguageCodes.contains(code.rawValue) else {
      throw WhisperKitEngineError.unknownLanguage(code.rawValue)
    }
    return code.rawValue
  }

  // MARK: - Audio

  /// WhisperKit has no disk-backed path.
  ///
  /// `transcribe(audioPath:)` loads the whole file into a `[Float]` and calls the array
  /// overload, so there is no streaming variant to prefer for long recordings. Loading here
  /// rather than passing the path costs no extra memory (it is the same array the SDK would
  /// have built) and it buys the segment callback, which the path overload does not expose.
  private static func samples(for audio: SpeechTranscription.AudioSource) throws -> [Float] {
    switch audio {
    case .file(let url):
      return try AudioProcessor.loadAudioAsFloatArray(fromPath: url.path)
    case .samples(let samples, _):
      return samples
    }
  }

  private static func duration(
    of audio: SpeechTranscription.AudioSource, sampleCount: Int
  ) -> TimeInterval {
    switch audio {
    case .file(let url):
      if let measured = try? duration(of: url), measured > 0 { return measured }
    case .samples(_, let sampleRate) where sampleRate > 0:
      return TimeInterval(sampleCount) / TimeInterval(sampleRate)
    case .samples:
      break
    }
    // Whatever reached the encoder was resampled to 16 kHz on the way in.
    return TimeInterval(sampleCount) / TimeInterval(WhisperKit.sampleRate)
  }

  /// Duration without decoding the file. `AVAudioFile` reads only the header. Parakeet's,
  /// which Cadence's engine called; this product does not link FluidAudioEngines.
  private static func duration(of url: URL) throws -> TimeInterval {
    let file = try AVAudioFile(forReading: url)
    guard file.processingFormat.sampleRate > 0 else { return 0 }
    return Double(file.length) / file.processingFormat.sampleRate
  }

  // MARK: - Types

  /// Whisper emits words with a leading space (`" world"`). That is kept rather than trimmed
  /// here: a caller joining words decides spacing itself, including attaching trailing
  /// punctuation, and a word trimmed twice is indistinguishable from one trimmed once.
  private static func words(_ timings: [WordTiming]) -> [TimedWord] {
    timings.map {
      TimedWord(
        text: $0.word,
        start: TimeInterval($0.start),
        end: TimeInterval($0.end),
        confidence: $0.probability
      )
    }
  }

  private static func segments(_ segments: [TranscriptionSegment]) -> [TimedWord] {
    segments.map {
      TimedWord(text: $0.text, start: TimeInterval($0.start), end: TimeInterval($0.end))
    }
  }

  /// Mean per-word probability. Whisper reports one per word where Parakeet reports none, so
  /// this is a real number rather than a placeholder.
  private static func confidence(_ timings: [WordTiming]) -> Float? {
    guard !timings.isEmpty else { return nil }
    return timings.reduce(0) { $0 + $1.probability } / Float(timings.count)
  }
}

public enum WhisperKitEngineError: Error, Equatable, LocalizedError {
  case notLoaded
  /// An entry handed to the engine that is not the Whisper it runs.
  case wrongModel(String)
  /// The folder lacks a compiled model or a tokenizer file. WhisperKit would download the
  /// tokenizer in the middle of a transcription, with no progress shown; the engine refuses
  /// instead.
  case notInstalled(String)
  /// A language the decoder has no token for.
  case unknownLanguage(String)

  public var errorDescription: String? {
    switch self {
    case .notLoaded: "The Whisper model could not be loaded."
    case .wrongModel(let id): "\(id) isn't a model this engine runs."
    case .notInstalled(let name):
      "\(name) isn't installed, or some of its files are missing. Download it again."
    case .unknownLanguage(let code): "Whisper doesn't know the language “\(code)”."
    }
  }
}

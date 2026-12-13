import AudioModels
import Foundation
@preconcurrency import MLX
import MLXSupport
import SpeechTranscription

public enum MLXTranscriptionError: Error, Equatable, LocalizedError {
  /// An entry handed to an engine that runs another model.
  case wrongModel(String)
  /// The folder does not hold every file the entry pins.
  case notInstalled(String)

  public var errorDescription: String? {
    switch self {
    case .wrongModel(let id): "\(id) isn't a model this engine runs."
    case .notInstalled(let name):
      "\(name) isn't installed, or some of its files are missing. Download it again."
    }
  }
}

/// Cohere Transcribe 2 Nano on MLX (`ModelEntry.cohereTranscribe2Nano`): an encoder-decoder
/// that writes the text, and two small heads on the encoder that time its words. Loads from an
/// installed folder and never downloads.
///
/// An actor on `MLXQueue`, the serial queue every MLX product here shares (mlx-swift #461), so
/// its MLX work never runs beside another's. Recordings over 35 s are cut at the quietest
/// tenth of a second before each 35 s mark and transcribed piece by piece; progress moves
/// per piece, and cancellation is honoured while the audio is decoded and at every token. A
/// piece the timing heads cannot align keeps its text, its words spread evenly over it.
///
/// MLX keeps freed GPU buffers for reuse, without limit by default. On an iPhone 17 Pro Max that
/// cache grew about 700 MB a second and the process was killed at 3.3 GB, five seconds in,
/// with no crash or jetsam report (Cadence, 2026-12-10); on a Mac it reached 9.4 GB on an hour.
/// `prepare` and each transcription lower it to `cacheLimit` (256 MB by default), process-wide
/// and never raised (`MLXCacheLimit`): an hour then peaks at
/// 1.5 GB on the iPhone and runs at 87 times real time.
///
/// The GPU is denied to an iOS app in the background, and MLX cannot report that as an error:
/// a failed command buffer throws a C++ exception from Metal's completion handler, outside any
/// MLX call (`mlx/backend/metal/eval.cpp`, `check_error`), which terminates the process. An app
/// that stays alive in the background (an audio background mode) must pass `gpuAvailable`,
/// false whenever it is not active: the engine checks it before every chunk and every token
/// and waits, holding `MLXQueue`, until it is true again or the task is cancelled. Closing it
/// on `inactive`, before `background`, leaves the work in flight time to finish: the longest
/// single submission is a piece's encoder pass with its first token, a fraction of the 0.4 s a
/// 35 s piece takes on an iPhone 17 Pro Max. The test
/// bench, which has no background mode, was suspended mid-run and finished correctly on
/// return.
public actor CohereEngine: TranscriptionEngine {
  public nonisolated var unownedExecutor: UnownedSerialExecutor {
    MLXQueue.queue.asUnownedSerialExecutor()
  }

  public nonisolated let descriptor: EngineDescriptor

  /// The 14 languages the 2.0 checkpoints were trained on.
  public static let languages = LanguageCode.cohereTranscribe2
  /// MLX's buffer cache, in bytes, unless the caller sets another.
  public static let defaultCacheLimit = 256 * 1_048_576

  private let entry: ModelEntry
  private let source: HuggingFaceSource
  private let folder: URL
  private let cacheLimit: Int
  private let gpuAvailable: (@Sendable () -> Bool)?
  private var model: CohereTranscribe2Model?

  /// `folder` is the installed folder: the installer's `installed(for:)`. `gpuAvailable`, on
  /// iOS, says whether the app may use the GPU now; nil means always.
  public init(
    entry: ModelEntry, folder: URL, descriptor: EngineDescriptor? = nil,
    cacheLimit: Int = CohereEngine.defaultCacheLimit,
    gpuAvailable: (@Sendable () -> Bool)? = nil
  ) throws {
    guard entry.id == ModelEntry.cohereTranscribe2Nano.id, let source = entry.huggingFace else {
      throw MLXTranscriptionError.wrongModel(entry.id)
    }
    self.descriptor =
      descriptor
      ?? EngineDescriptor(engineID: entry.id, modelID: entry.id, displayName: entry.displayName)
    self.entry = entry
    self.source = source
    self.folder = folder
    self.cacheLimit = cacheLimit
    self.gpuAvailable = gpuAvailable
  }

  /// Every file the entry pins is in `folder`, at its size. The installer checked their
  /// hashes when it installed them.
  static func isInstalled(_ source: HuggingFaceSource, in folder: URL) -> Bool {
    source.files.allSatisfy { file in
      let url = folder.appending(path: file.path)
      let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize
      return size.map { Int64($0) == file.bytes } ?? false
    }
  }

  public func prepare() async throws {
    guard model == nil else { return }
    guard Self.isInstalled(source, in: folder) else {
      throw MLXTranscriptionError.notInstalled(entry.displayName)
    }
    // TF32 off before this process's first matrix product, which may be this one: MLX reads
    // the switch once, and SpeechSynthesis refuses to run after a product that left it on.
    MLXPrecision.configure()
    MLXCacheLimit.lower(to: cacheLimit)
    try checkpoint()
    model = try withError { try CohereTranscribe2Model.fromModelDirectory(folder) }
  }

  /// Frees the model and MLX's cached buffers. The next `prepare` or `transcribe` loads it
  /// again, about 0.3 s.
  public func unload() {
    model = nil
    Memory.clearCache()
  }

  public nonisolated func transcribe(_ request: TranscriptionRequest) async throws
    -> TranscriptionOutput
  {
    request.progress(0)
    // Decoded before the queue, so reading a file never holds up another product's MLX work.
    let samples = try Self.samples(for: request)
    request.progress(0.02)
    return try await transcribe(samples, request: request)
  }

  private func transcribe(_ samples: [Float], request: TranscriptionRequest) async throws
    -> TranscriptionOutput
  {
    try await prepare()
    guard let model else { throw MLXTranscriptionError.notInstalled(entry.displayName) }
    // Process-wide: the app may have raised it since `prepare` (`MLXRuntime.limitMemory`).
    MLXCacheLimit.lower(to: cacheLimit)
    defer { Memory.clearCache() }
    let started = Date()
    let transcript = try withError {
      try model.transcribe(
        MLXArray(samples), language: Self.language(for: request)?.rawValue,
        options: CohereTranscribe2Options(transcriptMode: .verbatim, wordTimestamps: true),
        checkpoint: checkpoint
      ) { request.progress(0.02 + 0.98 * $0) }
    }
    request.progress(1)

    return TranscriptionOutput(
      text: transcript.text,
      words: transcript.chunks.flatMap(\.words).map {
        TimedWord(text: $0.text, start: $0.start, end: $0.end)
      },
      segments: transcript.chunks.map {
        TimedWord(text: $0.text, start: $0.start, end: $0.end)
      },
      audioDuration: TimeInterval(samples.count) / SpeechAudio.sampleRate,
      processingTime: Date().timeIntervalSince(started),
      detectedLanguage: request.languageHint.flatMap { Self.languages.contains($0) ? $0 : nil }
        ?? SpacelessScript.language(of: transcript.text)
        ?? Self.scriptLanguage(of: transcript.text)
        ?? LanguageDetection.resolved(
          hint: nil, text: transcript.text, expected: request.expectedLanguages,
          supported: Self.languages),
      descriptor: descriptor)
  }

  /// Throws when the task is cancelled, and waits while the GPU is unavailable. It blocks
  /// `MLXQueue` while it waits, which is the point: no other MLX work may run then either.
  private func checkpoint() throws {
    try Self.wait(until: gpuAvailable)
  }

  static func wait(until gpuAvailable: (@Sendable () -> Bool)?, every interval: TimeInterval = 0.25)
    throws
  {
    try GPUGate.wait(until: gpuAvailable, every: interval)
  }

  /// The language a text is in when its script names it among the model's 14: Arabic,
  /// Korean (Hangul) and Greek are each the only language of their script there. Most of its
  /// letters must be in it. NaturalLanguage, the fallback, wants 20 words, which a FLEURS
  /// sentence rarely has: it named 44 of 100 Arabic sentences and 14 of 100 Korean ones.
  static func scriptLanguage(of text: String) -> LanguageCode? {
    var counts: [LanguageCode: Int] = [:]
    var letters = 0
    for scalar in text.unicodeScalars where scalar.properties.isAlphabetic {
      letters += 1
      let language: LanguageCode? =
        switch scalar.value {
        case 0x0600...0x06FF, 0x0750...0x077F, 0x08A0...0x08FF, 0xFB50...0xFDFF, 0xFE70...0xFEFF:
          "ar"
        case 0x1100...0x11FF, 0x3130...0x318F, 0xAC00...0xD7AF: "ko"
        case 0x0370...0x03FF, 0x1F00...0x1FFF: "el"
        default: nil
        }
      if let language { counts[language, default: 0] += 1 }
    }
    guard let (language, count) = counts.max(by: { $0.value < $1.value }),
      Double(count) / Double(letters) >= 0.5
    else { return nil }
    return language
  }

  /// The language to prompt with: the hint, or the one expected language, when the model
  /// knows it. Otherwise nil, and the model detects it.
  static func language(for request: TranscriptionRequest) -> LanguageCode? {
    if let hint = request.languageHint { return languages.contains(hint) ? hint : nil }
    if request.expectedLanguages.count == 1, let only = request.expectedLanguages.first,
      languages.contains(only)
    {
      return only
    }
    return nil
  }

  /// The request's audio at 16 kHz mono.
  static func samples(for request: TranscriptionRequest) throws -> [Float] {
    switch request.audio {
    case .file(let url):
      return try SpeechAudio.read(url)
    case .samples(let samples, let rate):
      return try SpeechAudio.resample(samples, from: Double(rate))
    }
  }
}

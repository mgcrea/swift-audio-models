import AudioModels
import CryptoKit
import Foundation
@preconcurrency import MLX
import MLXSupport

/// Text to speech with Qwen3-TTS on MLX, in the voice of a reference clip with Base, 0.6B 8-bit
/// (`ModelEntry.qwen3TTS06BBase8bit`) or 1.7B bfloat16 (`ModelEntry.qwen3TTS17BBaseBF16`), or
/// in one of CustomVoice's own (`ModelEntry.qwen3TTS06BCustomVoice8bit`, `voices`), whichever
/// checkpoint the folder holds: the network reads its kind, widths and quantization from the
/// checkpoint's config.
///
/// MLX keeps freed GPU buffers for reuse, without limit by default. The limit is process-wide,
/// so the synthesizer lowers it to its `cacheLimit` at the start of each load and each `speak`,
/// as `CohereEngine` does to its own, and never raises it (`MLXCacheLimit`): it works under its
/// own limit whichever product ran last, and under an app's lower cap. On iOS, an app that stays alive in the background (an
/// audio background mode) must pass `gpuAvailable`, false whenever it is not active: the GPU
/// is refused to it then, and MLX terminates the process on the refusal. Synthesis checks it
/// before every token and every decoded segment, and waits, holding `MLXQueue`, until it is
/// true again or the task is cancelled (as `CohereEngine` does).
///
/// An actor on `MLXQueue`, the serial queue every MLX product here shares: every MLX
/// operation, the load included, runs there, one at a time in the process and off Swift's
/// cooperative pool (mlx-swift #461, see `MLXQueue`).
public actor SpeechSynthesizer {
  public nonisolated var unownedExecutor: UnownedSerialExecutor {
    MLXQueue.queue.asUnownedSerialExecutor()
  }

  private let model: Qwen3TTSModel
  private let gpuAvailable: (@Sendable () -> Bool)?
  private let cacheLimit: Int
  private var cachedReference: (key: ReferenceKey, audio: ReferenceAudio)?

  /// MLX's buffer cache, in bytes, unless the caller sets another: Cohere's figure, which kept
  /// an iPhone 17 Pro Max's peak at 1.5 GB through an hour of transcription.
  public static let defaultCacheLimit = 256 * 1_048_576

  /// The speech codes per second of audio: the "12Hz" in the checkpoints' names is 12.5.
  public static let codesPerSecond = 12.5

  /// CustomVoice's voices, lowercased as its config names them and sorted ("aiden", "ryan",
  /// "vivian"…); empty for Base, which speaks in a reference clip's voice instead.
  public nonisolated let voices: [String]

  /// Whether the checkpoint clones a reference clip's voice (Base) rather than speaking in
  /// voices of its own (CustomVoice).
  public nonisolated let clonesVoices: Bool

  /// Sets MLX's process-wide precision (TF32 off, which this product needs and checks). Call it
  /// early in the app's launch, before any MLX work: MLX reads the switch once, at the process's
  /// first matrix product, so a product that runs first without it leaves this one refusing to
  /// load until the app restarts. Safe to call any number of times.
  public static func configureMLX() {
    MLXPrecision.configure()
  }

  /// Loads an installed `qwen3-tts-0.6b-base-8bit`, `qwen3-tts-1.7b-base-bf16` or
  /// `qwen3-tts-0.6b-customvoice-8bit` folder (or the same files in Hugging Face's cache,
  /// `HuggingFaceCache.folder(for:)`). Throws `SpeechSynthesisError.imprecise` when the GPU
  /// does not compute float32 at full precision.
  public init(
    modelFolder: URL, cacheLimit: Int = defaultCacheLimit,
    gpuAvailable: (@Sendable () -> Bool)? = nil
  ) async throws {
    let model = try await Self.load(modelFolder, cacheLimit: cacheLimit, gpuAvailable: gpuAvailable)
    self.model = model
    self.gpuAvailable = gpuAvailable
    self.cacheLimit = cacheLimit
    voices = model.voices
    clonesVoices = model.clones
  }

  private static func load(
    _ folder: URL, cacheLimit: Int, gpuAvailable: (@Sendable () -> Bool)?
  ) async throws -> Qwen3TTSModel {
    try await MLXQueue.run(cancellable: { cancelled in
      MLXPrecision.configure()
      MLXCacheLimit.lower(to: cacheLimit)
      return try Qwen3TTSModel(folder: folder) {
        try GPUGate.wait(until: gpuAvailable, cancelled: cancelled)
      }
    })
  }

  /// Runs `work` on the shared queue, for MLX work that happens before an instance exists.
  static func onQueue<T>(_ work: @escaping @Sendable () throws -> sending T) async throws -> T {
    try await MLXQueue.run(work)
  }

  /// `text` in `voice`'s voice, 24 kHz, with Base. `seed` makes the sampling repeatable; nil
  /// draws a new one each call. Sampling is the checkpoint's: temperature 0.9, top-k 50, a
  /// repetition penalty of 1.5 over the last 64 tokens, at most 8192 codes (about 11 minutes)
  /// or `maxDuration` seconds when it is given. Throws `SpeechSynthesisError.cannotClone` with
  /// CustomVoice.
  public func speak(
    _ text: String, as voice: VoiceReference, language: SpeechLanguage, seed: UInt64? = nil,
    maxDuration: Double? = nil
  ) async throws -> MonoAudio {
    guard model.clones else { throw SpeechSynthesisError.cannotClone }
    MLXCacheLimit.lower(to: cacheLimit)
    let (text, transcript) = try Self.check(text, transcript: voice.text)
    let reference = try reference(for: voice.audio)
    let random = seed.map { MLXRandom.RandomState(seed: $0) } ?? MLXRandom.RandomState()
    guard
      let codes = try model.generateCodes(
        text, referenceText: transcript, reference: reference, language: language,
        parameters: Self.capped(SamplingParameters(cloning: model.generation), maxDuration),
        random: random, gpuAvailable: gpuAvailable)
    else { return MonoAudio(samples: [], sampleRate: Qwen3TTSModel.sampleRate) }
    return MonoAudio(
      samples: try model.decode(codes, after: reference, gpuAvailable: gpuAvailable),
      sampleRate: Qwen3TTSModel.sampleRate)
  }

  /// `text` in CustomVoice's `voice` (one of `voices`, in any case), 24 kHz. A voice speaks
  /// every language with its own accent; for Chinese or automatic, a dialect voice (Eric,
  /// Dylan) speaks its dialect, as Python does. `seed` makes the sampling repeatable; nil
  /// draws a new one each call. Sampling is the checkpoint's as published (temperature 0.9,
  /// top-k 50, a repetition penalty of 1.05 over the last 64 tokens), for at most 8192 codes
  /// or `maxDuration` seconds when it is given: the speech is cut there, which bounds a
  /// generation that runs on past its text. Throws `SpeechSynthesisError.unknownVoice` with
  /// Base, or a voice the checkpoint does not have.
  public func speak(
    _ text: String, voice: String, language: SpeechLanguage, seed: UInt64? = nil,
    maxDuration: Double? = nil
  ) async throws -> MonoAudio {
    let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !text.isEmpty else { throw SpeechSynthesisError.emptyText }
    MLXCacheLimit.lower(to: cacheLimit)
    let random = seed.map { MLXRandom.RandomState(seed: $0) } ?? MLXRandom.RandomState()
    guard
      let codes = try model.generateCodes(
        text, voice: voice, language: language,
        parameters: Self.capped(SamplingParameters(checkpoint: model.generation), maxDuration),
        random: random, gpuAvailable: gpuAvailable)
    else { return MonoAudio(samples: [], sampleRate: Qwen3TTSModel.sampleRate) }
    return MonoAudio(
      samples: try model.decode(codes, gpuAvailable: gpuAvailable),
      sampleRate: Qwen3TTSModel.sampleRate)
  }

  /// Frees MLX's cached buffers. The model stays loaded; drop the synthesizer to free it.
  public func clearCache() {
    Memory.clearCache()
  }

  /// `parameters` with at most `maxDuration` seconds of codes, at least one.
  static func capped(_ parameters: SamplingParameters, _ maxDuration: Double?)
    -> SamplingParameters
  {
    guard let maxDuration, maxDuration.isFinite else { return parameters }
    var capped = parameters
    let tokens = max(1, (maxDuration * codesPerSecond).rounded(.up))
    capped.maxTokens = Int(min(Double(parameters.maxTokens), tokens))
    return capped
  }

  /// The clip's x-vector and codes, kept for the next call while the clip's bytes are the
  /// same. mlx-audio-swift keyed this by the address of an array, which a later array can
  /// reuse; a key made of the file's contents cannot hand back another clip's codes.
  private func reference(for url: URL) throws -> ReferenceAudio {
    let key = try ReferenceKey(contentsOf: url)
    if let cachedReference, cachedReference.key == key { return cachedReference.audio }
    let audio = try model.reference(
      try Self.referenceClip(at: url).samples, gpuAvailable: gpuAvailable)
    cachedReference = (key, audio)
    return audio
  }

  /// The text and transcript trimmed, refused when either is left empty.
  static func check(_ text: String, transcript: String) throws -> (String, String) {
    let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !text.isEmpty else { throw SpeechSynthesisError.emptyText }
    let transcript = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !transcript.isEmpty else { throw SpeechSynthesisError.emptyTranscript }
    return (text, transcript)
  }

  /// The clip at 24 kHz mono, refused outside 1 to 30 seconds: shorter gives the encoder too
  /// little of the voice; longer costs memory and time for no likeness (step 0's best
  /// references were 12 to 15 seconds).
  static func referenceClip(at url: URL) throws -> MonoAudio {
    let clip = try MonoAudio(contentsOf: url, sampleRate: Qwen3TTSModel.sampleRate)
    guard (1...30).contains(clip.duration) else {
      throw SpeechSynthesisError.referenceLength(clip.duration)
    }
    return clip
  }
}

/// A reference clip's identity: the SHA-256 of its file's bytes, whatever its path.
struct ReferenceKey: Equatable {
  let digest: String

  init(contentsOf url: URL) throws {
    let data: Data
    do {
      data = try Data(contentsOf: url)
    } catch {
      throw AudioDecodingError.unreadable
    }
    digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }
}

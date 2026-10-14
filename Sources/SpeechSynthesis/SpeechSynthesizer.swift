import AudioModels
import CryptoKit
import Foundation
@preconcurrency import MLX

/// Text to speech in the voice of a reference clip, with Qwen3-TTS 0.6B Base on MLX
/// (`ModelEntry.qwen3TTS06BBase8bit`).
///
/// An actor on one serial queue shared by every instance: every MLX operation, the load
/// included, runs there, one at a time in the process and off Swift's cooperative pool.
/// mlx-swift 0.31.6 can deadlock a compiled function against `eval` when two tasks run MLX at
/// once (#461), so a queue per instance would not do: two synthesizers, or one loading beside
/// another's `speak`, would run MLX at once.
public actor SpeechSynthesizer {
  static let queue = DispatchSerialQueue(label: "SpeechSynthesis.SpeechSynthesizer")
  public nonisolated var unownedExecutor: UnownedSerialExecutor {
    Self.queue.asUnownedSerialExecutor()
  }

  private let model: Qwen3TTSModel
  private var cachedReference: (key: ReferenceKey, audio: ReferenceAudio)?

  /// Loads an installed `qwen3-tts-0.6b-base-8bit` folder. Throws
  /// `SpeechSynthesisError.imprecise` when the GPU does not compute float32 at full precision.
  public init(modelFolder: URL) async throws {
    model = try await Self.load(modelFolder)
  }

  private static func load(_ folder: URL) async throws -> Qwen3TTSModel {
    try await onQueue { try Qwen3TTSModel(folder: folder) }
  }

  /// Runs `work` on the shared queue, for MLX work that happens before an instance exists.
  static func onQueue<T>(_ work: @escaping @Sendable () throws -> sending T) async throws -> T {
    try await withCheckedThrowingContinuation { continuation in
      queue.async {
        do { continuation.resume(returning: try work()) } catch {
          continuation.resume(throwing: error)
        }
      }
    }
  }

  /// `text` in `voice`'s voice, 24 kHz. `seed` makes the sampling repeatable; nil draws a new
  /// one each call. Sampling is the checkpoint's: temperature 0.9, top-k 50, a repetition
  /// penalty of 1.5 over the last 64 tokens, at most 8192 codes (about 11 minutes).
  public func speak(
    _ text: String, as voice: VoiceReference, language: SpeechLanguage, seed: UInt64? = nil
  ) async throws -> MonoAudio {
    let (text, transcript) = try Self.check(text, transcript: voice.text)
    let reference = try reference(for: voice.audio)
    let random = seed.map { MLXRandom.RandomState(seed: $0) } ?? MLXRandom.RandomState()
    guard
      let codes = try model.generateCodes(
        text, referenceText: transcript, reference: reference, language: language,
        parameters: SamplingParameters(cloning: model.generation), random: random)
    else { return MonoAudio(samples: [], sampleRate: Qwen3TTSModel.sampleRate) }
    return MonoAudio(
      samples: model.decode(codes, after: reference), sampleRate: Qwen3TTSModel.sampleRate)
  }

  /// The clip's x-vector and codes, kept for the next call while the clip's bytes are the
  /// same. mlx-audio-swift keyed this by the address of an array, which a later array can
  /// reuse; a key made of the file's contents cannot hand back another clip's codes.
  private func reference(for url: URL) throws -> ReferenceAudio {
    let key = try ReferenceKey(contentsOf: url)
    if let cachedReference, cachedReference.key == key { return cachedReference.audio }
    let audio = model.reference(try Self.referenceClip(at: url).samples)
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

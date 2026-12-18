@preconcurrency import AVFoundation
import Foundation
import SpeechTranscription

/// Dictation on Parakeet, through a `ParakeetEngine`. Moved from Cadence's CadenceEngines,
/// without its catalog lookup: the caller builds the engine from its own entry and folder.
///
/// **Live words come from transcribing again.** Every half second the audio so far is
/// transcribed whole, each pass replacing the last guess, and `finish` transcribes it once
/// more. FluidAudio's streaming managers are English-only or a weaker multilingual model; the
/// v3 model over a growing buffer measured at most 0.125 s a pass on a 16 s question in Armada,
/// where this approach comes from, and it detects which of its 25 languages is spoken without
/// being told.
///
/// **Give it an engine of its own**, not the one a file transcription queue uses. A loaded
/// `AsrManager` cannot serve two transcriptions at once, and dictation must not wait behind an
/// hour-long file, or corrupt it. The cost is a second copy of the model in memory while
/// dictation is switched on.
///
/// **It never downloads.** `ParakeetEngine` loads from an installed folder and refuses one that
/// lacks a file: `warmUp` and `finish` then throw `DictationError.modelMissing`.
///
/// **Failures are thrown, not turned into empty text.** A live pass that fails stops the live
/// passes (the partials stay at the last guess) and the final pass runs regardless: its error,
/// if it fails too, is what `finish` throws.
public actor ParakeetDictationRecognizer: DictationRecognizer {
  public static let sampleRate: Double = 16_000

  /// Transcribes 16 kHz mono samples to trimmed text. The engine's, or a test's.
  typealias Transcribe = @Sendable ([Float]) async throws -> String

  private let prepare: @Sendable () async throws -> Void
  private let transcribe: Transcribe
  private let liveInterval: Duration

  /// `expectedLanguages` are the only ones the speaker uses, empty for any the model knows.
  public init(engine: ParakeetEngine, expectedLanguages: Set<LanguageCode> = []) {
    self.init(
      prepare: { try await engine.prepare() },
      transcribe: { samples in
        let request = TranscriptionRequest(
          audio: .samples(samples, sampleRate: Int(Self.sampleRate)),
          expectedLanguages: expectedLanguages)
        return try await engine.transcribe(request).text
          .trimmingCharacters(in: .whitespacesAndNewlines)
      })
  }

  /// For tests, which stand in for the model.
  init(
    prepare: @escaping @Sendable () async throws -> Void,
    transcribe: @escaping Transcribe,
    liveInterval: Duration = .milliseconds(500)
  ) {
    self.prepare = prepare
    self.transcribe = transcribe
    self.liveInterval = liveInterval
  }

  /// Whether Parakeet can be kept to `languages`, which it can only do when they share an
  /// alphabet. Settings says so rather than let a mixed set look like it worked.
  public static func canKeep(to languages: Set<LanguageCode>) -> Bool {
    ParakeetEngine.canKeep(to: languages)
  }

  public func warmUp() async throws {
    do {
      try await prepare()
    } catch {
      throw Self.reported(error, loading: true)
    }
  }

  public func start() async throws -> LiveDictation {
    guard
      let format = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: Self.sampleRate, channels: 1,
        interleaved: false)
    else { throw DictationError.unsupportedAudioFormat }

    let (samples, input) = AsyncStream<[Float]>.makeStream()
    let (partials, output) = AsyncStream<String>.makeStream(bufferingPolicy: .bufferingNewest(1))
    let run = ParakeetDictationRun(
      transcribe: transcribe, liveInterval: liveInterval, partials: output)
    await run.begin(samples)

    return LiveDictation(
      format: format,
      feed: { buffer in
        guard let channel = buffer.floatChannelData?[0] else { return }
        input.yield(Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))))
      },
      partials: partials,
      finish: {
        input.finish()
        do {
          return try await run.finish()
        } catch {
          throw Self.reported(error, loading: false)
        }
      },
      cancel: {
        input.finish()
        await run.cancel()
      }
    )
  }

  /// A failure as a `DictationError`: a model whose files are missing says so, whether it was
  /// loading or transcribing (`transcribe` loads first); anything else failed to load or to
  /// recognize. A cancellation stays one.
  static func reported(_ error: any Error, loading: Bool) -> any Error {
    switch error {
    case is CancellationError, is DictationError: error
    case FluidAudioEngineError.notInstalled(let name): DictationError.modelMissing(name)
    default:
      loading
        ? DictationError.modelFailedToLoad(error.localizedDescription)
        : DictationError.recognitionFailed(error.localizedDescription)
    }
  }
}

private actor ParakeetDictationRun {
  /// Under a quarter of a second of new audio is not worth a pass.
  private static let minimumNewSamples = Int(ParakeetDictationRecognizer.sampleRate / 4)

  private let transcribe: ParakeetDictationRecognizer.Transcribe
  private let liveInterval: Duration
  private let partials: AsyncStream<String>.Continuation
  private var audio: [Float] = []
  private var collecting: Task<Void, Never>?
  private var live: Task<Void, Never>?

  init(
    transcribe: @escaping ParakeetDictationRecognizer.Transcribe, liveInterval: Duration,
    partials: AsyncStream<String>.Continuation
  ) {
    self.transcribe = transcribe
    self.liveInterval = liveInterval
    self.partials = partials
  }

  func begin(_ samples: AsyncStream<[Float]>) {
    collecting = Task { [weak self] in
      for await chunk in samples { await self?.append(chunk) }
    }
    let interval = liveInterval
    live = Task { [weak self] in
      var transcribed = 0
      while !Task.isCancelled {
        try? await Task.sleep(for: interval)
        guard let self, !Task.isCancelled else { return }
        // A failed pass ends the live passes: a model that cannot load would otherwise be
        // loaded again twice a second. The final pass still runs and reports it.
        guard let covered = await self.pass(after: transcribed) else { return }
        transcribed = covered
      }
    }
  }

  func finish() async throws -> String {
    // Every buffer already fed is transcribed: the collector drains the finished stream
    // before the final pass reads `audio`.
    await collecting?.value
    live?.cancel()
    // An in-flight pass is awaited rather than raced: two transcriptions on one `AsrManager`
    // at once is exactly what an engine of its own avoids.
    await live?.value
    let heard = audio
    audio = []
    defer { partials.finish() }
    let text = try await transcribeWhole(heard)
    partials.yield(text)
    return text
  }

  func cancel() async {
    collecting?.cancel()
    live?.cancel()
    await live?.value
    partials.finish()
    audio = []
  }

  private func append(_ chunk: [Float]) {
    audio += chunk
  }

  /// One live pass, returning how many samples it covered, or nil when it failed.
  private func pass(after transcribed: Int) async -> Int? {
    guard audio.count >= transcribed + Self.minimumNewSamples else { return transcribed }
    let heard = audio
    guard let text = try? await transcribeWhole(heard) else { return nil }
    if !Task.isCancelled, !text.isEmpty { partials.yield(text) }
    return heard.count
  }

  private func transcribeWhole(_ samples: [Float]) async throws -> String {
    guard !samples.isEmpty else { return "" }
    var padded = samples
    // Under a second is padded with silence rather than handed over short.
    let minimum = Int(ParakeetDictationRecognizer.sampleRate)
    if padded.count < minimum { padded += [Float](repeating: 0, count: minimum - padded.count) }
    return try await transcribe(padded)
  }
}

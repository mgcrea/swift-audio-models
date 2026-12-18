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
/// **Failures are thrown, not turned into empty text.** A live pass that fails is tried again
/// on the next tick, as Cadence did, so one bad pass does not freeze the partials for the rest
/// of the dictation. The live passes stop for good when the model is missing or fails to load,
/// which would otherwise load it again twice a second, or after three failures in a row; the
/// partials then stay at the last guess. The final pass runs regardless: its error, if it fails
/// too, is what `finish` throws.
///
/// **`finish` heeds the caller's cancellation.** Cancelled before the final pass, it runs none;
/// cancelled during it, it publishes nothing. Either way the partials end and it throws
/// `CancellationError`.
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
        // Loaded first, apart, so a pass can tell a model that does not load from one pass
        // that failed: the first ends the live passes, the second is tried again.
        do {
          try await engine.prepare()
        } catch let error as CancellationError {
          throw error
        } catch {
          throw LoadFailure(underlying: error)
        }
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
    case let failure as LoadFailure: reported(failure.underlying, loading: true)
    case FluidAudioEngineError.notInstalled(let name): DictationError.modelMissing(name)
    default:
      loading
        ? DictationError.modelFailedToLoad(error.localizedDescription)
        : DictationError.recognitionFailed(error.localizedDescription)
    }
  }

  /// Whether a failed live pass should end the live passes rather than be tried again: the
  /// model is missing or did not load, and loading it again twice a second would fail the
  /// same way.
  static func endsLivePasses(_ error: any Error) -> Bool {
    switch reported(error, loading: false) {
    case DictationError.modelMissing, DictationError.modelFailedToLoad: true
    default: false
    }
  }

  /// The model failing to load inside a pass, told apart from the pass failing.
  struct LoadFailure: Error {
    let underlying: any Error
  }
}

private actor ParakeetDictationRun {
  /// Under a quarter of a second of new audio is not worth a pass.
  private static let minimumNewSamples = Int(ParakeetDictationRecognizer.sampleRate / 4)
  /// Live passes failing this many times in a row end the live passes.
  static let maximumFailedPasses = 3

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
      var failures = 0
      while !Task.isCancelled {
        try? await Task.sleep(for: interval)
        guard let self, !Task.isCancelled else { return }
        switch await self.pass(after: transcribed) {
        case .success(let covered):
          transcribed = covered
          failures = 0
        case .failure(let error):
          // Tried again on the next tick, over the same audio and whatever came since, unless
          // the model cannot load or it keeps failing. The final pass still runs and reports.
          failures += 1
          if ParakeetDictationRecognizer.endsLivePasses(error)
            || failures >= Self.maximumFailedPasses
          {
            return
          }
        }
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
    // The caller's task: an actor method runs in it. Cancelled, no pass runs, and a pass it
    // was cancelled during publishes nothing, whatever the model made of the cancellation.
    try Task.checkCancellation()
    let text: String
    do {
      text = try await transcribeWhole(heard)
    } catch {
      if Task.isCancelled { throw CancellationError() }
      throw error
    }
    try Task.checkCancellation()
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

  /// One live pass: how many samples it covered, or why it failed.
  private func pass(after transcribed: Int) async -> Result<Int, any Error> {
    guard audio.count >= transcribed + Self.minimumNewSamples else { return .success(transcribed) }
    let heard = audio
    let text: String
    do {
      text = try await transcribeWhole(heard)
    } catch {
      return .failure(error)
    }
    if !Task.isCancelled, !text.isEmpty { partials.yield(text) }
    return .success(heard.count)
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

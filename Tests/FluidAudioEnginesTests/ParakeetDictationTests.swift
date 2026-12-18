@preconcurrency import AVFoundation
import AudioModels
import Foundation
import SpeechTranscription
import Synchronization
import Testing

@testable import FluidAudioEngines

/// The live loop with the model stood in for: each pass is told how many samples it heard and
/// answers with that, so the partials and the final text say which audio each pass covered.
@Suite("Parakeet dictation")
struct ParakeetDictationTests {
  struct Broken: LocalizedError {
    var errorDescription: String? { "the model broke" }
  }

  /// A stand-in model, counting its passes. `failing` fails every pass, `failuresLeft` the
  /// next few, `error` is what they throw, and `gate`, when set, holds every pass until it
  /// opens, whatever the caller's cancellation.
  final class Model: Sendable {
    let passes = Mutex([Int]())
    let failing = Mutex(false)
    let failuresLeft = Mutex(0)
    let error = Mutex<any Error>(Broken())
    let gate = Mutex<Gate?>(nil)

    func transcribe(_ samples: [Float]) async throws -> String {
      passes.withLock { $0.append(samples.count) }
      if let gate = gate.withLock({ $0 }) { await gate.wait() }
      let fails = failuresLeft.withLock { left in
        defer { left = max(0, left - 1) }
        return left > 0
      }
      if fails || failing.withLock({ $0 }) { throw error.withLock { $0 } }
      return "\(samples.filter { $0 != 0 }.count) samples"
    }
  }

  /// Opens once, for every waiter; deaf to cancellation, as a model in the middle of a pass is.
  final class Gate: Sendable {
    private let state = Mutex<(open: Bool, waiting: [CheckedContinuation<Void, Never>])>(
      (false, []))

    func wait() async {
      await withCheckedContinuation { continuation in
        let resumeNow = state.withLock { state in
          if state.open { return true }
          state.waiting.append(continuation)
          return false
        }
        if resumeNow { continuation.resume() }
      }
    }

    func open() {
      let waiting = state.withLock { state in
        state.open = true
        defer { state.waiting = [] }
        return state.waiting
      }
      for continuation in waiting { continuation.resume() }
    }
  }

  private func recognizer(
    _ model: Model, prepare: @escaping @Sendable () async throws -> Void = {},
    liveInterval: Duration = .milliseconds(20)
  ) -> ParakeetDictationRecognizer {
    ParakeetDictationRecognizer(
      prepare: prepare, transcribe: { try await model.transcribe($0) },
      liveInterval: liveInterval)
  }

  private func waitForPasses(_ model: Model, _ count: Int) async throws {
    while model.passes.withLock({ $0.count }) < count {
      try await Task.sleep(for: .milliseconds(5))
    }
  }

  /// `seconds` of non-silent 16 kHz mono.
  private func buffer(_ format: AVAudioFormat, seconds: Double) throws -> AVAudioPCMBuffer {
    let count = AVAudioFrameCount(seconds * format.sampleRate)
    let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: count))
    buffer.frameLength = count
    let samples = try #require(buffer.floatChannelData?[0])
    for index in 0..<Int(count) { samples[index] = 0.25 }
    return buffer
  }

  @Test func itTakes16kMono() async throws {
    let dictation = try await recognizer(Model()).start()
    #expect(dictation.format.sampleRate == 16_000)
    #expect(dictation.format.channelCount == 1)
    await dictation.cancel()
  }

  /// The live passes re-read everything heard so far, and the finish once more, the whole of
  /// it: its text is the last partial.
  @Test func livePassesThenTheWholeOnFinish() async throws {
    let model = Model()
    let dictation = try await recognizer(model).start()
    let partials = Task {
      var heard = [String]()
      for await partial in dictation.partials { heard.append(partial) }
      return heard
    }
    dictation.feed(try buffer(dictation.format, seconds: 0.5))
    while model.passes.withLock({ $0.isEmpty }) { try await Task.sleep(for: .milliseconds(5)) }
    dictation.feed(try buffer(dictation.format, seconds: 1.5))

    let text = try await dictation.finish()
    #expect(text == "32000 samples")
    #expect(model.passes.withLock { $0.last } == 32_000)
    let heard = await partials.value
    #expect(heard.last == "32000 samples")
  }

  /// Under a second is padded with silence rather than handed over short.
  @Test func aShortDictationIsPadded() async throws {
    let model = Model()
    let dictation = try await recognizer(model).start()
    dictation.feed(try buffer(dictation.format, seconds: 0.1))
    #expect(try await dictation.finish() == "1600 samples")
    #expect(model.passes.withLock { $0.last } == 16_000)
  }

  @Test func nothingHeardIsEmptyTextWithNoPass() async throws {
    let model = Model()
    let dictation = try await recognizer(model).start()
    #expect(try await dictation.finish() == "")
    #expect(model.passes.withLock { $0.isEmpty })
  }

  /// Cadence turned this into "": a failed model now says so.
  @Test func aFailedFinalPassIsThrown() async throws {
    let model = Model()
    model.failing.withLock { $0 = true }
    let dictation = try await recognizer(model).start()
    dictation.feed(try buffer(dictation.format, seconds: 1))
    await #expect(throws: DictationError.recognitionFailed("the model broke")) {
      try await dictation.finish()
    }
    for await _ in dictation.partials {}
  }

  /// A live pass that fails is tried again on the next tick, as Cadence did, and the partials
  /// carry on once one succeeds.
  @Test func aFailedLivePassIsTriedAgain() async throws {
    let model = Model()
    model.failuresLeft.withLock { $0 = 2 }
    let dictation = try await recognizer(model).start()
    let firstPartial = Task { () -> String? in
      for await partial in dictation.partials { return partial }
      return nil
    }
    dictation.feed(try buffer(dictation.format, seconds: 1))
    // Live words, before any finish: the third pass's, after two failed.
    #expect(await firstPartial.value == "16000 samples")
    #expect(model.passes.withLock { $0.count } >= 3)
    #expect(try await dictation.finish() == "16000 samples")
  }

  /// Three failures in a row end the live passes, so a model that keeps failing is not run
  /// twice a second for the rest of the dictation; the final pass still runs.
  @Test func threeFailedLivePassesInARowStopTheLoop() async throws {
    let model = Model()
    model.failing.withLock { $0 = true }
    let dictation = try await recognizer(model).start()
    dictation.feed(try buffer(dictation.format, seconds: 1))
    try await waitForPasses(model, 3)
    dictation.feed(try buffer(dictation.format, seconds: 1))
    try await Task.sleep(for: .milliseconds(150))
    #expect(model.passes.withLock { $0.count } == 3)

    model.failing.withLock { $0 = false }
    #expect(try await dictation.finish() == "32000 samples")
  }

  /// A model that is missing or does not load ends the live passes at the first failure, and
  /// the final pass says which it was.
  @Test(arguments: [
    (
      ParakeetDictationRecognizer.LoadFailure(
        underlying: FluidAudioEngineError.notInstalled("Parakeet TDT v3")) as any Error,
      DictationError.modelMissing("Parakeet TDT v3")
    ),
    (
      ParakeetDictationRecognizer.LoadFailure(underlying: Broken()),
      DictationError.modelFailedToLoad("the model broke")
    ),
    (FluidAudioEngineError.notInstalled("Parakeet TDT v3"), .modelMissing("Parakeet TDT v3")),
  ])
  func aModelThatCannotLoadStopsTheLoopAtOnce(error: any Error, reported: DictationError)
    async throws
  {
    let model = Model()
    model.failing.withLock { $0 = true }
    model.error.withLock { $0 = error }
    let dictation = try await recognizer(model).start()
    dictation.feed(try buffer(dictation.format, seconds: 1))
    try await waitForPasses(model, 1)
    dictation.feed(try buffer(dictation.format, seconds: 1))
    try await Task.sleep(for: .milliseconds(150))
    #expect(model.passes.withLock { $0.count } == 1)
    await #expect(throws: reported) { try await dictation.finish() }
  }

  /// A caller cancelled before `finish`, with nothing heard: no pass, the partials end, and
  /// it throws `CancellationError` rather than an empty text.
  @Test func aCancelledCallerWithNothingHeardIsCancelled() async throws {
    let model = Model()
    let dictation = try await recognizer(model).start()
    let finishing = Task {
      withUnsafeCurrentTask { $0?.cancel() }
      return try await dictation.finish()
    }
    await #expect(throws: CancellationError.self) { try await finishing.value }
    for await _ in dictation.partials {}
    #expect(model.passes.withLock { $0.isEmpty })
  }

  /// A caller cancelled during the final pass of a model that takes its time: the pass's text
  /// is not published, the partials end, and it throws `CancellationError`.
  @Test func aCallerCancelledDuringTheFinalPassPublishesNothing() async throws {
    let model = Model()
    let gate = Gate()
    model.gate.withLock { $0 = gate }
    let dictation = try await recognizer(model, liveInterval: .seconds(60)).start()
    let partials = Task {
      var heard = [String]()
      for await partial in dictation.partials { heard.append(partial) }
      return heard
    }
    dictation.feed(try buffer(dictation.format, seconds: 1))
    let finishing = Task { try await dictation.finish() }
    try await waitForPasses(model, 1)
    finishing.cancel()
    gate.open()
    await #expect(throws: CancellationError.self) { try await finishing.value }
    #expect(await partials.value.isEmpty)
    #expect(model.passes.withLock { $0 } == [16_000])
  }

  @Test func cancellingEndsThePartialsWithoutAPass() async throws {
    let model = Model()
    let dictation = try await recognizer(model).start()
    await dictation.cancel()
    for await _ in dictation.partials {}
    #expect(model.passes.withLock { $0.isEmpty })
  }

  @Test func aMissingModelSaysSoOnWarmUp() async throws {
    let recognizer = recognizer(
      Model(), prepare: { throw FluidAudioEngineError.notInstalled("Parakeet TDT v3") })
    await #expect(throws: DictationError.modelMissing("Parakeet TDT v3")) {
      try await recognizer.warmUp()
    }
  }

  @Test func aModelThatDoesNotLoadSaysSoOnWarmUp() async throws {
    let recognizer = recognizer(Model(), prepare: { throw Broken() })
    await #expect(throws: DictationError.modelFailedToLoad("the model broke")) {
      try await recognizer.warmUp()
    }
  }

  @Test func aCancellationStaysOne() {
    #expect(
      ParakeetDictationRecognizer.reported(CancellationError(), loading: false)
        is CancellationError)
  }

  /// The real engine on a folder without the model: the public init builds, and the first use
  /// says the model is missing rather than downloading it.
  @Test func theRealEngineOnAnEmptyFolderSaysTheModelIsMissing() async throws {
    let folder = FileManager.default.temporaryDirectory
      .appending(path: "parakeet-dictation-\(UUID().uuidString)", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let engine = try ParakeetEngine(entry: .parakeetV3, folder: folder)
    let recognizer = ParakeetDictationRecognizer(engine: engine, expectedLanguages: ["fr"])
    await #expect(throws: DictationError.modelMissing(ModelEntry.parakeetV3.displayName)) {
      try await recognizer.warmUp()
    }
  }

  @Test func keepingToLanguagesFollowsTheEngine() {
    #expect(ParakeetDictationRecognizer.canKeep(to: ["fr", "en"]))
    #expect(!ParakeetDictationRecognizer.canKeep(to: ["fr", "ru"]))
    #expect(!ParakeetDictationRecognizer.canKeep(to: []))
  }
}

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

  /// A stand-in model, counting its passes.
  final class Model: Sendable {
    let passes = Mutex([Int]())
    let failing = Mutex(false)

    func transcribe(_ samples: [Float]) async throws -> String {
      passes.withLock { $0.append(samples.count) }
      if failing.withLock({ $0 }) { throw Broken() }
      return "\(samples.filter { $0 != 0 }.count) samples"
    }
  }

  private func recognizer(_ model: Model, prepare: @escaping @Sendable () async throws -> Void = {})
    -> ParakeetDictationRecognizer
  {
    ParakeetDictationRecognizer(
      prepare: prepare, transcribe: { try await model.transcribe($0) },
      liveInterval: .milliseconds(20))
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

  /// A failing live pass stops the live passes, so a model that cannot load is not loaded again
  /// twice a second; the final pass still runs.
  @Test func aFailedLivePassStopsTheLoop() async throws {
    let model = Model()
    model.failing.withLock { $0 = true }
    let dictation = try await recognizer(model).start()
    dictation.feed(try buffer(dictation.format, seconds: 1))
    while model.passes.withLock({ $0.isEmpty }) { try await Task.sleep(for: .milliseconds(5)) }
    dictation.feed(try buffer(dictation.format, seconds: 1))
    try await Task.sleep(for: .milliseconds(150))
    #expect(model.passes.withLock { $0.count } == 1)

    model.failing.withLock { $0 = false }
    #expect(try await dictation.finish() == "32000 samples")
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

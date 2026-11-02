@preconcurrency import AVFoundation
import AudioModels
import Foundation
import SpeechTranscription
import Testing

@testable import FluidAudioEngines

/// A live session on a fake detector and a fake reader, so what it does around the models
/// runs without them: the order settles land in, when the tail is read, and what `finish` and
/// `cancel` leave behind. Each chunk's samples all hold the speech probability the fake
/// detector reports for it, and the fake reader answers with how many samples it was given.
@Suite("Live pipeline", .timeLimit(.minutes(1)))
struct LivePipelineTests {
  static let chunk = UtteranceCutter.chunkSamples
  static let format = AVAudioFormat(
    commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false)!

  /// Counts reads, the most ever running at once, and the reads still running.
  actor Reads {
    private(set) var count = 0
    private(set) var running = 0
    private(set) var mostAtOnce = 0
    private(set) var lengths: [Int] = []
    /// Returns the read's index, from 0.
    func begin(_ length: Int) -> Int {
      defer { count += 1 }
      running += 1
      mostAtOnce = max(mostAtOnce, running)
      lengths.append(length)
      return count
    }
    func end() { running -= 1 }
  }

  /// Whatever the session published, latest last.
  actor Seen {
    private(set) var tails: [String] = []
    private(set) var ended = false
    func saw(_ transcript: LiveTranscript) {
      if !transcript.tail.isEmpty { tails.append(transcript.tail) }
    }
    func end() { ended = true }
  }

  /// A session on the fakes. `delay` gives each read's wait from its index, from 0, and the
  /// wait ignores cancellation, as a model's read does.
  static func make(
    reads: Reads, delay: @escaping @Sendable (Int) -> Duration = { _ in .zero },
    onEnd: @escaping @Sendable () async -> Void = {},
    onWrongFormat: @escaping @Sendable () -> Void = {}
  ) async -> (session: LiveSession, pipeline: LivePipeline) {
    await LivePipeline.make(
      format: format,
      detect: { $0.first ?? 0 },
      read: { samples in
        let index = await reads.begin(samples.count)
        // Detached, so cancelling the session does not cut it short: a model's read runs on.
        await Task.detached { try? await Task.sleep(for: delay(index)) }.value
        await reads.end()
        return "\(samples.count)"
      },
      onEnd: onEnd, onWrongFormat: onWrongFormat)
  }

  static func session(reads: Reads, delay: @escaping @Sendable (Int) -> Duration = { _ in .zero })
    async -> LiveSession
  {
    await make(reads: reads, delay: delay).session
  }

  static func audio(_ probabilities: [Float]) -> [Float] {
    probabilities.flatMap { [Float](repeating: $0, count: chunk) }
  }

  /// `samples` fed in 100 ms buffers, pausing between them when asked.
  static func feed(_ samples: [Float], to session: LiveSession, pause: Duration? = nil) async {
    var offset = 0
    while offset < samples.count {
      let count = min(1_600, samples.count - offset)
      let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
      buffer.frameLength = AVAudioFrameCount(count)
      for index in 0..<count { buffer.floatChannelData![0][index] = samples[offset + index] }
      session.feed(buffer)
      offset += count
      if let pause { try? await Task.sleep(for: pause) }
    }
  }

  /// Waits until `condition` holds, for up to five seconds.
  static func eventually(_ condition: () async -> Bool) async -> Bool {
    for _ in 0..<500 {
      if await condition() { return true }
      try? await Task.sleep(for: .milliseconds(10))
    }
    return false
  }

  static let speech = [Float](repeating: 0.9, count: 12)
  static let pause = [Float](repeating: 0.1, count: 4)

  /// Three utterances settle in the order they were spoken, each over its own samples, though
  /// every read is slower than the next: the first takes 150 ms, the next 100, then 50. Reads
  /// run one at a time, so a slow first read holds the others back rather than being passed.
  @Test func closesSettleInOrder() async {
    let reads = Reads()
    let session = await Self.session(reads: reads) { index in
      .milliseconds(max(0, 150 - 50 * index))
    }
    let probabilities =
      Self.speech + Self.pause + Self.speech + Self.speech + Self.pause
      + [Float](repeating: 0.9, count: 4) + Self.pause
    await Self.feed(Self.audio(probabilities), to: session)
    let transcript = await session.finish()

    var cutter = UtteranceCutter()
    var expected: [Range<Int>] = []
    for probability in probabilities {
      for case .closed(let range) in cutter.push(probability) { expected.append(range) }
    }
    #expect(expected.count == 3)
    #expect(
      transcript.settled
        == expected.map {
          LiveSegment(
            text: "\(max($0.count, 16_000))", start: Double($0.lowerBound) / 16_000,
            end: Double($0.upperBound) / 16_000)
        })
    #expect(transcript.tail == "")
    #expect(await reads.mostAtOnce == 1)
  }

  /// While someone speaks, the open utterance is read about once a second for the tail, and
  /// `finish` reads what is still open and settles it.
  @Test func theTailReadsTheOpenUtteranceAndFinishSettlesIt() async {
    let reads = Reads()
    let seen = Seen()
    let session = await Self.session(reads: reads)
    let watcher = Task {
      for await transcript in session.updates { await seen.saw(transcript) }
      await seen.end()
    }
    // 40 chunks: 10.2 s of speech with no pause, so nothing closes before `finish`.
    let samples = Self.audio([Float](repeating: 0.9, count: 40))
    await Self.feed(samples, to: session, pause: .milliseconds(2))
    #expect(await Self.eventually { await !seen.tails.isEmpty })
    let transcript = await session.finish()
    await watcher.value

    #expect(await seen.ended)
    #expect(transcript.settled == [LiveSegment(text: "\(samples.count)", start: 0, end: 10.24)])
    #expect(transcript.tail == "")
    // At most one tail read per second of audio, and the final read.
    #expect(await reads.count <= 11)
    #expect(await reads.mostAtOnce == 1)
  }

  /// `cancel` waits for the read already running, so the engine is free once it returns, and
  /// reads nothing after it. The updates end, and `finish` after it changes nothing.
  @Test func cancelReadsNothingMore() async {
    let reads = Reads()
    let seen = Seen()
    let session = await Self.session(reads: reads) { _ in .milliseconds(200) }
    let watcher = Task {
      for await transcript in session.updates { await seen.saw(transcript) }
      await seen.end()
    }
    await Self.feed(Self.audio(Self.speech + Self.pause + Self.speech + Self.pause), to: session)
    #expect(await Self.eventually { await reads.running == 1 })
    await session.cancel()
    #expect(await reads.running == 0)
    let count = await reads.count
    try? await Task.sleep(for: .milliseconds(300))
    #expect(await reads.count == count)
    await watcher.value
    #expect(await seen.ended)
    #expect(await session.finish().settled.isEmpty)
  }

  /// `finish` called twice, or `cancel` after it, returns the same transcript.
  @Test func finishTwiceReturnsTheSameTranscript() async {
    let session = await Self.session(reads: Reads())
    await Self.feed(Self.audio(Self.speech + Self.pause), to: session)
    let first = await session.finish()
    await session.cancel()
    #expect(first.settled.count == 1)
    #expect(await session.finish() == first)
  }

  /// A buffer at another rate is not read as 16 kHz: it reads as silence of the same length,
  /// so the speech after it keeps its place in time. 16,384 frames at 32 kHz are two chunks.
  @Test func aBufferInAnotherFormatKeepsItsTime() async {
    let wrong = Counter()
    let session = await Self.make(reads: Reads(), onWrongFormat: { wrong.add() }).session
    let other = AVAudioFormat(
      commonFormat: .pcmFormatFloat32, sampleRate: 32_000, channels: 1, interleaved: false)!
    let buffer = AVAudioPCMBuffer(pcmFormat: other, frameCapacity: 16_384)!
    buffer.frameLength = 16_384
    for index in 0..<16_384 { buffer.floatChannelData![0][index] = 0.9 }
    session.feed(buffer)
    await Self.feed(Self.audio(Self.speech + Self.pause), to: session)
    let transcript = await session.finish()
    #expect(wrong.value == 1)
    #expect(transcript.settled.map(\.start) == [Double(2 * Self.chunk - 1_600) / 16_000])
  }

  /// A cancel and then a finish while a slow read runs: both wait for the read, and the end is
  /// reported once, after it.
  @Test func aSessionEndsOnceAfterItsLastRead() async {
    let reads = Reads()
    let ends = Ends()
    let session = await Self.make(
      reads: reads, delay: { _ in .milliseconds(300) },
      onEnd: { await ends.end(readsRunning: await reads.running) }
    ).session
    await Self.feed(Self.audio(Self.speech + Self.pause), to: session)
    #expect(await Self.eventually { await reads.running == 1 })
    let cancelling = Task { await session.cancel() }
    try? await Task.sleep(for: .milliseconds(30))
    _ = await session.finish()
    #expect(await reads.running == 0)
    await cancelling.value
    await session.cancel()
    #expect(await ends.count == 1)
    #expect(await ends.readsRunning == [0])
  }

  /// A minute of speech and pauses, a 20 s run of speech among them: what the pipeline holds
  /// stays under 25 s, the open utterance and the 10 s it lets go of at a time.
  @Test func theAudioHeldStaysBounded() async {
    let (session, pipeline) = await Self.make(reads: Reads())
    let seconds = { (count: Double, probability: Float) in
      [Float](repeating: probability, count: Int(count * 16_000 / Double(Self.chunk)))
    }
    var probabilities = seconds(20, 0.9) + seconds(2, 0.1)
    for _ in 0..<3 { probabilities += seconds(8, 0.9) + seconds(2, 0.1) }
    probabilities += seconds(8, 0.1)
    let samples = Self.audio(probabilities)
    var most = 0
    var offset = 0
    while offset < samples.count {
      let next = min(offset + 16_000, samples.count)
      await Self.feed(Array(samples[offset..<next]), to: session, pause: .milliseconds(1))
      most = max(most, await pipeline.retainedSamples)
      offset = next
    }
    _ = await session.finish()
    #expect(most > 8 * 16_000)
    #expect(most < 25 * 16_000)
  }
}

/// The ends a session reported, and how many reads were running at each.
actor Ends {
  private(set) var count = 0
  private(set) var readsRunning: [Int] = []
  func end(readsRunning running: Int) {
    count += 1
    readsRunning.append(running)
  }
}

/// A count the audio thread can bump.
final class Counter: @unchecked Sendable {
  private let lock = NSLock()
  private var count = 0
  var value: Int { lock.withLock { count } }
  func add() { lock.withLock { count += 1 } }
}

/// What the transcriber refuses before it loads anything.
@Suite("Streaming transcriber")
struct StreamingTranscriberTests {
  let temp = TempDir()

  @Test func refusesAnythingButSileroAndParakeet() {
    #expect(throws: FluidAudioEngineError.wrongModel(ModelEntry.parakeetV3.id)) {
      try StreamingTranscriber(
        vad: .parakeetV3, vadFolder: temp.url, transcription: .parakeetV3,
        transcriptionFolder: temp.url)
    }
    #expect(throws: FluidAudioEngineError.wrongModel(ModelEntry.pyannoteDiarizer.id)) {
      try StreamingTranscriber(
        vad: .sileroVad, vadFolder: temp.url, transcription: .pyannoteDiarizer,
        transcriptionFolder: temp.url)
    }
  }

  /// Models that load in 50 ms, counting loads, read a chunk's first sample as its speech
  /// probability, and answer each read with its length.
  actor Loads {
    private(set) var count = 0
    func load() async {
      count += 1
      try? await Task.sleep(for: .milliseconds(50))
    }
  }

  static func fakes(_ loads: Loads) -> LiveModels {
    LiveModels(
      prepare: { await loads.load() },
      detector: { { $0.first ?? 0 } },
      reader: { _ in { "\($0.count)" } })
  }

  /// Session A finished, B started, then a late `cancel` of A: B is still the session in
  /// progress, so another `start` is refused until B ends.
  @Test func aLateEndOfAnEarlierSessionDoesNotFreeTheEngine() async throws {
    let transcriber = StreamingTranscriber(models: Self.fakes(Loads()))
    let first = try await transcriber.start(language: nil)
    await LivePipelineTests.feed(
      LivePipelineTests.audio(LivePipelineTests.speech + LivePipelineTests.pause), to: first)
    #expect(await first.finish().settled.count == 1)
    let second = try await transcriber.start(language: "fr")
    await first.cancel()
    _ = await first.finish()
    await #expect(throws: FluidAudioEngineError.sessionInProgress) {
      _ = try await transcriber.start(language: nil)
    }
    await second.cancel()
    let third = try await transcriber.start(language: nil)
    await third.cancel()
  }

  /// Overlapping calls, the app's `prepare` and `start`'s own among them, share one load.
  @Test func overlappingPreparesLoadOnce() async throws {
    let loads = Loads()
    let transcriber = StreamingTranscriber(models: Self.fakes(loads))
    async let one: Void = transcriber.prepare()
    async let two: Void = transcriber.prepare()
    async let session = transcriber.start(language: nil)
    _ = try await (one, two)
    await try session.cancel()
    #expect(await loads.count == 1)
  }

  /// Nothing installed: `start` says so, downloads nothing, and a failed start does not count
  /// as a session in progress.
  @Test func startWithoutTheModelsThrows() async throws {
    let transcriber = try StreamingTranscriber(
      vad: .sileroVad, vadFolder: temp.url, transcription: .parakeetV3,
      transcriptionFolder: temp.url)
    for _ in 0..<2 {
      await #expect(throws: FluidAudioEngineError.notInstalled("Silero VAD")) {
        _ = try await transcriber.start(language: "fr")
      }
    }
  }
}

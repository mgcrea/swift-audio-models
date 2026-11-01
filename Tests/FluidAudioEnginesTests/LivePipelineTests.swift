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
    func begin(_ length: Int) {
      count += 1
      running += 1
      mostAtOnce = max(mostAtOnce, running)
      lengths.append(length)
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

  static func session(reads: Reads, delay: @escaping @Sendable (Int) -> Duration = { _ in .zero })
    async -> LiveSession
  {
    await LivePipeline.session(
      format: format,
      detect: { $0.first ?? 0 },
      read: { samples in
        await reads.begin(samples.count)
        try? await Task.sleep(for: delay(samples.count))
        await reads.end()
        return "\(samples.count)"
      })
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

  /// Three utterances, read slowest first, settle in the order they were spoken, each over its
  /// own samples, and the reader never runs two reads at once.
  @Test func closesSettleInOrder() async {
    let reads = Reads()
    let session = await Self.session(reads: reads) { length in
      .milliseconds(max(0, 60 - length / 1_000))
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

  /// A buffer at another rate is dropped, not read as 16 kHz.
  @Test func aBufferInAnotherFormatIsDropped() async {
    let session = await Self.session(reads: Reads())
    let other = AVAudioFormat(
      commonFormat: .pcmFormatFloat32, sampleRate: 44_100, channels: 1, interleaved: false)!
    let buffer = AVAudioPCMBuffer(pcmFormat: other, frameCapacity: 44_100)!
    buffer.frameLength = 44_100
    for index in 0..<44_100 { buffer.floatChannelData![0][index] = 0.9 }
    session.feed(buffer)
    #expect(await session.finish() == LiveTranscript())
  }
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

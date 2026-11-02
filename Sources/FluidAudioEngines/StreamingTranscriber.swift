@preconcurrency import AVFoundation
import AudioModels
import FluidAudio
import Foundation
import SpeechTranscription

/// Live transcription: batch Parakeet run on the utterances Silero VAD cuts from the stream at
/// its pauses. The live engine the streaming bench chose (`parakeet-v3-chunked-smart-250`):
/// FluidAudio's streaming models read only English, or French worse than this does.
///
/// A closed utterance settles as one segment, read once by the batch engine with the session's
/// language. While one is open, the engine reads it again as the tail, at most once a second
/// and only when nothing else is being read. An utterance is never longer than 15 s, so that
/// costs a bounded amount a second however long the session runs. See `UtteranceCutter` for
/// where utterances are cut.
///
/// Both models come from folders an app's store installed and load offline. One session runs
/// at a time, since the engine reads one utterance at a time: `start` throws while another has
/// neither finished nor been cancelled.
public actor StreamingTranscriber {
  static let sampleRate = 16_000

  private let models: LiveModels
  private var preparation: Task<Void, any Error>?
  /// The running session's token, nil when none runs: only its own end clears it.
  private var current: Int?
  private var started = 0

  /// `vad` is `ModelEntry.sileroVad`, installed in `vadFolder`; `transcription` is a batch
  /// Parakeet entry, normally `.parakeetV3`, installed in `transcriptionFolder`. Nothing loads
  /// until `prepare` or `start`.
  public init(vad: ModelEntry, vadFolder: URL, transcription: ModelEntry, transcriptionFolder: URL)
    throws
  {
    guard vad.id == ModelEntry.sileroVad.id else { throw FluidAudioEngineError.wrongModel(vad.id) }
    let fluid = FluidLiveModels(
      vadFolder: vadFolder,
      engine: try ParakeetEngine(entry: transcription, folder: transcriptionFolder))
    models = LiveModels(
      prepare: { try await fluid.prepare() },
      detector: { try await fluid.detector() },
      reader: { fluid.reader(hint: $0) })
  }

  /// On other models: the tests' fakes.
  init(models: LiveModels) {
    self.models = models
  }

  /// Loads both models and warms the engine with two 1 s reads of silence: the first reads
  /// after a load pay for Core ML's own set-up, which should not fall on the first utterance.
  /// `start` does this itself; calling it first only moves the wait earlier. Calls that overlap
  /// share one load, and a load that failed is tried again by the next call.
  public func prepare() async throws {
    let task = preparation ?? Task { try await models.prepare() }
    preparation = task
    do {
      try await task.value
    } catch {
      if preparation == task { preparation = nil }
      throw error
    }
  }

  /// A new session. `language` is the hint the batch engine takes ("fr", "en"), or nil to
  /// detect it per utterance.
  public func start(language: String?) async throws -> LiveSession {
    guard current == nil else { throw FluidAudioEngineError.sessionInProgress }
    started += 1
    let token = started
    current = token
    do {
      try await prepare()
      let detect = try await models.detector()
      guard
        let format = AVAudioFormat(
          commonFormat: .pcmFormatFloat32, sampleRate: Double(Self.sampleRate), channels: 1,
          interleaved: false)
      else { throw FluidAudioEngineError.unsupportedAudioFormat }
      return await LivePipeline.make(
        format: format, detect: detect, read: models.reader(language.map { LanguageCode($0) }),
        onEnd: { await self.ended(token) }
      ).session
    } catch {
      ended(token)
      throw error
    }
  }

  /// A session's end, once its engine is free. A late end of an earlier session changes
  /// nothing.
  private func ended(_ token: Int) {
    if current == token { current = nil }
  }
}

/// What a live session runs on: a load, a speech detector per session, and a reader for a
/// language. The transcriber's are FluidAudio's; tests hand it fakes.
struct LiveModels: Sendable {
  let prepare: @Sendable () async throws -> Void
  let detector: @Sendable () async throws -> LivePipeline.Detect
  let reader: @Sendable (LanguageCode?) -> LivePipeline.Read
}

/// Silero and batch Parakeet from the installed folders.
private actor FluidLiveModels {
  private let vadFolder: URL
  private let engine: ParakeetEngine
  private var vad: VadManager?

  init(vadFolder: URL, engine: ParakeetEngine) {
    self.vadFolder = vadFolder
    self.engine = engine
  }

  func prepare() async throws {
    if vad == nil {
      vad = try await SileroVad.manager(from: vadFolder, threshold: UtteranceCutter.speechThreshold)
    }
    try await engine.prepare()
    let silence = [Float](repeating: 0, count: StreamingTranscriber.sampleRate)
    for _ in 0..<2 {
      _ = try await engine.transcribe(
        TranscriptionRequest(
          audio: .samples(silence, sampleRate: StreamingTranscriber.sampleRate)))
    }
  }

  /// A detector with its own streaming state, for one session.
  func detector() throws -> LivePipeline.Detect {
    guard let vad else {
      throw FluidAudioEngineError.notInstalled(ModelEntry.sileroVad.displayName)
    }
    let stream = SileroStream(vad: vad)
    return { await stream.probability(of: $0) }
  }

  /// A read that fails settles as nothing: the session goes on, and the recording itself is
  /// the app's to keep.
  nonisolated func reader(hint: LanguageCode?) -> LivePipeline.Read {
    let engine = engine
    return { samples in
      let request = TranscriptionRequest(
        audio: .samples(samples, sampleRate: StreamingTranscriber.sampleRate), languageHint: hint)
      return (try? await engine.transcribe(request))?.text ?? ""
    }
  }
}

/// Silero's streaming state for one session. A chunk the model fails on reads as silence.
private actor SileroStream {
  private let vad: VadManager
  private var state: VadStreamState

  init(vad: VadManager) {
    self.vad = vad
    state = VadStreamState.initial()
  }

  func probability(of chunk: [Float]) async -> Float {
    // The segmentation config is unused: `UtteranceCutter` reads the probability alone.
    guard let result = try? await vad.processStreamingChunk(chunk, state: state) else { return 0 }
    state = result.state
    return result.probability
  }
}

/// One session's work, behind the models it is handed, so it runs in tests on fakes.
///
/// Two tasks. The drain takes the fed samples in order, runs the detector on each whole chunk,
/// drives the cutter and keeps the audio an utterance not yet read may need. The reader reads
/// jobs one at a time, in the order they were queued: each closed utterance, and now and then
/// the open one for the tail. So the drain never waits on the engine, settles land in the order
/// the utterances closed, and the engine never reads two things at once.
///
/// The session ends once, in one stored task that `finish` and `cancel` both wait on. A `finish`
/// waits for the drain to take every sample fed, closes what is open, waits for the reader to
/// read everything queued and returns the transcript. A `cancel` stops both tasks, even during
/// a `finish`: a read already running is waited for and its text dropped. Either way `onEnd`
/// runs once, after the reader has stopped, so the engine is free when it is called, and every
/// later `finish` or `cancel` waits for that same end.
actor LivePipeline {
  typealias Detect = @Sendable ([Float]) async -> Float
  typealias Read = @Sendable ([Float]) async -> String

  /// Anything shorter is padded with silence to 1 s: FluidAudio refuses under 0.3 s, and pads
  /// to a second itself.
  static let minimumReadSamples = 16_000
  /// The open utterance is read again once it has this much new audio, 1 s.
  static let tailIntervalSamples = 16_000
  /// Audio no longer needed is let go in steps of 10 s, not on every buffer.
  static let trimSamples = 160_000

  enum Job: Sendable {
    case settle([Float], Range<Int>)
    /// The open utterance so far, read when `closes` stood at `generation`.
    case tail([Float], generation: Int)
  }

  private enum Phase {
    case running
    case finishing
    /// Finished, every utterance read.
    case finished
    case cancelled
  }

  private let detect: Detect
  private let onEnd: @Sendable () async -> Void
  private let updates: AsyncStream<LiveTranscript>.Continuation
  private let jobs: AsyncStream<Job>.Continuation
  private var drain: Task<Void, Never>?
  private var reader: Task<Void, Never>?
  /// The session's end, whichever of `finish` and `cancel` started it.
  private var ending: Task<LiveTranscript, Never>?
  private var phase = Phase.running
  /// Whether samples and reads still count: not once the session has ended or is cancelled.
  private var live: Bool { phase == .running || phase == .finishing }

  private var cutter = UtteranceCutter()
  private var segmenter = LiveSegmenter()
  private var published = LiveTranscript()
  /// Samples fed and not yet in a whole chunk.
  private var pending: [Float] = []
  /// Every sample fed from `base` on.
  private var audio: [Float] = []
  private var base = 0
  /// Jobs queued and not yet completed.
  private var queued = 0
  /// Where the last tail read ended.
  private var tailMark = 0
  /// Utterances closed so far: a tail read before the latest close is stale.
  private var closes = 0

  private var fed: Int { base + audio.count }

  /// The samples held: what an utterance not yet read may need, and a partial chunk.
  var retainedSamples: Int { audio.count + pending.count }

  /// Builds a session and starts its two tasks; the pipeline is returned for tests to look
  /// into. `onWrongFormat` is called, on the audio thread, for a buffer `feed` cannot read.
  static func make(
    format: AVAudioFormat, detect: @escaping Detect, read: @escaping Read,
    onEnd: @escaping @Sendable () async -> Void = {},
    onWrongFormat: @escaping @Sendable () -> Void = {
      assertionFailure("A live session was fed a buffer not in its format")
    }
  ) async -> (session: LiveSession, pipeline: LivePipeline) {
    let (input, feeder) = AsyncStream<[Float]>.makeStream()
    let (updates, publisher) = AsyncStream<LiveTranscript>.makeStream(
      bufferingPolicy: .bufferingNewest(1))
    let (jobs, queue) = AsyncStream<Job>.makeStream()
    let pipeline = LivePipeline(detect: detect, onEnd: onEnd, updates: publisher, jobs: queue)
    await pipeline.begin(input: input, jobs: jobs, read: read)
    let sampleRate = format.sampleRate
    let session = LiveSession(
      format: format,
      // The audio thread: a copy and a yield, never a wait.
      feed: { buffer in
        guard buffer.frameLength > 0 else { return }
        let given = buffer.format
        guard given.sampleRate == sampleRate, given.commonFormat == .pcmFormatFloat32,
          given.channelCount == 1 || !given.isInterleaved,
          let channel = buffer.floatChannelData?[0]
        else {
          // Read as silence of the same length, so every later time still lines up with the
          // app's recording of the same buffers.
          onWrongFormat()
          let frames = Double(buffer.frameLength) * sampleRate / max(given.sampleRate, 1)
          feeder.yield([Float](repeating: 0, count: Int(frames.rounded())))
          return
        }
        feeder.yield(Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))))
      },
      updates: updates,
      finish: {
        feeder.finish()
        return await pipeline.finish()
      },
      cancel: {
        feeder.finish()
        await pipeline.cancel()
      })
    return (session, pipeline)
  }

  private init(
    detect: @escaping Detect, onEnd: @escaping @Sendable () async -> Void,
    updates: AsyncStream<LiveTranscript>.Continuation, jobs: AsyncStream<Job>.Continuation
  ) {
    self.detect = detect
    self.onEnd = onEnd
    self.updates = updates
    self.jobs = jobs
  }

  private func begin(input: AsyncStream<[Float]>, jobs: AsyncStream<Job>, read: @escaping Read) {
    drain = Task.detached { [self] in
      for await samples in input { await self.ingest(samples) }
    }
    reader = Task.detached { [self] in
      for await job in jobs {
        let text: String? = await self.wants(job) ? await read(job.samples) : nil
        await self.complete(job, text)
      }
    }
  }

  // MARK: - The drain

  private func ingest(_ samples: [Float]) async {
    guard live else { return }
    audio += samples
    pending += samples
    while pending.count >= UtteranceCutter.chunkSamples {
      let chunk = Array(pending.prefix(UtteranceCutter.chunkSamples))
      pending.removeFirst(UtteranceCutter.chunkSamples)
      let probability = await detect(chunk)
      guard live else { return }
      apply(cutter.push(probability))
    }
    scheduleTail()
    let keep = min(cutter.keepFrom, fed)
    if keep - base >= Self.trimSamples {
      audio.removeFirst(keep - base)
      base = keep
    }
  }

  private func apply(_ events: [UtteranceCutter.Event]) {
    for case .closed(let range) in events {
      closes += 1
      // Queued even when empty, so the tail it ends is cleared in its turn.
      enqueue(.settle(Self.padded(samples(range)), range))
    }
  }

  private func scheduleTail() {
    guard phase == .running, queued == 0, let open = cutter.openStart,
      fed - max(tailMark, open) >= Self.tailIntervalSamples
    else { return }
    tailMark = fed
    enqueue(.tail(Self.padded(samples(open..<fed)), generation: closes))
  }

  private func samples(_ range: Range<Int>) -> [Float] {
    let lower = min(max(range.lowerBound, base), fed)
    let upper = max(min(range.upperBound, fed), lower)
    return Array(audio[(lower - base)..<(upper - base)])
  }

  private static func padded(_ samples: [Float]) -> [Float] {
    guard !samples.isEmpty, samples.count < minimumReadSamples else { return samples }
    return samples + [Float](repeating: 0, count: minimumReadSamples - samples.count)
  }

  private func enqueue(_ job: Job) {
    queued += 1
    jobs.yield(job)
  }

  // MARK: - The reader

  /// Whether a job is still worth reading: an empty utterance or a stale tail is not.
  private func wants(_ job: Job) -> Bool {
    switch job {
    case .settle(let samples, _): live && !samples.isEmpty
    case .tail(_, let generation): phase == .running && generation == closes
    }
  }

  private func complete(_ job: Job, _ text: String?) {
    queued -= 1
    guard live else { return }
    switch job {
    case .settle(_, let range):
      segmenter.settle(text ?? "", start: range.lowerBound, end: range.upperBound)
    case .tail(_, let generation):
      if let text, phase == .running, generation == closes { segmenter.tail(text) }
    }
    publish()
    scheduleTail()
  }

  private func publish() {
    guard segmenter.transcript != published else { return }
    published = segmenter.transcript
    updates.yield(published)
  }

  // MARK: - Ending

  func finish() async -> LiveTranscript {
    if ending == nil {
      phase = .finishing
      ending = Task { await self.wrapUp() }
    }
    return await ending!.value
  }

  func cancel() async {
    if live {
      phase = .cancelled
      drain?.cancel()
      reader?.cancel()
      jobs.finish()
      updates.finish()
    }
    // A `finish` already running sees the cancel and ends early; it still waits for the reader.
    if ending == nil { ending = Task { await self.end() } }
    _ = await ending!.value
  }

  /// `finish`'s end. A `cancel` part way through cuts it short.
  private func wrapUp() async -> LiveTranscript {
    await drain?.value
    if phase == .finishing, !pending.isEmpty {
      let probability = await detect(pending)
      if phase == .finishing { apply(cutter.push(probability, count: pending.count)) }
    }
    if phase == .finishing {
      pending = []
      apply(cutter.finish(at: fed))
      jobs.finish()
    }
    await reader?.value
    if phase == .finishing {
      phase = .finished
      segmenter.tail("")
      publish()
      updates.finish()
    }
    return await end()
  }

  /// Both tasks stopped, the audio let go, and `onEnd` told, once.
  private func end() async -> LiveTranscript {
    await reader?.value
    await drain?.value
    audio = []
    pending = []
    await onEnd()
    return segmenter.transcript
  }
}

extension LivePipeline.Job {
  fileprivate var samples: [Float] {
    switch self {
    case .settle(let samples, _), .tail(let samples, _): samples
    }
  }
}

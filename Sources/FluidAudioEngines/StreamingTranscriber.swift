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

  private let vadFolder: URL
  private let engine: ParakeetEngine
  private var vad: VadManager?
  private var warmed = false
  private var running = false

  /// `vad` is `ModelEntry.sileroVad`, installed in `vadFolder`; `transcription` is a batch
  /// Parakeet entry, normally `.parakeetV3`, installed in `transcriptionFolder`. Nothing loads
  /// until `prepare` or `start`.
  public init(vad: ModelEntry, vadFolder: URL, transcription: ModelEntry, transcriptionFolder: URL)
    throws
  {
    guard vad.id == ModelEntry.sileroVad.id else { throw FluidAudioEngineError.wrongModel(vad.id) }
    self.vadFolder = vadFolder
    engine = try ParakeetEngine(entry: transcription, folder: transcriptionFolder)
  }

  /// Loads both models and warms the engine with two 1 s reads of silence: the first reads
  /// after a load pay for Core ML's own set-up, which should not fall on the first utterance.
  /// `start` does this itself; calling it first only moves the wait earlier.
  public func prepare() async throws {
    if vad == nil {
      vad = try await SileroVad.manager(from: vadFolder, threshold: UtteranceCutter.speechThreshold)
    }
    guard !warmed else { return }
    try await engine.prepare()
    let silence = [Float](repeating: 0, count: Self.sampleRate)
    for _ in 0..<2 {
      _ = try await engine.transcribe(
        TranscriptionRequest(audio: .samples(silence, sampleRate: Self.sampleRate)))
    }
    warmed = true
  }

  /// A new session. `language` is the hint the batch engine takes ("fr", "en"), or nil to
  /// detect it per utterance.
  public func start(language: String?) async throws -> LiveSession {
    guard !running else { throw FluidAudioEngineError.sessionInProgress }
    running = true
    do {
      try await prepare()
      guard let vad,
        let format = AVAudioFormat(
          commonFormat: .pcmFormatFloat32, sampleRate: Double(Self.sampleRate), channels: 1,
          interleaved: false)
      else { throw FluidAudioEngineError.unsupportedAudioFormat }
      let silero = SileroStream(vad: vad)
      let engine = engine
      let hint = language.map { LanguageCode($0) }
      return await LivePipeline.session(
        format: format,
        detect: { await silero.probability(of: $0) },
        // A read that fails settles as nothing: the session goes on, and the recording itself
        // is the app's to keep.
        read: { samples in
          let request = TranscriptionRequest(
            audio: .samples(samples, sampleRate: Self.sampleRate), languageHint: hint)
          return (try? await engine.transcribe(request))?.text ?? ""
        },
        onEnd: { await self.ended() })
    } catch {
      running = false
      throw error
    }
  }

  private func ended() {
    running = false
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
/// `finish` waits for the drain to take every sample fed, closes what is open, waits for the
/// reader to read everything queued and returns the transcript. `cancel` stops both: a read
/// already running is waited for, so the engine is free when it returns, and its text dropped.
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
    case stopped
  }

  private let detect: Detect
  private let updates: AsyncStream<LiveTranscript>.Continuation
  private let jobs: AsyncStream<Job>.Continuation
  private var drain: Task<Void, Never>?
  private var reader: Task<Void, Never>?
  private var finishing: Task<LiveTranscript, Never>?
  private var phase = Phase.running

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

  /// Builds a session and starts its two tasks.
  static func session(
    format: AVAudioFormat, detect: @escaping Detect, read: @escaping Read,
    onEnd: @escaping @Sendable () async -> Void = {}
  ) async -> LiveSession {
    let (input, feeder) = AsyncStream<[Float]>.makeStream()
    let (updates, publisher) = AsyncStream<LiveTranscript>.makeStream(
      bufferingPolicy: .bufferingNewest(1))
    let (jobs, queue) = AsyncStream<Job>.makeStream()
    let pipeline = LivePipeline(detect: detect, updates: publisher, jobs: queue)
    await pipeline.begin(input: input, jobs: jobs, read: read)
    let sampleRate = format.sampleRate
    return LiveSession(
      format: format,
      // The audio thread: a copy and a yield, never a wait.
      feed: { buffer in
        guard buffer.format.sampleRate == sampleRate,
          buffer.format.commonFormat == .pcmFormatFloat32,
          let channel = buffer.floatChannelData?[0], buffer.frameLength > 0
        else { return }
        feeder.yield(Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))))
      },
      updates: updates,
      finish: {
        feeder.finish()
        let transcript = await pipeline.finish()
        await onEnd()
        return transcript
      },
      cancel: {
        feeder.finish()
        await pipeline.cancel()
        await onEnd()
      })
  }

  private init(
    detect: @escaping Detect, updates: AsyncStream<LiveTranscript>.Continuation,
    jobs: AsyncStream<Job>.Continuation
  ) {
    self.detect = detect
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
    guard phase != .stopped else { return }
    audio += samples
    pending += samples
    while pending.count >= UtteranceCutter.chunkSamples {
      let chunk = Array(pending.prefix(UtteranceCutter.chunkSamples))
      pending.removeFirst(UtteranceCutter.chunkSamples)
      let probability = await detect(chunk)
      guard phase != .stopped else { return }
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
    case .settle(let samples, _): phase != .stopped && !samples.isEmpty
    case .tail(_, let generation): phase == .running && generation == closes
    }
  }

  private func complete(_ job: Job, _ text: String?) {
    queued -= 1
    guard phase != .stopped else { return }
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
    if let finishing { return await finishing.value }
    guard phase == .running else { return segmenter.transcript }
    phase = .finishing
    let task = Task { await self.wrapUp() }
    finishing = task
    return await task.value
  }

  private func wrapUp() async -> LiveTranscript {
    await drain?.value
    guard phase == .finishing else { return segmenter.transcript }
    if !pending.isEmpty {
      let probability = await detect(pending)
      guard phase == .finishing else { return segmenter.transcript }
      apply(cutter.push(probability, count: pending.count))
      pending = []
    }
    apply(cutter.finish(at: fed))
    jobs.finish()
    await reader?.value
    guard phase == .finishing else { return segmenter.transcript }
    phase = .stopped
    segmenter.tail("")
    publish()
    updates.finish()
    audio = []
    return segmenter.transcript
  }

  func cancel() async {
    guard phase != .stopped else { return }
    phase = .stopped
    drain?.cancel()
    reader?.cancel()
    jobs.finish()
    updates.finish()
    await reader?.value
    await drain?.value
    audio = []
    pending = []
  }
}

extension LivePipeline.Job {
  fileprivate var samples: [Float] {
    switch self {
    case .settle(let samples, _), .tail(let samples, _): samples
    }
  }
}

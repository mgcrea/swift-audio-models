@preconcurrency import AVFoundation
import AudioModels
import CoreML
import FluidAudio
import Foundation
import SpeechTranscription
import Testing

@testable import FluidAudioEngines

/// FluidAudio's true streaming variants on long recordings: whether a call costs more an hour
/// in than it did at the start, how fast they run, and how far their words are from batch
/// Parakeet v3's. A measurement to choose a live engine by, not a check: it asserts nothing
/// about the numbers. Off unless AUDIO_MODELS_STREAMING_BENCH names a folder of audio files:
/// `AUDIO_MODELS_STREAMING_BENCH=<folder> swift test -c release --filter StreamingBenchTests`.
///
/// Each audio file may sit beside a `.txt` reference transcript and a `.lang` file holding
/// `en` or `fr`. With a `.txt`, WER is against it, and batch v3 gets a row of its own against
/// the same text; without one, WER is against batch v3's output. AUDIO_MODELS_STREAMING_
/// BENCH_VARIANTS, a comma-separated list of row names, runs only those. The table is printed
/// and also kept in the folder as streaming-bench-results.md, rewritten after every row.
///
/// `parakeet-v3-chunked` is batch v3 on the utterances Silero's streaming VAD cuts from the
/// same 100 ms buffers: threshold 0.5 (out below 0.35), a cut after 500 ms of silence, 100 ms
/// of padding each side, and a hard cut at 15 s of speech, the same for every file. Its p95
/// columns are the latency from feeding the buffer that closed the utterance to its text, each
/// with n, the utterances in its window, and it adds how many utterances there were and their
/// mean length. Its downloaded MB is the VAD's. `-smart` rows cut an utterance that reaches
/// 12 s at its quietest chunk of the last 3 s instead (soft cuts), keeping 15 s as the cap;
/// `-300` and `-250` set the silence to 0.3 s and 0.25 s (see `vadSegmentation`).
/// `-smart-250` is the live engine `StreamingTranscriber` ships, and it cuts with the same
/// `UtteranceCutter`, so what it measures is what ships: that adds joining a soft cut's
/// remainder under 0.3 s back to the utterance before it, counted after the soft and hard cuts.
///
/// It prints numbers only, never a transcript: the recordings it is run on can be private
/// conversations.
///
/// Models download into ~/Library/Caches/AudioModelsLiveTest/streaming-bench, one folder per
/// variant, so the bytes a variant downloads are its own even where two share a repo. The
/// download runs with the network on; the variant then loads again and runs with FluidAudio's
/// offline mode on, as `LiveFluidAudioTests` does, so one that reached for the network while
/// transcribing would fail here. The flag is one for the whole process, hence `.serialized`.
@Suite(
  "Streaming bench",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_STREAMING_BENCH"] != nil),
  .serialized)
struct StreamingBenchTests {
  static let cacheRoot = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
    .appending(path: "AudioModelsLiveTest/streaming-bench", directoryHint: .isDirectory)

  /// The variants the plan names; the multilingual Nemotron 3.5, which FluidAudio ships beside
  /// them without a `StreamingModelVariant` case (latin vocabulary: en, es, fr, it, pt, de),
  /// with and without its forced language prefix; and batch v3 on utterances a VAD cuts, which
  /// is not a streaming model but could stand in for one.
  static let candidates: [Candidate] =
    [
      StreamingModelVariant.parakeetEou160ms, .parakeetEou320ms, .nemotron560ms,
      .nemotron1120ms, .parakeetUnified320ms, .parakeetUnified1120ms,
    ].map(Candidate.variant) + [
      .multilingual(chunkMs: 560, forcedPrefix: false),
      .multilingual(chunkMs: 1120, forcedPrefix: false),
      .multilingual(chunkMs: 1120, forcedPrefix: true),
      .multilingual(chunkMs: 2240, forcedPrefix: true),
      .chunkedV3(smart: false, minSilence: 0.5),
      .chunkedV3(smart: true, minSilence: 0.5),
      .chunkedV3(smart: true, minSilence: 0.3),
      .chunkedV3(smart: true, minSilence: 0.25),
    ]

  enum Candidate: Sendable {
    case variant(StreamingModelVariant)
    case multilingual(chunkMs: Int, forcedPrefix: Bool)
    /// `smart` cuts a long utterance at its quietest chunk rather than at 15 s; `minSilence` is
    /// the VAD's `minSilenceDuration`.
    case chunkedV3(smart: Bool, minSilence: Double)

    /// The row that cuts with `UtteranceCutter`, whose settings are these.
    var cutsLikeTheLiveEngine: Bool {
      if case .chunkedV3(true, 0.25) = self { true } else { false }
    }

    var name: String {
      switch self {
      case .variant(let variant): variant.rawValue
      case .multilingual(let chunkMs, let forced):
        "nemotron-multilingual-\(chunkMs)ms" + (forced ? "-forced" : "")
      case .chunkedV3(let smart, let minSilence):
        "parakeet-v3-chunked" + (smart ? "-smart" : "")
          + (minSilence == 0.5 ? "" : "-\(Int((minSilence * 1000).rounded()))")
      }
    }
  }

  /// One loaded engine, behind the calls the bench makes.
  enum Engine: Sendable {
    case streaming(any StreamingAsrManager)
    case multilingual(StreamingNemotronMultilingualAsrManager)

    func append(_ buffer: sending AVAudioPCMBuffer) async throws {
      switch self {
      case .streaming(let manager): try await manager.appendAudio(buffer)
      case .multilingual(let manager): try await manager.appendAudio(buffer)
      }
    }

    func process() async throws {
      switch self {
      case .streaming(let manager): try await manager.processBufferedAudio()
      // Its own drain: `process(samples:)` appends nothing and runs every whole chunk.
      case .multilingual(let manager): _ = try await manager.process(samples: [])
      }
    }

    /// The count of per-token timestamps and of end-of-utterance events so far, before
    /// `finish()` clears them; nil where the engine has no such thing.
    func capabilities() async -> (timestamps: Int?, eou: Int?) {
      switch self {
      case .streaming(let manager):
        if let eou = manager as? StreamingEouAsrManager {
          return (await eou.getTokenTimestampsMs().count, await eou.getEouTimestampsMs().count)
        }
        if let nemotron = manager as? StreamingNemotronAsrManager {
          return (await nemotron.getTokenTimings().count, nil)
        }
        if let unified = manager as? StreamingUnifiedAsrManager {
          return (await unified.consumeTokenTimings().count, nil)
        }
        return (nil, nil)
      case .multilingual(let manager):
        return (await manager.getTokenTimings().count, nil)
      }
    }

    func finish() async throws -> String {
      switch self {
      case .streaming(let manager): try await manager.finish()
      case .multilingual(let manager): try await manager.finish()
      }
    }

    func cleanup() async {
      switch self {
      case .streaming(let manager): await manager.cleanup()
      case .multilingual(let manager): await manager.cleanup()
      }
    }
  }

  struct BenchFile {
    let url: URL
    let name: String
    let language: String
    let reference: String?
    let duration: TimeInterval
  }

  struct Run {
    var firstP95 = 0.0
    var lastP95 = 0.0
    var firstMean = 0.0
    var lastMean = 0.0
    var rtf = 0.0
    var text = ""
    var timestamps: Int?
    var eou: Int?
    var utterances: Int?
    var softCuts: Int?
    var hardCuts: Int?
    /// Soft cuts' remainders joined back, for the row that cuts with `UtteranceCutter`.
    var joinedFragments: Int?
    /// How many utterances each latency window holds, for the chunked rows.
    var firstCount: Int?
    var lastCount: Int?
    var meanUtterance: Double?
    /// p95 over the calls that did work (1 ms or more), first and last window. Where a chunk
    /// is longer than a 100 ms buffer, most calls only check the buffer and return: at 2240 ms
    /// fewer than 5 % of the calls run a chunk, and the p95 of all of them is an idle call's.
    var busyFirstP95: Double?
    var busyLastP95: Double?
  }

  // MARK: - The bench

  @Test func everyCandidateOnEveryFile() async throws {
    let environment = ProcessInfo.processInfo.environment
    let folder = URL(
      filePath: try #require(environment["AUDIO_MODELS_STREAMING_BENCH"]),
      directoryHint: .isDirectory)
    let only = environment["AUDIO_MODELS_STREAMING_BENCH_VARIANTS"].map {
      Set($0.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) })
    }
    let files = try Self.files(in: folder)
    try #require(!files.isEmpty, "no audio in \(folder.path)")

    // `swift test` holds a test's output until the run ends, and a run takes hours: the table
    // is also rewritten into the folder after every row, so it can be watched, and a variant
    // that crashes the process does not take the rows before it down with it.
    let results = folder.appending(path: "streaming-bench-results.md")
    var rows: [String] = []
    func emit(_ row: String) {
      rows.append(row)
      print("BENCH \(row)")
      try? ([Self.header] + rows).joined(separator: "\n").appending("\n")
        .write(to: results, atomically: true, encoding: .utf8)
    }

    // Batch v3 first: the reference where there is no `.txt`, a row of its own where there is.
    var batch: [String: String] = [:]
    for file in files {
      do {
        let (text, rtf) = try await Self.batchV3(file)
        batch[file.name] = text
        let wer = file.reference.map { Self.wer(reference: $0, hypothesis: text) }
        emit(
          Self.row(
            "parakeet-v3 (batch)", file, run: nil, rtf: rtf, wer: wer,
            against: file.reference == nil ? "-" : "txt", downloaded: nil, status: "ok"))
      } catch {
        emit(Self.failedRow("parakeet-v3 (batch)", file, error))
      }
    }

    for candidate in Self.candidates where only?.contains(candidate.name) ?? true {
      let root = Self.cacheRoot.appending(path: candidate.name, directoryHint: .isDirectory)
      // What the variant's own folder holds once it has loaded, which is what it downloads
      // into an empty one, and stays true on a rerun that downloads nothing.
      // For chunked v3, the VAD's: v3 itself is the batch row's, already installed.
      let downloaded: Int
      do {
        if case .chunkedV3 = candidate {
          _ = try await VadManager(config: Self.vadConfig, modelDirectory: root)
        } else {
          let engine = try await Self.load(candidate, root: root, language: "en")
          await engine.cleanup()
        }
        downloaded = Self.bytes(under: root)
      } catch {
        for file in files { emit(Self.failedRow(candidate.name, file, error)) }
        continue
      }
      for file in files {
        do {
          let run = try await Self.offline {
            if case .chunkedV3(let smart, let minSilence) = candidate {
              return try await Self.chunked(
                file, vadRoot: root, smart: smart, minSilence: minSilence,
                cutter: candidate.cutsLikeTheLiveEngine ? UtteranceCutter() : nil)
            }
            let engine = try await Self.load(candidate, root: root, language: file.language)
            do {
              let run = try await Self.stream(file, through: engine)
              await engine.cleanup()
              return run
            } catch {
              await engine.cleanup()
              throw error
            }
          }
          let reference = file.reference ?? batch[file.name]
          let wer = reference.map { Self.wer(reference: $0, hypothesis: run.text) }
          emit(
            Self.row(
              candidate.name, file, run: run, rtf: run.rtf, wer: wer,
              against: file.reference == nil ? "v3" : "txt", downloaded: downloaded,
              status: "ok"))
        } catch {
          emit(Self.failedRow(candidate.name, file, error))
        }
      }
    }

    print("BENCH TABLE\n\(Self.header)\n\(rows.joined(separator: "\n"))")
  }

  // MARK: - Loading and streaming

  /// The variant's models, downloaded into `root` unless they are there, and loaded. Each
  /// family is given `.cpuAndNeuralEngine`: `createManager()` without a configuration hands
  /// Nemotron a bare `MLModelConfiguration()`, `.all`, which its own init avoids because Core
  /// ML then routes the int8 encoder to the GPU.
  static func load(_ candidate: Candidate, root: URL, language: String) async throws -> Engine {
    switch candidate {
    case .variant(let variant):
      let manager = variant.createManager(
        configuration: MLModelConfigurationUtils.defaultConfiguration(
          computeUnits: .cpuAndNeuralEngine))
      if let eou = manager as? StreamingEouAsrManager {
        try await eou.loadModels(to: root)
      } else if let nemotron = manager as? StreamingNemotronAsrManager {
        try await nemotron.loadModels(to: root)
      } else if let unified = manager as? StreamingUnifiedAsrManager {
        try await unified.loadModels(to: root)
      } else {
        throw BenchError.unknownManager(variant.rawValue)
      }
      // The live transcript reads the partial text as it grows, and every family decodes the
      // whole of it again for this callback: its cost belongs in the measured call.
      await manager.setPartialTranscriptCallback { _ in }
      return .streaming(manager)
    case .multilingual(let chunkMs, let forcedPrefix):
      let tag = language == "fr" ? "fr-FR" : "en-US"
      let directory = try await StreamingNemotronMultilingualAsrManager.downloadVariant(
        languageCode: tag, chunkMs: chunkMs, to: root)
      let manager = StreamingNemotronMultilingualAsrManager(
        configuration: MLModelConfigurationUtils.defaultConfiguration(
          computeUnits: .cpuAndNeuralEngine))
      try await manager.loadModels(from: directory)
      await manager.setLanguage(tag)
      // Seeds the decoder with the language's tag after the language is set, and again on
      // every reset: Whisper's hard language lock.
      if forcedPrefix { await manager.setForcedPrefix(true) }
      await manager.setPartialCallback { _ in }
      return .multilingual(manager)
    case .chunkedV3:
      throw BenchError.unknownManager("parakeet-v3-chunked has no streaming engine")
    }
  }

  // MARK: - Batch v3 on utterances

  /// Silero at Silero's own threshold, 0.5, rather than FluidAudio's 0.85: a word the VAD
  /// misses is a word v3 never hears, so it errs towards speech. It leaves speech below 0.35.
  static let vadConfig = VadConfig(defaultThreshold: 0.5, computeUnits: .cpuAndNeuralEngine)

  /// An utterance ends after `minSilence` below the threshold, with Silero's 100 ms of padding
  /// on both sides. The VAD sees 256 ms chunks and starts counting at the end of the first quiet
  /// one, so 0.5 s and 0.3 s both end on the third quiet chunk, 512-768 ms after the speech
  /// stopped; 0.25 s ends on the second, 256-512 ms after.
  static func vadSegmentation(minSilence: Double) -> VadSegmentationConfig {
    VadSegmentationConfig(minSilenceDuration: minSilence, speechPadding: 0.1)
  }

  /// When a smart row's utterance reaches 12 s, it is cut at the middle of the 256 ms chunk
  /// with the lowest speech probability among those ending in the last 3 s, and what follows
  /// starts the next utterance: FluidAudio's `segmentSpeech` splits at the longest silence it
  /// has seen, which streaming can do only for silences already closed, so the quietest chunk
  /// stands in for it and is there even when nobody paused.
  static let softUtteranceSamples = 12 * 16_000
  static let softWindowSamples = 3 * 16_000

  /// Speech that runs on for 15 s is cut there regardless: v3's window, so no utterance is
  /// split again inside the engine.
  static let maxUtteranceSamples = 15 * 16_000

  /// `file` fed in 100 ms buffers to Silero's streaming VAD, each utterance it closes
  /// transcribed at once by batch v3 with the language hint, the texts joined. Latency is from
  /// the start of feeding the buffer that closed an utterance to its text being back; the
  /// windows place an utterance by where it ends. RTF counts the VAD and v3. With a `cutter`,
  /// the VAD's probabilities go to it and its cuts are the utterances; without one, the VAD's
  /// own events and the cuts written out below are.
  static func chunked(
    _ file: BenchFile, vadRoot: URL, smart: Bool, minSilence: Double, cutter: UtteranceCutter?
  ) async throws -> Run {
    var cutter = cutter
    let segmentation = vadSegmentation(minSilence: minSilence)
    let vad = try await VadManager(config: vadConfig, modelDirectory: vadRoot)
    let engine = try ParakeetEngine(
      entry: .parakeetV3, folder: try await LiveFluidAudioTests.installed(.parakeetV3))
    try await engine.prepare()
    // Warmed first, as an app holding the engine would have it: the first predictions after a
    // load pay for Core ML's own set-up, which belongs to no utterance.
    for _ in 0..<2 {
      _ = try await engine.transcribe(
        TranscriptionRequest(
          audio: .samples([Float](repeating: 0, count: 16_000), sampleRate: 16_000),
          languageHint: LanguageCode(file.language)))
    }

    let input = try AVAudioFile(forReading: file.url)
    let format = input.processingFormat
    guard format.sampleRate == 16_000, format.channelCount == 1 else {
      throw BenchError.format
    }
    let frames = AVAudioFrameCount(1_600)
    let clock = ContinuousClock()
    let window = 600.0
    var busy: Duration = .zero
    var first: [Double] = []
    var last: [Double] = []
    var texts: [String] = []
    var lengths: [Double] = []
    var hardCuts = 0
    var softCuts = 0
    // Each VAD chunk's last sample and speech probability, from the open utterance's start.
    var probabilities: [(end: Int, probability: Float)] = []

    var state = await vad.makeStreamState()
    var pending: [Float] = []
    // Audio kept from `base` on: from the open utterance's start, or a second back.
    var audio: [Float] = []
    var base = 0
    var start: Int?

    func transcribe(_ from: Int, _ to: Int, fedAt: ContinuousClock.Instant) async throws {
      guard to > from else { return }
      var samples = Array(audio[(from - base)..<(to - base)])
      // FluidAudio refuses under 0.3 s; a second of silence after is what it pads to anyway.
      if samples.count < 16_000 {
        samples += [Float](repeating: 0, count: 16_000 - samples.count)
      }
      let begin = clock.now
      let output = try await engine.transcribe(
        TranscriptionRequest(
          audio: .samples(samples, sampleRate: 16_000),
          languageHint: LanguageCode(file.language)))
      let end = clock.now
      busy += end - begin
      texts.append(output.text)
      lengths.append(Double(to - from) / 16_000)
      let latency = (end - fedAt).seconds * 1000
      let position = Double(to) / 16_000
      if position <= window { first.append(latency) }
      if position > file.duration - window { last.append(latency) }
    }

    var fedAt = clock.now
    while input.framePosition < input.length {
      guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames),
        let channel = buffer.floatChannelData?[0]
      else { throw BenchError.buffer }
      try input.read(into: buffer, frameCount: frames)
      if buffer.frameLength == 0 { break }
      fedAt = clock.now
      let samples = Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
      audio += samples
      pending += samples
      let fed = base + audio.count

      var cuts: [(Int, Int)] = []
      while pending.count >= VadManager.chunkSize {
        let chunk = Array(pending.prefix(VadManager.chunkSize))
        pending.removeFirst(VadManager.chunkSize)
        let begin = clock.now
        let result = try await vad.processStreamingChunk(
          chunk, state: state, config: segmentation)
        busy += clock.now - begin
        state = result.state
        if let events = cutter?.push(result.probability) {
          for case .closed(let range) in events {
            cuts.append((range.lowerBound, range.upperBound))
          }
          start = cutter?.openStart
          continue
        }
        probabilities.append((state.processedSamples, result.probability))
        if let event = result.event {
          if event.isStart, start == nil {
            start = max(base, event.sampleIndex)
          } else if event.isEnd, let open = start {
            cuts.append((open, min(fed, event.sampleIndex)))
            start = nil
          }
        }
        if smart, let open = start, state.processedSamples - open >= softUtteranceSamples {
          let window = probabilities.filter {
            $0.end > state.processedSamples - softWindowSamples
              && $0.end - VadManager.chunkSize >= open
          }
          if let quietest = window.min(by: { $0.probability < $1.probability }) {
            let cut = quietest.end - VadManager.chunkSize / 2
            if cut > open {
              cuts.append((open, cut))
              start = cut
              softCuts += 1
            }
          }
        }
        let floor = start ?? state.processedSamples
        probabilities.removeAll { $0.end <= floor }
      }
      while cutter == nil, let open = start, fed - open >= maxUtteranceSamples {
        cuts.append((open, open + maxUtteranceSamples))
        start = open + maxUtteranceSamples
        hardCuts += 1
      }
      for (from, to) in cuts { try await transcribe(from, to, fedAt: fedAt) }

      let keep = min(cutter?.keepFrom ?? .max, start ?? max(base, state.processedSamples - 16_000))
      if keep - base > 160_000 {
        audio.removeFirst(keep - base)
        base = keep
      }
    }
    if !pending.isEmpty {
      let begin = clock.now
      let result = try await vad.processStreamingChunk(
        pending, state: state, config: segmentation)
      busy += clock.now - begin
      if cutter != nil {
        _ = cutter?.push(result.probability, count: pending.count)
      } else if let event = result.event, event.isStart, start == nil {
        start = max(base, event.sampleIndex)
      }
    }
    if let events = cutter?.finish(at: base + audio.count) {
      for case .closed(let range) in events {
        try await transcribe(range.lowerBound, range.upperBound, fedAt: fedAt)
      }
    } else if let open = start {
      try await transcribe(open, base + audio.count, fedAt: fedAt)
    }

    return Run(
      firstP95: percentile95(first), lastP95: percentile95(last), firstMean: mean(first),
      lastMean: mean(last), rtf: busy.seconds / file.duration,
      text: texts.joined(separator: " "), utterances: texts.count,
      softCuts: cutter?.softCuts ?? softCuts, hardCuts: cutter?.hardCuts ?? hardCuts,
      joinedFragments: cutter?.joinedFragments, firstCount: first.count, lastCount: last.count,
      meanUtterance: mean(lengths))
  }

  /// `file` fed through `engine` in 100 ms buffers, each appended and then processed, as
  /// fast as the engine takes them rather than at the wall clock's pace.
  static func stream(_ file: BenchFile, through engine: Engine) async throws -> Run {
    let input = try AVAudioFile(forReading: file.url)
    let format = input.processingFormat
    let frames = AVAudioFrameCount(format.sampleRate / 10)
    let window = 600.0
    var first: [Double] = []
    var last: [Double] = []
    var busy: Duration = .zero
    let clock = ContinuousClock()
    var position = 0.0

    while input.framePosition < input.length {
      guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else {
        throw BenchError.buffer
      }
      try input.read(into: buffer, frameCount: frames)
      if buffer.frameLength == 0 { break }
      position += Double(buffer.frameLength) / format.sampleRate

      let appendStart = clock.now
      try await engine.append(buffer)
      let callStart = clock.now
      try await engine.process()
      let end = clock.now
      busy += end - appendStart

      let call = (end - callStart).seconds * 1000
      if position <= window { first.append(call) }
      if position > file.duration - window { last.append(call) }
    }

    let (timestamps, eou) = await engine.capabilities()
    let finishStart = clock.now
    let text = try await engine.finish()
    busy += clock.now - finishStart

    return Run(
      firstP95: percentile95(first), lastP95: percentile95(last), firstMean: mean(first),
      lastMean: mean(last), rtf: busy.seconds / position, text: text, timestamps: timestamps,
      eou: eou, busyFirstP95: percentile95(first.filter { $0 >= 1 }),
      busyLastP95: percentile95(last.filter { $0 >= 1 }))
  }

  /// Batch Parakeet v3's text for `file`, through the package's own engine, and its RTF.
  static func batchV3(_ file: BenchFile) async throws -> (String, Double) {
    let folder = try await LiveFluidAudioTests.installed(.parakeetV3)
    return try await offline {
      let engine = try ParakeetEngine(entry: .parakeetV3, folder: folder)
      try await engine.prepare()
      let clock = ContinuousClock()
      let start = clock.now
      let output = try await engine.transcribe(
        TranscriptionRequest(audio: .file(file.url), languageHint: LanguageCode(file.language)))
      return (output.text, (clock.now - start).seconds / file.duration)
    }
  }

  static func offline<T>(_ body: () async throws -> T) async throws -> T {
    try await LiveFluidAudioTests.offline(body)
  }

  // MARK: - Files

  static let audioExtensions: Set<String> = ["wav", "aiff", "aif", "caf", "m4a", "flac", "mp3"]

  static func files(in folder: URL) throws -> [BenchFile] {
    let names = try FileManager.default.contentsOfDirectory(atPath: folder.path).sorted()
    return try names.compactMap { name -> BenchFile? in
      let url = folder.appending(path: name)
      guard audioExtensions.contains(url.pathExtension.lowercased()) else { return nil }
      let stem = url.deletingPathExtension()
      let language =
        (try? String(contentsOf: stem.appendingPathExtension("lang"), encoding: .utf8))?
        .trimmingCharacters(in: .whitespacesAndNewlines) ?? "en"
      let reference = try? String(
        contentsOf: stem.appendingPathExtension("txt"), encoding: .utf8)
      let audio = try AVAudioFile(forReading: url)
      return BenchFile(
        url: url, name: stem.lastPathComponent, language: language, reference: reference,
        duration: Double(audio.length) / audio.processingFormat.sampleRate)
    }
  }

  /// The size of every file under `root`, in bytes.
  static func bytes(under root: URL) -> Int {
    guard
      let enumerator = FileManager.default.enumerator(
        at: root, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey])
    else { return 0 }
    var total = 0
    for case let url as URL in enumerator {
      let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
      if values?.isRegularFile == true { total += values?.fileSize ?? 0 }
    }
    return total
  }

  // MARK: - Numbers

  /// Lower case, letters and digits only: what punctuation and casing a model chose is not
  /// what WER here is about. An apostrophe or a hyphen splits a word, on both sides alike.
  static func words(_ text: String) -> [Substring] {
    let folded = text.lowercased().unicodeScalars.map {
      CharacterSet.alphanumerics.contains($0) ? Character($0) : " "
    }
    return String(folded).split(separator: " ")
  }

  /// Word error rate in percent, with its substitutions, deletions and insertions: which of
  /// the three dominates says whether words were misheard, never heard, or invented.
  struct WordErrors {
    var total = 0.0
    var substitutions = 0.0
    var deletions = 0.0
    var insertions = 0.0
  }

  /// The word-level edit distance over the reference's length. Each cell carries its own
  /// counts, so the split comes out of the same two-row pass as the distance.
  static func wer(reference: String, hypothesis: String) -> WordErrors {
    let ref = words(reference)
    let hyp = words(hypothesis)
    guard !ref.isEmpty else { return WordErrors(total: hyp.isEmpty ? 0 : 100) }
    struct Cell {
      var cost = 0
      var s = 0
      var d = 0
      var i = 0
    }
    var previous = (0...hyp.count).map { Cell(cost: $0, i: $0) }
    var current = [Cell](repeating: Cell(), count: hyp.count + 1)
    for row in 1...ref.count {
      current[0] = Cell(cost: row, d: row)
      for column in stride(from: 1, through: hyp.count, by: 1) {
        var best = previous[column - 1]
        if ref[row - 1] != hyp[column - 1] {
          best.cost += 1
          best.s += 1
        }
        if previous[column].cost + 1 < best.cost {
          best = previous[column]
          best.cost += 1
          best.d += 1
        }
        if current[column - 1].cost + 1 < best.cost {
          best = current[column - 1]
          best.cost += 1
          best.i += 1
        }
        current[column] = best
      }
      swap(&previous, &current)
    }
    let last = previous[hyp.count]
    let scale = 100 / Double(ref.count)
    return WordErrors(
      total: Double(last.cost) * scale, substitutions: Double(last.s) * scale,
      deletions: Double(last.d) * scale, insertions: Double(last.i) * scale)
  }

  static func percentile95(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return .nan }
    let sorted = values.sorted()
    return sorted[min(sorted.count - 1, Int((Double(sorted.count) * 0.95).rounded(.up)) - 1)]
  }

  static func mean(_ values: [Double]) -> Double {
    values.isEmpty ? .nan : values.reduce(0, +) / Double(values.count)
  }

  // MARK: - Table

  static let header = """
    | variant | file | lang | min | p95 first 10 min (ms) | p95 last 10 min (ms) | p95 growth \
    | mean growth | busy p95 first / last (ms) | busy p95 growth | RTF | WER % | S / D / I % | WER vs \
    | timestamps | EOU events | utterances (soft / hard cuts) | mean utterance s | downloaded MB \
    | status |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
    """

  static func row(
    _ name: String, _ file: BenchFile, run: Run?, rtf: Double, wer: WordErrors?, against: String,
    downloaded: Int?, status: String
  ) -> String {
    func number(_ value: Double?, _ digits: Int) -> String {
      guard let value, value.isFinite else { return "-" }
      return String(format: "%.\(digits)f", value)
    }
    let cells: [String] = [
      name, file.name, file.language, number(file.duration / 60, 1),
      number(run?.firstP95, 2) + (run?.firstCount.map { " (n=\($0))" } ?? ""),
      number(run?.lastP95, 2) + (run?.lastCount.map { " (n=\($0))" } ?? ""),
      number(run.map { $0.lastP95 / $0.firstP95 }, 2),
      number(run.map { $0.lastMean / $0.firstMean }, 2),
      run?.busyFirstP95.map { busy in
        "\(number(busy, 2)) / \(number(run?.busyLastP95, 2))"
      } ?? "-",
      number(run.flatMap { run in run.busyLastP95.map { $0 / (run.busyFirstP95 ?? .nan) } }, 2),
      number(rtf, 3), number(wer?.total, 1),
      wer.map {
        [$0.substitutions, $0.deletions, $0.insertions].map { number($0, 1) }
          .joined(separator: " / ")
      } ?? "-",
      against,
      run?.timestamps.map(String.init) ?? "-", run?.eou.map(String.init) ?? "-",
      run?.utterances.map {
        "\($0) (\(run?.softCuts ?? 0) / \(run?.hardCuts ?? 0)"
          + (run?.joinedFragments.map { " / \($0) joined" } ?? "") + ")"
      } ?? "-",
      number(run?.meanUtterance, 1),
      number(downloaded.map { Double($0) / 1_000_000 }, 0), status,
    ]
    return "| " + cells.joined(separator: " | ") + " |"
  }

  /// The error's type and nothing it carries: a FluidAudio error can quote the audio's path,
  /// and nothing here should echo what a recording says.
  static func failedRow(_ name: String, _ file: BenchFile, _ error: any Error) -> String {
    let cells =
      [name, file.name, file.language, String(format: "%.1f", file.duration / 60)]
      + Array(repeating: "-", count: 15) + ["failed: \(type(of: error))"]
    return "| " + cells.joined(separator: " | ") + " |"
  }

  enum BenchError: Error {
    case unknownManager(String)
    case buffer
    case format
  }
}

extension Duration {
  fileprivate var seconds: Double {
    let (seconds, attoseconds) = components
    return Double(seconds) + Double(attoseconds) / 1e18
  }
}

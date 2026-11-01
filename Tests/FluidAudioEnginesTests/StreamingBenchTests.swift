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

  /// The variants the plan names, plus the multilingual Nemotron 3.5, which FluidAudio ships
  /// beside them without a `StreamingModelVariant` case (latin vocabulary: en, es, fr, it, pt,
  /// de).
  static let candidates: [Candidate] =
    [
      StreamingModelVariant.parakeetEou160ms, .parakeetEou320ms, .nemotron560ms,
      .nemotron1120ms, .parakeetUnified320ms, .parakeetUnified1120ms,
    ].map(Candidate.variant) + [.multilingual(chunkMs: 560), .multilingual(chunkMs: 1120)]

  enum Candidate: Sendable {
    case variant(StreamingModelVariant)
    case multilingual(chunkMs: Int)

    var name: String {
      switch self {
      case .variant(let variant): variant.rawValue
      case .multilingual(let chunkMs): "nemotron-multilingual-\(chunkMs)ms"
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
      let downloaded: Int
      do {
        let engine = try await Self.load(candidate, root: root, language: "en")
        await engine.cleanup()
        downloaded = Self.bytes(under: root)
      } catch {
        for file in files { emit(Self.failedRow(candidate.name, file, error)) }
        continue
      }
      for file in files {
        do {
          let run = try await Self.offline {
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
        configuration: MLModelConfigurationUtils.defaultConfiguration())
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
    case .multilingual(let chunkMs):
      let tag = language == "fr" ? "fr-FR" : "en-US"
      let directory = try await StreamingNemotronMultilingualAsrManager.downloadVariant(
        languageCode: tag, chunkMs: chunkMs, to: root)
      let manager = StreamingNemotronMultilingualAsrManager(
        configuration: MLModelConfigurationUtils.defaultConfiguration())
      try await manager.loadModels(from: directory)
      await manager.setLanguage(tag)
      await manager.setPartialCallback { _ in }
      return .multilingual(manager)
    }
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
      eou: eou)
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

  /// Word error rate in percent: the word-level edit distance over the reference's length.
  static func wer(reference: String, hypothesis: String) -> Double {
    let ref = words(reference)
    let hyp = words(hypothesis)
    guard !ref.isEmpty else { return hyp.isEmpty ? 0 : 100 }
    var previous = Array(0...hyp.count)
    var current = [Int](repeating: 0, count: hyp.count + 1)
    for i in 1...ref.count {
      current[0] = i
      for j in stride(from: 1, through: hyp.count, by: 1) {
        let substitution = previous[j - 1] + (ref[i - 1] == hyp[j - 1] ? 0 : 1)
        current[j] = min(substitution, previous[j] + 1, current[j - 1] + 1)
      }
      swap(&previous, &current)
    }
    return 100 * Double(previous[hyp.count]) / Double(ref.count)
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
    | mean growth | RTF | WER % | WER vs | timestamps | EOU events | downloaded MB | status |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
    """

  static func row(
    _ name: String, _ file: BenchFile, run: Run?, rtf: Double, wer: Double?, against: String,
    downloaded: Int?, status: String
  ) -> String {
    func number(_ value: Double?, _ digits: Int) -> String {
      guard let value, value.isFinite else { return "-" }
      return String(format: "%.\(digits)f", value)
    }
    let cells: [String] = [
      name, file.name, file.language, number(file.duration / 60, 1),
      number(run?.firstP95, 2), number(run?.lastP95, 2),
      number(run.map { $0.lastP95 / $0.firstP95 }, 2),
      number(run.map { $0.lastMean / $0.firstMean }, 2),
      number(rtf, 3), number(wer, 1), against,
      run?.timestamps.map(String.init) ?? "-", run?.eou.map(String.init) ?? "-",
      number(downloaded.map { Double($0) / 1_000_000 }, 0), status,
    ]
    return "| " + cells.joined(separator: " | ") + " |"
  }

  /// The error's type and nothing it carries: a FluidAudio error can quote the audio's path,
  /// and nothing here should echo what a recording says.
  static func failedRow(_ name: String, _ file: BenchFile, _ error: any Error) -> String {
    let cells =
      [name, file.name, file.language, String(format: "%.1f", file.duration / 60)]
      + Array(repeating: "-", count: 10) + ["failed: \(type(of: error))"]
    return "| " + cells.joined(separator: " | ") + " |"
  }

  enum BenchError: Error {
    case unknownManager(String)
    case buffer
  }
}

extension Duration {
  fileprivate var seconds: Double {
    let (seconds, attoseconds) = components
    return Double(seconds) + Double(attoseconds) / 1e18
  }
}

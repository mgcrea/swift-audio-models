import AVFoundation
import Foundation
import Testing

@testable import PupitreModels

/// Downloads the real Demucs models (the 4-stem Core ML package, 421 MB; the 6-stem MLX
/// weights, 110 MB; the 6-stem Core ML package, 355 MB; cached between runs under ~/Library/
/// Caches) and checks the Swift separators against PyTorch and against each other. Off unless
/// PUPITRE_LIVE=1: `make test-models-live`.
// .serialized: both tests share the cache and call `installedDemucs()`, which installs into
// a common staging folder when nothing is cached yet. Run in parallel (Swift Testing's
// default), two installs of the same entry race on that folder; serialized, the first
// install populates the cache and the second finds it already there.
@Suite(
  "Live separation",
  .enabled(if: ProcessInfo.processInfo.environment["PUPITRE_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(20)))
struct LiveSeparationTests {
  init() { MLXTestSupport.metalLibrary }

  static let cache = ModelLocations(
    root: URL.cachesDirectory.appending(path: "PupitreModelsLiveTest", directoryHint: .isDirectory))

  private func installedDemucs(_ id: String = "demucs-4s-fp32") async throws -> (URL, ModelEntry) {
    let entry = try #require(ModelRegistry.entry(id: id))
    let source = try #require(entry.huggingFace)
    let compiled = Self.cache.installed(for: entry.id, source: source)
    if FileManager.default.fileExists(atPath: compiled.path()) { return (compiled, entry) }
    let updates = Updates()
    let url = try await ModelInstaller(locations: Self.cache).install(entry) { updates.append($0) }
    // The installer's own bookkeeping only ever reports `received` at a file boundary: 0
    // before the first file, or a running sum of whole files once one finishes. Any
    // `.downloading` update whose `received` is not one of those sums can only have come from
    // `URLSessionFetcher` reporting a partial file mid-download — proof that intermediate
    // progress actually reaches the caller, not just the installer's per-file jumps. (Only
    // checked when the install actually ran: once cached, this whole function returns early.)
    var boundary: Int64 = 0
    var boundaries: Set<Int64> = [0]
    for file in source.files {
      boundary += file.bytes
      boundaries.insert(boundary)
    }
    let sawIntermediateProgress = updates.all.contains { update in
      if case .downloading(let received, _) = update { return !boundaries.contains(received) }
      return false
    }
    #expect(sawIntermediateProgress, "no update fell strictly inside a file: \(updates.all)")
    return (url, entry)
  }

  private func read(_ name: String) throws -> StereoAudio {
    let url = try #require(
      Bundle.module.url(forResource: name, withExtension: "wav", subdirectory: "Fixtures/live"))
    let file = try AVAudioFile(forReading: url)
    let buffer = try #require(
      AVAudioPCMBuffer(
        pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
    try file.read(into: buffer)
    let n = Int(buffer.frameLength)
    let data = try #require(buffer.floatChannelData)
    return StereoAudio(
      left: Array(UnsafeBufferPointer(start: data[0], count: n)),
      right: Array(UnsafeBufferPointer(start: data[1], count: n)))
  }

  private func snr(_ reference: StereoAudio, _ estimate: StereoAudio) -> Double {
    var signal = 0.0
    var noise = 0.0
    for (r, e) in zip(reference.left + reference.right, estimate.left + estimate.right) {
      signal += Double(r * r)
      noise += Double((r - e) * (r - e))
    }
    return 10 * log10(signal / max(noise, 1e-20))
  }

  @Test func matchesPyTorchOnTheFixtureClip() async throws {
    let (compiled, entry) = try await installedDemucs()
    let separator = try await DemucsSeparator(compiledModel: compiled, entry: entry)
    let clip = try read("clip")
    let stems = try await separator.separate(clip) { _, _ in }
    for name in entry.outputs {
      let estimate = try #require(stems.audio(named: name))
      #expect(estimate.count == clip.count)
      let db = snr(try read(name), estimate)
      print("\(name): \(db) dB against PyTorch")
      #expect(db > 60, "\(name): \(db) dB against PyTorch")
    }
  }

  /// Fix round 1: `URLSessionFetcher` must report progress as bytes arrive, not only once the
  /// whole file has landed. Downloads the real (smaller, ~42 MB) `model.mlmodel` file
  /// directly, bypassing the installer, so this runs every time rather than only on a cold
  /// cache — `installedDemucs()` short-circuits once the package is already installed, and
  /// this needs a real, in-progress network download to say anything.
  @Test func reportsIntermediateDownloadProgress() async throws {
    let entry = try #require(ModelRegistry.entry(id: "demucs-4s-fp32"))
    let source = try #require(entry.huggingFace)
    let file = try #require(source.files.first { $0.path.hasSuffix("model.mlmodel") })
    let progress = ByteProgress()
    let downloaded = try await URLSessionFetcher().fetch(source.url(for: file)) {
      progress.append($0)
    }
    defer { try? FileManager.default.removeItem(at: downloaded) }
    let intermediate = Set(progress.all.filter { $0 > 0 && $0 < file.bytes })
    #expect(
      intermediate.count >= 5,
      "distinct intermediate values: \(intermediate.count) of \(progress.all.count) updates")
    let size = try #require(
      FileManager.default.attributesOfItem(atPath: downloaded.path())[.size] as? Int64)
    #expect(size == file.bytes)
  }

  /// The MLX separator's weights and network on a real song-like clip. The fixture's stems
  /// are the 4-stem model's, so the reference is the 6-stem Core ML package on the CPU, which
  /// matches PyTorch at 70 dB and more (docs/models/htdemucs-6s-fp32): two independent
  /// conversions of the same weights must agree. They did at 69–99 dB per stem (2026-09-27).
  @Test func mlxAgreesWithCoreMLOnTheCPU() async throws {
    let (weights, mlxEntry) = try await installedDemucs("demucs-6s-mlx")
    let (compiled, coreMLEntry) = try await installedDemucs("demucs-6s-fp32")
    let mlx = try await MLXDemucsSeparator(weights: weights, entry: mlxEntry)
    let coreML = try await DemucsSeparator(
      compiledModel: compiled, entry: coreMLEntry, computeUnits: .cpuOnly)
    let clip = try read("clip")
    let ours = try await mlx.separate(clip) { _, _ in }
    let theirs = try await coreML.separate(clip) { _, _ in }
    for name in mlxEntry.outputs {
      let estimate = try #require(ours.audio(named: name))
      let reference = try #require(theirs.audio(named: name))
      #expect(estimate.count == clip.count)
      let db = snr(reference, estimate)
      print("\(name): \(db) dB against Core ML")
      #expect(db > 60, "\(name): \(db) dB against Core ML")
    }
  }

  @Test func mlxGivesSilentStemsForSilence() async throws {
    let (weights, entry) = try await installedDemucs("demucs-6s-mlx")
    let separator = try await MLXDemucsSeparator(weights: weights, entry: entry)
    let silence = StereoAudio(
      left: .init(repeating: 0, count: 88_200), right: .init(repeating: 0, count: 88_200))
    let stems = try await separator.separate(silence) { _, _ in }
    #expect(stems.audio.count == 6)
    for stem in stems.audio {
      #expect(stem.count == 88_200)
      #expect((stem.left + stem.right).allSatisfy { $0.isFinite && abs($0) < 1e-3 })
    }
  }

  /// Review Focus 4: a short silent input.
  @Test func twoSecondsOfSilenceGiveSilentStemsOfTheSameLength() async throws {
    let (compiled, entry) = try await installedDemucs()
    let separator = try await DemucsSeparator(compiledModel: compiled, entry: entry)
    let silence = StereoAudio(
      left: .init(repeating: 0, count: 88_200), right: .init(repeating: 0, count: 88_200))
    let stems = try await separator.separate(silence) { _, _ in }
    for stem in stems.audio {
      #expect(stem.count == 88_200)
      #expect((stem.left + stem.right).allSatisfy { $0.isFinite && abs($0) < 1e-3 })
    }
  }
}

/// Collects raw byte counts from `FileFetcher.fetch`'s progress callback, thread-safe:
/// `didWriteData` arrives on `URLSession`'s own delegate queue, not the awaiting task.
private final class ByteProgress: @unchecked Sendable {
  private let lock = NSLock()
  private var values: [Int64] = []
  func append(_ value: Int64) { lock.withLock { values.append(value) } }
  var all: [Int64] { lock.withLock { values } }
}

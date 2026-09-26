import AVFoundation
import Foundation
import Testing

@testable import PupitreModels

/// Downloads the real Demucs 4-stem package (421 MB, cached between runs under ~/Library/
/// Caches) and checks the Swift separator against PyTorch. Off unless PUPITRE_LIVE=1:
/// `make test-models-live`.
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
  static let cache = ModelLocations(
    root: URL.cachesDirectory.appending(path: "PupitreModelsLiveTest", directoryHint: .isDirectory))

  private func installedDemucs() async throws -> (URL, ModelEntry) {
    let entry = try #require(ModelRegistry.entry(id: "demucs-4s-fp32"))
    let source = try #require(entry.huggingFace)
    let compiled = Self.cache.compiled(for: entry.id, revision: source.revision)
    if FileManager.default.fileExists(atPath: compiled.path()) { return (compiled, entry) }
    let updates = Updates()
    let url = try await ModelInstaller(locations: Self.cache).install(entry) { updates.append($0) }
    // The installer alone emits one initial update plus one per completed file
    // (`source.files.count + 1`); anything past that is URLSession's own progress, not only
    // the per-file jumps the installer adds. On a very fast connection URLSession can coalesce
    // a 421 MB, 3-file download into just a handful of `didWriteData` calls, so this only
    // requires at least one of them, not a fixed multiple of the file count.
    #expect(updates.all.count > source.files.count + 1)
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

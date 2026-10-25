import AudioModels
import Foundation
import StemSeparation
import Testing

@testable import FluidAudioEngines

/// A folder of the user's, in FluidAudio's own layout. Everything here is a temporary folder
/// with placeholder files: the download itself is the fetcher's, tested on its own.
@Suite("FluidAudio folder")
struct FluidAudioFolderTests {
  let temp = TempDir()

  private func write(_ bytes: Int, to path: String) throws {
    let url = temp.url.appending(path: path)
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(repeating: 0x78, count: bytes).write(to: url)
  }

  /// Other tools look for FluidAudio's name for the folder, not one derived from the entry.
  @Test func theModelFolderIsFluidAudiosName() {
    let names = [
      (ModelEntry.parakeetV3, "parakeet-tdt-0.6b-v3"),
      (ModelEntry.pyannoteDiarizer, "speaker-diarization"),
      (ModelEntry.nemotron3Diarizer, "nemotron-3-diarization"),
    ]
    for (entry, name) in names {
      #expect(FluidAudioFolder.modelFolder(for: entry, in: temp.url)?.lastPathComponent == name)
    }
  }

  /// FluidAudio keeps both precisions of v3 in one folder, so they cannot be told apart there.
  @Test func bothParakeetV3PrecisionsShareOneFolder() {
    #expect(
      FluidAudioFolder.modelFolder(for: .parakeetV3, in: temp.url)
        == FluidAudioFolder.modelFolder(for: .parakeetV3Int4, in: temp.url))
  }

  /// The folder is shared with other tools: only this model's folder goes.
  @Test func removingTakesOnlyThatModelsFolder() throws {
    try write(10, to: "speaker-diarization/a.bin")
    try write(10, to: "sortformer/b.bin")
    FluidAudioFolder.remove(.pyannoteDiarizer, from: temp.url)
    #expect(
      !FileManager.default.fileExists(atPath: temp.url.appending(path: "speaker-diarization").path))
    #expect(
      FileManager.default.fileExists(atPath: temp.url.appending(path: "sortformer/b.bin").path))
  }

  @Test func aForeignEntryIsNotInstallable() async throws {
    let entry = ModelEntry.demucs6Stem
    await #expect(throws: ModelInstallError.notDownloadable(entry.id)) {
      try await FluidAudioFolder.install(entry, into: temp.url) { _ in }
    }
    #expect(!FluidAudioFolder.isInstalled(entry, in: temp.url))
    #expect(FluidAudioFolder.installedBytes(entry, in: temp.url) == nil)
    #expect(FluidAudioFolder.modelFolder(for: entry, in: temp.url) == nil)
    try write(1, to: "keep/a.bin")
    FluidAudioFolder.remove(entry, from: temp.url)
    #expect(FileManager.default.fileExists(atPath: temp.url.appending(path: "keep/a.bin").path))
  }

  @Test func installedBytesCountTheModelsFolder() throws {
    #expect(FluidAudioFolder.installedBytes(.pyannoteDiarizer, in: temp.url) == nil)
    try write(100, to: "speaker-diarization/a.bin")
    try write(23, to: "speaker-diarization/sub/b.bin")
    try write(500, to: "sortformer/c.bin")
    #expect(FluidAudioFolder.installedBytes(.pyannoteDiarizer, in: temp.url) == 123)
  }

  /// A fetcher that writes nothing, so a folder it fills is never complete unless told so.
  private struct FakeFetcher: SDKFetcher {
    var complete = false
    var steps: [Double] = []
    func fetch(
      _ source: SDKSource, into folder: URL,
      progress: @escaping @Sendable (Int64, Int64) -> Void
    ) async throws {
      for step in steps { progress(Int64(step * Double(source.bytes)), source.bytes) }
      progress(source.bytes, source.bytes)
    }
    func isComplete(_ source: SDKSource, at folder: URL) -> Bool { complete }
  }

  /// The managed installer names the model by its display name; so must this.
  @Test func anIncompleteFolderIsNamedByDisplayName() async {
    await #expect(throws: ModelInstallError.incomplete("Parakeet TDT v3")) {
      try await FluidAudioFolder.install(
        .parakeetV3, into: temp.url, fetcher: FakeFetcher()
      ) { _ in }
    }
  }

  @Test func installReportsTheFetchersBytesAsDownloading() async throws {
    let entry = ModelEntry.parakeetV3
    let bytes = try #require(entry.sdk).bytes
    let seen = Seen()
    try await FluidAudioFolder.install(
      entry, into: temp.url, fetcher: FakeFetcher(complete: true, steps: [0.5])
    ) { seen.append($0) }
    #expect(
      seen.all == [
        .downloading(received: bytes / 2, total: bytes),
        .downloading(received: bytes, total: bytes),
      ])
  }
}

/// Collects progress from any thread.
private final class Seen: @unchecked Sendable {
  private let lock = NSLock()
  private var items: [InstallProgress] = []
  func append(_ item: InstallProgress) { lock.withLock { items.append(item) } }
  var all: [InstallProgress] { lock.withLock { items } }
}

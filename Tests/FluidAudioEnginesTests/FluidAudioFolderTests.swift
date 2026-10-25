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
}

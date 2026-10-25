import AudioModels
import CryptoKit
import Foundation
import SpeechTranscription
import Testing

@testable import WhisperKitEngines

/// The real download and the real engine, on speech `say` makes. About 630 MB the first time,
/// into ~/Library/Caches/AudioModelsLiveTest, where an install is kept for the next run. Off
/// unless AUDIO_MODELS_LIVE=1: `AUDIO_MODELS_LIVE=1 swift test --filter LiveWhisperKitTests`.
///
/// WhisperKit has no offline switch to turn on around the engine, so the test checks the
/// installed folder instead: loading and transcribing leave it file for file as it was, each
/// file's size and modification date included.
@Suite(
  "Live WhisperKit",
  .enabled(if: ProcessInfo.processInfo.environment["AUDIO_MODELS_LIVE"] == "1"),
  .serialized,
  .timeLimit(.minutes(30)))
struct LiveWhisperKitTests {
  static let installer = ModelInstaller(
    locations: ModelLocations(
      root: FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        .appending(path: "AudioModelsLiveTest", directoryHint: .isDirectory)),
    sdkFetchers: [WhisperKitFetcher.sdk: WhisperKitFetcher()])

  /// LiveFluidAudioTests' English sentence.
  static let english =
    "The quick brown fox jumps over the lazy dog, and then it runs back across the field "
    + "to sleep under the old oak tree by the river."

  /// The installed folder, installing it unless an earlier run left it complete.
  static func installed() async throws -> URL {
    let entry = ModelEntry.whisperLargeV3Turbo
    let target = try #require(installer.locations.installed(for: entry))
    let source = try #require(entry.sdk)
    if WhisperKitFetcher.isComplete(source, at: target) { return target }
    return try await installer.install(entry) { _ in }
  }

  /// A file as the check sees it: a rewrite of the same bytes, as a download of a file
  /// already there would be, changes its date though not its size.
  struct Stamp: Equatable {
    let size: Int
    let modified: Date?
  }

  /// Every file under `folder`, relative, with its size and modification date.
  static func listing(_ folder: URL) -> [String: Stamp] {
    let keys: [URLResourceKey] = [.fileSizeKey, .isRegularFileKey, .contentModificationDateKey]
    var files: [String: Stamp] = [:]
    let walk = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: keys)
    let root = folder.resolvingSymlinksInPath().path + "/"
    while let item = walk?.nextObject() as? URL {
      let values = try? item.resourceValues(forKeys: Set(keys))
      guard values?.isRegularFile == true else { continue }
      let path = item.resolvingSymlinksInPath().path.replacingOccurrences(of: root, with: "")
      files[path] = Stamp(size: values?.fileSize ?? 0, modified: values?.contentModificationDate)
    }
    return files
  }

  @Test func whisperInstallsAndHearsEnglish() async throws {
    let folder = try await Self.installed()
    let before = Self.listing(folder)
    let url = try Spoken.say(Self.english, language: "en")
    defer { try? FileManager.default.removeItem(at: url) }

    let engine = try WhisperKitEngine(entry: .whisperLargeV3Turbo, folder: folder)
    try await engine.prepare()
    let output = try await engine.transcribe(TranscriptionRequest(audio: .file(url)))

    #expect(output.text.lowercased().contains("fox"), "\(output.text)")
    #expect(output.detectedLanguage == "en", "\(output.text)")
    #expect(!output.words.isEmpty)
    #expect(output.audioDuration > 0)
    #expect(output.descriptor.modelID == "whisper-large-v3-turbo")
    #expect(Self.listing(folder) == before, "the engine wrote into the installed folder")
  }

  /// The commits the Hub downloaded from are the ones the entry pins: the installer checked
  /// the weights in staging, and this checks them again where they were installed.
  @Test func itsWeightsAreThePinnedOnes() async throws {
    let folder = try await Self.installed()
    for file in try #require(ModelEntry.whisperLargeV3Turbo.sdk).weights {
      let url = folder.appending(path: file.path)
      let size = try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64
      #expect(size == file.bytes, "\(file.path)")
      #expect(try Self.sha256(of: url) == file.sha256, "\(file.path)")
    }
    // The tokenizer came from its pinned commit too, whose files sit where WhisperKit looks.
    for name in ["tokenizer.json", "tokenizer_config.json", "config.json"] {
      let path = folder.appending(path: "models/openai/whisper-large-v3/\(name)").path
      #expect(FileManager.default.fileExists(atPath: path), "\(name)")
    }
  }

  /// Hashed in 8 MB reads, so a 420 MB weight is never held whole.
  static func sha256(of url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while let chunk = try handle.read(upToCount: 8 << 20), !chunk.isEmpty {
      hasher.update(data: chunk)
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
  }
}

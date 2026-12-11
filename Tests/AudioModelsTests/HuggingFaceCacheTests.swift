import Foundation
import Testing

@testable import AudioModels

/// Hugging Face's cache built by hand in a temporary folder, in huggingface_hub's layout:
/// files as symlinks into `blobs/`, LFS blobs named by their SHA-256, small ones by a Git
/// SHA-1 the reader cannot check by name.
@Suite("Hugging Face cache")
struct HuggingFaceCacheTests {
  let temp = TempDir()
  var cache: HuggingFaceCache { HuggingFaceCache(root: temp.url) }

  static let config = Data("{\"model_type\":\"fake\"}".utf8)
  static let revision = String(repeating: "a", count: 40)

  /// An MLX entry of two files at the repository's root: a small config and the weights.
  static func entry(packagePath: String = "") -> ModelEntry {
    let prefix = packagePath.isEmpty ? "" : "\(packagePath)/"
    return ModelEntry(
      id: "fake-mlx", step: .speak, displayName: "Fake", summary: "",
      source: .huggingFace(
        HuggingFaceSource(
          repo: "org/fake-8bit", revision: revision, packagePath: packagePath,
          files: [
            ModelFile(
              path: "\(prefix)config.json", bytes: Int64(config.count),
              sha256: sha256Hex(config)),
            ModelFile(
              path: "\(prefix)model.safetensors", bytes: Int64(Fixture.weights.count),
              sha256: sha256Hex(Fixture.weights)),
          ],
          format: .mlx)),
      license: .apache2)
  }

  private var repo: URL { temp.url.appending(path: "models--org--fake-8bit") }

  /// Writes `data` as a blob named `blob` and links `path` of snapshot `commit` to it.
  private func put(_ data: Data, blob: String, at path: String, commit: String = revision)
    throws
  {
    let blobs = repo.appending(path: "blobs")
    try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
    try data.write(to: blobs.appending(path: blob))
    let link = repo.appending(path: "snapshots/\(commit)/\(path)")
    try FileManager.default.createDirectory(
      at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
    let depth = path.split(separator: "/").count + 1
    let target = String(repeating: "../", count: depth) + "blobs/\(blob)"
    try FileManager.default.createSymbolicLink(atPath: link.path, withDestinationPath: target)
  }

  private func putModel(commit: String = revision, prefix: String = "") throws {
    try put(Self.config, blob: "0123abcd", at: "\(prefix)config.json", commit: commit)
    try put(
      Fixture.weights, blob: sha256Hex(Fixture.weights), at: "\(prefix)model.safetensors",
      commit: commit)
  }

  @Test func aCompleteSnapshotIsFoundAtThePinnedCommit() throws {
    try putModel()
    #expect(
      cache.folder(for: Self.entry())?.standardizedFileURL
        == repo.appending(path: "snapshots/\(Self.revision)").standardizedFileURL)
  }

  @Test func theFolderIsThePackagePathInsideTheSnapshot() throws {
    try putModel(prefix: "weights/")
    #expect(
      cache.folder(for: Self.entry(packagePath: "weights"))?.lastPathComponent == "weights")
  }

  @Test func anotherCommitWithTheSameFilesIsTheSameModel() throws {
    try putModel(commit: String(repeating: "b", count: 40))
    #expect(cache.folder(for: Self.entry()) != nil)
  }

  @Test func aSnapshotMissingTheWeightsIsNotTheModel() throws {
    try put(Self.config, blob: "0123abcd", at: "config.json")
    #expect(cache.folder(for: Self.entry()) == nil)
  }

  @Test func aSmallFileWithOtherContentsIsRefused() throws {
    let other = Data("{\"model_type\":\"else\"}".utf8)
    #expect(other.count == Self.config.count)
    try put(other, blob: "0123abcd", at: "config.json")
    try put(Fixture.weights, blob: sha256Hex(Fixture.weights), at: "model.safetensors")
    #expect(cache.folder(for: Self.entry()) == nil)
  }

  @Test func weightsOfTheWrongSizeAreRefused() throws {
    try put(Self.config, blob: "0123abcd", at: "config.json")
    try put(Fixture.weights.dropLast(), blob: sha256Hex(Fixture.weights), at: "model.safetensors")
    #expect(cache.folder(for: Self.entry()) == nil)
  }

  /// A large file the cache did not name by its hash is never read whole on a look.
  @Test func aLargeFileIsTrustedOnlyByItsBlobName() throws {
    let big = Data(count: Int(HuggingFaceCache.hashedLimit) + 1)
    let entry = ModelEntry(
      id: "big", step: .speak, displayName: "Big", summary: "",
      source: .huggingFace(
        HuggingFaceSource(
          repo: "org/fake-8bit", revision: Self.revision, packagePath: "",
          files: [
            ModelFile(path: "model.safetensors", bytes: Int64(big.count), sha256: sha256Hex(big))
          ], format: .mlx)),
      license: .apache2)
    try put(big, blob: "not-its-hash", at: "model.safetensors")
    #expect(cache.folder(for: entry) == nil)
  }

  /// Newer huggingface_hub: the repository's blob, named by the SHA-256, links on into a
  /// store shared by every repository, under another name.
  @Test func aBlobLinkingOnIntoASharedStoreIsTrustedByItsOwnName() throws {
    let shared = temp.url.appending(path: "blobs/7a")
    try FileManager.default.createDirectory(at: shared, withIntermediateDirectories: true)
    try Fixture.weights.write(to: shared.appending(path: "7aa53f-other-hash"))
    let blobs = repo.appending(path: "blobs")
    try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(
      atPath: blobs.appending(path: sha256Hex(Fixture.weights)).path,
      withDestinationPath: "../../blobs/7a/7aa53f-other-hash")
    let link = repo.appending(path: "snapshots/\(Self.revision)/model.safetensors")
    try FileManager.default.createDirectory(
      at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
    try FileManager.default.createSymbolicLink(
      atPath: link.path, withDestinationPath: "../../blobs/\(sha256Hex(Fixture.weights))")
    try put(Self.config, blob: "0123abcd", at: "config.json")
    #expect(cache.folder(for: Self.entry()) != nil)
  }

  @Test func aCoreMLEntryIsNeverReadFromTheCache() throws {
    try putModel()
    #expect(cache.folder(for: Fixture.entry()) == nil)
  }

  @Test func anEmptyOrMissingCacheHasNothing() {
    #expect(cache.folder(for: Self.entry()) == nil)
    #expect(
      HuggingFaceCache(root: temp.url.appending(path: "absent")).folder(for: Self.entry()) == nil)
  }

  @Test func theSuggestedRootIsInTheRealHome() {
    #expect(HuggingFaceCache.suggestedRoot.path.hasSuffix("/.cache/huggingface/hub"))
    #expect(!HuggingFaceCache.suggestedRoot.path.contains("/Library/Containers/"))
  }
}

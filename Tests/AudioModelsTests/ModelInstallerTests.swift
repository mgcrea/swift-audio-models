import Foundation
import Testing

@testable import AudioModels

@Suite("Model installer")
struct ModelInstallerTests {
  let temp = TempDir()
  var locations: ModelLocations { ModelLocations(root: temp.url) }

  private func installer(
    _ fetcher: FakeFetcher, _ compiler: FakeCompiler = FakeCompiler(),
    freeSpace: Int64? = nil
  ) -> ModelInstaller {
    ModelInstaller(
      locations: locations, fetcher: fetcher, compiler: compiler, freeSpace: { _ in freeSpace })
  }

  private func exists(_ url: URL) -> Bool {
    FileManager.default.fileExists(atPath: url.path(percentEncoded: false))
  }

  @Test func installsEveryFileThenCompilesThePackage() async throws {
    let compiler = FakeCompiler()
    let entry = Fixture.entry()
    let updates = Updates()
    let url = try await installer(.serving(), compiler).install(entry) { updates.append($0) }

    let source = try #require(entry.huggingFace)
    #expect(url == locations.installed(for: "fake", revision: source.revision))
    #expect(exists(url.appending(path: "marker")))
    #expect(locations.stagingFolders(for: "fake").isEmpty)
    let package = try #require(compiler.compiledPackages.first)
    #expect(package.lastPathComponent == "Fake.mlpackage")
    #expect(updates.all.last == .compiling)
    #expect(updates.all.contains(.downloading(received: entry.totalBytes, total: entry.totalBytes)))
  }

  @Test func mlxWeightsAreInstalledAsDownloadedWithoutCompiling() async throws {
    let compiler = FakeCompiler()
    let entry = Fixture.mlxEntry()
    let updates = Updates()
    let url = try await installer(.serving(), compiler).install(entry) { updates.append($0) }

    let source = try #require(entry.huggingFace)
    #expect(url == locations.installed(for: "fake-mlx", source: source))
    #expect(url.lastPathComponent == "\(source.revision).mlx")
    #expect(try Data(contentsOf: url.appending(path: "weights.safetensors")) == Fixture.weights)
    #expect(compiler.compiledPackages.isEmpty)
    #expect(!updates.all.contains(.compiling))
    #expect(locations.stagingFolders(for: "fake-mlx").isEmpty)
  }

  /// A repository that keeps its files at its root, as mlx-community's do: `packagePath` is
  /// empty, and the staging folder itself becomes the installed model.
  @Test func filesAtTheRepositoryRootInstallWithAnEmptyPackagePath() async throws {
    let config = Data("{}".utf8)
    let weights = Fixture.weights
    let entry = ModelEntry(
      id: "root", step: .speak, displayName: "root", summary: "",
      source: .huggingFace(
        HuggingFaceSource(
          repo: "test/root", revision: String(repeating: "c", count: 40), packagePath: "",
          files: [
            ModelFile(path: "config.json", bytes: Int64(config.count), sha256: sha256Hex(config)),
            ModelFile(
              path: "sub/weights.safetensors", bytes: Int64(weights.count),
              sha256: sha256Hex(weights)),
          ], format: .mlx)),
      license: .apache2)
    let fetcher = FakeFetcher.serving()
    fetcher.set("config.json", .data(config))
    let url = try await installer(fetcher).install(entry) { _ in }

    #expect(url == locations.installed(for: "root", source: try #require(entry.huggingFace)))
    #expect(try Data(contentsOf: url.appending(path: "config.json")) == config)
    #expect(try Data(contentsOf: url.appending(path: "sub/weights.safetensors")) == weights)
    // The model's files and nothing else: no staging folder left inside it or beside it.
    let children = try FileManager.default.contentsOfDirectory(
      atPath: url.path(percentEncoded: false))
    #expect(children.sorted() == ["config.json", "sub"])
    #expect(locations.stagingFolders(for: "root").isEmpty)
  }

  @Test func aWrongSizeFailsNamingTheFile() async {
    let fetcher = FakeFetcher.serving(weights: Data(repeating: 1, count: 10))
    await #expect(
      throws: ModelInstallError.fileMismatch(
        path: "Fake.mlpackage/Data/weights/weight.bin", repo: "test/fake")
    ) {
      try await installer(fetcher).install(Fixture.entry()) { _ in }
    }
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  @Test func aWrongHashOfTheRightSizeFails() async {
    var tampered = Fixture.weights
    tampered[0] ^= 0xFF
    await #expect(throws: ModelInstallError.self) {
      try await installer(.serving(weights: tampered)).install(Fixture.entry()) { _ in }
    }
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  /// Review Focus 1: a pinned commit that no longer exists answers 404.
  @Test func notFoundIsAMismatchNamingTheRepo() async {
    let fetcher = FakeFetcher.serving()
    fetcher.set("model.mlmodel", .error(HTTPStatusError(status: 404)))
    await #expect(
      throws: ModelInstallError.fileMismatch(
        path: "Fake.mlpackage/Data/model.mlmodel", repo: "test/fake")
    ) {
      try await installer(fetcher).install(Fixture.entry()) { _ in }
    }
  }

  @Test func otherFailuresAreNetworkErrors() async {
    let fetcher = FakeFetcher.serving()
    fetcher.set("Manifest.json", .error(URLError(.notConnectedToInternet)))
    let error = await #expect(throws: ModelInstallError.self) {
      try await installer(fetcher).install(Fixture.entry()) { _ in }
    }
    guard case .network? = error else {
      Issue.record("expected a network error, got \(String(describing: error))")
      return
    }
  }

  /// Review Focus 2: the disk fills during a download.
  @Test func aFullDiskSaysSoAndLeavesNoStaging() async {
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .error(CocoaError(.fileWriteOutOfSpace)))
    await #expect(throws: ModelInstallError.diskFull) {
      try await installer(fetcher).install(Fixture.entry()) { _ in }
    }
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  /// `URLSessionFetcher` reports a full disk as a `URLError` whose real cause is nested under
  /// `NSUnderlyingErrorKey`, not as a bare `CocoaError` or POSIX error.
  @Test func aFullDiskBehindAURLErrorSaysSoAndLeavesNoStaging() async {
    let fetcher = FakeFetcher.serving()
    let cause = NSError(domain: NSPOSIXErrorDomain, code: Int(ENOSPC))
    fetcher.set(
      "weight.bin",
      .error(URLError(.cannotWriteToFile, userInfo: [NSUnderlyingErrorKey: cause])))
    await #expect(throws: ModelInstallError.diskFull) {
      try await installer(fetcher).install(Fixture.entry()) { _ in }
    }
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  @Test func cancellingLeavesNoStaging() async {
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .hang)
    let task = Task { try await installer(fetcher).install(Fixture.entry()) { _ in } }
    try? await Task.sleep(for: .milliseconds(50))
    task.cancel()
    await #expect(throws: CancellationError.self) { try await task.value }
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  /// Two runs of one model each stage in a folder of their own, so the first one's cleanup
  /// cannot delete what the second has downloaded: what an uninstall followed at once by a
  /// reinstall used to do, both runs sharing `staging`.
  @Test func eachRunStagesInAFolderOfItsOwn() async throws {
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .hang)
    let installer = installer(fetcher)
    let first = Task { try await installer.install(Fixture.entry()) { _ in } }
    let second = Task { try await installer.install(Fixture.entry()) { _ in } }
    while fetcher.requested.count < 6 { try await Task.sleep(for: .milliseconds(5)) }
    #expect(locations.stagingFolders(for: "fake").count == 2)
    first.cancel()
    await #expect(throws: CancellationError.self) { try await first.value }
    let left = locations.stagingFolders(for: "fake")
    #expect(left.count == 1)
    // The second run's downloads are still there.
    let survivor = try #require(left.first)
    #expect(exists(survivor.appending(path: "Fake.mlpackage/Manifest.json")))
    second.cancel()
    await #expect(throws: CancellationError.self) { try await second.value }
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  /// A downloaded file that cannot be moved into staging is deleted, not left in the
  /// temporary folder. Here the second file's folder is the first file, already a file.
  @Test func aFileThatCannotBeMovedIntoStagingIsDeleted() async throws {
    let weights = Fixture.weights
    let file = ModelFile(
      path: "Pkg/weight.bin", bytes: Int64(weights.count), sha256: sha256Hex(weights))
    let clash = ModelFile(
      path: "Pkg/weight.bin/weight.bin", bytes: Int64(weights.count), sha256: sha256Hex(weights))
    let entry = ModelEntry(
      id: "clash", step: .separate, displayName: "clash", summary: "",
      source: .huggingFace(
        HuggingFaceSource(
          repo: "test/clash", revision: String(repeating: "a", count: 40), packagePath: "Pkg",
          files: [file, clash], format: .mlx)),
      license: .mit)
    let fetcher = FakeFetcher.serving()
    await #expect(throws: (any Error).self) {
      try await installer(fetcher).install(entry) { _ in }
    }
    #expect(fetcher.served.count == 2)
    #expect(fetcher.served.allSatisfy { !exists($0) })
    #expect(locations.stagingFolders(for: "clash").isEmpty)
  }

  /// A model that cannot fit is refused before anything is downloaded, saying how much it
  /// needs. Core ML counts twice: the compiled model sits beside the package until it is
  /// moved into place.
  @Test func notEnoughSpaceIsRefusedBeforeDownloading() async {
    let fetcher = FakeFetcher.serving()
    let entry = Fixture.entry()
    let needed = 2 * entry.totalBytes
    await #expect(throws: ModelInstallError.notEnoughSpace(needed: needed, available: needed - 1)) {
      try await installer(fetcher, freeSpace: needed - 1).install(entry) { _ in }
    }
    #expect(fetcher.requested.isEmpty)
    #expect(locations.stagingFolders(for: "fake").isEmpty)
    let message = ModelInstallError.notEnoughSpace(needed: 400_000_000, available: 1_000_000)
      .localizedDescription
    #expect(message.contains("400 MB") && message.contains("1 MB"), "\(message)")

    let mlx = Fixture.mlxEntry()
    _ = try? await installer(.serving(), freeSpace: mlx.totalBytes).install(mlx) { _ in }
    #expect(exists(locations.installed(for: mlx.id, source: mlx.huggingFace!)))
  }

  @Test func theVolumeReportsItsFreeSpace() throws {
    let free = try #require(ModelInstaller.availableCapacity(at: temp.url))
    #expect(free > 0)
  }

  @Test func aCompileFailureIsReported() async {
    let compiler = FakeCompiler()
    compiler.failure = CocoaError(.fileReadCorruptFile)
    let error = await #expect(throws: ModelInstallError.self) {
      try await installer(.serving(), compiler).install(Fixture.entry()) { _ in }
    }
    guard case .compileFailed? = error else {
      Issue.record("expected compileFailed, got \(String(describing: error))")
      return
    }
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  /// Cancelling while the model is being prepared must not install it.
  @Test func cancellingDuringCompileInstallsNothing() async {
    let compiler = FakeCompiler()
    compiler.cancelsItsTask = true
    let entry = Fixture.entry()
    await #expect(throws: CancellationError.self) {
      try await installer(.serving(), compiler).install(entry) { _ in }
    }
    let revision = entry.huggingFace!.revision
    #expect(!exists(locations.installed(for: "fake", revision: revision)))
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  @Test func aCompilerCancellationIsACancellation() async {
    let compiler = FakeCompiler()
    compiler.failure = CancellationError()
    await #expect(throws: CancellationError.self) {
      try await installer(.serving(), compiler).install(Fixture.entry()) { _ in }
    }
    #expect(locations.stagingFolders(for: "fake").isEmpty)
  }

  /// Models are re-downloadable, so they stay out of the user's backups.
  @Test func theModelsFolderIsExcludedFromBackup() async throws {
    _ = try await installer(.serving()).install(Fixture.entry()) { _ in }
    let values = try locations.root.resourceValues(forKeys: [.isExcludedFromBackupKey])
    #expect(values.isExcludedFromBackup == true)
  }

  @Test func aNewRevisionReplacesTheOldOne() async throws {
    let old = locations.installed(for: "fake", revision: String(repeating: "b", count: 40))
    try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)
    let url = try await installer(.serving()).install(Fixture.entry()) { _ in }
    #expect(exists(url))
    #expect(!exists(old))
  }

  /// Another app sharing the folder installed this revision while this run downloaded: its
  /// files stay, as that app may be loading them, and this run's copy goes.
  @Test func anExistingTargetIsKeptAndTheNewCopyDiscarded() async throws {
    let entry = Fixture.mlxEntry()
    let target = locations.installed(for: entry.id, source: try #require(entry.huggingFace))
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
    let marker = target.appending(path: "theirs")
    try Data("theirs".utf8).write(to: marker)
    let url = try await installer(.serving()).install(entry) { _ in }
    #expect(url == target)
    #expect(exists(marker))
    #expect(!exists(target.appending(path: "weights.safetensors")))
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  /// In a shared folder the store decides which revisions go, by the apps' claims.
  @Test func aSharedInstallLeavesTheOtherRevisions() async throws {
    let shared = ModelLocations(
      root: temp.url, sharing: .init(appID: "io.mgcrea.pochette", appName: "Pochette"))
    let old = shared.installed(for: "fake", revision: String(repeating: "b", count: 40))
    try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)
    let url = try await ModelInstaller(
      locations: shared, fetcher: FakeFetcher.serving(), compiler: FakeCompiler(),
      freeSpace: { _ in nil }
    ).install(Fixture.entry()) { _ in }
    #expect(exists(url))
    #expect(exists(old))
  }

  @Test func refusesAnEntryWithNothingToDownload() async {
    let planned = ModelEntry(
      id: "p", step: .beats, displayName: "p", summary: "", source: .planned, license: .mit)
    await #expect(throws: ModelInstallError.notDownloadable("p")) {
      try await installer(.serving()).install(planned) { _ in }
    }
  }

  @Test func diskUsageCountsEveryFile() throws {
    let folder = locations.folder(for: "x")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    try Data(count: 1000).write(to: folder.appending(path: "a"))
    try Data(count: 24).write(to: folder.appending(path: "b"))
    #expect(locations.diskUsage() == 1024)
  }
}

/// Collects progress updates from any thread.
final class Updates: @unchecked Sendable {
  private let lock = NSLock()
  private var items: [InstallProgress] = []
  func append(_ update: InstallProgress) { lock.withLock { items.append(update) } }
  var all: [InstallProgress] { lock.withLock { items } }
}

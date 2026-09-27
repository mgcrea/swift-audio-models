import Foundation
import Testing

@testable import PupitreModels

@Suite("Model installer")
struct ModelInstallerTests {
  let temp = TempDir()
  var locations: ModelLocations { ModelLocations(root: temp.url) }

  private func installer(_ fetcher: FakeFetcher, _ compiler: FakeCompiler = FakeCompiler())
    -> ModelInstaller
  {
    ModelInstaller(locations: locations, fetcher: fetcher, compiler: compiler)
  }

  private func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path()) }

  @Test func installsEveryFileThenCompilesThePackage() async throws {
    let compiler = FakeCompiler()
    let entry = Fixture.entry()
    let updates = Updates()
    let url = try await installer(.serving(), compiler).install(entry) { updates.append($0) }

    let source = try #require(entry.huggingFace)
    #expect(url == locations.installed(for: "fake", revision: source.revision))
    #expect(exists(url.appending(path: "marker")))
    #expect(!exists(locations.staging(for: "fake")))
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
    #expect(!exists(locations.staging(for: "fake-mlx")))
  }

  @Test func aWrongSizeFailsNamingTheFile() async {
    let fetcher = FakeFetcher.serving(weights: Data(repeating: 1, count: 10))
    await #expect(
      throws: ModelInstallError.fileMismatch(
        path: "Fake.mlpackage/Data/weights/weight.bin", repo: "test/fake")
    ) {
      try await installer(fetcher).install(Fixture.entry()) { _ in }
    }
    #expect(!exists(locations.staging(for: "fake")))
  }

  @Test func aWrongHashOfTheRightSizeFails() async {
    var tampered = Fixture.weights
    tampered[0] ^= 0xFF
    await #expect(throws: ModelInstallError.self) {
      try await installer(.serving(weights: tampered)).install(Fixture.entry()) { _ in }
    }
    #expect(!exists(locations.staging(for: "fake")))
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
    #expect(!exists(locations.staging(for: "fake")))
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
    #expect(!exists(locations.staging(for: "fake")))
  }

  @Test func cancellingLeavesNoStaging() async {
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .hang)
    let task = Task { try await installer(fetcher).install(Fixture.entry()) { _ in } }
    try? await Task.sleep(for: .milliseconds(50))
    task.cancel()
    await #expect(throws: CancellationError.self) { try await task.value }
    #expect(!exists(locations.staging(for: "fake")))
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
    #expect(!exists(locations.staging(for: "fake")))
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
    #expect(!exists(locations.staging(for: "fake")))
  }

  @Test func aCompilerCancellationIsACancellation() async {
    let compiler = FakeCompiler()
    compiler.failure = CancellationError()
    await #expect(throws: CancellationError.self) {
      try await installer(.serving(), compiler).install(Fixture.entry()) { _ in }
    }
    #expect(!exists(locations.staging(for: "fake")))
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

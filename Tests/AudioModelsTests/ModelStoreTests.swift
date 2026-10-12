import Foundation
import Testing

@testable import AudioModels

@Suite("Model store")
@MainActor
struct ModelStoreTests {
  let temp = TempDir()
  let defaults = UserDefaults(suiteName: "AudioModelsTests-\(UUID().uuidString)")!
  let a = Fixture.entry(id: "a")
  let b = Fixture.entry(id: "b")
  let planned = ModelEntry(
    id: "later", step: .separate, displayName: "later", summary: "", source: .planned,
    license: .mit)

  var locations: ModelLocations { ModelLocations(root: temp.url) }

  private func store(
    fetcher: FakeFetcher = .serving(), compiler: FakeCompiler = FakeCompiler(),
    defaultIDs: [ModelStep: String] = [.separate: "a"]
  ) -> ModelStore {
    ModelStore(
      installer: ModelInstaller(locations: locations, fetcher: fetcher, compiler: compiler),
      registry: [a, b, planned], defaultIDs: defaultIDs, defaultsPrefix: "test.model",
      defaults: defaults)
  }

  private func fakeInstalled(_ entry: ModelEntry, revision: String? = nil) throws -> URL {
    let rev = revision ?? entry.huggingFace!.revision
    let url = locations.installed(for: entry.id, revision: rev)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
  }

  @Test func launchReadsWhatIsOnDisk() throws {
    let ready = try fakeInstalled(a)
    let old = try fakeInstalled(b, revision: String(repeating: "c", count: 40))
    let s = store()
    #expect(s.state(of: a) == .ready(ready))
    #expect(s.state(of: b) == .outdated(old))
    #expect(s.state(of: planned) == nil)
  }

  /// An MLX model is a `<revision>.mlx` folder: ready at the pinned revision, outdated at
  /// another, and never mistaken for a Core ML one.
  @Test func launchReadsAnMLXModelFromDisk() throws {
    let mlx = Fixture.mlxEntry(id: "m")
    let old = String(repeating: "c", count: 40)
    let s = { () -> ModelStore in
      ModelStore(
        installer: ModelInstaller(locations: locations, fetcher: FakeFetcher.serving()),
        registry: [mlx], defaultIDs: [:], defaultsPrefix: "test.model", defaults: defaults)
    }
    let folder = locations.installed(for: "m", revision: old, format: .mlx)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    // A Core ML folder of the pinned revision is not this model.
    try FileManager.default.createDirectory(
      at: locations.installed(for: "m", revision: mlx.huggingFace!.revision),
      withIntermediateDirectories: true)
    #expect(s().state(of: mlx) == .outdated(folder))

    let current = locations.installed(for: "m", source: mlx.huggingFace!)
    try FileManager.default.createDirectory(at: current, withIntermediateDirectories: true)
    #expect(s().state(of: mlx) == .ready(current))
    #expect(s().installedURL(for: .separate) == current)
  }

  /// A model an update dropped from the registry leaves nothing behind, and a stored choice
  /// of it falls back to the step's default.
  @Test func launchDeletesModelsTheRegistryNoLongerLists() throws {
    let dropped = locations.installed(for: "dropped", revision: String(repeating: "e", count: 40))
    try FileManager.default.createDirectory(at: dropped, withIntermediateDirectories: true)
    let kept = try fakeInstalled(a)
    let stray = locations.root.appending(path: "notes.txt")
    try Data("keep".utf8).write(to: stray)
    defaults.set("dropped", forKey: ModelStore.activeKey(.separate, prefix: "test.model"))
    let s = store()
    let droppedPath = locations.folder(for: "dropped").path(percentEncoded: false)
    #expect(!FileManager.default.fileExists(atPath: droppedPath))
    #expect(FileManager.default.fileExists(atPath: kept.path(percentEncoded: false)))
    #expect(FileManager.default.fileExists(atPath: stray.path(percentEncoded: false)))
    #expect(s.activeID(for: .separate) == "a")
  }

  /// Review Focus 3: the app quit mid-download, possibly with more than one run's staging
  /// folder left, or the single `staging` folder of an earlier version.
  @Test func launchSweepsAnAbandonedDownload() throws {
    let abandoned = [
      locations.staging(for: "a", run: UUID()), locations.staging(for: "a", run: UUID()),
      locations.folder(for: "a").appending(path: "staging", directoryHint: .isDirectory),
    ]
    for staging in abandoned {
      try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
    }
    let kept = try fakeInstalled(a)
    #expect(locations.stagingFolders(for: "a").count == 3)
    let s = store()
    #expect(s.state(of: a) == .ready(kept))
    #expect(locations.stagingFolders(for: "a").isEmpty)
    for staging in abandoned {
      #expect(!FileManager.default.fileExists(atPath: staging.path(percentEncoded: false)))
    }
  }

  @Test func installEndsReadyAndActivatesTheFirstModelOfItsStep() async {
    let s = store(defaultIDs: [:])
    #expect(s.activeID(for: .separate) == nil)
    await s.install(b).value
    guard case .ready = s.state(of: b) else {
      Issue.record("expected ready, got \(String(describing: s.state(of: b)))")
      return
    }
    #expect(s.activeID(for: .separate) == "b")
    #expect(defaults.string(forKey: ModelStore.activeKey(.separate, prefix: "test.model")) == "b")
  }

  @Test func aSecondInstallDoesNotTakeOverTheActiveChoice() async throws {
    _ = try fakeInstalled(a)
    let s = store()
    s.setActive("a", for: .separate)
    await s.install(b).value
    #expect(s.activeID(for: .separate) == "a")
  }

  @Test func installingTwiceRunsOneDownload() async {
    let fetcher = FakeFetcher.serving()
    let s = store(fetcher: fetcher)
    let first = s.install(a)
    let second = s.install(a)
    await first.value
    await second.value
    #expect(fetcher.requested.count == 3)
  }

  @Test func aFailureShowsItsMessage() async {
    let fetcher = FakeFetcher.serving()
    fetcher.set("Manifest.json", .error(CocoaError(.fileWriteOutOfSpace)))
    let s = store(fetcher: fetcher)
    await s.install(a).value
    #expect(s.state(of: a) == .failed(ModelInstallError.diskFull.localizedDescription))
  }

  @Test func cancellingReturnsToNotInstalled() async throws {
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .hang)
    let s = store(fetcher: fetcher)
    let task = s.install(a)
    try await Task.sleep(for: .milliseconds(50))
    s.cancel(a)
    await task.value
    #expect(s.state(of: a) == .notInstalled)
  }

  /// A cancelled install's late result must not clobber a reinstall that started before it
  /// finished unwinding: uninstall cancels and clears the run, but the task itself keeps
  /// running until its `Task.checkCancellation()` fires, and that can land after a fresh
  /// `install(a)` is already under way.
  @Test func aStaleCancelledInstallDoesNotClobberAReinstall() async throws {
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .hang)
    let s = store(fetcher: fetcher)
    let first = s.install(a)
    try await Task.sleep(for: .milliseconds(50))
    s.uninstall(a)
    fetcher.set("weight.bin", .data(Fixture.weights))
    let second = s.install(a)
    await first.value
    await second.value
    guard case .ready = s.state(of: a) else {
      Issue.record("expected ready, got \(String(describing: s.state(of: a)))")
      return
    }
    #expect(locations.stagingFolders(for: "a").isEmpty)
  }

  /// Download right after Cancel, while the cancelled run is still unwinding, starts a new
  /// download. It used to hand back the dying run, which then ended with nothing installed,
  /// so the button did nothing.
  @Test func downloadingRightAfterCancellingStartsAgain() async throws {
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .slowToCancel(.milliseconds(100)))
    let s = store(fetcher: fetcher)
    let first = s.install(a)
    // Into the weights, which are what is slow to stop; a fixed sleep is not enough when the
    // suites run in parallel.
    while fetcher.requested.count < 3 { try await Task.sleep(for: .milliseconds(5)) }
    s.cancel(a)
    #expect(s.state(of: a) == .notInstalled)  // at once, not when the run stops
    fetcher.set("weight.bin", .data(Fixture.weights))
    let second = s.install(a)
    #expect(second != first)
    guard case .downloading? = s.state(of: a) else {
      Issue.record("expected downloading, got \(String(describing: s.state(of: a)))")
      return
    }
    await second.value
    await first.value
    #expect(
      s.state(of: a) == .ready(locations.installed(for: "a", revision: a.huggingFace!.revision)))
    // The new run waited for the old one to unwind before fetching anything.
    let log = fetcher.log
    let unwound = try #require(log.firstIndex(of: "unwound"), "\(log)")
    #expect(log.count == 7)
    #expect(
      Array(log[(unwound + 1)...]) == [
        "fetch Manifest.json", "fetch model.mlmodel", "fetch weight.bin",
      ])
    #expect(locations.stagingFolders(for: "a").isEmpty)
  }

  /// Cancelling twice, or a model with nothing running, is a no-op.
  @Test func cancellingWithNothingRunningChangesNothing() throws {
    let ready = try fakeInstalled(a)
    let s = store()
    s.cancel(a)
    s.cancel(b)
    #expect(s.state(of: a) == .ready(ready))
    #expect(s.state(of: b) == .notInstalled)
  }

  @Test func activeFallsBackToTheDefaultThenTheFirstInstalledThenNothing() throws {
    _ = try fakeInstalled(a)
    _ = try fakeInstalled(b)
    defaults.set("b", forKey: ModelStore.activeKey(.separate, prefix: "test.model"))
    let s = store()
    #expect(s.activeID(for: .separate) == "b")
    s.uninstall(b)
    #expect(s.activeID(for: .separate) == "a")  // the default
    s.uninstall(a)
    #expect(s.activeID(for: .separate) == nil)
    #expect(s.installedURL(for: .separate) == nil)
  }

  @Test func withoutADefaultTheFirstInstalledIsActive() throws {
    _ = try fakeInstalled(b)
    #expect(store(defaultIDs: [:]).activeID(for: .separate) == "b")
  }

  @Test func onlyAUsableModelCanBeMadeActive() throws {
    let s = store()
    s.setActive("b", for: .separate)
    #expect(s.activeID(for: .separate) == nil)
    s.setActive("later", for: .separate)
    #expect(s.activeID(for: .separate) == nil)
  }

  @Test func uninstallDeletesTheFolder() throws {
    _ = try fakeInstalled(a)
    let s = store()
    s.uninstall(a)
    #expect(s.state(of: a) == .notInstalled)
    let folderA = locations.folder(for: "a").path(percentEncoded: false)
    #expect(!FileManager.default.fileExists(atPath: folderA))
  }

  @Test func anOutdatedModelIsStillUsable() throws {
    let old = try fakeInstalled(a, revision: String(repeating: "d", count: 40))
    let s = store()
    #expect(s.activeID(for: .separate) == "a")
    #expect(s.installedURL(for: .separate) == old)
  }

  /// Spec: "the old folder stays usable until the new one is ready".
  @Test func anOutdatedModelStaysActiveWhileItUpdates() async throws {
    let old = try fakeInstalled(a, revision: String(repeating: "d", count: 40))
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .hang)
    let s = store(fetcher: fetcher)
    let task = s.install(a)
    guard case .downloading? = s.state(of: a) else {
      Issue.record("expected downloading, got \(String(describing: s.state(of: a)))")
      return
    }
    #expect(s.isUsable(a))
    #expect(s.activeID(for: .separate) == "a")
    #expect(s.installedURL(for: .separate) == old)
    s.cancel(a)
    await task.value
    #expect(s.state(of: a) == .outdated(old))
    #expect(s.installedURL(for: .separate) == old)
    #expect(s.lastError(of: a) == nil)
  }

  @Test func aFailedUpdateKeepsTheOldModelAndSaysWhy() async throws {
    let old = try fakeInstalled(a, revision: String(repeating: "d", count: 40))
    let fetcher = FakeFetcher.serving()
    fetcher.set("Manifest.json", .error(CocoaError(.fileWriteOutOfSpace)))
    let s = store(fetcher: fetcher)
    s.setActive("a", for: .separate)
    await s.install(a).value
    #expect(s.state(of: a) == .outdated(old))
    #expect(s.lastError(of: a) == ModelInstallError.diskFull.localizedDescription)
    #expect(s.activeID(for: .separate) == "a")
    #expect(s.installedURL(for: .separate) == old)

    fetcher.set("Manifest.json", .data(Fixture.manifest))
    let retry = s.install(a)
    #expect(s.lastError(of: a) == nil)
    await retry.value
    #expect(
      s.state(of: a) == .ready(locations.installed(for: "a", revision: a.huggingFace!.revision)))
  }

  @Test func aModelWhoseUpdateFailedCanBeRemoved() async throws {
    _ = try fakeInstalled(a, revision: String(repeating: "d", count: 40))
    let fetcher = FakeFetcher.serving()
    fetcher.set("Manifest.json", .error(URLError(.networkConnectionLost)))
    let s = store(fetcher: fetcher)
    await s.install(a).value
    s.uninstall(a)
    #expect(s.state(of: a) == .notInstalled)
    #expect(s.lastError(of: a) == nil)
    #expect(!s.isUsable(a))
    #expect(s.installedURL(for: .separate) == nil)
  }

  @Test func retryingAfterAFailureEndsReady() async {
    let fetcher = FakeFetcher.serving()
    fetcher.set("weight.bin", .error(URLError(.networkConnectionLost)))
    let s = store(fetcher: fetcher)
    await s.install(a).value
    guard case .failed? = s.state(of: a) else {
      Issue.record("expected failed, got \(String(describing: s.state(of: a)))")
      return
    }
    fetcher.set("weight.bin", .data(Fixture.weights))
    await s.install(a).value
    #expect(
      s.state(of: a) == .ready(locations.installed(for: "a", revision: a.huggingFace!.revision)))
    #expect(s.lastError(of: a) == nil)
  }

  @Test func aBundledModelIsReadyWhenItsResourceExists() throws {
    // Outside the models folder, which the store sweeps of anything it doesn't list.
    let app = TempDir()
    let bundleDir = app.url.appending(path: "Bundle", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(
      at: bundleDir.appending(path: "Tiny.mlmodelc"), withIntermediateDirectories: true)
    let bundled = ModelEntry(
      id: "tiny", step: .notes, displayName: "tiny", summary: "",
      source: .bundled(resource: "Tiny"), license: .mit)
    let s = ModelStore(
      installer: ModelInstaller(locations: locations), registry: [bundled], defaultIDs: [:],
      defaultsPrefix: "test.model", defaults: defaults, bundle: try #require(Bundle(url: bundleDir))
    )
    guard case .ready = s.state(of: bundled) else {
      Issue.record("expected ready")
      return
    }
    #expect(s.activeID(for: .notes) == "tiny")
  }

  /// A model inside the package that runs it: ready from the start, and nothing to remove.
  /// The store's root is a sibling folder: a store deletes every unlisted folder in its root.
  @Test func aPackagedModelIsReadyAndCannotBeRemoved() throws {
    let folder = temp.url.appending(path: "Tiny.mlpackage", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    let packaged = ModelEntry(
      id: "tiny", step: .notes, displayName: "Tiny", summary: "", source: .packaged(folder),
      license: .apache2)
    let s = ModelStore(
      installer: ModelInstaller(locations: ModelLocations(root: temp.url.appending(path: "m"))),
      registry: [packaged], defaultIDs: [:], defaultsPrefix: "test.model", defaults: defaults)
    #expect(s.state(of: packaged) == .ready(folder))
    #expect(s.installedURL(for: .notes) == folder)
    s.uninstall(packaged)
    #expect(s.state(of: packaged) == .ready(folder))
    #expect(FileManager.default.fileExists(atPath: folder.path(percentEncoded: false)))
  }

  @Test func aPackagedModelWhoseFilesAreGoneFails() {
    let packaged = ModelEntry(
      id: "tiny", step: .notes, displayName: "Tiny", summary: "",
      source: .packaged(temp.url.appending(path: "Missing.mlpackage")), license: .apache2)
    let s = ModelStore(
      installer: ModelInstaller(locations: ModelLocations(root: temp.url.appending(path: "m"))),
      registry: [packaged], defaultIDs: [:], defaultsPrefix: "test.model", defaults: defaults)
    #expect(s.state(of: packaged) == .failed("Tiny is missing from the app."))
    #expect(s.installedURL(for: .notes) == nil)
  }
}

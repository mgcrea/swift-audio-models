import Foundation
import Testing

@testable import AudioModels

/// A model an SDK downloads in its own layout: the installer checks what the registry pins,
/// installs the folder at the first pin's commit, and the store shows and claims it like any
/// other.
@Suite("SDK install")
struct SDKInstallTests {
  let temp = TempDir()
  let entry = Fixture.sdkEntry
  var source: SDKSource { entry.sdk! }
  var locations: ModelLocations { ModelLocations(root: temp.url) }
  var pinned: String { "\(String(repeating: "a", count: 40)).fake" }
  var target: URL {
    locations.folder(for: entry.id).appending(path: pinned, directoryHint: .isDirectory)
  }

  private func installer(
    _ fetcher: FakeSDKFetcher = FakeSDKFetcher(), freeSpace: Int64? = nil
  ) -> ModelInstaller {
    ModelInstaller(
      locations: locations, fetcher: FakeFetcher([:]), compiler: FakeCompiler(),
      sdkFetchers: ["fake": fetcher], freeSpace: { _ in freeSpace })
  }

  private func exists(_ url: URL) -> Bool {
    FileManager.default.fileExists(atPath: url.path(percentEncoded: false))
  }

  @Test func installsIntoTheFirstPinsRevisionFolder() async throws {
    let url = try await installer().install(entry) { _ in }
    #expect(url == target)
    #expect(locations.installed(for: entry) == target)
    #expect(try Data(contentsOf: url.appending(path: "m/weights/weight.bin")) == Fixture.weights)
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  @Test func aWrongWeightFailsAndLeavesNothing() async {
    await #expect(throws: ModelInstallError.fileMismatch(path: "m/weights/weight.bin", repo: "o/r"))
    {
      try await installer(FakeSDKFetcher(.writesAWrongWeight)).install(entry) { _ in }
    }
    #expect(!exists(target))
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  @Test func anIncompleteDownloadFails() async {
    await #expect(throws: ModelInstallError.incomplete("Fake")) {
      try await installer(FakeSDKFetcher(.leavesAFileOut)).install(entry) { _ in }
    }
    #expect(!exists(target))
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  @Test func anUnregisteredSDKIsNotDownloadable() async {
    let installer = ModelInstaller(
      locations: locations, fetcher: FakeFetcher([:]), compiler: FakeCompiler(),
      freeSpace: { _ in nil })
    await #expect(throws: ModelInstallError.notDownloadable(entry.id)) {
      try await installer.install(entry) { _ in }
    }
  }

  /// Installed meanwhile by another app sharing the folder: its copy stays, this run's goes.
  @Test func anExistingTargetIsKept() async throws {
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
    try Data("theirs".utf8).write(to: target.appending(path: "marker"))
    let url = try await installer().install(entry) { _ in }
    #expect(url == target)
    #expect(exists(target.appending(path: "marker")))
    #expect(!exists(target.appending(path: "m/weights/weight.bin")))
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  /// No compiled copy beside the download, so the figure is the bytes themselves.
  @Test func spaceIsCheckedAgainstTheBytesOnce() async {
    let fetcher = FakeSDKFetcher()
    let bytes = source.bytes
    await #expect(throws: ModelInstallError.notEnoughSpace(needed: bytes, available: bytes - 1)) {
      try await installer(fetcher, freeSpace: bytes - 1).install(entry) { _ in }
    }
    #expect(fetcher.fetches == 0)
  }

  @Test func cancellingAnSDKInstallLeavesNoStaging() async throws {
    let fetcher = FakeSDKFetcher(.waits)
    let installer = installer(fetcher)
    let entry = entry
    let task = Task { try await installer.install(entry) { _ in } }
    while fetcher.fetches == 0 { try await Task.sleep(for: .milliseconds(5)) }
    task.cancel()
    await #expect(throws: CancellationError.self) { try await task.value }
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
    #expect(!exists(target))
  }

  /// An SDK cancelled halfway can throw what the cancel broke instead of a cancellation: the
  /// user cancelled, so it is still a cancel, not a failed download.
  @Test func aCancelWinsOverTheErrorTheSDKThrows() async throws {
    let fetcher = FakeSDKFetcher(.failsOnceCancelled)
    let installer = installer(fetcher)
    let entry = entry
    let task = Task { try await installer.install(entry) { _ in } }
    while fetcher.fetches == 0 { try await Task.sleep(for: .milliseconds(5)) }
    task.cancel()
    await #expect(throws: CancellationError.self) { try await task.value }
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  /// The cancel lands once the fetch has returned: nothing installs.
  @Test func aCancelAfterTheFetchInstallsNothing() async {
    // A task of its own, so the cancel stops the install and not the test.
    let installer = installer(FakeSDKFetcher(.cancelsAfterWriting))
    let entry = entry
    let task = Task { try await installer.install(entry) { _ in } }
    await #expect(throws: CancellationError.self) { try await task.value }
    #expect(!exists(target))
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  /// Hashing hundreds of megabytes of weights takes a while, and checks for no cancel: one
  /// that lands meanwhile must still install nothing.
  @Test func aCancelWhileTheWeightsAreCheckedInstallsNothing() async {
    // A task of its own, so the cancel stops the install and not the test.
    let installer = installer(FakeSDKFetcher(.cancelsWhileChecking))
    let entry = entry
    let task = Task { try await installer.install(entry) { _ in } }
    await #expect(throws: CancellationError.self) { try await task.value }
    #expect(!exists(target))
    #expect(locations.stagingFolders(for: entry.id).isEmpty)
  }

  @Test func progressIsReportedInBytes() async throws {
    let updates = Updates()
    _ = try await installer().install(entry) { updates.append($0) }
    #expect(updates.all.first == .downloading(received: 0, total: source.bytes))
    #expect(updates.all.last == .downloading(received: source.bytes, total: source.bytes))
  }

  // MARK: In the store

  @Test @MainActor func aStoreShowsAnSDKModelAndClaimsIt() async throws {
    let shared = ModelLocations(
      root: temp.url, sharing: .init(appID: "io.mgcrea.pochette", appName: "Pochette"))
    let store = ModelStore(
      installer: ModelInstaller(
        locations: shared, fetcher: FakeFetcher([:]), compiler: FakeCompiler(),
        sdkFetchers: ["fake": FakeSDKFetcher()], freeSpace: { _ in nil }),
      registry: [entry], defaultIDs: [.transcribe: entry.id], defaultsPrefix: "test.model",
      defaults: UserDefaults(suiteName: "AudioModelsTests-\(UUID().uuidString)")!)
    await store.install(entry).value
    #expect(store.state(of: entry) == .ready(target))
    #expect(store.installedURL(for: .transcribe) == target)
    let data = try Data(contentsOf: temp.url.appending(path: ".claims/io.mgcrea.pochette.json"))
    let claim = try JSONDecoder().decode(ModelClaim.self, from: data)
    #expect(claim.models[entry.id] == [pinned])
  }

  /// The store over a shared folder, where Pupitre's claim may keep a revision Pochette drops.
  @MainActor
  private func sharedStore(pupitreClaims: [String] = []) throws -> ModelStore {
    let shared = ModelLocations(
      root: temp.url, sharing: .init(appID: "io.mgcrea.pochette", appName: "Pochette"))
    if !pupitreClaims.isEmpty {
      try ModelClaims.write(
        ModelClaim(name: "Pupitre", models: [entry.id: pupitreClaims]),
        appID: "io.mgcrea.pupitre", in: temp.url)
    }
    return ModelStore(
      installer: ModelInstaller(
        locations: shared, fetcher: FakeFetcher([:]), compiler: FakeCompiler(),
        sdkFetchers: ["fake": FakeSDKFetcher()], freeSpace: { _ in nil }),
      registry: [entry], defaultIDs: [:], defaultsPrefix: "test.model",
      defaults: UserDefaults(suiteName: "AudioModelsTests-\(UUID().uuidString)")!)
  }

  private func revision(_ hex: Character) throws -> URL {
    let url = locations.folder(for: entry.id)
      .appending(path: "\(String(repeating: hex, count: 40)).fake", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
  }

  /// An SDK revision folder is named and claimed like any other: once the pinned one is
  /// installed, the launch sweep drops an older one no app claims and keeps the one Pupitre
  /// still runs.
  @Test @MainActor func theLaunchSweepDropsAnOlderSDKRevisionNoAppClaims() throws {
    try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
    let unclaimed = try revision("b")
    let theirs = try revision("c")
    let store = try sharedStore(pupitreClaims: [theirs.lastPathComponent])
    #expect(store.state(of: entry) == .ready(target))
    #expect(!exists(unclaimed))
    #expect(exists(theirs))
    #expect(exists(target))
  }

  /// Before the update the older revision is in use, so this app's own claim keeps it at
  /// launch; once the pinned one is installed, the prune drops it, and Pupitre's stays.
  @Test @MainActor func anInstallPrunesTheOlderSDKRevisionNoAppClaims() async throws {
    let older = try revision("b")
    let theirs = try revision("c")
    let store = try sharedStore(pupitreClaims: [theirs.lastPathComponent])
    #expect(exists(older), "in use until the update")
    await store.install(entry).value
    #expect(store.state(of: entry) == .ready(target))
    #expect(!exists(older))
    #expect(exists(theirs))
  }

  @Test @MainActor func anOlderSDKRevisionShowsOutdated() throws {
    let older = locations.folder(for: entry.id)
      .appending(path: "\(String(repeating: "b", count: 40)).fake", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: older, withIntermediateDirectories: true)
    let store = ModelStore(
      installer: installer(), registry: [entry], defaultIDs: [:], defaultsPrefix: "test.model",
      defaults: UserDefaults(suiteName: "AudioModelsTests-\(UUID().uuidString)")!)
    #expect(store.state(of: entry) == .outdated(older))
  }
}

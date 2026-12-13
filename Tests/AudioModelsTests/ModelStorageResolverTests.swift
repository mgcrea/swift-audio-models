import Foundation
import Testing

@testable import AudioModels

@Suite("Model storage resolver")
struct ModelStorageResolverTests {
  let temp = TempDir()

  private var support: URL { temp.url.appending(path: "Support", directoryHint: .isDirectory) }

  @Test func theGroupIsSharedAndMigratesThePrivateFolder() {
    let group = temp.url.appending(path: "Group", directoryHint: .isDirectory)
    let resolved = ModelStorageResolver.resolve(
      groupID: "group.test", appName: "Test", privateFolder: "Test",
      applicationSupport: support, container: { _ in group })
    #expect(resolved.kind == .shared(groupID: "group.test"))
    #expect(resolved.isShared)
    #expect(
      resolved.locations.root.standardizedFileURL.path == group.appending(path: "Models").path)
    #expect(resolved.locations.sharing?.appName == "Test")
    #expect(
      resolved.locations.sharing?.legacyRoot?.path(percentEncoded: false)
        == support.appending(path: "Test/Models", directoryHint: .isDirectory)
        .path(percentEncoded: false))
    #expect(FileManager.default.fileExists(atPath: group.appending(path: "Models").path))
  }

  @Test func aFolderNotInTheLayoutIsNotMigrated() {
    let resolved = ModelStorageResolver.resolve(
      groupID: "group.test", appName: "Cadence", privateFolder: "Cadence",
      migratesPrivateFolder: false, applicationSupport: support,
      container: { _ in temp.url.appending(path: "Group") })
    #expect(resolved.isShared)
    #expect(resolved.locations.sharing?.legacyRoot == nil)
  }

  @Test func noContainerFallsBackToThePrivateFolder() {
    let resolved = ModelStorageResolver.resolve(
      groupID: "group.test", appName: "Test", privateFolder: "Test",
      applicationSupport: support, container: { _ in nil })
    #expect(resolved.kind == .privateFallback(groupID: "group.test"))
    #expect(!resolved.isShared)
    #expect(resolved.locations.sharing == nil)
    #expect(resolved.locations.root.lastPathComponent == "Models")
  }

  /// The Mac hands back a container URL whether or not the app is entitled: one that cannot be
  /// created is no group.
  @Test func anUncreatableContainerFallsBack() throws {
    let file = temp.url.appending(path: "NotAFolder")
    try Data().write(to: file)
    let resolved = ModelStorageResolver.resolve(
      groupID: "group.test", appName: "Test", privateFolder: "Test",
      applicationSupport: support, container: { _ in file })
    #expect(resolved.kind == .privateFallback(groupID: "group.test"))
  }

  @Test func noGroupIsPrivateOnly() {
    let resolved = ModelStorageResolver.resolve(
      groupID: nil, appName: "Test", privateFolder: "Test", applicationSupport: support,
      container: { _ in
        Issue.record("asked for a container")
        return nil
      })
    #expect(resolved.kind == .privateOnly)
  }
}

// MARK: - Fixtures shared by the suites below

/// Builds a model in Hugging Face's layout under `hub`: each file a link into `blobs/`, the
/// blob named by its SHA-256 as the cache names every LFS file.
func putInHubCache(
  _ entry: ModelEntry, under hub: URL, data: Data = Fixture.weights, commit: String? = nil
) throws {
  let source = try #require(entry.huggingFace)
  let repo = hub.appending(
    path: "models--\(source.repo.replacingOccurrences(of: "/", with: "--"))",
    directoryHint: .isDirectory)
  for file in source.files {
    let blobs = repo.appending(path: "blobs")
    try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
    try data.write(to: blobs.appending(path: file.sha256))
    let link = repo.appending(path: "snapshots/\(commit ?? source.revision)/\(file.path)")
    try FileManager.default.createDirectory(
      at: link.deletingLastPathComponent(), withIntermediateDirectories: true)
    let depth = file.path.split(separator: "/").count + 1
    try FileManager.default.createSymbolicLink(
      atPath: link.path,
      withDestinationPath: String(repeating: "../", count: depth) + "blobs/\(file.sha256)")
  }
}

@Suite("Hugging Face cache scan")
struct HuggingFaceCacheScanTests {
  let temp = TempDir()
  let entry = Fixture.mlxEntry(id: "m")

  @Test func findsAModelUnderTheHubOrItsParent() throws {
    let hub = temp.url.appending(path: "huggingface/hub", directoryHint: .isDirectory)
    try putInHubCache(entry, under: hub)
    for picked in [hub, hub.deletingLastPathComponent()] {
      let found = HuggingFaceCacheScan.folders(for: [entry], under: picked)
      #expect(found["m"]?.lastPathComponent == "Fake")
    }
  }

  /// A file of the wrong size (a download that stopped) is no copy, nor is a Core ML entry,
  /// which the cache never holds compiled.
  @Test func aWrongCopyOrAnotherFormatIsNotFound() throws {
    try putInHubCache(entry, under: temp.url, data: Data(repeating: 1, count: 10))
    let coreML = Fixture.entry(id: "c")
    #expect(HuggingFaceCacheScan.folders(for: [entry, coreML], under: temp.url).isEmpty)
  }
}

@Suite("Model disk usage")
struct ModelDiskUsageTests {
  let temp = TempDir()
  var locations: ModelLocations { ModelLocations(root: temp.url) }

  private func write(_ bytes: Int, at path: String) throws {
    let url = temp.url.appending(path: path)
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try Data(repeating: 0, count: bytes).write(to: url)
  }

  @Test func countsListedRevisionsAndSplitsStagingOut() throws {
    let a = Fixture.entry(id: "a")
    let b = Fixture.entry(id: "b")
    try write(100, at: "a/\(String(repeating: "a", count: 40)).mlmodelc/model.bin")
    try write(20, at: "a/\(String(repeating: "c", count: 40)).mlmodelc/old.bin")
    try write(7, at: "a/staging-\(UUID().uuidString)/part.bin")
    try write(5, at: "a/staging/legacy.bin")
    try write(1000, at: "other/x.mlmodelc/model.bin")  // another app's model
    try write(3, at: "claims/other.json")
    let report = ModelDiskUsage.report(for: [a, b, a], in: locations)
    #expect(report.removableBytes == ["a": 120])
    #expect(report.totalRemovableBytes == 120)
    #expect(report.stagingBytes == 12)
    #expect(ModelDiskUsage.removableBytes(of: a, in: locations) == 120)
    #expect(ModelDiskUsage.removableBytes(of: b, in: locations) == 0)
  }
}

@Suite("Model resolver")
@MainActor
struct ModelResolverTests {
  let temp = TempDir()
  let defaults = UserDefaults(suiteName: "AudioModelsTests-\(UUID().uuidString)")!
  let x = Fixture.mlxEntry(id: "x")
  let y = Fixture.mlxEntry(id: "y")
  let prefix = "test.model"

  var locations: ModelLocations {
    ModelLocations(root: temp.url.appending(path: "Models", directoryHint: .isDirectory))
  }
  var hub: URL { temp.url.appending(path: "hub", directoryHint: .isDirectory) }

  private func resolver(
    defaultIDs: [ModelStep: String] = [:], bookmarkKey: String? = nil
  ) -> ModelResolver {
    let store = ModelStore(
      installer: ModelInstaller(locations: locations, fetcher: FakeFetcher.serving()),
      registry: [x, y], defaultIDs: defaultIDs, defaultsPrefix: prefix, defaults: defaults)
    return ModelResolver(
      store: store, registry: [x, y], defaultIDs: defaultIDs, defaultsPrefix: prefix,
      defaults: defaults, cacheBookmarkKey: bookmarkKey)
  }

  @discardableResult
  private func install(_ entry: ModelEntry, revision: String? = nil) throws -> URL {
    let url = locations.installed(
      for: entry.id, revision: revision ?? entry.huggingFace!.revision, format: .mlx)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
  }

  @Test func nothingAnywhereIsNoModel() async {
    let r = resolver()
    await r.setCacheRoot(hub)
    #expect(r.activeID(for: .separate) == nil)
    #expect(r.activeURL(for: .separate) == nil)
    #expect(!r.setActive("x", for: .separate))
  }

  @Test func aCacheOnlyModelIsUsableAndActive() async throws {
    try putInHubCache(x, under: hub)
    let r = resolver()
    #expect(r.activeID(for: .separate) == nil)
    await r.setCacheRoot(hub)
    #expect(r.isUsable(x))
    #expect(!r.store.isUsable(x))
    let active = try #require(r.active(for: .separate))
    #expect(active.entry.id == "x")
    #expect(active.source == .huggingFaceCache)
    #expect(active.url.lastPathComponent == "Fake")
  }

  @Test func theManagedCopyWinsOverTheCacheButAnOutdatedOneDoesNot() async throws {
    try putInHubCache(x, under: hub)
    try putInHubCache(y, under: hub)
    let current = try install(x)
    try install(y, revision: String(repeating: "c", count: 40))
    let r = resolver()
    await r.setCacheRoot(hub)
    #expect(r.resolution(of: x) == ResolvedModel(entry: x, url: current, source: .managed))
    #expect(r.resolution(of: y)?.source == .huggingFaceCache)
    #expect(r.resolutions(of: y).map(\.source) == [.huggingFaceCache, .managedOutdated])
  }

  @Test func aChoiceOfACacheModelIsKeptUnderTheStoresKey() async throws {
    try install(x)
    try putInHubCache(y, under: hub)
    let r = resolver(defaultIDs: [.separate: "x"])
    await r.setCacheRoot(hub)
    #expect(r.activeID(for: .separate) == "x")
    #expect(r.setActive("y", for: .separate))
    #expect(r.activeID(for: .separate) == "y")
    #expect(defaults.string(forKey: ModelStore.activeKey(.separate, prefix: prefix)) == "y")
    // The store alone cannot load it, and still says so.
    #expect(r.store.activeID(for: .separate) == "x")
    // Back to a managed one goes through the store.
    #expect(r.setActive("x", for: .separate))
    #expect(r.store.activeID(for: .separate) == "x")
    #expect(r.activeID(for: .separate) == "x")
    // Not listed for the step: nothing changes.
    #expect(!r.setActive("y", for: .transcribe))
    #expect(!r.setActive("nope", for: .separate))
  }

  /// A cache choice whose copy is gone falls back like any unusable choice.
  @Test func aChosenCacheModelThatGoesFallsBack() async throws {
    try install(x)
    try putInHubCache(y, under: hub)
    let r = resolver(defaultIDs: [.separate: "x"])
    await r.setCacheRoot(hub)
    r.setActive("y", for: .separate)
    try FileManager.default.removeItem(at: hub)
    await r.rescanCache()
    #expect(r.cacheFolders.isEmpty)
    #expect(r.activeID(for: .separate) == "x")
    #expect(r.active(for: .separate)?.source == .managed)
  }

  @Test func theGrantIsKeptAndForgotten() async throws {
    try putInHubCache(x, under: hub)
    let key = "test.huggingFaceCache"
    let first = resolver(bookmarkKey: key)
    await first.setCacheRoot(hub)
    #expect(defaults.data(forKey: key) != nil)

    let second = resolver(bookmarkKey: key)
    #expect(
      second.cacheRoot?.standardizedFileURL.resolvingSymlinksInPath()
        == hub.standardizedFileURL.resolvingSymlinksInPath())
    await second.rescanCache()
    #expect(second.cacheFolders["x"] != nil)

    await second.setCacheRoot(nil)
    #expect(second.cacheRoot == nil)
    #expect(second.cacheFolders.isEmpty)
    #expect(defaults.data(forKey: key) == nil)
    #expect(resolver(bookmarkKey: key).cacheRoot == nil)
  }

  @Test func theDiskReportCountsOnlyTheManagedFolder() async throws {
    try putInHubCache(y, under: hub)
    let url = try install(x)
    try Data(repeating: 0, count: 50).write(to: url.appending(path: "w.bin"))
    let r = resolver()
    await r.setCacheRoot(hub)
    let report = await r.diskReport()
    #expect(report.removableBytes == ["x": 50])
    #expect(report.stagingBytes == 0)
  }
}

import Foundation
import Testing

@testable import AudioModels

/// Pochette and Pupitre in one folder: each sees the other's models, and neither deletes what
/// the other still needs.
@Suite("Shared model store")
@MainActor
struct SharedModelStoreTests {
  let temp = TempDir()
  let legacyTemp = TempDir()
  let defaults = UserDefaults(suiteName: "AudioModelsTests-\(UUID().uuidString)")!
  let m = Fixture.mlxEntry(id: "m")
  var pinned: String { "\(m.huggingFace!.revision).mlx" }
  let old = "\(String(repeating: "c", count: 40)).mlx"

  var root: URL { temp.url }
  var legacy: URL { legacyTemp.url.appending(path: "Models", directoryHint: .isDirectory) }

  func locations(legacy: URL? = nil) -> ModelLocations {
    ModelLocations(
      root: root,
      sharing: .init(appID: "io.mgcrea.pochette", appName: "Pochette", legacyRoot: legacy))
  }

  private func store(
    _ locations: ModelLocations? = nil, fetcher: FakeFetcher = .serving()
  ) -> ModelStore {
    ModelStore(
      installer: ModelInstaller(
        locations: locations ?? self.locations(), fetcher: fetcher, compiler: FakeCompiler(),
        freeSpace: { _ in nil }),
      registry: [m], defaultIDs: [.separate: "m"], defaultsPrefix: "test.model",
      defaults: defaults)
  }

  @discardableResult
  private func make(_ path: String, in base: URL? = nil) throws -> URL {
    let url = (base ?? root).appending(path: path, directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
  }

  private func exists(_ url: URL) -> Bool {
    FileManager.default.fileExists(atPath: url.path(percentEncoded: false))
  }

  private func pupitreClaims(_ models: [String: [String]]) throws {
    try ModelClaims.write(
      ModelClaim(name: "Pupitre", models: models), appID: "io.mgcrea.pupitre", in: root)
  }

  // MARK: Claims

  @Test func launchWritesAClaimNamingThePinnedRevision() {
    _ = store()
    #expect(
      ModelClaims.all(in: root)?["io.mgcrea.pochette"]
        == ModelClaim(name: "Pochette", models: ["m": [pinned]]))
  }

  @Test func theClaimAlsoNamesTheOutdatedRevisionInUse() throws {
    try make("m/\(old)")
    _ = store()
    #expect(ModelClaims.all(in: root)?["io.mgcrea.pochette"]?.models["m"] == [pinned, old])
  }

  @Test func launchKeepsWhatAnotherAppClaims() throws {
    let theirs = try make("beats/x.mlx")
    let theirOld = try make("m/\(old)")
    let junk = try make("m/deadbeef.mlmodelc")
    let unclaimed = try make("dropped/y.mlx")
    try pupitreClaims(["beats": ["x.mlx"], "m": [old]])
    _ = store()
    #expect(exists(theirs))
    #expect(exists(theirOld))
    #expect(!exists(junk))
    #expect(!exists(unclaimed.deletingLastPathComponent()))
  }

  /// Review Focus 1: Pupitre is downloading when Pochette launches.
  @Test func anotherAppsDownloadSurvivesLaunch() throws {
    let theirs = ModelLocations(
      root: root, sharing: .init(appID: "io.mgcrea.pupitre", appName: "Pupitre"))
    let running = theirs.staging(for: "m", run: UUID())
    let abandoned = locations().staging(for: "m", run: UUID())
    for url in [running, abandoned] {
      try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }
    _ = store()
    #expect(exists(running))
    #expect(!exists(abandoned))
  }

  /// Review Focus 3.
  @Test func anUnreadableClaimStopsTheSweep() throws {
    let unclaimed = try make("dropped/y.mlx")
    try make(".claims")
    try Data("{".utf8).write(to: root.appending(path: ".claims/future.json"))
    _ = store()
    #expect(exists(unclaimed))
  }

  // MARK: Moving the private models in

  @Test func launchMovesTheModelsOutOfTheOldFolder() throws {
    let before = try make("m/\(pinned)", in: legacy)
    try Data("w".utf8).write(to: before.appending(path: "weights.safetensors"))
    let s = store(locations(legacy: legacy))
    let after = root.appending(path: "m/\(pinned)", directoryHint: .isDirectory)
    #expect(exists(after.appending(path: "weights.safetensors")))
    #expect(s.state(of: m) == .ready(locations().installed(for: "m", source: m.huggingFace!)))
    #expect(!exists(legacy))
  }

  @Test func aCopyTheSharedFolderHasIsDropped() throws {
    try make("m/\(pinned)", in: legacy)
    let shared = try make("m/\(pinned)")
    try Data("shared".utf8).write(to: shared.appending(path: "marker"))
    _ = store(locations(legacy: legacy))
    #expect(exists(shared.appending(path: "marker")))
    #expect(!exists(legacy))
  }

  /// Review Focus 5: a file where the model's folder should be makes the move fail.
  @Test func aMoveThatFailsKeepsTheOldFolder() throws {
    let before = try make("m/\(pinned)", in: legacy)
    try Data("in the way".utf8).write(to: root.appending(path: "m"))
    _ = store(locations(legacy: legacy))
    #expect(exists(before))
  }

  // MARK: Installing and removing

  /// Review Focus 2: Pupitre runs an older revision Pochette has replaced.
  @Test func anInstallKeepsTheRevisionAnotherAppClaims() async throws {
    let theirs = try make("m/\(old)")
    try pupitreClaims(["m": [old]])
    let s = store()
    await s.install(m).value
    #expect(exists(theirs))
    #expect(s.state(of: m) == .ready(locations().installed(for: "m", source: m.huggingFace!)))
  }

  @Test func anInstallDropsARevisionNoAppClaims() async throws {
    let mine = try make("m/\(old)")
    let s = store()
    await s.install(m).value
    #expect(!exists(mine))
    #expect(ModelClaims.all(in: root)?["io.mgcrea.pochette"]?.models["m"] == [pinned])
  }

  @Test func removingItRemovesItForEveryApp() throws {
    try make("m/\(pinned)")
    try pupitreClaims(["m": [pinned]])
    let s = store()
    s.uninstall(m)
    #expect(!exists(root.appending(path: "m")))
    #expect(s.state(of: m) == .notInstalled)
  }

  /// Another app's download lives in this model's folder: removing the model spares it.
  @Test func removingItSparesAnotherAppsDownload() throws {
    try make("m/\(pinned)")
    let theirs = ModelLocations(
      root: root, sharing: .init(appID: "io.mgcrea.pupitre", appName: "Pupitre"))
    let running = theirs.staging(for: "m", run: UUID())
    try FileManager.default.createDirectory(at: running, withIntermediateDirectories: true)
    let s = store()
    s.uninstall(m)
    #expect(!exists(root.appending(path: "m/\(pinned)")))
    #expect(exists(running))
    #expect(s.state(of: m) == .notInstalled)
  }

  /// Without this app's claim the sweep could take its own models: it must not run.
  @Test func aClaimThatCannotBeWrittenStopsTheSweep() throws {
    let unclaimed = try make("dropped/y.mlx")
    // A read-only claims folder: no claim to read, none can be written.
    let claims = try make(".claims")
    try FileManager.default.setAttributes(
      [.posixPermissions: 0o555], ofItemAtPath: claims.path(percentEncoded: false))
    defer {
      try? FileManager.default.setAttributes(
        [.posixPermissions: 0o755], ofItemAtPath: claims.path(percentEncoded: false))
    }
    _ = store()
    #expect(ModelClaims.all(in: root)?.isEmpty == true)
    #expect(exists(unclaimed))
  }

  // MARK: Seeing what another app did

  @Test func refreshSeesWhatAnotherAppDid() throws {
    let s = store()
    #expect(s.state(of: m) == .notInstalled)
    let installed = try make("m/\(pinned)")
    s.refresh()
    #expect(s.state(of: m) == .ready(locations().installed(for: "m", source: m.huggingFace!)))
    #expect(s.installedURL(for: .separate) != nil)
    try FileManager.default.removeItem(at: installed)
    s.refresh()
    #expect(s.state(of: m) == .notInstalled)
    #expect(s.installedURL(for: .separate) == nil)
  }

  /// Review Focus 4: coming back to the app does not wipe why the download failed.
  @Test func refreshKeepsAFailure() async {
    let s = store(fetcher: FakeFetcher([:]))
    await s.install(m).value
    guard case .failed = s.state(of: m) else {
      Issue.record("expected failed, got \(String(describing: s.state(of: m)))")
      return
    }
    s.refresh()
    guard case .failed = s.state(of: m) else {
      Issue.record("refresh lost the failure: \(String(describing: s.state(of: m)))")
      return
    }
  }

  @Test func theOtherAppsAreNamedInTheWarning() throws {
    try pupitreClaims(["m": [pinned]])
    try ModelClaims.write(
      ModelClaim(name: "Cadence", models: ["other": ["z.mlx"]]), appID: "io.mgcrea.cadence",
      in: root)
    let s = store()
    #expect(s.otherApps(using: m) == ["Pupitre"])
    #expect(
      s.removalWarning(for: m) == "Pupitre uses this model too and will have to download it again."
    )
  }

  @Test func withNoOtherAppRemoveDoesNotWarn() {
    #expect(store().removalWarning(for: m) == nil)
    let privateStore = store(ModelLocations(root: legacyTemp.url))
    #expect(privateStore.otherApps(using: m).isEmpty)
    #expect(privateStore.removalWarning(for: m) == nil)
  }
}

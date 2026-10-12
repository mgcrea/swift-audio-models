import Foundation
import Testing

@testable import AudioModels

/// A folder shared by several apps: each app's downloads are recognisably its own, so one
/// app's launch sweep never deletes another's download in progress.
@Suite("Shared locations")
struct SharedLocationsTests {
  let temp = TempDir()
  let pochette = ModelLocations.Sharing(appID: "io.mgcrea.pochette", appName: "Pochette")
  let pupitre = ModelLocations.Sharing(appID: "io.mgcrea.pupitre", appName: "Pupitre")

  @Test func aSharedFolderNamesItsStagingAfterTheApp() {
    let run = UUID()
    let shared = ModelLocations(root: temp.url, sharing: pochette)
    #expect(
      shared.staging(for: "m", run: run).lastPathComponent
        == "staging-io.mgcrea.pochette-\(run.uuidString)")
    #expect(
      ModelLocations(root: temp.url).staging(for: "m", run: run).lastPathComponent
        == "staging-\(run.uuidString)")
  }

  @Test func onlyThisAppsStagingIsItsOwn() throws {
    let mine = ModelLocations(root: temp.url, sharing: pochette)
    let theirs = ModelLocations(root: temp.url, sharing: pupitre)
    let a = mine.staging(for: "m", run: UUID())
    let b = theirs.staging(for: "m", run: UUID())
    for url in [a, b] {
      try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    }
    #expect(mine.ownStagingFolders(for: "m").map(\.lastPathComponent) == [a.lastPathComponent])
    #expect(mine.stagingFolders(for: "m").count == 2)
    // A private folder has one app: every staging folder is its own.
    #expect(ModelLocations(root: temp.url).ownStagingFolders(for: "m").count == 2)
  }

  @Test func directoriesListsFoldersOnly() throws {
    let folder = temp.url.appending(path: "m", directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    try Data("x".utf8).write(to: temp.url.appending(path: "notes.txt"))
    #expect(ModelLocations.directories(in: temp.url).map(\.lastPathComponent) == ["m"])
    #expect(ModelLocations.directories(in: temp.url.appending(path: "missing")).isEmpty)
  }
}

import Foundation
import Testing

@testable import AudioModels

/// What no app claims can go; what any app claims stays.
@Suite("Model claims")
struct ModelClaimsTests {
  let temp = TempDir()
  var root: URL { temp.url }

  private func make(_ path: String) throws -> URL {
    let url = root.appending(path: path, directoryHint: .isDirectory)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
  }

  private func exists(_ url: URL) -> Bool {
    FileManager.default.fileExists(atPath: url.path(percentEncoded: false))
  }

  @Test func aClaimReadsBackByAppID() throws {
    let claim = ModelClaim(name: "Pupitre", models: ["m": ["a.mlx"]])
    try ModelClaims.write(claim, appID: "io.mgcrea.pupitre", in: root)
    #expect(ModelClaims.all(in: root) == ["io.mgcrea.pupitre": claim])
  }

  @Test func noClaimsFolderIsNoClaims() {
    #expect(ModelClaims.all(in: root) == [:])
  }

  /// Review Focus 3: a claim this version cannot read may name what another app needs.
  @Test func anUnreadableClaimReadsAsUnknown() throws {
    try ModelClaims.write(ModelClaim(name: "P", models: [:]), appID: "p", in: root)
    try Data("{".utf8).write(to: root.appending(path: ".claims/broken.json"))
    #expect(ModelClaims.all(in: root) == nil)
  }

  @Test func theSweepKeepsWhatAnyClaimNames() throws {
    let mine = try make("m/a.mlx")
    let theirs = try make("m/b.mlx")
    let unclaimed = try make("m/c.mlx")
    let staging = try make("m/staging-io.mgcrea.pupitre-\(UUID().uuidString)")
    let dropped = try make("gone/a.mlx")
    try ModelClaims.write(ModelClaim(name: "P", models: ["m": ["a.mlx"]]), appID: "p", in: root)
    let claims = [
      ModelClaim(name: "P", models: ["m": ["a.mlx"]]),
      ModelClaim(name: "Q", models: ["m": ["b.mlx"]]),
    ]
    ModelClaims.sweep(root, claims: claims)
    #expect(exists(mine))
    #expect(exists(theirs))
    #expect(!exists(unclaimed))
    #expect(exists(staging))
    #expect(!exists(dropped.deletingLastPathComponent()))
    #expect(exists(root.appending(path: ".claims")))
  }

  @Test func pruningAModelKeepsAnotherClaimsRevision() throws {
    let current = try make("m/new.mlx")
    let theirs = try make("m/old.mlx")
    let stale = try make("m/older.mlx")
    ModelClaims.prune(
      "m", in: root,
      claims: [
        ModelClaim(name: "P", models: ["m": ["new.mlx"]]),
        ModelClaim(name: "Q", models: ["m": ["old.mlx"]]),
      ])
    #expect(exists(current))
    #expect(exists(theirs))
    #expect(!exists(stale))
  }

  @Test func anUnclaimedModelKeepsADownloadInProgress() throws {
    let weights = try make("x/a.mlx")
    let staging = try make("x/staging-io.mgcrea.pupitre-\(UUID().uuidString)")
    let other = try make("y/a.mlx")
    ModelClaims.sweep(root, claims: [])
    #expect(!exists(weights))
    #expect(exists(staging))
    #expect(!exists(other.deletingLastPathComponent()))
  }
}

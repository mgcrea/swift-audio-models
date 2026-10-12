import Foundation

/// What one app sharing a models folder still needs from it: for each model its registry
/// lists, the installed folder names (`<revision>.<ext>`) it pins or is running. Kept as
/// `<root>/.claims/<appID>.json`.
public struct ModelClaim: Codable, Equatable, Sendable {
  /// The app's name, for another app's Remove confirmation.
  public var name: String
  public var models: [String: [String]]

  public init(name: String, models: [String: [String]]) {
    self.name = name
    self.models = models
  }
}

/// The claims of every app sharing a folder, and the deletions they allow: whatever no claim
/// names can go, whatever any claim names stays. A claim left by an app since deleted keeps
/// what it named, which is at most one revision of each model; that is the price of never
/// deleting what an app still needs.
enum ModelClaims {
  static let folderName = ".claims"

  static func url(for appID: String, in root: URL) -> URL {
    root.appending(path: folderName, directoryHint: .isDirectory)
      .appending(path: "\(appID).json")
  }

  static func write(_ claim: ModelClaim, appID: String, in root: URL) throws {
    let url = url(for: appID, in: root)
    try FileManager.default.createDirectory(
      at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
    try encoder.encode(claim).write(to: url, options: .atomic)
  }

  /// Every app's claim by app id, or nil when one cannot be read: a sweep that cannot tell
  /// what another app needs must delete nothing.
  static func all(in root: URL) -> [String: ModelClaim]? {
    let folder = root.appending(path: folderName, directoryHint: .isDirectory)
    let files = FileManager.default
    guard files.fileExists(atPath: folder.path(percentEncoded: false)) else { return [:] }
    guard let children = try? files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
    else { return nil }
    var claims: [String: ModelClaim] = [:]
    // `.atomic` writes through a temporary file beside the claim: only `.json` is a claim.
    for file in children where file.pathExtension == "json" {
      guard let data = try? Data(contentsOf: file),
        let claim = try? JSONDecoder().decode(ModelClaim.self, from: data)
      else { return nil }
      claims[file.deletingPathExtension().lastPathComponent] = claim
    }
    return claims
  }

  /// Deletes every revision no claim names, in every model folder, and then the folders left
  /// empty. Dot-folders (`.claims`) and staging folders are never touched, even in a model no
  /// claim names: a staging folder is a download running in some app, which removes it itself.
  static func sweep(_ root: URL, claims: [ModelClaim]) {
    let claimed = union(claims)
    for folder in ModelLocations.directories(in: root)
    where !folder.lastPathComponent.hasPrefix(".") {
      prune(folder, keeping: claimed[folder.lastPathComponent] ?? [])
      let left =
        (try? FileManager.default.contentsOfDirectory(atPath: folder.path(percentEncoded: false)))
        ?? []
      if left.isEmpty { try? FileManager.default.removeItem(at: folder) }
    }
  }

  /// Deletes the revisions of one model that no claim names, after an install.
  static func prune(_ id: String, in root: URL, claims: [ModelClaim]) {
    prune(
      root.appending(path: id, directoryHint: .isDirectory),
      keeping: union(claims)[id] ?? [])
  }

  private static func prune(_ folder: URL, keeping revisions: Set<String>) {
    let children =
      (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil))
      ?? []
    for child in children
    where !revisions.contains(child.lastPathComponent) && !ModelLocations.isStaging(child) {
      try? FileManager.default.removeItem(at: child)
    }
  }

  private static func union(_ claims: [ModelClaim]) -> [String: Set<String>] {
    claims.reduce(into: [:]) { result, claim in
      for (id, revisions) in claim.models { result[id, default: []].formUnion(revisions) }
    }
  }
}

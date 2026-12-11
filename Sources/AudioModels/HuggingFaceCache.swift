import Foundation

/// Hugging Face's own cache, the folder `huggingface_hub`, the `hf` CLI and Python mlx-audio
/// download into (`~/.cache/huggingface/hub`), read and never written. An app finds there a
/// model the person already downloaded with another tool, and loads it in place.
///
/// The layout is huggingface_hub's: `models--<org>--<name>/snapshots/<commit>/<path>`, each
/// file a symlink into `blobs/`, where a Git LFS file (every weight) is named by its SHA-256,
/// itself sometimes a link on into a store shared by every repository.
/// A model counts as present when one snapshot holds every file its entry pins, each of the
/// pinned size and hash. Any snapshot does, not only the pinned commit's: a re-upload of the
/// same files is the same model. A partial snapshot (a download that stopped, or a tool that
/// fetched only the configs) is not.
///
/// Only MLX entries: those load the files as downloaded, while a Core ML entry is installed
/// compiled, which no cache holds.
public struct HuggingFaceCache: Sendable {
  public let root: URL

  /// Above this size a file is checked only by the name of the blob it links to, which the
  /// cache gives every LFS file: hashing gigabytes on each look would stall the app.
  static let hashedLimit: Int64 = 64 << 20

  public init(root: URL) {
    self.root = root
  }

  /// `~/.cache/huggingface/hub` in the person's real home, also from inside a sandbox, where
  /// `homeDirectoryForCurrentUser` is the app's container. For an open panel to start in:
  /// a sandboxed app reads it only once the person picked it.
  public static var suggestedRoot: URL {
    let home =
      getpwuid(getuid())?.pointee.pw_dir.map { String(cString: $0) }
      ?? FileManager.default.homeDirectoryForCurrentUser.path(percentEncoded: false)
    return URL(filePath: home, directoryHint: .isDirectory)
      .appending(path: ".cache/huggingface/hub", directoryHint: .isDirectory)
  }

  /// The folder an engine loads for `entry`: `packagePath` inside the first snapshot that
  /// holds every pinned file, the pinned commit's tried first. Nil when none does, or when
  /// `entry` is not an MLX model from Hugging Face.
  public func folder(for entry: ModelEntry) -> URL? {
    guard let source = entry.huggingFace, source.format == .mlx else { return nil }
    let snapshots = root.appending(
      path: "models--\(source.repo.replacingOccurrences(of: "/", with: "--"))/snapshots",
      directoryHint: .isDirectory)
    let commits =
      (try? FileManager.default.contentsOfDirectory(atPath: snapshots.path(percentEncoded: false)))
      ?? []
    let ordered =
      commits.contains(source.revision)
      ? [source.revision] + commits.filter { $0 != source.revision }.sorted()
      : commits.sorted()
    for commit in ordered {
      let snapshot = snapshots.appending(path: commit, directoryHint: .isDirectory)
      if source.files.allSatisfy({ holds($0, in: snapshot) }) {
        return source.packagePath.isEmpty
          ? snapshot : snapshot.appending(path: source.packagePath, directoryHint: .isDirectory)
      }
    }
    return nil
  }

  /// Every file a symlink chain from `url` passes through, `url` excluded. Newer
  /// huggingface_hub versions add a hop: the repository's blob, named by the SHA-256, links on
  /// into a store shared by every repository (`hub/blobs/7a/<another hash>`), so the name to
  /// read is not the last one's.
  static func links(from url: URL) -> [URL] {
    var hops: [URL] = []
    var current = url
    for _ in 0..<8 {
      guard
        let target = try? FileManager.default.destinationOfSymbolicLink(
          atPath: current.path(percentEncoded: false))
      else { break }
      current = URL(filePath: target, relativeTo: current.deletingLastPathComponent())
        .standardizedFileURL
      hops.append(current)
    }
    return hops
  }

  /// Whether `snapshot` has `file` at its path, of its size and hash.
  private func holds(_ file: ModelFile, in snapshot: URL) -> Bool {
    let url = snapshot.appending(path: file.path)
    let resolved = url.resolvingSymlinksInPath()
    guard
      let size = try? FileManager.default.attributesOfItem(
        atPath: resolved.path(percentEncoded: false))[.size] as? NSNumber,
      size.int64Value == file.bytes
    else { return false }
    if Self.links(from: url).contains(where: { $0.lastPathComponent == file.sha256 }) {
      return true
    }
    guard file.bytes <= Self.hashedLimit else { return false }
    return (try? FileDigest.sha256(of: resolved)) == file.sha256
  }
}

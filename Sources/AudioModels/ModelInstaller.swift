import CryptoKit
import Foundation

public enum InstallProgress: Equatable, Sendable {
  case downloading(received: Int64, total: Int64)
  case compiling
}

public enum ModelInstallError: Error, Equatable, LocalizedError {
  case notDownloadable(String)
  case network(String)
  /// A file whose size or hash is not what the registry pins, or that is missing at the
  /// pinned revision. Names the file and the repository, which is where the fix starts.
  case fileMismatch(path: String, repo: String)
  case diskFull
  /// Refused before the first byte: the volume has less free space than the install needs.
  case notEnoughSpace(needed: Int64, available: Int64)
  case compileFailed(String)

  public var errorDescription: String? {
    switch self {
    case .notDownloadable(let id):
      "\(id) isn't a model this app can download."
    case .network(let detail):
      "The download failed: \(detail). Check your connection and try again."
    case .fileMismatch(let path, let repo):
      "\(path) from \(repo) isn't the file this app expects. The repository may have changed; "
        + "try again, or update the app."
    case .diskFull:
      "There isn't enough disk space. Free up some space and try again."
    case .notEnoughSpace(let needed, let available):
      "This model needs \(Self.bytes(needed)) of free disk space, and "
        + "\(Self.bytes(available)) is free. Free up some space and try again."
    case .compileFailed(let detail):
      "The model downloaded but couldn't be prepared: \(detail)."
    }
  }

  private static func bytes(_ count: Int64) -> String {
    ByteCountFormatter.string(fromByteCount: count, countStyle: .file)
  }
}

/// Downloads a model's files one by one into a staging folder of its own, checks each against
/// the registry, compiles a Core ML package (MLX weights need nothing) and moves the result
/// into place. Anything that stops it (an error or cancellation) deletes that staging folder,
/// so a model is either fully installed or not there at all.
///
/// A download that stops starts again from the first byte: there is no resuming. URLSession's
/// resume data only exists for a task cancelled with `cancel(byProducingResumeData:)`, would
/// have to outlive the app to be worth having, and is refused by a server that has since
/// changed the file, so it buys back little for a model downloaded once.
public struct ModelInstaller: Sendable {
  public let locations: ModelLocations
  private let fetcher: any FileFetcher
  private let compiler: any ModelCompiler
  private let freeSpace: @Sendable (URL) -> Int64?

  /// `freeSpace` answers how many bytes can be written at a URL, nil when the volume will not
  /// say; a test hands in a fixed figure.
  public init(
    locations: ModelLocations, fetcher: any FileFetcher = URLSessionFetcher(),
    compiler: any ModelCompiler = CoreMLCompiler(),
    freeSpace: @escaping @Sendable (URL) -> Int64? = ModelInstaller.availableCapacity
  ) {
    self.locations = locations
    self.fetcher = fetcher
    self.compiler = compiler
    self.freeSpace = freeSpace
  }

  /// The "important usage" figure rather than the plain available capacity: it counts the
  /// purgeable space (caches, iCloud files already uploaded) the system frees on demand for a
  /// download the user asked for, which is what this is. The plain figure leaves that out and
  /// refuses downloads that would have fitted.
  public static func availableCapacity(at url: URL) -> Int64? {
    try? url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
      .volumeAvailableCapacityForImportantUsage
  }

  /// What the install holds on disk at its peak: the downloaded files, and for Core ML the
  /// compiled model beside them, about as large again, until the package is deleted. The
  /// check is to refuse a download that cannot fit, before an hour of it is spent; a disk
  /// that fills up anyway is still reported as `.diskFull` when the write fails.
  static func spaceNeeded(for entry: ModelEntry) -> Int64 {
    let total = entry.totalBytes
    return entry.huggingFace?.format == .coreML ? 2 * total : total
  }

  /// Returns the compiled model's URL. `@concurrent` so hashing hundreds of megabytes never
  /// runs on the caller's actor.
  @concurrent
  public func install(
    _ entry: ModelEntry, progress: @escaping @Sendable (InstallProgress) -> Void
  ) async throws -> URL {
    guard let source = entry.huggingFace else {
      throw ModelInstallError.notDownloadable(entry.id)
    }
    let files = FileManager.default
    let staging = locations.staging(for: entry.id, run: UUID())
    try Self.mappingDiskFull { try locations.createRoot() }
    let needed = Self.spaceNeeded(for: entry)
    if let available = freeSpace(locations.root), available < needed {
      throw ModelInstallError.notEnoughSpace(needed: needed, available: available)
    }
    do {
      try Self.mappingDiskFull {
        try files.createDirectory(at: staging, withIntermediateDirectories: true)
      }
      let total = entry.totalBytes
      var done: Int64 = 0
      progress(.downloading(received: 0, total: total))
      for file in source.files {
        try Task.checkCancellation()
        let base = done
        let temporary = try await fetch(file, from: source) { received in
          progress(.downloading(received: base + received, total: total))
        }
        let destination = staging.appending(path: file.path)
        do {
          try Self.mappingDiskFull {
            try files.createDirectory(
              at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try files.moveItem(at: temporary, to: destination)
          }
        } catch {
          // The fetcher handed this file over; until it is in staging nothing else deletes
          // it, and a failed move would leave hundreds of megabytes in the temporary folder.
          try? files.removeItem(at: temporary)
          throw error
        }
        try Self.verify(destination, against: file, repo: source.repo)
        done += file.bytes
        progress(.downloading(received: done, total: total))
      }
      try Task.checkCancellation()
      if source.format == .coreML { progress(.compiling) }
      let prepared = try await prepare(staging.appending(path: source.packagePath), source)
      // The compiler may finish its work regardless of a cancel that came in meanwhile, and a
      // cancel during Preparing must not install.
      do {
        try Task.checkCancellation()
      } catch {
        try? files.removeItem(at: prepared)
        throw error
      }
      let target = locations.installed(for: entry.id, source: source)
      if files.fileExists(atPath: target.path(percentEncoded: false)) {
        // Installed meanwhile, by another app sharing the folder: its files stay, as it may
        // be loading them. A move is a rename, so a target that exists is complete.
        try? files.removeItem(at: prepared)
      } else {
        do {
          try Self.mappingDiskFull { try files.moveItem(at: prepared, to: target) }
        } catch {
          // A compiled Core ML model sits in the temporary folder, outside staging.
          try? files.removeItem(at: prepared)
          throw error
        }
      }
      // In a shared folder another app may still run an older revision: the store prunes
      // there, by the apps' claims.
      if locations.sharing == nil {
        Self.removeEverything(in: locations.folder(for: entry.id), except: target)
      }
      try? files.removeItem(at: staging)
      return target
    } catch {
      try? files.removeItem(at: staging)
      throw error
    }
  }

  /// Turns the downloaded folder into what gets installed: a Core ML package is compiled; MLX
  /// weights are used as downloaded.
  private func prepare(_ downloaded: URL, _ source: HuggingFaceSource) async throws -> URL {
    switch source.format {
    case .mlx:
      return downloaded
    case .coreML:
      do {
        return try await compiler.compile(downloaded)
      } catch is CancellationError {
        throw CancellationError()
      } catch {
        throw ModelInstallError.compileFailed(error.localizedDescription)
      }
    }
  }

  private func fetch(
    _ file: ModelFile, from source: HuggingFaceSource,
    progress: @escaping @Sendable (Int64) -> Void
  ) async throws -> URL {
    do {
      return try await fetcher.fetch(source.url(for: file), progress: progress)
    } catch is CancellationError {
      throw CancellationError()
    } catch let error as URLError where error.code == .cancelled {
      throw CancellationError()
    } catch let error as HTTPStatusError where error.status == 404 {
      throw ModelInstallError.fileMismatch(path: file.path, repo: source.repo)
    } catch let error as HTTPStatusError {
      throw ModelInstallError.network("HTTP \(error.status)")
    } catch let error as ModelInstallError {
      throw error
    } catch  where Self.isDiskFull(error) {
      throw ModelInstallError.diskFull
    } catch {
      throw ModelInstallError.network(error.localizedDescription)
    }
  }

  static func verify(_ url: URL, against file: ModelFile, repo: String) throws {
    let size = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init)
    guard size == file.bytes, try FileDigest.sha256(of: url) == file.sha256 else {
      throw ModelInstallError.fileMismatch(path: file.path, repo: repo)
    }
  }

  private static func mappingDiskFull(_ body: () throws -> Void) throws {
    do { try body() } catch  where isDiskFull(error) { throw ModelInstallError.diskFull }
  }

  /// A full disk arrives directly as `CocoaError.fileWriteOutOfSpace` or POSIX `ENOSPC`, or,
  /// from `URLSessionFetcher`, as a `URLError` (e.g. `.cannotWriteToFile`) whose real cause is
  /// nested under `NSUnderlyingErrorKey`. Walks that chain, bounded so a cyclic or pathological
  /// `userInfo` cannot loop forever.
  static func isDiskFull(_ error: any Error) -> Bool {
    var current: any Error = error
    for _ in 0..<8 {
      if let cocoa = current as? CocoaError, cocoa.code == .fileWriteOutOfSpace { return true }
      let ns = current as NSError
      if ns.domain == NSPOSIXErrorDomain && ns.code == Int(ENOSPC) { return true }
      guard let underlying = ns.userInfo[NSUnderlyingErrorKey] as? any Error else { return false }
      current = underlying
    }
    return false
  }

  /// Removes the older revisions beside `keep`. Staging folders are left alone, this run's
  /// included (the caller removes its own): another one belongs to a run still going, and is
  /// that run's to delete, or the launch sweep's if the app quits first.
  private static func removeEverything(in folder: URL, except keep: URL) {
    let files = FileManager.default
    let children = (try? files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil))
    for child in children ?? []
    where child.standardizedFileURL != keep.standardizedFileURL
      && !ModelLocations.isStaging(child)
    {
      try? files.removeItem(at: child)
    }
  }
}

/// SHA-256 of a file, read in 4 MB chunks so a 378 MB weight file is never in memory whole.
enum FileDigest {
  static func sha256(of url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while let chunk = try handle.read(upToCount: 4 << 20), !chunk.isEmpty {
      hasher.update(data: chunk)
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
  }
}

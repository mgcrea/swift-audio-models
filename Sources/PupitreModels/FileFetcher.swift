import Foundation

/// Downloads one file. The installer depends on this rather than on `URLSession`, so tests
/// serve files from memory and never touch the network.
public protocol FileFetcher: Sendable {
  /// Downloads `url` to a temporary file the caller then owns, reporting bytes received.
  func fetch(_ url: URL, progress: @escaping @Sendable (Int64) -> Void) async throws -> URL
}

/// A response that was not 2xx. Hugging Face answers 404 for a file missing at a revision.
public struct HTTPStatusError: Error, Equatable {
  public let status: Int
}

public struct URLSessionFetcher: FileFetcher {
  private let session: URLSession

  public init(session: URLSession = .shared) {
    self.session = session
  }

  public func fetch(_ url: URL, progress: @escaping @Sendable (Int64) -> Void) async throws
    -> URL
  {
    let delegate = ProgressDelegate(progress: progress)
    let (temporary, response) = try await session.download(from: url, delegate: delegate)
    if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
      try? FileManager.default.removeItem(at: temporary)
      throw HTTPStatusError(status: http.statusCode)
    }
    // Moved somewhere this process controls, so the system's cleanup of its own download
    // folder cannot race the installer's move.
    let kept = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.moveItem(at: temporary, to: kept)
    return kept
  }
}

/// Per-task delegate: `URLSession` reports download progress to it.
private final class ProgressDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
  let progress: @Sendable (Int64) -> Void

  init(progress: @escaping @Sendable (Int64) -> Void) {
    self.progress = progress
  }

  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
    totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
  ) {
    progress(totalBytesWritten)
  }

  /// Required by the protocol; the async `download(from:delegate:)` hands the file back itself.
  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask,
    didFinishDownloadingTo location: URL
  ) {}
}

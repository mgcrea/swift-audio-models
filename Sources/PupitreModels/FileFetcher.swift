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

/// Downloads with a session-level delegate, not a task-level one: only a session delegate
/// actually receives `didWriteData` as bytes arrive. `session.download(from:delegate:)` takes
/// a *task* delegate, and in practice that gets none of them for a real network download,
/// however large the file — confirmed by experiment (0 calls for a 20 MB file through that
/// API, versus 174 for the same file through a session-level delegate on a `downloadTask`).
/// Reporting nothing until the whole file lands is exactly what the Models pane's progress
/// bar cannot afford for a 378 MB file.
public struct URLSessionFetcher: FileFetcher {
  private let configuration: URLSessionConfiguration

  public init(configuration: URLSessionConfiguration = .default) {
    self.configuration = configuration
  }

  public func fetch(_ url: URL, progress: @escaping @Sendable (Int64) -> Void) async throws
    -> URL
  {
    let delegate = DownloadDelegate(progress: progress)
    let session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
    defer { session.finishTasksAndInvalidate() }
    let task = session.downloadTask(with: url)
    return try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        delegate.attach(continuation)
        task.resume()
      }
    } onCancel: {
      task.cancel()
    }
  }
}

/// Bridges one `URLSessionDownloadTask` to structured concurrency. A session (not a task)
/// delegate, created fresh per fetch so each download's progress reaches only its own caller.
private final class DownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
  private let progress: @Sendable (Int64) -> Void
  private let lock = NSLock()
  private var continuation: CheckedContinuation<URL, any Error>?

  init(progress: @escaping @Sendable (Int64) -> Void) {
    self.progress = progress
  }

  /// Set before `task.resume()` is called, so no delegate callback can race it.
  func attach(_ continuation: CheckedContinuation<URL, any Error>) {
    lock.withLock { self.continuation = continuation }
  }

  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
    totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
  ) {
    progress(totalBytesWritten)
  }

  /// Runs synchronously, before this delegate call returns: `location` is a file in
  /// `URLSession`'s own scratch space that it deletes right after, so the move to somewhere
  /// this process owns has to happen here, not after hopping back to the awaiting task.
  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask,
    didFinishDownloadingTo location: URL
  ) {
    if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode)
    {
      try? FileManager.default.removeItem(at: location)
      finish(.failure(HTTPStatusError(status: http.statusCode)))
      return
    }
    let kept = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    do {
      try FileManager.default.moveItem(at: location, to: kept)
      finish(.success(kept))
    } catch {
      finish(.failure(error))
    }
  }

  /// Always called last, success or failure (including cancellation, as a `URLError` whose
  /// `.code == .cancelled` the installer already maps to `CancellationError`). On success
  /// `didFinishDownloadingTo` already resolved the result, so `error` is nil and there is
  /// nothing left to do.
  func urlSession(
    _ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?
  ) {
    if let error { finish(.failure(error)) }
  }

  /// Resumes the continuation exactly once: the second call (if any) finds it already nilled
  /// out and does nothing.
  private func finish(_ result: Result<URL, any Error>) {
    let continuation: CheckedContinuation<URL, any Error>? = lock.withLock {
      defer { self.continuation = nil }
      return self.continuation
    }
    continuation?.resume(with: result)
  }
}

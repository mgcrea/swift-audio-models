import Foundation

/// Downloads one file. The installer depends on this rather than on `URLSession`, so tests
/// serve files from memory and never touch the network.
public protocol FileFetcher: Sendable {
  /// Downloads `url` to a temporary file the caller then owns, reporting bytes received.
  func fetch(_ url: URL, progress: @escaping @Sendable (Int64) -> Void) async throws -> URL

  /// The same, refusing a body over `expectedBytes` with `DownloadTooLarge`: a pinned file's
  /// size is known, so a server sending more is not sending it. Nil takes any size, as
  /// `fetch(_:progress:)` does.
  ///
  /// `URLSessionFetcher` and `HardenedFetcher` stop as soon as the response announces more, or
  /// more has arrived, so an endless body never fills the disk. The default, for any other
  /// fetcher, downloads whole and then measures: it refuses the file, not the bytes written.
  func fetch(
    _ url: URL, expectedBytes: Int64?, progress: @escaping @Sendable (Int64) -> Void
  ) async throws -> URL
}

extension FileFetcher {
  public func fetch(
    _ url: URL, expectedBytes: Int64?, progress: @escaping @Sendable (Int64) -> Void
  ) async throws -> URL {
    let file = try await fetch(url, progress: progress)
    guard let expectedBytes else { return file }
    let size = (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize).map(Int64.init)
    guard let size, size <= expectedBytes else {
      try? FileManager.default.removeItem(at: file)
      throw DownloadTooLarge(url: url, limit: expectedBytes)
    }
    return file
  }
}

/// A download that announced or sent more than the bytes it was expected to hold, stopped
/// there. What was written is deleted.
public struct DownloadTooLarge: Error, Equatable, Sendable, LocalizedError {
  public let url: URL
  /// The most it was allowed, in bytes.
  public let limit: Int64

  public init(url: URL, limit: Int64) {
    self.url = url
    self.limit = limit
  }

  public var errorDescription: String? {
    "The download from \(url.host() ?? url.absoluteString) was larger than the "
      + "\(limit) bytes expected, so it stopped there."
  }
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
    try await fetch(url, expectedBytes: nil, progress: progress)
  }

  public func fetch(
    _ url: URL, expectedBytes: Int64?, progress: @escaping @Sendable (Int64) -> Void
  ) async throws -> URL {
    let delegate = DownloadDelegate(progress: progress, limit: expectedBytes)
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
/// Internal rather than private so a test can deliver a completion before `attach`.
///
/// With an allowlist (`HardenedFetcher`), it also checks every redirect and refuses every
/// authentication challenge but the server's certificate; without one it follows redirects
/// and handles challenges as `URLSession` does by default.
final class DownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
  private let progress: @Sendable (Int64) -> Void
  private let allowlist: HostAllowlist?
  /// The most bytes the body may hold, nil for any.
  private let limit: Int64?
  private let lock = NSLock()
  private var continuation: CheckedContinuation<URL, any Error>?
  /// A result that arrived before `attach`, held until the continuation shows up.
  private var pending: Result<URL, any Error>?
  private var finished = false

  init(
    progress: @escaping @Sendable (Int64) -> Void, allowlist: HostAllowlist? = nil,
    limit: Int64? = nil
  ) {
    self.progress = progress
    self.allowlist = allowlist
    self.limit = limit
  }

  /// Called before `task.resume()`, but a cancelled task can still complete first: if the
  /// fetch was cancelled on entry, `onCancel` runs `task.cancel()` before this, and the
  /// session may report that on its own queue at once. A result already in hand is delivered
  /// here instead of waiting for a callback that has come and gone.
  func attach(_ continuation: CheckedContinuation<URL, any Error>) {
    let ready: Result<URL, any Error>? = lock.withLock {
      if let pending {
        self.pending = nil
        return pending
      }
      self.continuation = continuation
      return nil
    }
    if let ready { continuation.resume(with: ready) }
  }

  func urlSession(
    _ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64,
    totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64
  ) {
    // The response's announced length (unknown is negative) or what has arrived: either over
    // the limit stops the download before another byte lands.
    if let limit, totalBytesWritten > limit || totalBytesExpectedToWrite > limit {
      refuse(downloadTask, limit: limit)
      return
    }
    progress(totalBytesWritten)
  }

  /// Ends the fetch with `DownloadTooLarge` and cancels the task, whose own cancellation then
  /// arrives second and is dropped. `URLSession` deletes the partial file.
  private func refuse(_ task: URLSessionTask, limit: Int64) {
    let url = task.originalRequest?.url ?? task.currentRequest?.url ?? URL(filePath: "/")
    finish(.failure(DownloadTooLarge(url: url, limit: limit)))
    task.cancel()
  }

  /// `request` is the redirect as `URLSession` resolved it, a relative `Location` already
  /// made absolute against `response`'s URL; resolved again here in case it is not, so a
  /// relative redirect is judged on the host that sent it. A refused redirect fails the fetch
  /// at once and is not asked; one allowed goes without any private header.
  func urlSession(
    _ session: URLSession, task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse,
    newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void
  ) {
    guard let allowlist else { return completionHandler(request) }
    let target = request.url.flatMap { URL(string: $0.absoluteString, relativeTo: response.url) }?
      .absoluteURL
    guard let target, allowlist.allows(target) else {
      let refused = target ?? request.url ?? response.url ?? URL(filePath: "/")
      finish(.failure(HardenedFetchError.redirectRefused(refused)))
      completionHandler(nil)
      task.cancel()
      return
    }
    var allowed = request
    allowed.url = target
    allowed.httpShouldHandleCookies = false
    for header in HardenedFetcher.privateHeaders {
      allowed.setValue(nil, forHTTPHeaderField: header)
    }
    completionHandler(allowed)
  }

  /// The server's certificate is checked as usual; any other challenge (a password, a client
  /// certificate) is refused when an allowlist is set, so nothing of the user's is offered.
  func urlSession(
    _ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge,
    completionHandler:
      @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?)
      -> Void
  ) {
    let isServerTrust =
      challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust
    if allowlist == nil || isServerTrust {
      completionHandler(.performDefaultHandling, nil)
    } else {
      completionHandler(.cancelAuthenticationChallenge, nil)
    }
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
    // Measured again on disk: a body whose progress went unreported is held to the limit too.
    if let limit,
      let size = (try? location.resourceValues(forKeys: [.fileSizeKey]).fileSize),
      Int64(size) > limit
    {
      try? FileManager.default.removeItem(at: location)
      refuse(downloadTask, limit: limit)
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
  /// `didFinishDownloadingTo` already resolved the result and `finish` ignores this one; the
  /// fallback error only lands if a task somehow completed cleanly without a file, so the
  /// fetch still ends.
  func urlSession(
    _ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?
  ) {
    finish(.failure(error ?? URLError(.zeroByteResource)))
  }

  /// Delivers the first result exactly once: to the attached continuation, or into `pending`
  /// for `attach` to pick up. Any later result (a completion after `didFinishDownloadingTo`
  /// already resolved) is dropped.
  private func finish(_ result: Result<URL, any Error>) {
    let continuation: CheckedContinuation<URL, any Error>? = lock.withLock {
      guard !finished else { return nil }
      finished = true
      guard let attached = self.continuation else {
        pending = result
        return nil
      }
      self.continuation = nil
      return attached
    }
    continuation?.resume(with: result)
  }
}

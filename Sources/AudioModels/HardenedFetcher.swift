import Foundation

/// The hosts a download may reach, its redirects included: HTTPS only, on the default port,
/// with no user or password in the URL.
public struct HostAllowlist: Hashable, Sendable {
  /// Hosts allowed as they are, lowercased.
  public let hosts: Set<String>
  /// Domains whose subdomains are allowed, lowercased and without a leading dot: `hf.co` lets
  /// `cdn-lfs.hf.co` through, and not `hf.co` itself unless `hosts` names it.
  public let subdomainsOf: Set<String>

  public init(hosts: Set<String>, subdomainsOf: Set<String> = []) {
    self.hosts = Set(hosts.map { $0.lowercased() })
    self.subdomainsOf = Set(subdomainsOf.map { $0.lowercased() })
  }

  /// Hugging Face, as a pinned download from it was measured to go on 2026-12-18:
  /// `https://huggingface.co/<repo>/resolve/<commit>/<path>` answers a file Git keeps itself
  /// with a 307 to a relative `/api/resolve-cache/models/...` on huggingface.co, and an LFS
  /// file with a 302 to a signed URL on `us.aws.cdn.hf.co` (`/xet-bridge-us/...`). The CDN's
  /// host is Hugging Face's choice per request (its `us` reads as a region), so every
  /// subdomain of `hf.co`, a domain Hugging Face owns, is allowed rather than that one host.
  /// `huggingface.co`'s own subdomains are not: nothing measured went there. A redirect
  /// anywhere else fails the install naming the host, which is the cue to measure again.
  public static let huggingFace = HostAllowlist(
    hosts: ["huggingface.co"], subdomainsOf: ["hf.co"])

  /// Whether a request may go to `url`.
  public func allows(_ url: URL) -> Bool {
    guard url.scheme?.lowercased() == "https", url.user == nil, url.password == nil,
      url.port == nil || url.port == 443,
      let host = url.host(percentEncoded: false)?.lowercased(), !host.isEmpty
    else { return false }
    return hosts.contains(host) || subdomainsOf.contains { host.hasSuffix("." + $0) }
  }
}

/// Why a hardened download stopped before it reached a file.
public enum HardenedFetchError: Error, Equatable, LocalizedError {
  /// The URL asked for is not on the allowlist, or not HTTPS.
  case hostNotAllowed(URL)
  /// The server redirected to a URL not on the allowlist, or not HTTPS. Nothing was asked of
  /// it.
  case redirectRefused(URL)

  public var errorDescription: String? {
    switch self {
    case .hostNotAllowed(let url):
      "The download from \(url.host() ?? url.absoluteString) was refused: it is not a host "
        + "this app downloads from."
    case .redirectRefused(let url):
      "The download was sent to \(url.host() ?? url.absoluteString), which is not a host this "
        + "app downloads from, so it stopped there."
    }
  }
}

/// A `FileFetcher` that reaches only the hosts it is given and carries nothing of the user's.
///
/// - The session is ephemeral: no cookies stored or sent, no URL cache, no credential storage,
///   and an authentication challenge other than the server's certificate is cancelled.
/// - Proxies are turned off explicitly, so none comes from the system's settings or from the
///   environment of whatever launched the app (`https_proxy`, which `URLSession` itself
///   ignores on Apple platforms but SDKs read and pass on).
/// - HTTPS only, the first URL and every redirect checked against the allowlist before it is
///   asked. A relative redirect is resolved against the URL that sent it, so it stays on that
///   host. A refused redirect ends the download with `HardenedFetchError.redirectRefused`.
/// - No `Authorization`, `Proxy-Authorization` or `Cookie` header is ever sent: none is
///   added, no environment variable is read (`HF_TOKEN` included), and one on a redirect is
///   removed.
///
/// Progress is reported as `URLSessionFetcher` reports it, through the same session-level
/// delegate.
public struct HardenedFetcher: FileFetcher {
  public let allowlist: HostAllowlist
  /// Test seam: a stub `URLProtocol` in place of the network.
  private let protocolClasses: [AnyClass]?

  public init(allowlist: HostAllowlist) {
    self.init(allowlist: allowlist, protocolClasses: nil)
  }

  init(allowlist: HostAllowlist, protocolClasses: [AnyClass]?) {
    self.allowlist = allowlist
    self.protocolClasses = protocolClasses
  }

  /// Fetches only from Hugging Face's hosts (`HostAllowlist.huggingFace`).
  public static let huggingFace = HardenedFetcher(allowlist: .huggingFace)

  /// The configuration every fetch builds afresh, so nothing one download learned (a cookie,
  /// a cached response) reaches the next.
  var configuration: URLSessionConfiguration {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.httpCookieStorage = nil
    configuration.httpCookieAcceptPolicy = .never
    configuration.httpShouldSetCookies = false
    configuration.urlCache = nil
    configuration.urlCredentialStorage = nil
    configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
    configuration.httpAdditionalHeaders = nil
    configuration.tlsMinimumSupportedProtocolVersion = .TLSv12
    // CFNetwork's keys, written out: the constants for HTTPS and SOCKS are macOS-only.
    configuration.connectionProxyDictionary = [
      "HTTPEnable": 0, "HTTPSEnable": 0, "SOCKSEnable": 0, "ProxyAutoConfigEnable": 0,
      "ProxyAutoDiscoveryEnable": 0,
    ]
    if let protocolClasses { configuration.protocolClasses = protocolClasses }
    return configuration
  }

  public func fetch(_ url: URL, progress: @escaping @Sendable (Int64) -> Void) async throws
    -> URL
  {
    guard allowlist.allows(url) else { throw HardenedFetchError.hostNotAllowed(url) }
    var request = URLRequest(url: url)
    request.httpShouldHandleCookies = false
    let delegate = DownloadDelegate(progress: progress, allowlist: allowlist)
    let session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
    defer { session.finishTasksAndInvalidate() }
    let task = session.downloadTask(with: request)
    return try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        delegate.attach(continuation)
        task.resume()
      }
    } onCancel: {
      task.cancel()
    }
  }

  /// The headers never sent, removed from a redirect's request if anything put them there.
  static let privateHeaders = ["Authorization", "Proxy-Authorization", "Cookie"]
}

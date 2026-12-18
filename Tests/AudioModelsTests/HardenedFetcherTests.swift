import Foundation
import Testing

@testable import AudioModels

/// `HardenedFetcher` against `HostStub`, which serves files and redirects from memory and
/// records every request it is asked, host and headers included. Each test works under a path
/// of its own, so tests running at once never read each other's requests.
@Suite("Hardened fetcher")
struct HardenedFetcherTests {
  let id = UUID().uuidString
  let fetcher = HardenedFetcher(allowlist: .huggingFace, protocolClasses: [HostStub.self])

  private func url(_ string: String) -> URL { URL(string: string)! }

  private func fetchData(_ url: URL) async throws -> Data {
    let file = try await fetcher.fetch(url) { _ in }
    defer { try? FileManager.default.removeItem(at: file) }
    return try Data(contentsOf: file)
  }

  @Test func theAllowlistTakesHuggingFaceAndItsCDNOverHTTPSOnly() {
    let allowed = [
      "https://huggingface.co/a/resolve/b/c", "https://HuggingFace.co/x",
      "https://us.aws.cdn.hf.co/xet-bridge-us/x", "https://cas-bridge.xethub.hf.co/x",
      "https://huggingface.co:443/x",
    ]
    let refused = [
      "http://huggingface.co/x", "http://us.aws.cdn.hf.co/x", "https://hf.co/x",
      "https://evilhf.co/x", "https://huggingface.co.evil.example/x",
      "https://cdn-lfs.huggingface.co/x", "https://user:pw@huggingface.co/x",
      "https://huggingface.co:8443/x", "ftp://huggingface.co/x", "file:///etc/hosts",
    ]
    for string in allowed { #expect(HostAllowlist.huggingFace.allows(url(string)), "\(string)") }
    for string in refused { #expect(!HostAllowlist.huggingFace.allows(url(string)), "\(string)") }
  }

  /// Hugging Face answers a file Git keeps itself with a 307 to a relative path on its own
  /// host: followed, and judged on that host.
  @Test func aRelativeRedirectOnHuggingFaceIsFollowed() async throws {
    let start = url("https://huggingface.co/\(id)/resolve/abc/config.json")
    HostStub.serve(start, .redirect(307, "/api/resolve-cache/\(id)/config.json"))
    HostStub.serve(
      url("https://huggingface.co/api/resolve-cache/\(id)/config.json"), .data(Data("{}".utf8)))
    #expect(try await fetchData(start) == Data("{}".utf8))
    #expect(
      HostStub.requests(containing: id).map(\.url.absoluteString) == [
        start.absoluteString, "https://huggingface.co/api/resolve-cache/\(id)/config.json",
      ])
  }

  /// An LFS file goes to the CDN, a subdomain of hf.co.
  @Test func aRedirectToTheCDNIsFollowed() async throws {
    let start = url("https://huggingface.co/\(id)/resolve/abc/weight.bin")
    let cdn = url("https://us.aws.cdn.hf.co/xet-bridge-us/\(id)?X-Amz-Signature=s")
    HostStub.serve(start, .redirect(302, cdn.absoluteString))
    HostStub.serve(cdn, .data(Data([1, 2, 3])))
    #expect(try await fetchData(start) == Data([1, 2, 3]))
    let hosts = HostStub.requests(containing: id).map { $0.url.host() }
    #expect(hosts == ["huggingface.co", "us.aws.cdn.hf.co"])
  }

  @Test func aRedirectToAnotherHostIsRefusedAndNeverAsked() async throws {
    let start = url("https://huggingface.co/\(id)/resolve/abc/weight.bin")
    let elsewhere = url("https://evil.example/\(id)/weight.bin")
    HostStub.serve(start, .redirect(302, elsewhere.absoluteString))
    HostStub.serve(elsewhere, .data(Data([9])))
    await #expect(throws: HardenedFetchError.redirectRefused(elsewhere)) {
      _ = try await fetchData(start)
    }
    #expect(HostStub.requests(containing: id).allSatisfy { $0.url.host() == "huggingface.co" })
  }

  @Test func aRedirectToPlainHTTPIsRefused() async throws {
    let start = url("https://huggingface.co/\(id)/resolve/abc/weight.bin")
    let plain = url("http://huggingface.co/\(id)/plain/weight.bin")
    HostStub.serve(start, .redirect(302, plain.absoluteString))
    HostStub.serve(plain, .data(Data([9])))
    await #expect(throws: HardenedFetchError.redirectRefused(plain)) {
      _ = try await fetchData(start)
    }
    #expect(HostStub.requests(containing: id).allSatisfy { $0.url.scheme == "https" })
  }

  @Test func aURLOffTheListIsNeverAsked() async throws {
    let elsewhere = url("https://evil.example/\(id)/weight.bin")
    HostStub.serve(elsewhere, .data(Data([9])))
    await #expect(throws: HardenedFetchError.hostNotAllowed(elsewhere)) {
      _ = try await fetchData(elsewhere)
    }
    #expect(HostStub.requests(containing: id).isEmpty)
  }

  /// FluidAudio sends `HF_TOKEN` from the environment as a bearer token; this sends nothing of
  /// the kind, nor the cookie the first response sets, on the redirect either.
  @Test func noTokenOrCookieIsSentEvenWithHFTokenSet() async throws {
    setenv("HF_TOKEN", "hf_secret_from_the_environment", 1)
    setenv("HUGGING_FACE_HUB_TOKEN", "hf_secret_from_the_environment", 1)
    defer {
      unsetenv("HF_TOKEN")
      unsetenv("HUGGING_FACE_HUB_TOKEN")
    }
    let start = url("https://huggingface.co/\(id)/resolve/abc/weight.bin")
    let cdn = url("https://us.aws.cdn.hf.co/xet-bridge-us/\(id)")
    HostStub.serve(
      start, .redirect(302, cdn.absoluteString, setCookie: "session=abc; Domain=hf.co; Path=/"))
    HostStub.serve(cdn, .data(Data([1])))
    _ = try await fetchData(start)
    let requests = HostStub.requests(containing: id)
    #expect(requests.count == 2)
    for request in requests {
      let names = Set(request.headers.keys.map { $0.lowercased() })
      #expect(names.isDisjoint(with: ["authorization", "proxy-authorization", "cookie"]))
      #expect(!request.headers.values.contains { $0.contains("hf_secret") })
    }
  }

  @Test func theSessionKeepsNothingAndTakesNoProxy() {
    let configuration = fetcher.configuration
    #expect(configuration.httpCookieStorage == nil)
    #expect(configuration.httpShouldSetCookies == false)
    #expect(configuration.urlCache == nil)
    #expect(configuration.urlCredentialStorage == nil)
    #expect(configuration.httpAdditionalHeaders == nil)
    let proxies = configuration.connectionProxyDictionary ?? [:]
    for key in ["HTTPEnable", "HTTPSEnable", "SOCKSEnable", "ProxyAutoConfigEnable"] {
      #expect(proxies[key] as? Int == 0, "\(key)")
    }
  }

  @Test func aMissingFileThrowsItsStatus() async {
    let start = url("https://huggingface.co/\(id)/resolve/abc/missing.bin")
    await #expect(throws: HTTPStatusError(status: 404)) { _ = try await fetchData(start) }
  }
}

@Suite("File hash cache")
struct FileHashCacheTests {
  let temp = TempDir()

  private final class Count: @unchecked Sendable {
    var value = 0
  }

  private func file(_ bytes: [UInt8]) throws -> URL {
    let url = temp.url.appending(path: "weight.bin")
    try Data(bytes).write(to: url)
    return url
  }

  @Test func anUnchangedFileIsHashedOnce() throws {
    let url = try file([1, 2, 3])
    var cache = FileHashCache()
    let count = Count()
    let hashing: (URL) throws -> String = {
      count.value += 1
      return try FileDigest.sha256(of: $0)
    }
    let first = try cache.sha256(of: url, hashing: hashing)
    let second = try cache.sha256(of: url, hashing: hashing)
    #expect(first == second)
    #expect(first == "039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81")
    #expect(count.value == 1)
  }

  /// Saved and read back, as an app keeps it across launches, it still answers from memory.
  @Test func aSavedCacheStillSkipsTheHash() throws {
    let url = try file([1, 2, 3])
    var cache = FileHashCache()
    _ = try cache.sha256(of: url)
    var restored = try JSONDecoder().decode(
      FileHashCache.self, from: JSONEncoder().encode(cache))
    let count = Count()
    _ = try restored.sha256(of: url) { _ in
      count.value += 1
      return "never"
    }
    #expect(count.value == 0)
    #expect(restored == cache)
  }

  /// A byte changed in place, same size: the date moves, so the file is hashed again.
  @Test func aChangedFileIsHashedAgain() throws {
    let url = try file([1, 2, 3])
    var cache = FileHashCache()
    let before = try cache.sha256(of: url)
    try Data([1, 2, 4]).write(to: url)
    try FileManager.default.setAttributes(
      [.modificationDate: Date().addingTimeInterval(5)], ofItemAtPath: url.path)
    #expect(try cache.sha256(of: url) != before)
  }

  @Test func aMissingFileThrows() {
    var cache = FileHashCache()
    #expect(throws: (any Error).self) {
      _ = try cache.sha256(of: temp.url.appending(path: "none.bin"))
    }
  }
}

/// Serves `HardenedFetcher` from memory: a file, or a redirect to an absolute or relative
/// `Location`, by the request's whole URL. URLSession leaves a custom protocol's redirects to
/// the protocol, so this resolves a relative `Location` against the request's URL, as an
/// HTTP client does, and the delegate then judges the result.
final class HostStub: URLProtocol, @unchecked Sendable {
  enum Route {
    case data(Data)
    case redirect(Int, String, setCookie: String? = nil)
  }

  struct Seen {
    let url: URL
    let headers: [String: String]
  }

  private nonisolated(unsafe) static var routes: [String: Route] = [:]
  private nonisolated(unsafe) static var seen: [Seen] = []
  private static let lock = NSLock()

  static func serve(_ url: URL, _ route: Route) {
    lock.withLock { routes[url.absoluteString] = route }
  }

  static func requests(containing text: String) -> [Seen] {
    lock.withLock { seen.filter { $0.url.absoluteString.contains(text) } }
  }

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

  override func startLoading() {
    guard let url = request.url else { return }
    let route = Self.lock.withLock {
      Self.seen.append(Seen(url: url, headers: request.allHTTPHeaderFields ?? [:]))
      return Self.routes[url.absoluteString]
    }
    switch route {
    case .data(let data)?:
      let response = HTTPURLResponse(
        url: url, statusCode: 200, httpVersion: "HTTP/1.1",
        headerFields: ["Content-Length": "\(data.count)"])!
      client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
      client?.urlProtocol(self, didLoad: data)
      client?.urlProtocolDidFinishLoading(self)
    case .redirect(let status, let location, let cookie)?:
      var headers = ["Location": location]
      if let cookie { headers["Set-Cookie"] = cookie }
      let response = HTTPURLResponse(
        url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
      let target = URL(string: location, relativeTo: url)!.absoluteURL
      client?.urlProtocol(
        self, wasRedirectedTo: URLRequest(url: target), redirectResponse: response)
      client?.urlProtocolDidFinishLoading(self)
    case nil:
      let response = HTTPURLResponse(
        url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: [:])!
      client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
      client?.urlProtocolDidFinishLoading(self)
    }
  }

  override func stopLoading() {}
}

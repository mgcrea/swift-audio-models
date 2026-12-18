import Foundation

/// SHA-256s already worked out, by file path, each kept only while the file has the size and
/// modification date it had when it was hashed. Checking a 480 MB model someone else put on
/// disk takes seconds; an app saves this (it is `Codable`) and checks the same files again on
/// the next launch by reading their attributes alone.
///
/// A file rewritten in place with the same size, its date set back, would pass as the one
/// hashed: this guards against downloads that were interrupted, files from another release and
/// edits made by mistake, not against someone covering their tracks on the user's own disk.
public struct FileHashCache: Codable, Hashable, Sendable {
  struct Record: Codable, Hashable, Sendable {
    var bytes: Int64
    /// Seconds since the reference date, compared exactly: a `Double` survives JSON and
    /// property lists unchanged.
    var modified: Double
    var sha256: String
  }

  var records: [String: Record] = [:]

  public init() {}

  /// How many files are remembered.
  public var count: Int { records.count }

  /// The file's SHA-256, from memory when its size and modification date are unchanged since
  /// it was hashed, otherwise hashed now and remembered. Throws when the file cannot be read.
  public mutating func sha256(of url: URL) throws -> String {
    try sha256(of: url, hashing: FileDigest.sha256(of:))
  }

  /// The same, with the hashing given: a test counts how often it runs.
  mutating func sha256(of url: URL, hashing: (URL) throws -> String) throws -> String {
    let key = url.standardizedFileURL.path(percentEncoded: false)
    // A URL keeps the attributes it read once; a file changed since must be read again.
    var fresh = url
    fresh.removeAllCachedResourceValues()
    let values = try fresh.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
    guard let size = values.fileSize, let date = values.contentModificationDate else {
      throw CocoaError(.fileReadUnknown, userInfo: [NSFilePathErrorKey: key])
    }
    let bytes = Int64(size)
    let modified = date.timeIntervalSinceReferenceDate
    if let record = records[key], record.bytes == bytes, record.modified == modified {
      return record.sha256
    }
    let digest = try hashing(url)
    records[key] = Record(bytes: bytes, modified: modified, sha256: digest)
    return digest
  }
}

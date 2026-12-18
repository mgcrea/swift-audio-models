import Foundation

/// SHA-256s already worked out, by file path, each kept only while the file is the same one
/// on disk, as its attributes tell: the same size, modification date, inode and status-change
/// date it had when it was hashed. Checking a 480 MB model someone else put on disk takes
/// seconds; an app saves this (it is `Codable`) and checks the same files again on the next
/// launch by reading their attributes alone.
///
/// The inode catches a file replaced by another (a copy or download moved over it, its date
/// set back to match); the status-change date, which nothing short of the clock or a raw disk
/// edit sets back, catches a file rewritten in place, even with its modification date restored.
/// It does not catch the clock turned back around an edit, a file whose bytes were changed on
/// another machine with the volume's metadata copied along, or a volume that reports neither
/// (then size and date alone decide, as before). It guards against downloads that were
/// interrupted, files from another release and edits made by mistake, not against someone
/// covering their tracks on the user's own disk with write access to it.
///
/// A cache saved before the inode and status-change date were kept decodes with neither, and
/// such a record never answers: each file is hashed once more and remembered in full.
public struct FileHashCache: Codable, Hashable, Sendable {
  struct Record: Codable, Hashable, Sendable {
    var bytes: Int64
    /// Seconds since the reference date, compared exactly: a `Double` survives JSON and
    /// property lists unchanged.
    var modified: Double
    var sha256: String
    /// The file's inode (`st_ino`); nil in a record saved before it was kept, or on a volume
    /// that has none.
    var inode: UInt64?
    /// The file's status-change date (`st_ctime`), seconds since the reference date like
    /// `modified`; nil as `inode` is.
    var changed: Double?
  }

  var records: [String: Record] = [:]

  public init() {}

  /// How many files are remembered.
  public var count: Int { records.count }

  /// The file's SHA-256, from memory when its size, modification date, inode and
  /// status-change date are unchanged since it was hashed, otherwise hashed now and
  /// remembered. Throws when the file cannot be read.
  public mutating func sha256(of url: URL) throws -> String {
    try sha256(of: url, hashing: FileDigest.sha256(of:))
  }

  /// The same, with the hashing given: a test counts how often it runs.
  mutating func sha256(of url: URL, hashing: (URL) throws -> String) throws -> String {
    let key = url.standardizedFileURL.path(percentEncoded: false)
    let identity = try Self.identity(of: url, key: key)
    if let record = records[key], record.matches(identity) { return record.sha256 }
    let digest = try hashing(url)
    records[key] = Record(
      bytes: identity.bytes, modified: identity.modified, sha256: digest, inode: identity.inode,
      changed: identity.changed)
    return digest
  }

  /// What a record is compared on, read fresh from the file.
  struct Identity: Equatable {
    var bytes: Int64
    var modified: Double
    var inode: UInt64?
    var changed: Double?
  }

  static func identity(of url: URL, key: String) throws -> Identity {
    // A URL keeps the attributes it read once; a file changed since must be read again.
    var fresh = url
    fresh.removeAllCachedResourceValues()
    let values = try fresh.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
    guard let size = values.fileSize, let date = values.contentModificationDate else {
      throw CocoaError(.fileReadUnknown, userInfo: [NSFilePathErrorKey: key])
    }
    var identity = Identity(
      bytes: Int64(size), modified: date.timeIntervalSinceReferenceDate, inode: nil, changed: nil)
    // `stat` rather than resource keys: `.fileResourceIdentifierKey` is an opaque object with
    // no stable encoding, and Foundation has no key for the status-change date.
    var status = stat()
    if stat(key, &status) == 0 {
      identity.inode = UInt64(status.st_ino)
      identity.changed =
        Double(status.st_ctimespec.tv_sec) - Date.timeIntervalBetween1970AndReferenceDate
        + Double(status.st_ctimespec.tv_nsec) / 1_000_000_000
    }
    return identity
  }
}

extension FileHashCache.Record {
  /// Whether the file is the one hashed. A record saved before the inode and status-change
  /// date were kept has neither, and the file has both, so it is hashed again rather than
  /// trusted on size and date alone.
  func matches(_ identity: FileHashCache.Identity) -> Bool {
    bytes == identity.bytes && modified == identity.modified && inode == identity.inode
      && changed == identity.changed
  }
}

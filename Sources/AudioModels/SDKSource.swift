import Foundation

/// A model whose SDK downloads its own files, in its own layout, from repositories pinned to
/// commits. The SDK does the fetching; the installer still checks the weights the registry
/// pins, and installs, claims and sweeps the folder like any other model.
public struct SDKSource: Hashable, Sendable {
  /// A repository the SDK reads from, at a full 40-hex commit.
  public struct Pin: Hashable, Sendable {
    public let repo: String
    public let revision: String

    public init(repo: String, revision: String) {
      self.repo = repo
      self.revision = revision
    }
  }

  /// The key of the `SDKFetcher` the app registers for it, e.g. `fluidaudio`.
  public let sdk: String
  /// Every repository the download reads. The first names the installed folder,
  /// `<revision>.<folderExtension>`, so a new pin of it installs beside the old one.
  public let pins: [Pin]
  /// The files checked by size and SHA-256 once the SDK is done, at paths relative to the
  /// installed folder. The SDK's smaller files (configs, vocabularies) are its own to check.
  public let weights: [ModelFile]
  /// What the download costs, for the size shown before it starts and the free-space check.
  public let bytes: Int64
  /// The extension of the installed folder, which also tells an older revision when one is
  /// on disk.
  public let folderExtension: String

  /// `pins` must not be empty: the first one names the installed folder.
  public init(
    sdk: String, pins: [Pin], weights: [ModelFile], bytes: Int64, folderExtension: String
  ) {
    precondition(!pins.isEmpty, "An SDK source needs a pinned repository to name its folder.")
    self.sdk = sdk
    self.pins = pins
    self.weights = weights
    self.bytes = bytes
    self.folderExtension = folderExtension
  }

  /// The installed folder's name, `<first pin's revision>.<folderExtension>`.
  var folderName: String { "\(pins[0].revision).\(folderExtension)" }
}

/// Downloads an `SDKSource` with its SDK's own downloader. An app registers one per SDK it
/// links, so `AudioModels` never imports an SDK.
public protocol SDKFetcher: Sendable {
  /// Writes the SDK's layout into `folder`, which exists and is empty, from the pinned
  /// commits only, reporting bytes received out of the total. Cancellation should stop it.
  /// The installer shows these reports as they come and adds none of its own, so the total is
  /// `source.bytes` throughout and a fetch that succeeds ends on `(bytes, bytes)`.
  func fetch(
    _ source: SDKSource, into folder: URL,
    progress: @escaping @Sendable (_ received: Int64, _ total: Int64) -> Void
  ) async throws

  /// Whether `folder` holds everything the SDK needs to load the model, beyond the pinned
  /// weights the installer has already checked.
  func isComplete(_ source: SDKSource, at folder: URL) -> Bool
}

import Foundation

/// One file of a downloadable model, as the registry pins it.
public struct ModelFile: Hashable, Sendable {
  /// Inside the repository at the pinned revision, e.g. `Foo.mlpackage/Manifest.json`.
  public let path: String
  public let bytes: Int64
  /// 64 lowercase hex characters.
  public let sha256: String

  public init(path: String, bytes: Int64, sha256: String) {
    self.path = path
    self.bytes = bytes
    self.sha256 = sha256
  }
}

public struct License: Hashable, Sendable {
  public let name: String
  public let url: URL

  public init(name: String, url: URL) {
    self.name = name
    self.url = url
  }

  public static let mit = License(
    name: "MIT", url: URL(string: "https://opensource.org/license/mit")!)
  public static let apache2 = License(
    name: "Apache 2.0", url: URL(string: "https://www.apache.org/licenses/LICENSE-2.0")!)
  public static let ccBy4 = License(
    name: "CC BY 4.0", url: URL(string: "https://creativecommons.org/licenses/by/4.0/")!)
}

/// What a downloaded model is, which decides how it is installed and which separator runs it.
public enum ModelFormat: Hashable, Sendable {
  /// A Core ML `.mlpackage`, compiled to `<revision>.mlmodelc` on install.
  case coreML
  /// Weights for an MLX network written in Swift, installed as downloaded in `<revision>.mlx`.
  case mlx

  /// The extension of the installed folder, `<revision>.<extension>`.
  public var installedExtension: String {
    switch self {
    case .coreML: "mlmodelc"
    case .mlx: "mlx"
    }
  }
}

/// A model folder on Hugging Face, pinned to a commit, downloaded file by file and rebuilt
/// under `packagePath`.
public struct HuggingFaceSource: Hashable, Sendable {
  public let repo: String
  /// A full 40-hex commit, never a branch: a branch can move under a shipped app.
  public let revision: String
  /// The folder inside the repository that becomes the installed model (a `.mlpackage` for
  /// Core ML, the weights' folder for MLX); every file path starts with it.
  public let packagePath: String
  public let files: [ModelFile]
  public let format: ModelFormat

  /// `format` is required: defaulting it would install an MLX model where no separator looks.
  public init(
    repo: String, revision: String, packagePath: String, files: [ModelFile], format: ModelFormat
  ) {
    self.repo = repo
    self.revision = revision
    self.packagePath = packagePath
    self.files = files
    self.format = format
  }

  public func url(for file: ModelFile) -> URL {
    URL(string: "https://huggingface.co/\(repo)/resolve/\(revision)/\(file.path)")!
  }
}

public struct ModelEntry: Identifiable, Hashable, Sendable {
  public enum Source: Hashable, Sendable {
    /// Ships inside the app as `<resource>.mlmodelc`: nothing to download.
    case bundled(resource: String)
    /// Ships inside the package that runs it, at this URL: nothing to download, and nothing
    /// for an app to remove.
    case packaged(URL)
    case huggingFace(HuggingFaceSource)
    /// Downloaded by an SDK in its own layout, at pinned commits.
    case sdk(SDKSource)
    /// Listed so the roadmap is visible; nothing to install yet.
    case planned
  }

  /// Stable: it names the folder on disk and the defaults keys.
  public let id: String
  public let step: ModelStep
  public let displayName: String
  public let summary: String
  /// Who made the model (the lab or company, not who converted it), shown beside its licence.
  public let author: String?
  public let source: Source
  public let license: License
  /// Text a licence obliges the app to show, for the About pane.
  public let attribution: String?
  /// What the model produces, in output order: stem names for a separator.
  public let outputs: [String]

  public init(
    id: String, step: ModelStep, displayName: String, summary: String,
    author: String? = nil, source: Source, license: License, attribution: String? = nil,
    outputs: [String] = []
  ) {
    self.id = id
    self.step = step
    self.displayName = displayName
    self.summary = summary
    self.author = author
    self.source = source
    self.license = license
    self.attribution = attribution
    self.outputs = outputs
  }

  public var huggingFace: HuggingFaceSource? {
    if case .huggingFace(let source) = source { source } else { nil }
  }

  public var sdk: SDKSource? {
    if case .sdk(let source) = source { source } else { nil }
  }

  /// Whether the model is downloaded into the models folder, from Hugging Face or by an SDK:
  /// what the store tracks, installs, claims and removes.
  public var isDownloaded: Bool { huggingFace != nil || sdk != nil }

  /// The extension of the installed folder, nil for a model that is not downloaded.
  public var installedExtension: String? {
    huggingFace?.format.installedExtension ?? sdk?.folderExtension
  }

  public var isPlanned: Bool { source == .planned }

  /// What a download costs, for the size shown before it starts and the progress bar.
  public var totalBytes: Int64 {
    (huggingFace?.files.reduce(0) { $0 + $1.bytes } ?? 0) + (sdk?.bytes ?? 0)
  }
}

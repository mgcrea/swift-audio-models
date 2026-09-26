import Foundation
import Testing

@testable import PupitreModels

/// The registry is data a person types in by hand from a Hugging Face listing, so these tests
/// are its spell-checker: a typo in a hash or a path fails here, not on a user's Mac.
@Suite("Model registry")
struct ModelRegistryTests {
  private let hex = Set("0123456789abcdef")

  @Test func idsAreUnique() {
    let ids = ModelRegistry.all.map(\.id)
    #expect(Set(ids).count == ids.count)
  }

  @Test func everyDownloadIsPinnedAndChecked() {
    for entry in ModelRegistry.all {
      guard let source = entry.huggingFace else { continue }
      #expect(source.revision.count == 40, "\(entry.id): revision must be a full commit")
      #expect(source.revision.allSatisfy(hex.contains), "\(entry.id): revision is not hex")
      #expect(!source.files.isEmpty, "\(entry.id): no files")
      for file in source.files {
        #expect(file.path.hasPrefix(source.packagePath + "/"), "\(entry.id): \(file.path)")
        #expect(file.bytes > 0, "\(entry.id): \(file.path) has no size")
        #expect(
          file.sha256.count == 64 && file.sha256.allSatisfy(hex.contains),
          "\(entry.id): \(file.path) hash")
      }
      #expect(!entry.license.name.isEmpty)
    }
  }

  /// `url(for:)` force-unwraps `URL(string:)`: every pinned path must make a valid URL.
  @Test func everyFileHasADownloadURL() {
    for entry in ModelRegistry.all {
      guard let source = entry.huggingFace else { continue }
      for file in source.files {
        let url = source.url(for: file)
        #expect(url.host() == "huggingface.co", "\(entry.id): \(file.path)")
        #expect(url.path().hasSuffix(file.path), "\(entry.id): \(file.path)")
      }
    }
  }

  @Test func defaultsBelongToTheirStepAndAreInstallable() throws {
    for step in PipelineStep.allCases {
      guard let id = ModelRegistry.defaultID(for: step) else { continue }
      let entry = try #require(ModelRegistry.entry(id: id))
      #expect(entry.step == step)
      #expect(!entry.isPlanned)
    }
  }

  @Test func separationEntriesNameTheirStems() {
    for entry in ModelRegistry.entries(for: .separate) {
      #expect(!entry.outputs.isEmpty, "\(entry.id) must list its stems in output order")
    }
  }

  @Test func demucsFourStemMatchesTheVerifiedDownload() throws {
    let entry = try #require(ModelRegistry.entry(id: "demucs-4s-fp32"))
    #expect(entry.totalBytes == 421_188_693)
    #expect(entry.outputs == ["vocals", "drums", "bass", "other"])
    let source = try #require(entry.huggingFace)
    #expect(source.repo == "dexxdean/htdemucs-coreml")
    #expect(
      source.url(for: source.files[0]).absoluteString
        == "https://huggingface.co/dexxdean/htdemucs-coreml/resolve/"
        + "8b4d48132d579d5aa53fb0569de605c64318a2af/HTDemucs_CoreML.mlpackage/Manifest.json")
  }

  /// Our own conversion, so the piano gets its own stem; checked against PyTorch on a real
  /// song before it was pinned (docs/models/htdemucs-6s-fp32/README.md).
  @Test func demucsSixStemIsTheSeparationDefault() throws {
    #expect(ModelRegistry.defaultID(for: .separate) == "demucs-6s-fp32")
    let entry = try #require(ModelRegistry.entry(id: "demucs-6s-fp32"))
    #expect(entry.totalBytes == 355_488_222)
    #expect(entry.outputs == ["vocals", "drums", "bass", "other", "guitar", "piano"])
    let source = try #require(entry.huggingFace)
    #expect(source.repo == "mgcrea/pupitre-models")
    #expect(
      source.url(for: source.files[0]).absoluteString
        == "https://huggingface.co/mgcrea/pupitre-models/resolve/"
        + "2e4838907a7a9eb0f06024568a1bcd7b11eebcff/htdemucs-6s-fp32/"
        + "HTDemucs6s_CoreML.mlpackage/Manifest.json")
  }

  @Test func everyStepIsListed() {
    for step in PipelineStep.allCases {
      #expect(!ModelRegistry.entries(for: step).isEmpty, "\(step) has no entries")
    }
  }
}

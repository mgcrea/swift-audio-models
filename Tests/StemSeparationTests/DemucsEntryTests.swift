import AudioModels
import Foundation
import Testing

@testable import StemSeparation

/// The entry is data a person types in by hand from a Hugging Face listing, so these tests
/// are its spell-checker: a typo in a hash or a path fails here, not on a user's Mac.
@Suite("Demucs entry")
struct DemucsEntryTests {
  private let hex = Set("0123456789abcdef")
  private let entry = ModelEntry.demucs6Stem

  @Test func isPinnedAndChecked() throws {
    let source = try #require(entry.huggingFace)
    #expect(source.revision.count == 40, "revision must be a full commit")
    #expect(source.revision.allSatisfy(hex.contains), "revision is not hex")
    #expect(!source.files.isEmpty)
    for file in source.files {
      #expect(file.path.hasPrefix(source.packagePath + "/"), "\(file.path)")
      #expect(file.bytes > 0, "\(file.path) has no size")
      #expect(file.sha256.count == 64 && file.sha256.allSatisfy(hex.contains), "\(file.path)")
    }
  }

  /// `url(for:)` force-unwraps `URL(string:)`: every pinned path must make a valid URL.
  @Test func everyFileHasADownloadURL() throws {
    let source = try #require(entry.huggingFace)
    for file in source.files {
      let url = source.url(for: file)
      #expect(url.host() == "huggingface.co", "\(file.path)")
      #expect(url.path(percentEncoded: false).hasSuffix(file.path), "\(file.path)")
    }
  }

  /// Our own export for the MLX network, so the piano gets its own stem; checked against
  /// PyTorch on a real song before it was pinned (Models/htdemucs-6s-mlx/README.md).
  @Test func isOurSixStemMLXExport() throws {
    #expect(entry.id == "demucs-6s-mlx")
    #expect(entry.step == .separate)
    #expect(entry.totalBytes == 109_714_420)
    #expect(entry.outputs == ["drums", "bass", "other", "vocals", "guitar", "piano"])
    let source = try #require(entry.huggingFace)
    #expect(source.format == .mlx)
    #expect(source.repo == "mgcrea/pupitre-models")
    #expect(
      source.url(for: source.files[0]).absoluteString
        == "https://huggingface.co/mgcrea/pupitre-models/resolve/"
        + "ebd983f5636006a71e0fb4e2489f7114ed251870/htdemucs-6s-mlx/htdemucs_6s.safetensors")
  }

  /// A Models pane names who made each model beside its licence, and an About pane shows the
  /// credit the licence asks for.
  @Test func namesItsAuthorLicenceAndCredit() {
    #expect(entry.author == "Meta")
    #expect(entry.license == .mit)
    #expect(entry.attribution?.contains("Meta Platforms") == true)
  }

  @Test func separationErrorsNameNoApp() {
    for error in [SeparationError.unexpectedModel("x"), .imprecise(0.01)] {
      let text = error.errorDescription ?? ""
      #expect(!text.contains("Pupitre"), "\(error)")
      #expect(!text.contains("—"), "\(error)")
    }
  }
}

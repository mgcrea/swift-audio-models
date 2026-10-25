import AudioModels
import Foundation

/// Whisper large-v3-turbo as WhisperKit runs it: Argmax's Core ML conversion and OpenAI's
/// tokenizer, each repository pinned to the commit its files were read at from the Hugging
/// Face API (2026-10-25), never `main`. `bytes` sums what the fetcher downloads: the variant's
/// folder and the tokenizer's three files, not the repositories, which carry every variant.
///
/// To read them again for a bump: `GET https://huggingface.co/api/models/<repo>/revision/main`
/// for the commit, then `.../tree/<commit>/<folder>?recursive=1&expand=1` for each file's
/// `size` and `lfs.oid`.
extension ModelEntry {
  /// OpenAI's turbo model. "large-v3-turbo" is the name it is known by; the artifact is
  /// `large-v3-v20240930`, the 30 September 2024 release with the decoder cut to four layers.
  /// The `_626MB` folder is a compressed build of that model, not another one.
  public static let whisperLargeV3Turbo = ModelEntry(
    id: "whisper-large-v3-turbo",
    step: .transcribe,
    displayName: "Whisper large-v3-turbo",
    summary: "OpenAI Whisper, compressed for the Neural Engine: 100 languages, detected "
      + "automatically.",
    author: "OpenAI",
    source: .sdk(
      SDKSource(
        sdk: WhisperKitFetcher.sdk,
        pins: [WhisperModel.modelPin, WhisperModel.tokenizerPin],
        weights: [
          ModelFile(
            path: "\(WhisperModel.variantPath)/AudioEncoder.mlmodelc/weights/weight.bin",
            bytes: 421_968_768,
            sha256: "e4740fa28ed65907af754af893dfce98473fafb84dd8d718ad346985fe7678c1"),
          ModelFile(
            path: "\(WhisperModel.variantPath)/TextDecoder.mlmodelc/weights/weight.bin",
            bytes: 203_199_860,
            sha256: "d69700903d518ada33170ab77faaaf464496fb9ff65752c6d5a6109aa2fb02db"),
        ],
        bytes: 629_482_970, folderExtension: "whisperkit")),
    license: License(
      name: "MIT", url: URL(string: "https://github.com/openai/whisper/blob/main/LICENSE")!),
    attribution: "Whisper large-v3-turbo by OpenAI, Core ML conversion by Argmax")
}

/// Where the entry meets WhisperKit's strings: the variant folder it matches, the two
/// repositories, and the layout the Hub writes them in. WhisperKit has no enum to land in,
/// only names matched against a repository, so a wrong one here fails a test rather than a
/// user's download.
enum WhisperModel {
  /// The full folder name from the repository's listing. A shortened one is not a harmless
  /// abbreviation: `openai_whisper-large-v3-v20240930` is the uncompressed build, 1.6 GB, in
  /// another folder of the same repository.
  static let variant = "openai_whisper-large-v3-v20240930_626MB"

  static let modelPin = SDKSource.Pin(
    repo: "argmaxinc/whisperkit-coreml",
    revision: "0f63a7800b00dd0226abd051b906c246e1907482")

  /// The repository WhisperKit takes a large-v3 tokenizer from, whatever variant it runs:
  /// it asks for `openai/whisper-large-v3` by name once the model's shape says large-v3.
  static let tokenizerPin = SDKSource.Pin(
    repo: "openai/whisper-large-v3",
    revision: "06f233fe06e710322aca913c1bc4249a0d71fce1")

  /// What the tokenizer loader reads. Its local load fails without either of the first two,
  /// and then it downloads the tokenizer from `main`.
  static let tokenizerFiles = ["tokenizer.json", "tokenizer_config.json", "config.json"]

  /// The compiled models WhisperKit loads from the variant folder.
  static let compiledModels = [
    "AudioEncoder.mlmodelc", "TextDecoder.mlmodelc", "MelSpectrogram.mlmodelc",
  ]

  /// The variant folder, relative to the installed folder: the Hub's
  /// `models/<owner>/<repo>`, then the variant. `WhisperKitTests` checks it against the
  /// Hub's own `localRepoLocation`.
  static let variantPath = "models/\(modelPin.repo)/\(variant)"

  /// The tokenizer's folder, relative to the installed folder, in the same layout.
  static let tokenizerPath = "models/\(tokenizerPin.repo)"

  /// Whether `source` is the entry's. Sources are compared whole, so a pin moved without its
  /// weights is not taken for this model.
  static func isWhisper(_ source: SDKSource) -> Bool {
    source == ModelEntry.whisperLargeV3Turbo.sdk
  }
}

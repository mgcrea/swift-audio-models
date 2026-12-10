import AudioModels
import Foundation

/// The models this product runs. Sizes and hashes are the Hugging Face API's at the pinned
/// commit (`tree/<commit>?expand=1`: `lfs.oid` for the weights, the fetched file's SHA-256
/// for the rest), never a web page's. Which of them an app offers is the app's registry.
extension ModelEntry {
  static let cohereTranscribe2Attribution = """
    This product uses Cohere Transcribe 2.0 Nano by Cohere Labs, licensed under the Apache \
    License 2.0. Source: https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano. MLX \
    conversion by Neywa Labs (nativ-community).
    """

  /// Cohere Transcribe 2.0 Nano (450M), 8-bit, as nativ-community converted it for MLX: the
  /// encoder-decoder and the two heads that time its words (kept in float32). Third-party and
  /// already in a usable form, so pinned where it is, not re-hosted. The four files the
  /// loader reads, at the repository's root. The id names the folder on disk and apps'
  /// defaults keys: it never changes.
  public static let cohereTranscribe2Nano = ModelEntry(
    id: "cohere-transcribe-2-nano-8bit",
    step: .transcribe,
    displayName: "Cohere Transcribe 2 Nano",
    summary: "14 languages, Arabic, Chinese, Japanese and Korean among them, with word timings.",
    author: "Cohere Labs",
    source: .huggingFace(
      HuggingFaceSource(
        repo: "nativ-community/cohere-transcribe-2.0-nano-8bit",
        revision: "799ef690ef530fe42b00cbe07d6eb3a401498cc8",
        packagePath: "",
        files: [
          ModelFile(
            path: "config.json", bytes: 2422,
            sha256: "1d19bb6e8606415cc7471971fc8dd9fb06793167c2205a926584f1e98a73bc59"),
          ModelFile(
            path: "model.safetensors", bytes: 564_756_155,
            sha256: "1fc1671edf42ba9214326b5509d7dffe309c0c64c4bbb91e697e612e0bd91ae8"),
          ModelFile(
            path: "processor_config.json", bytes: 1187,
            sha256: "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"),
          ModelFile(
            path: "tokenizer.json", bytes: 1_816_684,
            sha256: "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
        ],
        format: .mlx)),
    license: .apache2,
    attribution: cohereTranscribe2Attribution)
}

import AudioModels
import Foundation

/// The speech models this package runs. Sizes and hashes are the Hugging Face API's at the
/// pinned commit (`?blobs=true`: `lfs.sha256` for the two weight files, the fetched file's
/// SHA-256 for the rest), never a web page's. Which of them an app offers is the app's
/// registry.
extension ModelEntry {
  static let qwen3TTSAttribution = """
    This product uses Qwen3-TTS by Alibaba Cloud (the Qwen team), licensed under the Apache \
    License 2.0. Source: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base.
    """

  /// Qwen3-TTS 12 Hz 0.6B Base, 8-bit, as mlx-community converted it for MLX. Third-party and
  /// already in a usable form, so pinned where it is, not re-hosted. Every file the loader
  /// reads, at the repository's root: `packagePath` is empty. The id names the folder on disk
  /// and apps' defaults keys: it never changes.
  public static let qwen3TTS06BBase8bit = ModelEntry(
    id: "qwen3-tts-0.6b-base-8bit",
    step: .speak,
    displayName: "Qwen3-TTS 0.6B",
    summary: "Speaks text in the voice of a short recording.",
    author: "Alibaba (Qwen team)",
    source: .huggingFace(
      HuggingFaceSource(
        repo: "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit",
        revision: "50f45ef0047cde7e84c2ef04326acb8ada2436a7",
        packagePath: "",
        files: [
          ModelFile(
            path: "config.json", bytes: 5522,
            sha256: "b404fb6f99dac6f7a81f3a03af5675b131ecf9936ac75a7c9d75e54044600044"),
          ModelFile(
            path: "generation_config.json", bytes: 245,
            sha256: "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa"),
          ModelFile(
            path: "merges.txt", bytes: 1_671_839,
            sha256: "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
          ModelFile(
            path: "model.safetensors", bytes: 1_304_461_214,
            sha256: "9488e7005cc0cf44f8804eb543668d0763bb1c649ce6f1eddc663519524b3182"),
          ModelFile(
            path: "tokenizer_config.json", bytes: 7344,
            sha256: "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670"),
          ModelFile(
            path: "vocab.json", bytes: 2_776_833,
            sha256: "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
          ModelFile(
            path: "speech_tokenizer/config.json", bytes: 2336,
            sha256: "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167"),
          ModelFile(
            path: "speech_tokenizer/model.safetensors", bytes: 682_293_092,
            sha256: "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"),
        ],
        format: .mlx)),
    license: .apache2,
    attribution: qwen3TTSAttribution)
}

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

  /// Qwen3-TTS 12 Hz 1.7B Base in bfloat16, as mlx-community converted it for MLX: the same
  /// network as the 0.6B, wider (a 2048-wide talker and x-vector, the code predictor reached
  /// through `small_to_mtp_projection`) and unquantized: about 2.3 times the download and the
  /// memory, and slower. Its text tokenizer, generation config and
  /// speech tokenizer are byte for byte the 0.6B's. Every file the loader reads, at the
  /// repository's root. The id names the folder on disk and apps' defaults keys: it never
  /// changes.
  public static let qwen3TTS17BBaseBF16 = ModelEntry(
    id: "qwen3-tts-1.7b-base-bf16",
    step: .speak,
    displayName: "Qwen3-TTS 1.7B",
    summary: "Speaks text in the voice of a short recording. Larger and slower than the 0.6B.",
    author: "Alibaba (Qwen team)",
    source: .huggingFace(
      HuggingFaceSource(
        repo: "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
        revision: "a6eb4f68e4b056f1215157bb696209bc82a6db48",
        packagePath: "",
        files: [
          ModelFile(
            path: "config.json", bytes: 5317,
            sha256: "39ffdadc03c1a7c7f8116ee8830d6a577ac87039edcbd88759b4fcc4db272070"),
          ModelFile(
            path: "generation_config.json", bytes: 245,
            sha256: "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa"),
          ModelFile(
            path: "merges.txt", bytes: 1_671_839,
            sha256: "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
          ModelFile(
            path: "model.safetensors", bytes: 3_857_414_009,
            sha256: "81fb76175ff74e69be25fef2cc3e54f016df3034f1514c8e1c89da06a3510cff"),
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
    attribution: qwen3TTS17BAttribution)

  static let qwen3TTS17BAttribution = """
    This product uses Qwen3-TTS by Alibaba Cloud (the Qwen team), licensed under the Apache \
    License 2.0. Source: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base.
    """

  /// Qwen3-TTS 12 Hz 0.6B CustomVoice, 8-bit, as mlx-community converted it for MLX: the
  /// 0.6B network with nine voices of its own, named in its config (`spk_id`), and no speaker
  /// encoder, so it speaks in those voices and clones none. None of the nine is French: Ryan
  /// and Aiden are English voices, Serena, Vivian, Uncle Fu, Eric and Dylan Chinese (the last
  /// two in Sichuan and Beijing dialects), Ono Anna Japanese, Sohee Korean; every one speaks
  /// all ten languages, with its own accent. Its text tokenizer, generation config and speech
  /// tokenizer are byte for byte the Base's. Every file the loader reads, at the repository's
  /// root. The id names the folder on disk and apps' defaults keys: it never changes.
  public static let qwen3TTS06BCustomVoice8bit = ModelEntry(
    id: "qwen3-tts-0.6b-customvoice-8bit",
    step: .speak,
    displayName: "Qwen3-TTS 0.6B CustomVoice",
    summary: "Speaks text in one of nine built-in voices.",
    author: "Alibaba (Qwen team)",
    source: .huggingFace(
      HuggingFaceSource(
        repo: "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        revision: "049ef77fe8816b536193c0c25f9a214d17921282",
        packagePath: "",
        files: [
          ModelFile(
            path: "config.json", bytes: 6058,
            sha256: "2eea3665564268139c3beb8d497fd3c2e4524e9eed5452836cdf1de96ed3cdbd"),
          ModelFile(
            path: "generation_config.json", bytes: 245,
            sha256: "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa"),
          ModelFile(
            path: "merges.txt", bytes: 1_671_839,
            sha256: "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
          ModelFile(
            path: "model.safetensors", bytes: 1_286_743_170,
            sha256: "3bcb2c4a127e6243e81a30b7126c7865f686d3559de4f938e5d3b150c6a9560d"),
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
    attribution: qwen3TTSCustomVoiceAttribution)

  static let qwen3TTSCustomVoiceAttribution = """
    This product uses Qwen3-TTS by Alibaba Cloud (the Qwen team), licensed under the Apache \
    License 2.0. Source: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice.
    """
}

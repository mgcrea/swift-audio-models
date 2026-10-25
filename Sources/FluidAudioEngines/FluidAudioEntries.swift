import AudioModels
import Foundation

/// The speech models FluidAudio downloads and runs. Each repository is pinned to the commit its
/// weights were read at from the Hugging Face API (2026-10-25), never `main`, which is where
/// FluidAudio itself downloads most of them from. `bytes` sums what FluidAudio fetches for the
/// model: its `.mlmodelc` folders, its vocabulary and every root `*.json` and `*.txt`, not the
/// repository, which carries every variant. Which of them an app offers is the app's registry.
///
/// To read them again for a bump: `GET https://huggingface.co/api/models/<repo>/revision/main`
/// for the commit, then `.../tree/<commit>?recursive=1&expand=1` for each file's `size` and
/// `lfs.oid`.
extension ModelEntry {
  /// CC BY asks for credit and for a modification to be indicated, and every one of these
  /// is FluidInference's Core ML conversion.
  static let parakeetAttribution =
    "Parakeet TDT 0.6B by NVIDIA, Core ML conversion by FluidInference"

  static let parakeetV3Pin = SDKSource.Pin(
    repo: "FluidInference/parakeet-tdt-0.6b-v3-coreml",
    revision: "7dd20fe6b1797d35f5e3307e8b1732d9a178edfe")

  /// The decoder and joint network both v3 builds share; only the encoder differs.
  static let parakeetV3Shared = [
    ModelFile(
      path: "parakeet-tdt-0.6b-v3/Decoder.mlmodelc/weights/weight.bin", bytes: 23_604_992,
      sha256: "48adf0f0d47c406c8253d4f7fef967436a39da14f5a65e66d5a4b407be355d41"),
    ModelFile(
      path: "parakeet-tdt-0.6b-v3/JointDecisionv3.mlmodelc/weights/weight.bin",
      bytes: 12_642_764,
      sha256: "4e0e63d840032f7f07ddb1d64446051166281e5491bf22da8a945c41f6eedb3e"),
  ]

  /// NVIDIA's multilingual Parakeet, 25 European languages, with an 8-bit encoder.
  public static let parakeetV3 = ModelEntry(
    id: "parakeet-tdt-0.6b-v3",
    step: .transcribe,
    displayName: "Parakeet TDT v3",
    summary: "NVIDIA Parakeet TDT 0.6B, multilingual.",
    author: "NVIDIA",
    source: .sdk(
      SDKSource(
        sdk: FluidAudioFetcher.sdk, pins: [parakeetV3Pin],
        weights: parakeetV3Shared + [
          ModelFile(
            path: "parakeet-tdt-0.6b-v3/Encoder.mlmodelc/weights/weight.bin",
            bytes: 445_187_200,
            sha256: "e2020f323703477a5b21d7c2d282c403e371afb5962e79877e3033e73ba6f421")
        ],
        bytes: 483_257_242, folderExtension: "fluid")),
    license: .ccBy4,
    attribution: parakeetAttribution)

  /// The same model with a 4-bit encoder, from the same commit: smaller, for a little
  /// accuracy. Installed in a folder of its own, beside v3's.
  public static let parakeetV3Int4 = ModelEntry(
    id: "parakeet-tdt-0.6b-v3-int4",
    step: .transcribe,
    displayName: "Parakeet TDT v3 (compact)",
    summary: "The same multilingual model with a 4-bit encoder.",
    author: "NVIDIA",
    source: .sdk(
      SDKSource(
        sdk: FluidAudioFetcher.sdk, pins: [parakeetV3Pin],
        weights: parakeetV3Shared + [
          ModelFile(
            path: "parakeet-tdt-0.6b-v3/EncoderInt4.mlmodelc/weights/weight.bin",
            bytes: 297_912_320,
            sha256: "6fcf5596562948c7482e116bdb3f364279bed970893b86737b67fe89f36367d9")
        ],
        bytes: 335_897_098, folderExtension: "fluid")),
    license: .ccBy4,
    attribution: parakeetAttribution)

  /// moondream's further training of v3: the same architecture, tokenizer and languages.
  /// Its repository has one 8-bit encoder, whatever precision is asked for.
  public static let parakeetUltra = ModelEntry(
    id: "parakeet-ultra",
    step: .transcribe,
    displayName: "Parakeet Ultra",
    summary: "Parakeet v3, further trained by moondream.",
    author: "moondream",
    source: .sdk(
      SDKSource(
        sdk: FluidAudioFetcher.sdk,
        pins: [
          SDKSource.Pin(
            repo: "FluidInference/parakeet-ultra-coreml",
            revision: "95eaa59a39d4394f047a4dc5cce480388a60d1b6")
        ],
        weights: [
          ModelFile(
            path: "parakeet-ultra/Decoder.mlmodelc/weights/weight.bin", bytes: 23_604_992,
            sha256: "02a0d219f281b9665bc10c8768649403b2eebbbf4b44c627041d948e0de11bb4"),
          ModelFile(
            path: "parakeet-ultra/Encoder.mlmodelc/weights/weight.bin", bytes: 594_211_328,
            sha256: "315ba01f33cadbf601d43ac7f5c86208b7aa75fdaa34705c9869d5abe3521c9b"),
          ModelFile(
            path: "parakeet-ultra/JointDecisionv3.mlmodelc/weights/weight.bin",
            bytes: 12_642_764,
            sha256: "3f310b85b82341c53ec383025ab094a4e462ee1c592e1ad7c6bfe39cff66ca25"),
        ],
        bytes: 632_314_500, folderExtension: "fluid")),
    license: .ccBy4,
    // CC BY twice over: moondream's weights and the NVIDIA model they were trained from.
    attribution: "Parakeet Ultra by moondream, trained from Parakeet TDT 0.6B v3 by NVIDIA, "
      + "Core ML conversion by FluidInference")

  /// English only, and the one to choose when everything transcribed is in English.
  public static let parakeetV2 = ModelEntry(
    id: "parakeet-tdt-0.6b-v2",
    step: .transcribe,
    displayName: "Parakeet TDT v2 (English)",
    summary: "English only, and the most accurate model offered for it.",
    author: "NVIDIA",
    source: .sdk(
      SDKSource(
        sdk: FluidAudioFetcher.sdk,
        pins: [
          SDKSource.Pin(
            repo: "FluidInference/parakeet-tdt-0.6b-v2-coreml",
            revision: "ee09c569f73759e6d44c9bd16766f477b2b36d39")
        ],
        weights: [
          ModelFile(
            path: "parakeet-tdt-0.6b-v2/Decoder.mlmodelc/weights/weight.bin", bytes: 14_429_952,
            sha256: "27d26890221d82322c1092fd99d7b40578e435d5cf4b83c887c42603caf97aba"),
          ModelFile(
            path: "parakeet-tdt-0.6b-v2/Encoder.mlmodelc/weights/weight.bin", bytes: 445_187_200,
            sha256: "4adc7ad44f9d05e1bffeb2b06d3bb02861a5c7602dff63a6b494aed3bf8a6c3e"),
        ],
        bytes: 464_413_250, folderExtension: "fluid")),
    license: .ccBy4,
    attribution: parakeetAttribution)

  /// pyannote's Community-1 pipeline, at the commit FluidAudio itself pins. CC BY 4.0 is what
  /// FluidInference's NOTICE puts these Core ML files under; FluidAudio's MIT covers its code.
  public static let pyannoteDiarizer = ModelEntry(
    id: "pyannote-community-1",
    step: .diarize,
    displayName: "pyannote Community-1",
    summary: "Works out who is speaking when, in any language, for a 22 MB download.",
    author: "pyannote",
    source: .sdk(
      SDKSource(
        sdk: FluidAudioFetcher.sdk,
        pins: [
          SDKSource.Pin(
            repo: "FluidInference/speaker-diarization-coreml",
            revision: "df2625ac79a7ac6b65ad868fee6d80f320da4232")
        ],
        weights: [
          ModelFile(
            path: "speaker-diarization/Embedding.mlmodelc/weights/weight.bin", bytes: 13_412_288,
            sha256: "99356b2985b8d43880a657024d941d450b38820451ccff903f76ed4e52d1868b")
        ],
        bytes: 21_786_966, folderExtension: "fluid")),
    license: .ccBy4,
    attribution: "pyannote Community-1 by pyannote, WeSpeaker and BUT Speech@FIT, "
      + "modified Core ML conversion by FluidInference")

  /// NVIDIA's end-to-end diarizer, in its `fast128` preset: on FluidAudio's AMI run it counted
  /// the speakers right in more meetings than `offline` did. Only that preset's bundle is
  /// downloaded, so the id names it.
  public static let nemotron3Diarizer = ModelEntry(
    id: "nemotron-3-diarization-fast128",
    step: .diarize,
    displayName: "Nemotron 3 Diarization",
    summary: "Follows people talking over each other, for up to eight speakers.",
    author: "NVIDIA",
    source: .sdk(
      SDKSource(
        sdk: FluidAudioFetcher.sdk,
        pins: [
          SDKSource.Pin(
            repo: "FluidInference/nemotron-3-diarization-coreml",
            revision: "25a90f97f254428d4b30374b76af9c74fdee8327")
        ],
        weights: [
          ModelFile(
            path: "nemotron-3-diarization/monolithic/v2/Nemotron3Diarizer_fast128.mlmodelc/"
              + "weights/weight.bin",
            bytes: 198_590_592,
            sha256: "e8c90d2d0e16787a420de6805fd5b7a95c116fac0163208b5bc4d8a9ae459ca4")
        ],
        bytes: 199_096_509, folderExtension: "fluid")),
    license: License(name: "OpenMDW 1.1", url: URL(string: "https://openmdw.ai/license/1-1/")!),
    attribution: "Nemotron 3 Diarization by NVIDIA, Core ML conversion by FluidInference")
}

// swift-tools-version: 6.3
import PackageDescription

// The machine-learning models Pochette, Pupitre and Cadence run on the device: which exist,
// which are on disk, and the code that runs them. One product per job, so an app links only
// what it uses.
//
// `AudioModels` is the model entry, the installer (pinned Hugging Face commits, every file's
// size and SHA-256 checked before an install is kept), the store an app's Models pane
// observes, and the audio the models take. Foundation, CryptoKit, Core ML and AVFoundation.
//
// `StemSeparation` is HTDemucs on MLX, a network written in Swift, and the entry pinning its
// weights. mlx-swift is pinned exactly: the separator relies on MLX_ENABLE_TF32, an
// environment variable internal to MLX (see MLXSupport/MLXPrecision.swift).
//
// `NoteTranscription` is Spotify's Basic Pitch (Apache 2.0): audio to notes. Its Core ML
// package, 272 KB, ships inside the target and compiles on first use, so nothing downloads;
// its post-processing is basic-pitch's note_creation.py in Swift. Apple frameworks only.
//
// `SpeechSynthesis` is text to speech in a voice taken from a reference clip and its
// transcript: Qwen3-TTS Base (Alibaba, Apache 2.0 weights) on MLX, vendored from
// mlx-audio-swift (MIT) and corrected against Python mlx-audio, with the entries pinning its
// 0.6B 8-bit and 1.7B bfloat16 checkpoints. mlx-swift only: no tokenizer or Hugging Face package.
//
// `MLXTranscription` is speech to text on MLX: Cohere Transcribe 2 Nano (Cohere, Apache 2.0
// weights), vendored from mlx-audio-swift (MIT) with its own SentencePiece tokenizer checked
// against Hugging Face `tokenizers`, the entry pinning nativ-community's 8-bit checkpoint, and
// the `SpeechTranscription` engine that runs it from an installed folder. mlx-swift only, like
// SpeechSynthesis: mlx-audio-swift itself needs mlx-swift 0.33 and brings swift-transformers
// and the Hugging Face client.
//
// `SpeechTranscription` is speech to text behind one protocol: the engine contract and the
// types around it, Foundation only but for the AVFoundation format and buffers a live session
// takes and NaturalLanguage to read a transcript's language, so an app can talk about
// transcription without linking an engine. Dictation's contract is here too
// (`DictationRecognizer`, `LiveDictation`, `DictationError`), moved from Cadence's
// CadenceEngines so Drakar and Cadence share one.
//
// `AppleSpeech` is Apple's on-device speech recognition as an engine for it: nothing downloads
// but each language's assets, which macOS installs on first use and shares with every app.
// Copied from Cadence's CadenceEngines at 824d462, without diarization. Apple frameworks only,
// and no AudioModels: there is no model file to pin. `AppleDictationRecognizer` is dictation on
// the same analyzer, with Armada's contextual strings.
//
// `VoiceIO` is the microphone for a dictation or a recording (`DictationCapture`): permission,
// a start that a stop made while the prompt was up cancels, each buffer converted on the
// audio thread (`TapPipe`), and its level, which `SilenceDetector` turns into an end. Moved
// from Cadence. Apple frameworks only and no other target: its failures carry no words, so
// each app says them in its own name.
//
// `FluidAudioEngines` is FluidAudio's models as entries (Parakeet for transcription, pyannote
// and Nemotron for diarization), each pinned to a commit, the `SDKFetcher` that has FluidAudio
// download them, `ParakeetFileFetcher`, which downloads Parakeet itself through AudioModels'
// `HardenedFetcher` rather than FluidAudio's downloader (which reads tokens, a host and proxies
// from the environment), and the `SpeechTranscription` engines that run them from an installed folder
// and never download (copied from Cadence's CadenceEngines at 3edbb15), with
// `ParakeetDictationRecognizer` for dictation on a `ParakeetEngine`. The only target that
// imports FluidAudio, which is pinned exactly: its folder names, markers and loaders are what
// the entries, the fetcher and the engines rely on.
//
// `WhisperKitEngines` is OpenAI's Whisper large-v3-turbo in Argmax's Core ML conversion, as an
// entry pinning both repositories it reads (the model's and its tokenizer's), the
// `SDKFetcher` that downloads them at those commits, and the `SpeechTranscription` engine that
// runs it from an installed folder and never downloads (copied from Cadence's CadenceEngines
// at 3edbb15). The only target that imports WhisperKit, which is pinned exactly: at 1.0.0 the
// package grew sibling products (TTSKit, SpeakerKit) that no app here wants, so only the
// `WhisperKit` product is taken. Its manifest also adds Vapor and swift-openapi-* when an
// environment variable enables its server target: unset here, and pinning keeps it that way.
//
// Why the SDKs are exact and not `from`. FluidAudio's README and Documentation/ contain
// snippets that do not compile against the tagged release; its Sources/FluidAudioCLI/ is the
// only trustworthy record of its call sites. A project whose own docs lie about its API is not
// one to let SwiftPM bump silently, and the entries' folder names and markers depend on it.
// WhisperKit is exact for that reason and the one given for it above. A bump of either is a
// deliberate change that re-reads the SDK and runs the live suites.
//
// SwiftPM resolves every dependency of a package, so an app that links only AudioModels
// still fetches mlx-swift, FluidAudio and WhisperKit once. Nothing it does not link is built
// into it.
let package = Package(
  name: "swift-audio-models",
  platforms: [.macOS(.v26), .iOS(.v26)],
  products: [
    .library(name: "AudioModels", targets: ["AudioModels"]),
    .library(name: "StemSeparation", targets: ["StemSeparation"]),
    .library(name: "NoteTranscription", targets: ["NoteTranscription"]),
    .library(name: "SpeechTranscription", targets: ["SpeechTranscription"]),
    .library(name: "AppleSpeech", targets: ["AppleSpeech"]),
    .library(name: "VoiceIO", targets: ["VoiceIO"]),
    .library(name: "SpeechSynthesis", targets: ["SpeechSynthesis"]),
    .library(name: "MLXTranscription", targets: ["MLXTranscription"]),
    .library(name: "FluidAudioEngines", targets: ["FluidAudioEngines"]),
    .library(name: "WhisperKitEngines", targets: ["WhisperKitEngines"]),
  ],
  dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.31.6"),
    .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.18.4"),
    .package(url: "https://github.com/argmaxinc/WhisperKit.git", exact: "1.1.1"),
  ],
  targets: [
    .target(name: "AudioModels"),
    // Not a product: the process-wide MLX set-up both MLX products share.
    .target(name: "MLXSupport", dependencies: [.product(name: "MLX", package: "mlx-swift")]),
    .target(
      name: "StemSeparation",
      dependencies: ["AudioModels", "MLXSupport", .product(name: "MLX", package: "mlx-swift")]),
    .target(
      name: "NoteTranscription", dependencies: ["AudioModels"],
      resources: [
        .copy("Resources/nmp.mlpackage"), .copy("Resources/BasicPitch-LICENSE.txt"),
        .copy("Resources/BasicPitch-NOTICE.txt"),
      ]),
    .target(name: "SpeechTranscription"),
    .target(name: "AppleSpeech", dependencies: ["SpeechTranscription"]),
    .target(name: "VoiceIO"),
    .target(
      name: "SpeechSynthesis",
      dependencies: [
        "AudioModels", "MLXSupport", .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
      ],
      resources: [.copy("Resources/NOTICE.txt")]),
    .target(
      name: "MLXTranscription",
      dependencies: [
        "AudioModels", "SpeechTranscription", "MLXSupport",
        .product(name: "MLX", package: "mlx-swift"), .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLXFast", package: "mlx-swift"),
        .product(name: "MLXRandom", package: "mlx-swift"),
        .product(name: "MLXFFT", package: "mlx-swift"),
      ],
      resources: [.copy("Resources/NOTICE.txt")]),
    .target(
      name: "FluidAudioEngines",
      dependencies: [
        "AudioModels", "SpeechTranscription", .product(name: "FluidAudio", package: "FluidAudio"),
      ]),
    .target(
      name: "WhisperKitEngines",
      dependencies: [
        "AudioModels", "SpeechTranscription", .product(name: "WhisperKit", package: "WhisperKit"),
      ]),
    .testTarget(name: "AudioModelsTests", dependencies: ["AudioModels"]),
    .testTarget(
      name: "StemSeparationTests", dependencies: ["AudioModels", "StemSeparation"],
      resources: [.copy("Fixtures")]),
    .testTarget(
      name: "NoteTranscriptionTests", dependencies: ["AudioModels", "NoteTranscription"],
      resources: [.copy("Fixtures")]),
    .testTarget(name: "SpeechTranscriptionTests", dependencies: ["SpeechTranscription"]),
    .testTarget(
      name: "AppleSpeechTests", dependencies: ["AppleSpeech", "SpeechTranscription"]),
    .testTarget(name: "VoiceIOTests", dependencies: ["VoiceIO"]),
    .testTarget(
      name: "SpeechSynthesisTests", dependencies: ["AudioModels", "MLXSupport", "SpeechSynthesis"],
      resources: [.copy("Fixtures")]),
    .testTarget(
      name: "MLXTranscriptionTests",
      dependencies: ["AudioModels", "MLXTranscription", "SpeechTranscription"],
      resources: [.copy("Fixtures")]),
    .testTarget(
      name: "FluidAudioEnginesTests",
      dependencies: [
        "AudioModels", "FluidAudioEngines", "SpeechTranscription", "StemSeparation",
        .product(name: "FluidAudio", package: "FluidAudio"),
      ]),
    .testTarget(
      name: "WhisperKitEnginesTests",
      dependencies: [
        "AudioModels", "SpeechTranscription", "WhisperKitEngines",
        .product(name: "WhisperKit", package: "WhisperKit"),
      ]),
  ]
)

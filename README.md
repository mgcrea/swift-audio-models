# swift-audio-models

Machine-learning models for audio, run on the device, shared by Pochette, Pupitre and
Cadence. Private.

| Product          | What it is                                                                 |
| ---------------- | -------------------------------------------------------------------------- |
| `AudioModels`    | A model entry pinned to a Hugging Face commit with every file's size and SHA-256; the installer that checks them; the observable store an app's Models pane reads; `StereoAudio` and decoding any audio file into it. Foundation, CryptoKit, Core ML, AVFoundation. |
| `StemSeparation` | HTDemucs (Meta, MIT) on MLX, a network written in Swift: a song into drums, bass, other, vocals, guitar and piano. `ModelEntry.demucs6Stem` pins its weights. `MLXRuntime.limitMemory(cache:ceiling:)` caps MLX's cache and ceiling at launch, from `SupportKitMemory`'s budget, and `MLXRuntime.clearCache()` answers memory pressure. Depends on mlx-swift, pinned exactly. |
| `NoteTranscription` | Spotify's Basic Pitch (Apache 2.0): audio to notes. Its Core ML model (272 KB) ships inside the package and compiles on first use; its post-processing is basic-pitch's in Swift, checked against Python. `ModelEntry.basicPitch` lists it, built in. Apple frameworks only. |
| `SpeechSynthesis` | Qwen3-TTS (Alibaba, Apache 2.0) on MLX: text to speech in the voice of a short reference clip and its transcript with Base, or in one of CustomVoice's nine built-in voices (`SpeechSynthesizer`, an actor), 24 kHz `MonoAudio` out, written as 16-bit WAV. `ModelEntry.qwen3TTS06BBase8bit` pins mlx-community's 0.6B 8-bit Base checkpoint (2 GB), `ModelEntry.qwen3TTS17BBaseBF16` its 1.7B bfloat16 one (4.5 GB, about 5.5 GB of memory while speaking), `ModelEntry.qwen3TTS06BCustomVoice8bit` its 0.6B 8-bit CustomVoice (2 GB, none of its voices French); the same synthesizer loads any of them. It caps MLX's buffer cache, and on iOS waits while the GPU is refused to a backgrounded app (`gpuAvailable`); `SpeechSynthesizer.configureMLX()` at launch keeps another MLX product from leaving TF32 on first. Vendored from mlx-audio-swift (MIT, `NOTICE.txt`) and corrected against Python mlx-audio. Depends on mlx-swift. |
| `SpeechTranscription` | Speech to text and who spoke, behind two protocols (`TranscriptionEngine`, `DiarizationEngine`): the requests, words and segments with times, language codes and speaker turns, and reading a transcript's language back (`LanguageDetection`); dictation's contract, `DictationRecognizer`, the `LiveDictation` it starts (feed buffers, read partials, `finish` throws) and `DictationError`, worded with no app's name. Foundation, AVFoundation for a live session's audio and NaturalLanguage, so an app can talk about transcription without linking an engine. |
| `AppleSpeech` | Apple's on-device recognition as an engine (`AppleSpeechEngine`): words and segments with times, in the language asked for. `AppleDictationRecognizer` dictates on `DictationTranscriber`, with up to 100 contextual strings of 60 characters (names the speaker is likely to say). Both let go of the app's oldest speech language when holding one more would be refused (about five per app). Nothing downloads but each language's assets, which macOS installs on first use and shares between apps. Apple frameworks only, no `AudioModels`: there is no model file to pin. |
| `VoiceIO` | The microphone for a dictation or a recording (`DictationCapture`): permission, a start that a stop made while the prompt was up cancels, the iOS audio session, each buffer converted on the audio thread to the format the consumer takes (`TapPipe`) and its level, which `SilenceDetector` turns into an end. Its failures carry no words: each app says them in its own name. Apple frameworks only. |
| `FluidAudioEngines` | FluidAudio's models as entries (Parakeet TDT v3, its compact build, Parakeet Ultra and v2 for transcription; pyannote Community-1 and Nemotron 3 for diarization; Silero VAD for detecting speech), `FluidAudioFetcher` to have FluidAudio download them at their pinned commits, and the engines that run them from an installed folder (`ParakeetEngine`, `FluidDiarizerEngine`, `NemotronDiarizerEngine`); `ParakeetDictationRecognizer` dictates on a `ParakeetEngine` of its own, transcribing everything heard every half second and once more at the end; `StreamingTranscriber` reads live audio with Parakeet, utterance by utterance, cut where Silero VAD hears a pause. Depends on FluidAudio, pinned exactly. |
| `MLXTranscription` | Cohere Transcribe 2 Nano (Cohere, Apache 2.0) on MLX: speech to text in 14 languages with word timings (`CohereEngine`, a `TranscriptionEngine`). `ModelEntry.cohereTranscribe2Nano` pins nativ-community's 8-bit conversion (567 MB). Vendored from mlx-audio-swift (MIT, `NOTICE.txt`), with its own tokenizer checked against Hugging Face `tokenizers`. Caps MLX's buffer cache, which an iPhone needs, and waits while the caller says the GPU is unavailable, which an iOS app in the background needs. Depends on mlx-swift. |
| `WhisperKitEngines` | OpenAI's Whisper large-v3-turbo in Argmax's Core ML conversion: `ModelEntry.whisperLargeV3Turbo` pins its repository and its tokenizer's, `WhisperKitFetcher` downloads both, and `WhisperKitEngine` runs it from an installed folder. 100 languages, detected automatically. Depends on WhisperKit, pinned exactly. |

Each app keeps its own registry (which entries its Settings list, which is the default per
step) and its own defaults prefix. The models folder is shared: Pochette and Pupitre use
`ModelLocations.appGroup("group.io.mgcrea.audio-models", appName:, migratingFrom:)`, so a
model either downloaded is installed in both. Each app writes a claim
(`Models/.claims/<bundle id>.json`) naming the revisions it pins or runs, and only what no
claim names is ever deleted. `store.refresh()` picks up what the other app changed;
`removalWarning(for:)` is the Remove confirmation's text. `applicationSupport("<App>")` is
still there for an app with a folder of its own. A model id and an app's folder name never
change: either change orphans installed models.

The diarizers, Whisper and Parakeet Ultra and v2 are downloaded by their SDKs. Their entries
carry an `SDKSource`: the repositories to read, each pinned to a commit, and the weights checked
by size and SHA-256 once the SDK is done. The app registers a fetcher per SDK
(`ModelInstaller(sdkFetchers:)`), so `AudioModels` never imports one, and the installed folder
is staged, claimed and swept like any other. Parakeet v3, both precisions, can skip
FluidAudio's downloader, which takes its host, a token and proxies from the environment:
`ParakeetFileFetcher`, registered under `FluidAudioFetcher.sdk`, fetches every file FluidAudio
would at the pinned commit (`ParakeetFiles`, listed by `Scripts/list_hf_files.py`, each checked
by size and SHA-256) through `HardenedFetcher`, which reaches only `huggingface.co` and
`*.hf.co` over HTTPS, sends no token or cookie and takes no proxy, and writes FluidAudio's
layout and revision marker, so an install `FluidAudioFetcher` made stays ready. Given
`fallback: FluidAudioFetcher()` it hands the other FluidAudio models to FluidAudio.
`FluidAudioFolder.verifiedRoot(for:in:cache:)` accepts a copy in FluidAudio's own folder
(`~/Library/Application Support/FluidAudio/Models`) only when every file its loader reads
matches the pin, hashing once and remembering each file by size, dates and inode in a
`FileHashCache` the app saves; it never writes there. The engines load only from an installed folder
and never download. `FluidAudioFolder` installs an entry straight into a user's own folder in
FluidAudio's layout, for tools that read it there, with no claims and no sweep: Parakeet v3
through `ParakeetFileFetcher`, keeping files already there with the pinned bytes, the rest
through FluidAudio's downloader.
`FluidAudioFetcher` pins FluidAudio's revisions for the whole process, so an app builds its
installer before any engine prepares. `HuggingFaceCache` reads Hugging Face's own cache
(`~/.cache/huggingface/hub`, huggingface_hub's layout) and never writes it: `folder(for:)` is the
snapshot holding every file an MLX entry pins, weights trusted by the SHA-256 their blob is
named by, so an app can load a model the person already downloaded with Python or the `hf` CLI. Parakeet fills `detectedLanguage` from its transcript
when the request names no language (`NLLanguageRecognizer`, at least 20 words, 0.5
confidence).

The design is Pochette's `docs/superpowers/specs/2026-10-09-audio-models-design.md`. The speech
engines, Apple's, Parakeet, Whisper and the diarizers, came from Cadence in 0.6.0: Pochette's
`docs/superpowers/specs/2026-10-11-speech-transcription-design.md` and
`docs/superpowers/specs/2026-10-13-speech-engines-design.md`.
Sharing the folder: Pochette's
`docs/superpowers/specs/2026-10-12-shared-models-group-design.md`.

## Tests

`swift test` runs offline in seconds once mlx-swift is fetched. The MLX tests run on the GPU.
The live suite downloads the real Demucs weights (110 MB, cached in
`~/Library/Caches/AudioModelsLiveTest`) and checks the separator against PyTorch above 60 dB:

    AUDIO_MODELS_LIVE=1 swift test --filter LiveSeparationTests

Its clip and reference stems are in Git LFS and are not fetched by default (`.lfsconfig`), so
an app resolving this package never downloads them. Fetch them before the live suite:

    git lfs pull --include="Tests/StemSeparationTests/Fixtures/live/*" --exclude=""

NoteTranscription's tests run the real model offline, on a fixture basic-pitch's own
Python made (`Scripts/make_basic_pitch_fixture.py`).

SpeechSynthesis' offline tests check the text tokenizer, the speaker encoder's mel and the
sampler against Python mlx-audio's own output (`Scripts/make_speech_synthesis_fixture.py`),
on the checkpoint's small files. Its live suite downloads the real checkpoint (2 GB, cached
beside Demucs'), checks each stage against Python (the speech tokenizer's codes, the
x-vector, the decoder above 60 dB, a greedy run replayed) and prints the memory and speed of
a fixed sentence. The decoder is also checked against Qwen's own PyTorch decoder on 163 codes
(`Scripts/make_speech_decoder_fixture.py`), past the 72-code sliding window every one of its
layers attends through and mlx-audio ignores: with full attention it scores 14.6 dB. It
decodes 32 codes at a time with the context that keeps it exact, so its memory stays near
400 MB above the model whatever the length; Python's `chunked_decode` took ~5 GB on 327 codes,
which an iPhone app does not survive. Pull its fixtures first:

    git lfs pull --include="Tests/SpeechSynthesisTests/Fixtures/live/*" --exclude=""
    AUDIO_MODELS_LIVE=1 swift test --filter LiveSpeechSynthesisTests

The 1.7B is checked offline on its config and its tensors' names and shapes
(`Fixtures/checkpoint-1.7b`, `Fixtures/tensors-1.7b.json`); its other small files are the
0.6B's. Its live suite never downloads: it reads the checkpoint from Hugging Face's own cache
and fails when that does not hold every pinned file. `QWEN_TTS_REFERENCE` (a WAV with its
transcript in a `.txt` beside it) and `QWEN_TTS_TEXT` change the voice and the sentence, and
`AUDIO_MODELS_OUTPUT` keeps the utterance, x-vector and codes for a comparison with Python:

    AUDIO_MODELS_LIVE=1 swift test --filter LiveSpeechSynthesis17BTests

On 2026-12-13 (M5 Max), cloning Filiation's story-film narrator: the x-vector matched Python
mlx-audio 0.6.10's (cosine 1.000), the reference's codes 93 to 100 % per group, Whisper heard
the French sentence word for word, and the utterance was as close to the narrator as Python's
(x-vector cosine 0.994 for both). 6.1 s spoken in 7.9 s, 5.5 GB peak.

CustomVoice is checked offline on its config, its voices and dialects, its tensors' names and
shapes (`Fixtures/checkpoint-customvoice`, `Fixtures/tensors-customvoice.json`) and its prompt's
layout; its other small files are the Base 0.6B's, the 682 MB speech tokenizer among them. Its
live suite reads the checkpoint from Hugging Face's cache too, compares Swift's prompt with
Python mlx-audio 0.6.10's on the real weights (`Scripts/make_custom_voice_fixture.py`) and
speaks through the public API:

    AUDIO_MODELS_LIVE=1 swift test --filter LiveCustomVoiceTests

On 2026-12-13 (M5 Max): the prompt matched Python's at 71 dB (bfloat16's rounding), and Whisper
heard Ryan's French sentence word for word. 4.6 s spoken in 3.2 s in a debug build, 2.2 GB peak.

MLXTranscription's offline tests check its tokenizer against Hugging Face `tokenizers` on the
checkpoint's own `tokenizer.json` (`Scripts/make_cohere_fixture.py`), and the entry, the install
check and the GPU wait without the model. Its live suite installs the real checkpoint (567 MB,
cached beside the others) and transcribes speech `say` makes, in English, French and Japanese,
and over 35 s for the chunked path:

    AUDIO_MODELS_LIVE=1 swift test --filter LiveCohereTests

All MLX work in the package runs on one serial queue, `MLXQueue` in `MLXSupport`: mlx-swift
0.31.6 can deadlock when two tasks evaluate at once (mlx-swift #461).

SpeechTranscription's, AppleSpeech's and VoiceIO's offline tests need no speech assets and no
microphone: `DictationCapture`'s answer the permission prompt themselves. AppleSpeech's live
tests run the real engine and the real dictation on speech `say` makes:
`AUDIO_MODELS_LIVE=1 swift test --filter "LiveSpeechTests|LiveAppleDictationTests"`.
`LiveParakeetDictationTests` does the same for Parakeet's dictation, with the model
`LiveFluidAudioTests` installs.

FluidAudioEngines' and WhisperKitEngines' offline tests use stand-ins for the network and no
model. Their live suites install the real models through the fetchers and run the engines on
speech `say` makes (`LiveFluidAudioTests`, `LiveWhisperKitTests`). With `AUDIO_MODELS_LIVE=1`
every speech model comes to about 2.8 GB, installed under
`~/Library/Caches/AudioModelsLiveTest`:

    AUDIO_MODELS_LIVE=1 swift test --filter "LiveFluidAudioTests|LiveWhisperKitTests"

`Scripts/` regenerates the fixtures; `Models/` holds each published model's conversion and
how to add one.

Releases are tagged `x.y.z`; the apps pin `.upToNextMinor(from:)`.

0.5.0 added `ModelStep.speak`, which breaks every exhaustive `switch` over `ModelStep`: an app
moving past 0.4.x adds the case (Pochette's `Models/ModelCopy.swift`, Pupitre's
`Models/ModelStep+Copy.swift`; Pupitre's Models pane also lists every step, with no filter for
steps that have no entries).

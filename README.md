# swift-audio-models

Machine-learning models for audio, run on the device, shared by Pochette, Pupitre and
Cadence. Private.

| Product          | What it is                                                                 |
| ---------------- | -------------------------------------------------------------------------- |
| `AudioModels`    | A model entry pinned to a Hugging Face commit with every file's size and SHA-256; the installer that checks them; the observable store an app's Models pane reads; `StereoAudio` and decoding any audio file into it. Foundation, CryptoKit, Core ML, AVFoundation. |
| `StemSeparation` | HTDemucs (Meta, MIT) on MLX, a network written in Swift: a song into drums, bass, other, vocals, guitar and piano. `ModelEntry.demucs6Stem` pins its weights. Depends on mlx-swift, pinned exactly. |
| `NoteTranscription` | Spotify's Basic Pitch (Apache 2.0): audio to notes. Its Core ML model (272 KB) ships inside the package and compiles on first use; its post-processing is basic-pitch's in Swift, checked against Python. `ModelEntry.basicPitch` lists it, built in. Apple frameworks only. |
| `SpeechSynthesis` | Qwen3-TTS 0.6B Base (Alibaba, Apache 2.0) on MLX: text to speech in the voice of a short reference clip and its transcript (`SpeechSynthesizer`, an actor), 24 kHz `MonoAudio` out, written as 16-bit WAV. `ModelEntry.qwen3TTS06BBase8bit` pins mlx-community's 8-bit checkpoint (2 GB). Vendored from mlx-audio-swift (MIT, `NOTICE.txt`) and corrected against Python mlx-audio. Depends on mlx-swift. |
| `SpeechTranscription` | Speech to text behind one protocol (`TranscriptionEngine`), with Apple's on-device recognition (`AppleSpeechEngine`) as its engine: words and segments with times, in the language asked for. Nothing downloads but each language's assets, which macOS installs on first use and shares between apps. Copied from Cadence's CadenceEngines; Apple frameworks only. |

Each app keeps its own registry (which entries its Settings list, which is the default per
step) and its own defaults prefix. The models folder is shared: Pochette and Pupitre use
`ModelLocations.appGroup("group.io.mgcrea.audio-models", appName:, migratingFrom:)`, so a
model either downloaded is installed in both. Each app writes a claim
(`Models/.claims/<bundle id>.json`) naming the revisions it pins or runs, and only what no
claim names is ever deleted. `store.refresh()` picks up what the other app changed;
`removalWarning(for:)` is the Remove confirmation's text. `applicationSupport("<App>")` is
still there for an app with a folder of its own. A model id and an app's folder name never
change: either change orphans installed models.

The design is Pochette's `docs/superpowers/specs/2026-10-09-audio-models-design.md`. Whisper
and Parakeet, Cadence's other engines, join `SpeechTranscription` when an app needs them from
here: Pochette's `docs/superpowers/specs/2026-10-11-speech-transcription-design.md`.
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
a fixed sentence. Pull its fixtures first:

    git lfs pull --include="Tests/SpeechSynthesisTests/Fixtures/live/*" --exclude=""
    AUDIO_MODELS_LIVE=1 swift test --filter LiveSpeechSynthesisTests

SpeechTranscription's offline tests need no speech assets. Its live tests run the real engine
on speech `say` makes: `AUDIO_MODELS_LIVE=1 swift test --filter LiveSpeechTests`.

`Scripts/` regenerates the fixtures; `Models/` holds each published model's conversion and
how to add one.

Releases are tagged `x.y.z`; the apps pin `.upToNextMinor(from:)`.

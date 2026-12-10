# Models this package pins

One folder per model converted for these apps and published on Hugging Face as
[`mgcrea/pupitre-models`](https://huggingface.co/mgcrea/pupitre-models) (public, created
2026-09-26 for Pupitre, kept under that name because shipped builds pin commits in it).
Third-party models that already exist in a usable form are not re-hosted: the entry points at
their own repo, pinned to a commit, and a folder here says where it came from and how it was
checked (`basic-pitch`, `qwen3-tts`, `cohere-transcribe-2`). Models an SDK downloads itself (FluidAudio's and
WhisperKit's) have no folder here: their entries pin the SDK's own repositories (step 5 below).

| Folder | Entry | Pinned commit |
|---|---|---|
| `htdemucs-6s-mlx` | `ModelEntry.demucs6Stem` (`demucs-6s-mlx`) | `ebd983f5636006a71e0fb4e2489f7114ed251870` |

The FP32 Core ML conversion it replaced on 2026-09-27 stays in Pupitre's docs/models/htdemucs-6s-fp32, as the record of that attempt.

## Adding or updating a model

1. **Convert and keep the script here**, with the model's README (source, licence, credit,
   the exact command with its version pins), `LICENSE` and `ATTRIBUTION.md` as needed. The
   folder is uploaded as is, so it must read standalone: no paths into this repo.
2. **Check it against the original before publishing**, on a real song, with the original
   run through its own chunking (demucs' `apply_model` with `shifts=0`, which the Swift code
   reimplements; never a loop copied from the Swift, which agrees with it whatever it gets
   wrong): every output above 60 dB SNR, on `.cpuOnly` for Core ML and
   with `MLX_ENABLE_TF32=0` for MLX (on an M5, MLX's default TF32 costs Demucs 60 dB). On
   macOS 27 `.cpuAndGPU` is wrong whenever another app uses the GPU
   (Pupitre's docs/spikes/2026-09-25-htdemucs-coreml), so a Core ML GPU check only
   counts with nothing else running. A synthetic clip is not enough when a stem it lacks
   (guitar, piano) is near silent. FP16 packages failed this for Demucs (noise above 10 kHz,
   10 to 20 dB): ship FP32.
3. **Upload** from a folder mirroring the repo layout:
   `uvx --from huggingface_hub hf upload mgcrea/pupitre-models <local dir> . --repo-type model`.
   `hf upload` creates a missing repo, public by default. In this CLI version (huggingface_hub,
   2026-09) the create command is `hf repos create`, not `repo create`.
4. **Pin it**: the commit is `.sha` from
   `curl -s "https://huggingface.co/api/models/mgcrea/pupitre-models?blobs=true"`, and each
   LFS file's hash is `.siblings[].lfs.sha256` there. Hash non-LFS files (e.g. `Manifest.json`)
   by fetching their `resolve/<commit>/<path>` URL. Put every file of the `.mlpackage` (or the
   MLX weights folder, with `format: .mlx`) in the entry (`Sources/<Product>/<Model>Entry.swift`)
   with its size and SHA-256, and add an entry test pinning the commit and total size, as
   `DemucsEntryTests` does.
5. **An SDK-fetched model** (`SDKSource`: Parakeet, the diarizers, Whisper) is not uploaded; its
   entry pins the repositories the SDK reads. For each repository,
   `GET https://huggingface.co/api/models/<repo>/revision/main` gives the commit, then
   `GET https://huggingface.co/api/models/<repo>/tree/<commit>?recursive=1&expand=1` gives
   each file's `size` and `lfs.oid` (the SHA-256). FluidAudio fetches the model's `.mlmodelc`
   folders, its vocabulary file and every root `*.json` and `*.txt`, and `bytes` sums exactly
   those. `weights` pins every file of 10 MB or more by size and SHA-256 at its path in the
   installed folder; the SDK checks the smaller ones. Whisper also pins its tokenizer
   repository (`openai/whisper-large-v3`: `tokenizer.json`, `tokenizer_config.json`,
   `config.json`), listed after the model's own repository, which names the installed folder.
   Pins are full 40-hex commits, never `main`. A new SDK release can change its folder names,
   markers and loaders, so read the new release's sources before bumping the exact pin in
   `Package.swift`, and run the live suite.

   The installed folder is named by the first pin's commit and the entry's `folderExtension`
   alone, nothing of the SDK's release. So when a bump changes what the SDK expects to find
   locally (a new marker, a new required file, a folder moved) and the repository has no new
   commit, change the entry's `folderExtension` in that same release (`fluid` to `fluid2`):
   an install left by the previous release would otherwise still show ready, and then fail
   to load, or be deleted and downloaded again by the SDK inside a transcription. Before any
   SDK bump, also run the live suite against an install the previous release left, not only
   a fresh one.

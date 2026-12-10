# Cohere Transcribe 2 Nano, 8-bit

Cohere's Transcribe 2 Nano (450M parameters, released 2026-12-07), Apache 2.0, as
`ModelEntry.cohereTranscribe2Nano` (`cohere-transcribe-2-nano-8bit`, step `.transcribe`). Not
re-hosted: the entry pins
[`nativ-community/cohere-transcribe-2.0-nano-8bit`](https://huggingface.co/nativ-community/cohere-transcribe-2.0-nano-8bit),
Neywa Labs' MLX conversion, at commit `799ef690ef530fe42b00cbe07d6eb3a401498cc8`.

**Files:** the four the loader reads, 566,576,448 bytes, at the repository's root:
`config.json`, `processor_config.json`, `tokenizer.json` and `model.safetensors` (linear
layers affine 8-bit, group size 64; the encoder's convolutions unquantized). Sizes and hashes
from `https://huggingface.co/api/models/nativ-community/cohere-transcribe-2.0-nano-8bit?blobs=true`.
The three small files are also the test fixtures (`Tests/MLXTranscriptionTests/Fixtures/checkpoint`),
which `CohereEngineTests` checks against the entry.

**Code:** `Sources/MLXTranscription/Cohere`, vendored from mlx-audio-swift at `ea001a1` (MIT, see
`Sources/MLXTranscription/Resources/NOTICE.txt`). Each file's header says what changed. The
tokenizer is this package's own (`CohereTokenizer`), so the product does not bring in
swift-transformers. mlx-audio-swift itself could not be a dependency: it requires mlx-swift
0.33+, and this package pins 0.31.6 exactly.

The model reports no language. In automatic mode it is prompted with `<|unklang|>`, and the
engine reads the language back from the transcript: Japanese and Chinese by their characters
(`SpacelessScript`), Arabic, Korean and Greek by their script, the only one each has among the
14, and the rest through `LanguageDetection`, which needs about 20 words.

**How it was checked** (2026-12-10, M5 Max, Cadence's phonon2 corpus):

- The tokenizer gives Hugging Face `tokenizers` 0.22.1's ids and decodes on 37 lines in the
  14 languages, plus the prompt tags and special tokens (`Scripts/make_cohere_fixture.py`).
- `CohereEngine` against mlx-audio-swift at `ea001a1` on the same checkpoint: on 2,620
  LibriSpeech test-clean files, WER 1.98 % for both (1,040 and 1,045 errors in 52,576 words).
  98 % of transcripts are identical, the rest differing by a word where two tokens are nearly
  tied. 99.9 % of word timings are within 20 ms. On the same chapters stitched back into 87
  recordings of 3 to 8 minutes, both 1.96 %, so chunking at 35 s adds no drift.
  On FLEURS's Arabic, Japanese, Korean, Chinese and Vietnamese (100 sentences each, with and
  without the language named), every error rate is within 0.7 points of mlx-audio-swift's,
  most within 0.1. Over all 4,599 files of the corpus, 97 % of transcripts are identical.
- Fast math (Xcode's default, `MTL_FAST_MATH=YES`) against mlx-audio-swift's recommended
  precise settings (`MTL_FAST_MATH=NO`, `MTL_MATH_MODE=SAFE`): WER 1.98 % and 1.96 % on the
  same two sets, 98.5 % of transcripts identical, so an app needs no MLX xcconfig for this
  model.

**Running it:** see `CohereEngine`'s documentation. Two things are not optional on an iPhone.
MLX's buffer cache must be capped (the engine sets 256 MB, process-wide): unbounded, it killed
the process at 3.3 GB within seconds. And an app that stays alive in the background must pass
`gpuAvailable`, because MLX cannot survive iOS refusing it the GPU.

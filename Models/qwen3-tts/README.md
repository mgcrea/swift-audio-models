# Qwen3-TTS 12 Hz 0.6B Base, 8-bit

Alibaba's Qwen3-TTS (the Qwen team), Apache 2.0, as `ModelEntry.qwen3TTS06BBase8bit`
(`qwen3-tts-0.6b-base-8bit`, step `.speak`). Not re-hosted: the entry pins
[`mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit`](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit),
mlx-community's MLX conversion of `Qwen/Qwen3-TTS-12Hz-0.6B-Base`, at commit
`50f45ef0047cde7e84c2ef04326acb8ada2436a7`.

**Files:** the eight the loader reads, 1,991,218,425 bytes, at the repository's root
(`packagePath` is empty): `config.json`, `generation_config.json`, `tokenizer_config.json`,
`vocab.json`, `merges.txt`, `model.safetensors` (the talker and speaker encoder, the talker's
linear layers 8-bit), `speech_tokenizer/config.json` and `speech_tokenizer/model.safetensors`
(the speech tokenizer, float32, in PyTorch's layout). Sizes and hashes come from
`https://huggingface.co/api/models/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit?blobs=true`
(`lfs.sha256` for the two weight files) and from the fetched files for the rest; the API's
`blobId` of each fetched file matched its git hash. `Qwen3TTSEntryTests` pins them.

**Code:** `Sources/SpeechSynthesis`, vendored from mlx-audio-swift at `244458d` (MIT, see
`Sources/SpeechSynthesis/Resources/NOTICE.txt`) and corrected against Python mlx-audio 0.5.9,
the implementation Cadence's voice-cloning step 0 measured.

**How it was checked:** `Scripts/make_speech_synthesis_fixture.py` runs Python mlx-audio
0.5.9 on MLX 0.31.1, the core mlx-swift 0.31.6 bundles, with TF32 off. On a 4.8 s clip `say`
speaks: the text tokenizer's ids are identical on a French and English corpus, the speech
tokenizer's codes are identical, the x-vector's cosine is 1.0, the decoder is 122 dB from
Python's, and Python's greedy run replays within bfloat16 rounding. On an M5 Max a release
build speaks 4 s of French in 1.4 s, peaking at 5.1 GB.

**Known gaps** (the 0.5.0 review, 2026-10-14; none fixed yet):

- Cancellation is checked in the generation loop only, not before the reference is encoded, between
  decode chunks or after decoding: a 30 s reference can take over a second to stop in a debug
  build, and a cancel during decoding still returns audio.
- An utterance that ends on its first token comes back as empty audio, not an error.
- The reference is read twice (hashed, then decoded), so a file rewritten between the two reads
  can cache the new take's codes under the old take's hash.
- The 1 to 30 s check runs after the whole file is decoded; an hour-long file is decoded before
  it is refused.
- `MonoAudio` trusts `AVAudioFile.length`, which VBR MP3 and ADTS AAC only estimate: a short
  read throws `.unreadable` on a valid file (M4A is exact; MP3 unverified).
- Decoding more than 300 codes (the chunked path) is never exercised by a test.
- `NOTICE.txt` names Mimi's moshi lineage without moshi's own MIT notice ("Copyright (c) Kyutai").

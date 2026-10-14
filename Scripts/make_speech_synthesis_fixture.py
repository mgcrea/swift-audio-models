"""Generates SpeechSynthesis' fixtures with Python mlx-audio 0.5.9, the reference its Swift
port is checked against (the engine Cadence's voice-cloning step 0 measured), on the pinned
checkpoint mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit @ 50f45ef0. TF32 is off, as the Swift
side runs it.

Offline, read by `swift test` (plain git, binary):
- Fixtures/checkpoint/: the checkpoint's small files, byte for byte: config.json,
  generation_config.json, speech_tokenizer/config.json, tokenizer_config.json, vocab.json,
  merges.txt. The config and tokenizer tests read them.
- Fixtures/tensors.json: every tensor of the two weight files, with its dtype and shape, from
  their safetensors headers: the loader's names and shapes are checked against it offline.
- Fixtures/python/tokenizer.json: a French and English corpus and the ids transformers'
  Qwen2Tokenizer gives each line, the way mlx-audio loads it.
- Fixtures/python/mel-input.f32 and mel.f32: one second of synthetic audio and mlx-audio's
  speaker-encoder mel of it, [frames, 128].
- Fixtures/python/sampling.json and sampling-logits.f32: mlx-audio's greedy `_sample_token`
  on fixed logits, with the cloning path's suppression and repetition penalty.

Live, read only with AUDIO_MODELS_LIVE=1 (Git LFS, Fixtures/live/):
- clip.f32: a reference clip macOS `say` speaks, at 24 kHz as mlx-audio loads it.
- reference.json: its transcript, the speech tokenizer's codes for it, the speaker encoder's
  x-vector, and a greedy run (temperature 0) on a fixed French sentence: each step's 16
  picks and how far each led its runner-up.
- greedy-logits.f32: the logits of every pick of that run, in order: per step, the talker's
  3072 then the code predictor's 15 × 2048.
- decoded.f32: the speech tokenizer's decoder on the clip's codes.

Synthetic, or spoken by `say`: no recording of a person is committed. Raw arrays are
little-endian float32.

Run from the repo root on a Mac with the French voice Thomas (`say -v '?'`):
  uv run --python 3.12 --with 'mlx-audio==0.5.9' --with 'mlx==0.31.1' \
    --with 'transformers==5.19.0' --with 'huggingface_hub==2.2.0' --with 'numpy<2.5' \
    python Scripts/make_speech_synthesis_fixture.py
"""
import os

os.environ["MLX_ENABLE_TF32"] = "0"  # before MLX's first product

import json
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_audio.tts.models.qwen3_tts.qwen3_tts import Model, mel_spectrogram
from mlx_audio.tts.utils import load_model
from mlx_audio.utils import load_audio

REPO = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
COMMIT = "50f45ef0047cde7e84c2ef04326acb8ada2436a7"
ROOT = Path(__file__).resolve().parents[1] / "Tests/SpeechSynthesisTests/Fixtures"
CHECKPOINT, PYTHON, LIVE = ROOT / "checkpoint", ROOT / "python", ROOT / "live"
for folder in (CHECKPOINT / "speech_tokenizer", PYTHON, LIVE):
    folder.mkdir(parents=True, exist_ok=True)

model_path = Path(snapshot_download(REPO, revision=COMMIT))
for name in ["config.json", "generation_config.json", "speech_tokenizer/config.json",
             "tokenizer_config.json", "vocab.json", "merges.txt"]:
    shutil.copyfile(model_path / name, CHECKPOINT / name)


def layout(path):
    """Every tensor's name, dtype and shape, from a safetensors file's header."""
    with open(path, "rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    header.pop("__metadata__", None)
    return {name: {"dtype": t["dtype"], "shape": t["shape"]} for name, t in sorted(header.items())}


json.dump({name: layout(model_path / name)
           for name in ["model.safetensors", "speech_tokenizer/model.safetensors"]},
          open(ROOT / "tensors.json", "w"), indent=0)
model = load_model(str(model_path))


def f32(array, name, folder):
    np.asarray(array, dtype="<f4").tofile(folder / name)


# The tokenizer: French and English, accents composed and decomposed, digits, guillemets
# with the narrow no-break space French typesetting puts inside them, both apostrophes,
# merges starting with '#', the whitespace ICU and onig disagree on, and the ChatML prompt.
corpus = [
    "Il était une fois une petite fille de village, la plus jolie qu'on eût su voir.",
    "« Bonjour ! » dit-elle. « Où vas-tu ? »",
    "« Ça alors ! » s’écria l’ogre, à 23 h 45.",
    "L'été 2026, 1 234 567 enfants ont lu 3,14 livres — en moyenne.",
    "Qu'est-ce que c'est ? C'EST l'œuvre du XIXᵉ siècle : naïve, ambiguë, Noël.",
    "The quick brown fox jumps over the lazy dog. Don't, I'LL, we've, they'd.",
    "#include <stdio.h> ## fin ### \t tab\u000bvertical\u0085next\r\nwindows\n\n  end  ",
    "Emoji 🎻🎶 and CJK 你好，世界 and Ελληνικά.",
    "<|im_start|>assistant\nBonjour.<|im_end|>\n<|im_start|>assistant\n",
    "   leading spaces, trailing spaces   ",
    "",
]
corpus += [unicodedata.normalize("NFD", line) for line in corpus[:5]]
json.dump(
    {"cases": [{"text": line, "ids": model.tokenizer.encode(line)} for line in corpus]},
    open(PYTHON / "tokenizer.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# The speaker encoder's mel, on one second of a chirp over noise.
t = np.arange(24_000) / 24_000
signal = 0.3 * np.sin(2 * np.pi * (200 + 3000 * t) * t)
signal += np.random.default_rng(3).normal(0, 0.02, t.shape)
signal = signal.astype(np.float32)
f32(signal, "mel-input.f32", PYTHON)
f32(np.array(mel_spectrogram(mx.array(signal)))[0], "mel.f32", PYTHON)

# Greedy picks of `_sample_token`, which uses nothing of `self`, on bfloat16 logits as the
# talker's are: suppression of the control codes but end-of-speech, and the 1.5 penalty over
# the last 64 tokens.
rng = np.random.default_rng(11)
vocabulary, eos = 3072, 2150
suppressed = [i for i in range(vocabulary - 1024, vocabulary) if i != eos]
logits, cases = [], []


def case(name, row, history):
    picked = Model._sample_token(
        None, mx.array(row[None, None, :]).astype(mx.bfloat16), temperature=0.0,
        repetition_penalty=1.5, generated_tokens=history or None, suppress_tokens=suppressed)
    logits.append(row)
    cases.append({"name": name, "history": history, "token": int(picked[0, 0])})


base = rng.normal(0, 2, vocabulary).astype(np.float32)
case("plain", base.copy(), [])
row = base.copy(); row[100], row[200] = 9.0, 8.0
case("penalty demotes the leader", row, [100])
row = base.copy(); row[100], row[200] = 9.0, 8.0
case("penalty forgets past 64", row, [100] + list(range(300, 364)))
row = base.copy(); row[2500] = 20.0
case("suppressed code", row, [])
row = base.copy(); row[eos] = 20.0
case("end of speech allowed", row, [])
row = -np.abs(base) - 1; row[100], row[200] = -1.0, -1.2
case("negative leader penalised by multiplying", row, [100])
f32(np.stack(logits), "sampling-logits.f32", PYTHON)
json.dump({"vocabulary": vocabulary, "eos": eos, "repetitionPenalty": 1.5, "cases": cases},
          open(PYTHON / "sampling.json", "w"), indent=1)

# The live reference: a clip `say` speaks, as mlx-audio loads it.
transcript = "Il était une fois, au bord de la mer, une petite fille qui aimait les histoires."
with tempfile.TemporaryDirectory() as tmp:
    wav = Path(tmp) / "clip.wav"
    subprocess.run(["say", "-v", "Thomas", "--file-format=WAVE", "--data-format=LEI16@24000",
                    "-o", str(wav), transcript], check=True)
    clip = load_audio(str(wav), sample_rate=24_000)
mx.eval(clip)
f32(np.array(clip), "clip.f32", LIVE)

codes = model.speech_tokenizer.encode(clip[None, None, :])  # [1, 16, frames]
embedding = model.extract_speaker_embedding(clip)  # [1, 1024]
decoded, lengths = model.speech_tokenizer.decode(codes.transpose(0, 2, 1))
decoded = np.array(decoded[0])[: int(lengths[0])]
f32(decoded, "decoded.f32", LIVE)

# The talker and code predictor at temperature 0, every pick the likeliest. Each pick's
# logits are kept, as the sampler received them, with how far the pick led the runner-up once
# suppression and the repetition penalty were applied: Swift replays these picks and must
# compute the same logits, give or take bfloat16 rounding, and the same pick wherever it was
# not a near tie. (A free run cannot be compared: mlx-swift's Metal kernels round some sums
# one bfloat16 step apart from the wheel's, and a near tie that flips sends the rest of the
# utterance elsewhere.)
records = []


def recording_sample_token(logits, **options):
    picked = Model._sample_token(model, logits, **options)
    row = np.array(logits[0, -1].astype(mx.float32))
    scores = row.copy()
    if options.get("suppress_tokens"):
        scores[options["suppress_tokens"]] = -np.inf
    history = options.get("generated_tokens") or []
    penalty = options.get("repetition_penalty", 1.0)
    for token in set(history[-64:]) if penalty != 1.0 else []:
        scores[token] = scores[token] * penalty if scores[token] < 0 else scores[token] / penalty
    pick = int(picked[0, 0])
    records.append((row, pick, float(scores[pick] - np.max(np.delete(scores, pick)))))
    return picked


greedy_text = "Bonjour, je m'appelle Thomas et je vais vous lire une histoire."
model._sample_token = recording_sample_token
for _ in model.generate(text=greedy_text, ref_audio=clip, ref_text=transcript,
                        lang_code="french", temperature=0.0, max_tokens=24):
    pass
del model._sample_token
groups = 16
assert len(records) % groups == 0, len(records)
f32(np.concatenate([row for row, _, _ in records]), "greedy-logits.f32", LIVE)
picks = [[pick for _, pick, _ in records[i:i + groups]] for i in range(0, len(records), groups)]
margins = [[margin for _, _, margin in records[i:i + groups]]
           for i in range(0, len(records), groups)]

json.dump({
    "transcript": transcript,
    "sampleCount": int(clip.shape[0]),
    "codes": np.array(codes[0]).tolist(),
    "speakerEmbedding": np.array(embedding[0].astype(mx.float32)).tolist(),
    "greedy": {"text": greedy_text, "language": "french", "maxTokens": 24,
               "picks": picks, "margins": margins},
}, open(LIVE / "reference.json", "w"))
print(f"clip {clip.shape[0] / 24_000:.2f} s, {codes.shape[2]} code frames, "
      f"{len(picks)} greedy steps, {len(corpus)} tokenizer lines")

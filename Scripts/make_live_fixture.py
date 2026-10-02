"""Generates the live test's fixture: a synthetic 12 s stereo clip and the stems PyTorch's
htdemucs_6s produces for it through demucs' own `apply_model` (7.8 s segments, 25% overlap,
triangular weights, the last chunk centred in its window, no random shifts), normalised by
the mono mix with the population standard deviation, as vDSP_normalize computes it.
DemucsChunking reimplements apply_model, so the reference has to come from demucs itself: a
loop copied from the Swift would agree with the Swift whatever the Swift gets wrong.
Synthetic so no recording's copyright is committed; the test compares Swift against PyTorch,
so the content only has to be music-like.

Run from the repo root:
  uv run --python 3.12 --with 'torch==2.8.0' --with 'demucs==4.1.0' --with soundfile \
    --with 'numpy<2.5' python apps/apple/Packages/PupitreModels/Scripts/make_live_fixture.py
"""
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

OUT = Path(__file__).resolve().parents[1] / "Tests/PupitreModelsTests/Fixtures/live"
SR, SECONDS, SEG = 44_100, 12, 343_980

rng = np.random.default_rng(1234)
t = np.arange(SR * SECONDS) / SR
beat = 60 / 96
bass = 0.3 * np.sin(2 * np.pi * 55 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * t / (4 * beat)))
chord = sum(0.08 * np.sign(np.sin(2 * np.pi * f * t)) for f in (220.0, 277.18, 329.63))
voice = 0.15 * np.sin(2 * np.pi * (440 + 6 * np.sin(2 * np.pi * 5 * t)) * t)
drums = np.zeros_like(t)
for k in range(int(SECONDS / beat)):
    start = int(k * beat * SR)
    n = int(0.08 * SR)
    drums[start:start + n] += 0.5 * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.015 * SR))
left = bass + chord + voice + drums
right = bass + 0.8 * chord + voice + drums
mix = np.stack([left, right]).astype(np.float32)
mix /= np.abs(mix).max() / 0.8

OUT.mkdir(parents=True, exist_ok=True)
sf.write(OUT / "clip.wav", mix.T, SR, subtype="FLOAT")

torch.set_grad_enabled(False)
x = torch.from_numpy(mix)
mono = x.mean(0)
mean, std = mono.mean(), mono.std(unbiased=False)
x = (x - mean) / std
model = get_model("htdemucs_6s").models[0].eval()
assert int(model.segment * SR) == SEG, model.segment
# shifts=0: demucs' default of one shift offsets the clip by a random amount on every run.
stems = apply_model(model, x[None], shifts=0, split=True, overlap=0.25)[0] * std + mean
for name, stem in zip(model.sources, stems):
    sf.write(OUT / f"{name}.wav", stem.numpy().T, SR, subtype="FLOAT")
print("wrote", sorted(p.name for p in OUT.iterdir()))

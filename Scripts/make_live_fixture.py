"""Generates the live test's fixture: a synthetic 12 s stereo clip and the stems PyTorch's
HTDemucs produces for it with exactly the chunking DemucsSeparator uses (10 s segments, 25%
overlap, triangular weights, normalised by the mono mix). Synthetic so no recording's
copyright is committed; the test compares Swift against PyTorch, so the content only has to
exercise every stem.

Run from the repo root:
  uv run --python 3.11 --with 'torch<2.9' --with 'torchaudio<2.9' --with demucs \
    --with soundfile --with numpy \
    python apps/apple/Packages/PupitreModels/Scripts/make_live_fixture.py
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "docs/spikes/2026-09-25-htdemucs-coreml"))
import convert  # noqa: E402  (RealValuedHTDemucs: the wrapper the Core ML package was made from)
from demucs.pretrained import get_model  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "Tests/PupitreModelsTests/Fixtures/live"
SR, SECONDS, SEG = 44_100, 12, 441_000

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
mean, std = mono.mean(), mono.std()
x = (x - mean) / std
model = get_model("htdemucs").models[0].eval()
model.use_train_segment = False
wrapper = convert.RealValuedHTDemucs(model, SEG).eval()
stride = int(0.75 * SEG)
w = torch.cat([torch.arange(1, SEG // 2 + 1), torch.arange(SEG - SEG // 2, 0, -1)]).float()
w /= w.max()
T = x.shape[1]
acc = torch.zeros(4, 2, T)
wsum = torch.zeros(T)
for off in range(0, T, stride):
    n = min(SEG, T - off)
    chunk = torch.zeros(1, 2, SEG)
    chunk[0, :, :n] = x[:, off:off + n]
    out = wrapper(chunk)[0]
    acc[..., off:off + n] += out[..., :n] * w[:n]
    wsum[off:off + n] += w[:n]
stems = acc / wsum * std + mean
for name, stem in zip(["vocals", "drums", "bass", "other"], stems):
    sf.write(OUT / f"{name}.wav", stem.numpy().T, SR, subtype="FLOAT")
print("wrote", sorted(p.name for p in OUT.iterdir()))

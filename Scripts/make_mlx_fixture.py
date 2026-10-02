"""Generates the MLX network's offline fixture: a tiny, randomly initialised HTDemucs with
htdemucs_6s's architecture (two sources, 8 channels, 3 transformer layers, 0.5 s segments),
its weights exported exactly as the published model's are, and what PyTorch computes with it.

- `model/weights.safetensors`: the export, by docs/models/htdemucs-6s-mlx/export.py, in a
  folder of its own as an installed model is.
- `reference.safetensors`:
  - `chunk` (2, 22050) and `chunk_out` (2, 2, 22050): one normalised segment through the
    network;
  - `clip` (2, 52920) and `clip_out` (2, 2, 52920): 1.2 s through demucs' own
    `apply_model` (split, 25% overlap, no shifts), which DemucsChunking reimplements: four
    chunks, the last two running past the end and so centred in their windows. Calling
    demucs rather than a loop written here is the point: a loop copied from the Swift agrees
    with the Swift whatever the Swift gets wrong.

The layer scales, norms and biases are randomised well away from their initial values, so
every branch (DConv, attention, feed-forward) contributes to the output. With its initial
values of 1e-3 and 1e-4 a wrong branch would hardly show.

Run from the repo root:
  uv run --python 3.12 --with 'torch==2.8.0' --with 'demucs==4.1.0' --with 'mlx==0.32.2' \
    --with 'numpy<2.5' python apps/apple/Packages/PupitreModels/Scripts/make_mlx_fixture.py
"""
import sys
from fractions import Fraction
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from demucs.apply import apply_model
from demucs.htdemucs import HTDemucs

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "docs/models/htdemucs-6s-mlx"))
import export  # noqa: E402  (the published model's exporter)

OUT = Path(__file__).resolve().parents[1] / "Tests/PupitreModelsTests/Fixtures/mlx"
SR = 44_100

torch.manual_seed(0)
model = HTDemucs(
    sources=["a", "b"], channels=8, dconv_mode=3, dconv_comp=4, t_layers=3,
    t_hidden_scale=2.0, segment=Fraction(1, 2), t_dropout=0.0,
).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith(".scale"):
            p.uniform_(0.3, 1.0)
        elif ".norm" in name and name.endswith(".weight"):
            p.uniform_(0.5, 1.5)
        elif name.endswith(".bias"):
            p.normal_(0, 0.05)
segment = int(model.segment * SR)

rng = np.random.default_rng(7)
t = np.arange(int(1.2 * SR)) / SR
tone = 0.4 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 347 * t + 1)
clip = np.stack([tone, 0.8 * tone + 0.1 * np.sin(2 * np.pi * 90 * t)])
clip = (clip + 0.05 * rng.standard_normal(clip.shape)).astype(np.float32)

torch.set_grad_enabled(False)
# One segment, normalised as the caller does.
chunk = (clip[:, :segment] - clip.mean()) / clip.std()
chunk_out = model(torch.from_numpy(chunk)[None])[0].numpy()

# The whole clip as `demucs.separate --shifts 0` runs it: normalised by the mono mix, then
# demucs' own chunking. The standard deviation is the population one, as vDSP_normalize
# computes it, where demucs takes N - 1: the normalisation is the caller's (apply_model never
# sees it), and matching the Swift's keeps this fixture about the chunking and the network.
# shifts=0 because demucs' default of one shift offsets the clip by a random amount on every
# run.
x = torch.from_numpy(clip)
mono = x.mean(0)
mean, std = mono.mean(), mono.std(unbiased=False)
x = (x - mean) / std
total = x.shape[1]
clip_out = (apply_model(model, x[None], shifts=0, split=True, overlap=0.25)[0] * std
            + mean).numpy()

(OUT / "model").mkdir(parents=True, exist_ok=True)
arrays, metadata = export.convert(model, "tiny")
mx.save_safetensors(str(OUT / "model" / "weights.safetensors"), arrays, metadata=metadata)
mx.save_safetensors(str(OUT / "reference.safetensors"), {
    "chunk": mx.array(chunk.astype(np.float32)), "chunk_out": mx.array(chunk_out),
    "clip": mx.array(clip), "clip_out": mx.array(clip_out),
})
print(f"{sum(a.size for a in arrays.values()):,} parameters; segment {segment}; "
      f"output rms {np.sqrt((chunk_out ** 2).mean()):.3f}; clip {total} samples")

"""Separates a clip with PyTorch's htdemucs_6s through demucs' own `apply_model`, to check an
MLX implementation's chunking against: 343,980-sample segments (7.8 s at 44.1 kHz), 25%
overlap, triangular weights, a chunk that runs past the end centred in its window, and no
random shifts (`shifts=0`; demucs' default of one offsets the clip randomly on every run). The
clip is normalised by the mean and population standard deviation of its mono mix first, as
the caller does. Writes one float32 WAV per stem, named after the stem.

Run:
  uv run --python 3.12 --with 'torch==2.8.0' --with 'demucs==4.1.0' --with soundfile \
    --with 'numpy<2.5' python make_reference.py --clip <clip.wav> --out <output dir>
"""
import argparse
from pathlib import Path

import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

SEG = 343_980


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", type=Path, required=True, help="44.1 kHz stereo")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data, sr = sf.read(args.clip, dtype="float32", always_2d=True)
    assert sr == 44_100 and data.shape[1] == 2, f"expected 44.1 kHz stereo, got {sr} Hz"
    torch.set_grad_enabled(False)
    x = torch.from_numpy(data.T.copy())
    mono = x.mean(0)
    mean, std = mono.mean(), mono.std(unbiased=False)
    x = (x - mean) / std

    model = get_model("htdemucs_6s").models[0].eval()
    assert int(model.segment * sr) == SEG, model.segment
    stems = apply_model(model, x[None], shifts=0, split=True, overlap=0.25)[0] * std + mean

    args.out.mkdir(parents=True, exist_ok=True)
    for name, stem in zip(model.sources, stems):
        sf.write(args.out / f"{name}.wav", stem.numpy().T, sr, subtype="FLOAT")


if __name__ == "__main__":
    main()

"""Exports Meta's htdemucs_6s weights for an MLX implementation of HTDemucs: one safetensors
file, float32, keyed by the PyTorch state_dict names, with every convolution already in MLX's
channel-last layout.

- Conv1d (O, I, K) -> (O, K, I); Conv2d (O, I, H, W) -> (O, H, W, I).
- ConvTranspose1d (I, O, K) -> (O, K, I); ConvTranspose2d (I, O, H, W) -> (O, H, W, I).
- `freq_emb.embedding.weight` is written as `freq_emb`, pre-multiplied by the embedding's
  scale (10) and the model's `freq_emb_scale` (0.2): the value the forward pass adds.
- Everything else (linear layers, attention in_proj, norms, layer scales) is as in PyTorch.

The metadata records the stem order, the segment length and the sample rate.

Run:
  uv run --python 3.12 --with 'torch==2.8.0' --with 'demucs==4.1.0' --with 'mlx==0.32.2' \
    --with 'numpy<2.5' python export.py --out htdemucs_6s.safetensors
"""
import argparse

import mlx.core as mx
import numpy as np
import torch
from demucs.pretrained import get_model

LAYOUTS = {
    torch.nn.Conv1d: (0, 2, 1),
    torch.nn.Conv2d: (0, 2, 3, 1),
    torch.nn.ConvTranspose1d: (1, 2, 0),
    torch.nn.ConvTranspose2d: (1, 2, 3, 0),
}


def convert(model, name: str):
    """The arrays and metadata to save for `model`, a demucs `HTDemucs` in eval mode."""
    permutations = {
        f"{module_name}.weight": LAYOUTS[type(module)]
        for module_name, module in model.named_modules() if type(module) in LAYOUTS
    }
    arrays = {}
    for key, value in model.state_dict().items():
        a = value.detach().float().numpy()
        if key in permutations:
            a = a.transpose(permutations[key])
        if key == "freq_emb.embedding.weight":
            key, a = "freq_emb", a * model.freq_emb.scale * model.freq_emb_scale
        arrays[key] = mx.array(np.ascontiguousarray(a))
    metadata = {
        "format": "pupitre-htdemucs-mlx",
        "version": "1",
        "model": name,
        "sources": ",".join(model.sources),
        "segment": str(int(model.segment * model.samplerate)),
        "samplerate": str(model.samplerate),
    }
    return arrays, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="htdemucs_6s")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = get_model(args.model).models[0].eval()
    arrays, metadata = convert(model, args.model)
    mx.save_safetensors(args.out, arrays, metadata=metadata)
    print(f"{len(arrays)} tensors, {sum(a.size for a in arrays.values()):,} parameters, "
          f"sources {model.sources}, segment {metadata['segment']}")


if __name__ == "__main__":
    main()

---
license: mit
library_name: mlx
tags: [audio, source-separation, demucs, mlx]
---

# HTDemucs 6-stem, MLX weights

Meta's Hybrid Transformer Demucs (`htdemucs_6s`: drums, bass, other, vocals, guitar, piano)
as one float32 safetensors file for an MLX implementation of the network, made for Pupitre.
There is no code here to run the model: the file holds weights only, for a port of demucs
4.1.0's `HTDemucs.forward`.

## Files

- `htdemucs_6s.safetensors`: 525 tensors, 27,414,996 parameters, 109,714,420 bytes.
- `export.py`: writes that file from the `demucs` package's pretrained model.
- `make_reference.py`: separates a clip with the original PyTorch model through the chunking
  below, to check an implementation against.
- `ATTRIBUTION.md`: the credit the weights' licence asks for. The weights are by Meta
  Platforms, Inc., under the MIT licence.

## Layout

- **Keys** are the PyTorch `state_dict` names (`encoder.0.conv.weight`,
  `crosstransformer.layers.1.cross_attn.in_proj_weight`, and so on).
- **Convolutions are channel-last**, as MLX's `conv1d`, `conv2d` and their transposes take
  them:

  | PyTorch module | PyTorch shape | Stored shape |
  |---|---|---|
  | Conv1d | (O, I, K) | (O, K, I) |
  | Conv2d | (O, I, H, W) | (O, H, W, I) |
  | ConvTranspose1d | (I, O, K) | (O, K, I) |
  | ConvTranspose2d | (I, O, H, W) | (O, H, W, I) |

- **`freq_emb`** replaces `freq_emb.embedding.weight`. It is pre-multiplied by the
  embedding's scale (10) and `freq_emb_scale` (0.2), so it is exactly what the forward pass
  adds after the first frequency encoder.
- **Everything else is as in PyTorch:** linear layers (y = x·Wᵀ + b), attention `in_proj`,
  norms and layer scales.
- **The metadata** records `sources` (the output order, as above), `segment` (343980 samples,
  7.8 s) and `samplerate` (44100).

## Running it

Separate a song in 7.8 s segments, as demucs' `apply_model(split=True, overlap=0.25,
shifts=0)` does:

1. Normalise the whole song by the mean and standard deviation of its mono mix.
2. Cut 343,980-sample chunks with a 25% overlap. A chunk that runs past the end of the song
   is centred in its 343,980-sample window: the window starts half the shortfall early, on
   real audio, is zero-padded only past the song's end, and the chunk's samples are read
   back from the middle of the output.
3. Weight each chunk's output with a triangle, from its start: a short chunk takes only
   the rising first part.
4. Divide by the summed weights and de-normalise.

On Apple GPUs with neural accelerators (M5 and later), MLX runs float32 matrix products as
TF32 by default. That costs this model most of its accuracy: about 23 dB against PyTorch
instead of 86 dB. Set `MLX_ENABLE_TF32=0` in the environment before the process's first MLX
operation.

## How it was checked

A Swift MLX implementation (mlx-swift 0.31.6, TF32 off) separated "Je suis" (BigFlo & Oli,
4:01, 44.1 kHz stereo), and `make_reference.py` separated the same song. Each stem was then
compared by signal-to-noise ratio, taking the PyTorch stem as the reference:

| Stem | Level (dBFS) | SNR (dB) |
|---|---|---|
| drums | -19.5 | 121.2 |
| bass | -34.1 | 100.9 |
| other | -23.0 | 109.6 |
| vocals | -16.6 | 120.7 |
| guitar | -29.3 | 102.0 |
| piano | -24.9 | 111.2 |

On an M5 Max (macOS 27.0), the whole song separates in 4.6 s. The output was bit-identical
from run to run, and under a concurrent GPU load.

These figures were measured with an earlier `make_reference.py` which, like the Swift of
the time, put the last chunk at the start of its window and zero-padded the rest, rather
than calling demucs' `apply_model`. They measure the network, which that does not change;
the chunking the two sides shared was not demucs' own.

## Reproducing the export

```bash
uv run --python 3.12 --with 'torch==2.8.0' --with 'demucs==4.1.0' --with 'mlx==0.32.2' \
  --with 'numpy<2.5' python export.py --out htdemucs_6s.safetensors
uv run --python 3.12 --with 'torch==2.8.0' --with 'demucs==4.1.0' --with soundfile \
  --with 'numpy<2.5' python make_reference.py --clip <clip.wav> --out <output dir>
```

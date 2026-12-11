"""Generates the live fixture for SpeechSynthesis' segmented decoder from Qwen's own PyTorch
speech tokenizer (qwen_tts, Qwen3-TTS-Tokenizer-12Hz), not from another port: its decoder
attends through a 72-code sliding window on every layer, which mlx-audio does not, so only
codes longer than the window tell the two apart.

Writes (Git LFS, read only with AUDIO_MODELS_LIVE=1):
- Fixtures/live/long-codes.json: the tokenizer's codes for a ~13 s clip `say -v Thomas`
  speaks, [16][frames], well past the window.
- Fixtures/live/long-decoded.f32: the reference decoder on those codes in one pass
  (`decoder(codes)`, not `chunked_decode`), little-endian float32 at 24 kHz.

Synthetic, spoken by `say`: no recording of a person is committed. Runs on the CPU in
float32. Needs a checkout of https://github.com/QwenLM/Qwen3-TTS (QWEN_TTS_SRC) and an
environment with torch and transformers 4.57 (the 2026-12-11 run used torch 2.14.1). From the
repo root:
  QWEN_TTS_SRC=…/Qwen3-TTS python Scripts/make_speech_decoder_fixture.py
"""

import json
import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.environ["QWEN_TTS_SRC"])
from huggingface_hub import snapshot_download  # noqa: E402
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (  # noqa: E402
    Qwen3TTSTokenizerV2Model,
)

LIVE = Path("Tests/SpeechSynthesisTests/Fixtures/live")
TEXT = (
    "Il était une fois, dans un petit village au bord de la mer, un vieux pêcheur qui "
    "racontait chaque soir des histoires aux enfants. Il parlait des tempêtes, des baleines "
    "et des îles lointaines, et personne ne savait jamais ce qui était vrai."
)

folder = snapshot_download("Qwen/Qwen3-TTS-Tokenizer-12Hz")
model = Qwen3TTSTokenizerV2Model.from_pretrained(folder, torch_dtype=torch.float32).eval()

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "clip.wav"
    subprocess.run(
        ["say", "-v", "Thomas", "--file-format=WAVE", "--data-format=LEI16@24000",
         "-o", str(path), TEXT],
        check=True,
    )
    with wave.open(str(path)) as clip:
        assert clip.getframerate() == 24_000 and clip.getnchannels() == 1
        samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype="<i2")
audio = torch.from_numpy(samples.astype(np.float32) / 32768.0)

with torch.no_grad():
    codes = model.encode(audio[None], padding_mask=torch.ones(1, audio.numel(), dtype=torch.long))
    codes = codes.audio_codes[0].transpose(0, 1)[None]  # [1, 16, frames]
    assert codes.shape[-1] > 2 * model.config.decoder_config.sliding_window, codes.shape
    decoded = model.decoder(codes)[0, 0]

(LIVE / "long-codes.json").write_text(json.dumps(codes[0].tolist()))
decoded.numpy().astype("<f4").tofile(LIVE / "long-decoded.f32")
print(f"{codes.shape[-1]} codes, {decoded.numel() / 24_000:.2f} s decoded")

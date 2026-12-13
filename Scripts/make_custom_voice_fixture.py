"""Writes the CustomVoice live fixtures: the talker's prefill for one sentence, as Python
mlx-audio 0.6.10 builds it (`_prepare_generation_inputs`), for LiveCustomVoiceTests to compare
with Swift's prompt on the real weights. Three cases: Ryan in French (a language token), Eric
in automatic (his dialect in the language token's place) and Ryan in automatic (no language
token, one position shorter).

    uv venv -p 3.12 /tmp/mlx-audio && uv pip install -p /tmp/mlx-audio/bin/python mlx-audio==0.6.10
    /tmp/mlx-audio/bin/python Scripts/make_custom_voice_fixture.py

Reads mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit at the entry's revision from Hugging
Face's cache (downloading it if absent). Writes, per case, Tests/SpeechSynthesisTests/Fixtures/
live/<name>.f32 (float32, [positions, 1024]) and <name>.json (the text, voice, language and
shape).
"""
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model

REPO = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
REVISION = "049ef77fe8816b536193c0c25f9a214d17921282"
TEXT = "Le lancement est fixé au quinze janvier, si les tests de paiement sont prêts."
CASES = [
    ("customvoice-prefill", "ryan", "french"),
    ("customvoice-prefill-eric-auto", "eric", "auto"),
    ("customvoice-prefill-ryan-auto", "ryan", "auto"),
]
OUT = Path(__file__).resolve().parent.parent / "Tests/SpeechSynthesisTests/Fixtures/live"

from huggingface_hub import snapshot_download

model = load_model(snapshot_download(REPO, revision=REVISION))
OUT.mkdir(parents=True, exist_ok=True)
for name, voice, language in CASES:
    inputs, _, _ = model._prepare_generation_inputs(text=TEXT, language=language, speaker=voice)
    array = np.array(inputs.astype(mx.float32))[0]
    array.astype("<f4").tofile(OUT / f"{name}.f32")
    json.dump(
        {"text": TEXT, "voice": voice, "language": language, "shape": list(array.shape)},
        open(OUT / f"{name}.json", "w"), indent=2)
    print(name, array.shape)

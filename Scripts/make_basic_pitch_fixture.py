"""Generates NoteTranscription's fixture: a synthetic 8 s mono clip at 22.05 kHz, and what
Basic Pitch 0.4.0 makes of it through its own code. That is the model's unwrapped frame and
onset activations (Core ML on the CPU, as basic_pitch.inference runs it), and the notes
note_creation turns them into with the package's defaults (onset 0.5, frame 0.3, minimum note
80 ms, inferred onsets, the melodia pass), before pitch bends. Synthetic, so no recording's
copyright is committed: the test compares Swift against Python, so the clip only has to
sound like notes.

Run from the repo root:
  uv run --python 3.11 --with 'basic-pitch==0.4.0' --with 'coremltools==9.0' \
    --with 'setuptools<81' python Scripts/make_basic_pitch_fixture.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

import basic_pitch
from basic_pitch import note_creation as nc
from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP
from basic_pitch.inference import Model, run_inference

OUT = Path(__file__).resolve().parents[1] / "Tests/NoteTranscriptionTests/Fixtures/basic-pitch"
OUT.mkdir(parents=True, exist_ok=True)
SR = AUDIO_SAMPLE_RATE

clip = np.zeros(int(SR * 8.0), dtype=np.float64)


def tone(midi, start, duration, amplitude):
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    n = int(duration * SR)
    t = np.arange(n) / SR
    envelope = np.exp(-3.0 * t) * np.minimum(1.0, t / 0.005)
    wave = sum((0.6**h) * np.sin(2 * np.pi * f0 * (h + 1) * t) for h in range(4))
    s = int(start * SR)
    clip[s : s + n] += amplitude * envelope * wave


# A C major chord, a melody over a held bass, a repeated note, then silence.
for m in (60, 64, 67):
    tone(m, 0.25, 1.5, 0.25)
tone(36, 2.0, 3.0, 0.3)
for i, m in enumerate((72, 74, 76, 77, 79, 77, 76, 74)):
    tone(m, 2.0 + 0.35 * i, 0.3, 0.3)
for i in range(4):
    tone(69, 5.2 + 0.25 * i, 0.2, 0.3)
clip += np.random.default_rng(7).normal(0, 1e-4, clip.shape)
clip = (clip / np.max(np.abs(clip)) * 0.8).astype(np.float32)
clip.tofile(OUT / "clip.f32")
wavfile.write(OUT / "clip.wav", SR, clip)  # librosa reads it back unchanged: same rate

model_path = Path(basic_pitch.__file__).parent / "saved_models/icassp_2022/nmp.mlpackage"
output = run_inference(OUT / "clip.wav", Model(model_path))
(OUT / "clip.wav").unlink()
frames = output["note"].astype(np.float32)
onsets = output["onset"].astype(np.float32)
frames.tofile(OUT / "note.f32")
onsets.tofile(OUT / "onset.f32")

min_note_frames = int(np.round(80 / 1000 * (SR / FFT_HOP)))
notes = nc.output_to_notes_polyphonic(
    frames.copy(), onsets.copy(), onset_thresh=0.5, frame_thresh=0.3,
    min_note_len=min_note_frames, infer_onsets=True, max_freq=None, min_freq=None,
    melodia_trick=True,
)
times = nc.model_frames_to_time(frames.shape[0])
rows = sorted(
    [int(s), int(e), int(p), float(a), float(times[s]), float(times[e])] for s, e, p, a in notes
)
json.dump(
    {"frameCount": int(frames.shape[0]), "minNoteFrames": min_note_frames, "notes": rows},
    open(OUT / "notes.json", "w"), indent=1,
)
print(f"{frames.shape[0]} frames, {len(rows)} notes, pitches {sorted({r[2] for r in rows})}")

# Dense random activations: thousands of notes, most found by the melodia pass, so the
# decoder's search for the loudest energy left is checked far beyond what the clip asks.
rng = np.random.default_rng(4)
n = 600
dense_frames = (rng.random((n, 88)) ** 3).astype(np.float32)
dense_frames[rng.random((n, 88)) < 0.5] = 0
dense_onsets = (rng.random((n, 88)) ** 6).astype(np.float32)
dense_frames.tofile(OUT / "dense-note.f32")
dense_onsets.tofile(OUT / "dense-onset.f32")
dense = nc.output_to_notes_polyphonic(
    dense_frames.copy(), dense_onsets.copy(), onset_thresh=0.5, frame_thresh=0.3,
    min_note_len=min_note_frames, infer_onsets=True, max_freq=None, min_freq=None,
    melodia_trick=True,
)
dense_rows = sorted([int(s), int(e), int(p), float(a)] for s, e, p, a in dense)
json.dump({"frameCount": n, "notes": dense_rows}, open(OUT / "dense-notes.json", "w"))
print(f"dense: {n} frames, {len(dense_rows)} notes")

# Basic Pitch

Spotify's Basic Pitch (ICASSP 2022), Apache 2.0, as `ModelEntry.basicPitch`. Not published
on Hugging Face: at 272 KB it ships inside `Sources/NoteTranscription/Resources`, so no app
downloads it.

**Source:** `basic_pitch/saved_models/icassp_2022/nmp.mlpackage` in the `basic-pitch==0.4.0`
wheel on PyPI, copied byte for byte, with the wheel's `LICENSE` and `NOTICE` beside it.
`BasicPitchEntryTests` pins each file's size and SHA-256.

**Input:** `input_2`, float32 `[1, 43844, 1]`: 2 s of mono at 22.05 kHz, less one hop.
**Outputs:** float32, `[1, 172, 264]` contours (`Identity`, unused: no pitch bends),
`[1, 172, 88]` frames (`Identity_1`) and `[1, 172, 88]` onsets (`Identity_2`).

The Swift port of the post-processing is checked against basic-pitch's own Python on
`Tests/NoteTranscriptionTests/Fixtures/basic-pitch`, made by
`Scripts/make_basic_pitch_fixture.py`.

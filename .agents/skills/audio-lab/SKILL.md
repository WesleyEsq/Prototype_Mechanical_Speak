---
name: audio-lab
description: >-
  Acoustic analysis, spectrogram visualization, A/B comparison, parameter sweep
  generation, and WAV slicing for Mechanical_Speak using tools/audio-lab/audio_lab.py.
  Use whenever modifying DSP code, tuning voice presets, diagnosing audio artifacts
  (clicks, static, muffling, loudness imbalance), or preparing audition clips for the user.
---

# Audio Lab Workflow (`tools/audio-lab`)

Use `python3 tools/audio-lab/audio_lab.py` to inspect synthesized audio objectively and visually before presenting renders to the user. Always write outputs strictly inside git-ignored `artifacts/` (`NFR-04`).

## Core Rules

1. **Never rely on waveform diff alone.** A tiny pitch shift causes a huge time-domain diff with zero timbre change. Always verify timbre edits with `inspect`, `compare`, and a visually inspected `spectrogram` PNG.
2. **Always open rendered PNGs with `read_file`.** Look directly for:
   - Vertical bright lines across all frequencies → clicks or sub-block step discontinuities.
   - Uniform gray fog across `2.5–8 kHz` unrelated to formants → detached white-noise static.
   - Missing upper formants or overly dark vowels → excessive rolloff or unbalanced gain.
3. **Prefer `sweep` sheets when tuning subjective knobs.** Rather than guessing one value and asking the user to audition repeatedly, render 3–5 values back-to-back with `--beep` so the user can pick the best step in one listen.

## Standard Procedures

### Diagnose a Render
```bash
python3 tools/audio-lab/audio_lab.py inspect artifacts/<clip>.wav
python3 tools/audio-lab/audio_lab.py spectrogram artifacts/<clip>.wav --out artifacts/<clip>.png
```
Then open `artifacts/<clip>.png` with `read_file`. Check:
- `edge/interior` click ratio should stay `<= 1.35x`.
- `clipped_samples` should be `0`, `peak` safely `< 0.95`.
- On voiced vowels, `HNR` should be healthy (`> 10 dB` for clean presets) and `flatness(2.5-8k)` should not spike into flat white-noise fog unless high breathiness is explicitly intended.

### Verify an A/B Change or Preset Contrast
```bash
python3 tools/audio-lab/audio_lab.py compare artifacts/<before>.wav artifacts/<after>.wav --out artifacts/<diff>.png
```
Open `artifacts/<diff>.png` with `read_file` to inspect the signed `B - A` spectral diff panel alongside the printed 5-band dB deltas.

### Build a 1-Play Parameter Sweep for the User
Rebuild release `ms_cli` first if Rust code changed (`cargo build --release -p ms_cli`), or pass `--rebuild`:
```bash
python3 tools/audio-lab/audio_lab.py sweep \
  --phones "k o N\\ n i tS i w a" \
  --param clarity \
  --values "0.2,0.5,0.75,1.0" \
  --beep \
  --out artifacts/sweep_clarity.wav \
  --png artifacts/sweep_clarity.png
```
Inspect `artifacts/sweep_clarity.png` with `read_file`, then point the user to `artifacts/sweep_clarity.wav` with the step table.

### Isolate an Artifact or Corpus Segment
```bash
python3 tools/audio-lab/audio_lab.py slice artifacts/<clip>.wav --start-ms 200 --end-ms 450 --out artifacts/slice.wav
```

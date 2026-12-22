# `tools/audio-lab`

Lightweight, zero-virtualenv Python CLI for acoustic diagnostics, spectrogram visualization, A/B comparisons, parameter sweep audition sheets, and WAV slicing during Mechanical_Speak development.

- **Dependencies:** Python 3 stdlib + `numpy` + `Pillow` (`PIL`).
- **Workspace hygiene:** Always write temporary WAVs and PNGs inside git-ignored `artifacts/scratch/` (`NFR-04`), reusing slot names (`check`, `before`, `after`, `sweep`, `slice`) and pruning when done.

## Subcommands

```bash
# 1. Inspect levels, F0, HNR, spectral flatness, 5-band dB, and 2.5 ms sub-block clicks
python3 tools/audio-lab/audio_lab.py inspect artifacts/scratch/check.wav

# 2. Render waveform + log-STFT spectrogram PNG (with 5-band gridlines)
python3 tools/audio-lab/audio_lab.py spectrogram artifacts/scratch/check.wav --out artifacts/scratch/check.png

# 3. Compare two renders quantitatively + render A / B / Diff PNG
python3 tools/audio-lab/audio_lab.py compare artifacts/scratch/before.wav artifacts/scratch/after.wav --out artifacts/scratch/diff.png

# 4. Generate a single concatenated parameter-sweep WAV (+ PNG) for 1-play auditioning
python3 tools/audio-lab/audio_lab.py sweep \
  --phones "k o N\\ n i tS i w a" \
  --param breathiness \
  --values "0.0,0.15,0.35,0.60" \
  --extra "--preset soft" \
  --beep \
  --out artifacts/scratch/sweep.wav \
  --png artifacts/scratch/sweep.png

# 5. Slice an individual syllable or clip window
python3 tools/audio-lab/audio_lab.py slice artifacts/scratch/check.wav --start-ms 200 --end-ms 450 --out artifacts/scratch/slice.wav
```

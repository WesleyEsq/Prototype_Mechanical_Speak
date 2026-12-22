# `tools/audio-lab`

Lightweight, zero-virtualenv Python CLI for acoustic diagnostics, spectrogram visualization, A/B comparisons, parameter sweep audition sheets, and WAV slicing during Mechanical_Speak development.

- **Dependencies:** Python 3 stdlib + `numpy` + `Pillow` (`PIL`).
- **Workspace hygiene:** Always write generated WAVs and PNGs inside git-ignored `artifacts/` (`NFR-04`).

## Subcommands

```bash
# 1. Inspect levels, F0, HNR, spectral flatness, 5-band dB, and 2.5 ms sub-block clicks
python3 tools/audio-lab/audio_lab.py inspect artifacts/m1_3_robotic.wav

# 2. Render waveform + log-STFT spectrogram PNG (with 5-band gridlines)
python3 tools/audio-lab/audio_lab.py spectrogram artifacts/m1_3_robotic.wav --out artifacts/robotic.png

# 3. Compare two renders quantitatively + render A / B / Diff PNG
python3 tools/audio-lab/audio_lab.py compare artifacts/m1_3_neutral.wav artifacts/m1_3_robotic.wav --out artifacts/diff.png

# 4. Generate a single concatenated parameter-sweep WAV (+ PNG) for 1-play auditioning
python3 tools/audio-lab/audio_lab.py sweep \
  --phones "k o N\\ n i tS i w a" \
  --param breathiness \
  --values "0.0,0.15,0.35,0.60" \
  --extra "--preset soft" \
  --beep \
  --out artifacts/sweep_breathiness.wav \
  --png artifacts/sweep_breathiness.png

# 5. Slice an individual syllable or clip window
python3 tools/audio-lab/audio_lab.py slice artifacts/m1_3_robotic.wav --start-ms 200 --end-ms 450 --out artifacts/syllable.wav
```

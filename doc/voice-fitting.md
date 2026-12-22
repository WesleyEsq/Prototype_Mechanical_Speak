# Stepwise Voice Fitting Pipeline — Mechanical_Speak

- **Covers:** `REQ-04`, `REQ-05`, `NFR-02`, `NFR-04`, `NFR-06`
- **Parent:** `doc/srs.md`

## 1. Pipeline Overview & Native Corpus Format
`ms_fitter` (Phase 3) executes 5 discrete, resumable stages (`REQ-04`). It supports **one clean native input format** (`corpus.json` + mono WAVs)—no `oto.ini` or Praat `TextGrid` parsers live inside core crates (optional one-off converter scripts may live outside the workspace later).

All raw audio and intermediate checkpoints stay strictly inside git-ignored `artifacts/` (`NFR-04`):

```text
artifacts/projects/<voice_slug>/
├── corpus.json            # Single native input manifest (WAVs + X-SAMPA segment timings)
├── project.json           # Base lang, lsp_order, stage completion hashes
├── stage1_manifest.json   # Validated/resampled WAV cache index & SNR/clipping report
├── stage2_segments.json   # Refined onset/steady/release boundaries + user locks
├── stage3_features.bin    # F0, 5-band aperiodicity, smoothed log-envelope, LSP frames
├── stage4_model.msv.json  # Fitted speaker timbre, 56 phone LSPs, coarticulation, presets
└── export/<voice_id>.msv.json  # Standalone audio-free model (<= 512 KB typical)
```

Re-running stage `N` invalidates only stages `> N` unless manual user overrides exist (preserved by clip/segment ID).

### Native `corpus.json` Schema
```json
{
  "format": "ms_corpus",
  "version": 1,
  "base_lang": "ja",
  "sample_rate": 24000,
  "clips": [
    {
      "id": "clip_001",
      "wav": "wav/a_i_u.wav",
      "segments": [
        { "phone": "a", "start_ms": 40.0, "end_ms": 260.0 },
        { "phone": "i", "start_ms": 260.0, "end_ms": 490.0 },
        { "phone": "u", "start_ms": 490.0, "end_ms": 720.0 }
      ]
    }
  ]
}
```
- Optional segment fields: `steady_start_ms`, `steady_end_ms`, `user_locked` (`bool`).
- All `phone` labels use the exact 56 ASCII X-SAMPA symbols from `doc/model-format.md`.
- **Merged multilingual corpora:** A single `corpus.json` may reference clips from multiple compatible voicebank datasets of the same speaker (e.g., Japanese `adachi_rei_3.5.0` + community English `AdachiRei_EN`) so core `en`/`ja`/`es` phonemes are fitted directly as `observed: true`, reducing reliance on cross-lingual prior warping.

## 2. Fitting Stages (`REQ-04`)

### Stage 1 — Native Corpus Import & Conditioning
- Validates `corpus.json` (`format == "ms_corpus"`, `version == 1`, valid X-SAMPA phone symbols, non-negative ordered timestamps inside clip duration).
- Accepts mono WAV (`16-bit`/`24-bit` PCM or `32-bit` float, `16–48 kHz`), resamples internally to the project's configured `sample_rate` (`24000` or `48000` Hz), removes DC offset, peak-normalizes to `-1 dBFS`, and flags clipped (`> 0.5%` saturated samples) or low-SNR (`< 18 dB`) clips.

### Stage 2 — Boundary Refinement
- Refines segment boundaries using `5 ms`-hop RMS energy, zero-crossing rate, and spectral flux (for plosive bursts / fricative onsets).
- Splits each segment into `(onset_ms, steady_start_ms, steady_end_ms, release_ms)` and honors `user_locked: true` overrides from the IDE.

### Stage 3 — Pitch-Adaptive Envelope, LSP & 5-Band Aperiodicity Extraction
Analyzes Hann-windowed frames (`5 ms` hop; window length `>= 25 ms` or `>= 3` pitch periods for low `F0`, zero-padded FFT `>= 1024`–`2048` @ `24 kHz` / doubled @ `48 kHz` for clean harmonic resolution) **without fragile formant root-finding or Viterbi tracking**:
1. **Pitch & Voicing:** YIN estimator (`60–800 Hz`) extracting `F0(t)`, periodicity confidence, jitter/shimmer, and voicing probability.
2. **Harmonic-Safe Smoothed Spectral Envelope:** Pre-emphasis (`1 - 0.90 z^-1`, stored as `deemph_coeff` and paired with flat/differentiated synthesis excitation) →
   - *Voiced frames:* pitch-adaptive **True Envelope / cepstral-liftered log-spectrum** (prevents high-`F0` female/synthetic voices like Adachi Rei from locking onto individual harmonics!).
   - *Unvoiced frames (fallback):* direct windowed autocorrelation LPC with bandwidth expansion (`γ = 0.992`).
3. **Envelope → Autocorrelation → LPC → LSP:** Inverse FFT of the smoothed power envelope yields regularized autocorrelation → Levinson-Durbin solves all-pole LPC (`order = 24` @ `24 kHz`, `28–32` @ `48 kHz`) with gentle bandwidth expansion (`γ = 0.992`) → Chebyshev/bisection root-finding converts `A(z)` to strictly ordered **LSP angles** `ω[0..M]`.
4. **5-Band Aperiodicity:** Compares harmonic comb energy against residual energy across the perceptual 5-band scale (edges anchored at `[1000, 2500, 4500, 7500] Hz`; Band 4 extends to Nyquist) to produce `aperiodicity[0..5]` per frame. At high `F0` (`400–500 Hz`), Band 0 uses the zero-padded FFT to separate its ~2 harmonics reliably.
5. **Timbre & Pure-Synthetic Profile:** Estimates average spectral tilt, voiced pulse openness, upper harmonic rolloff corner (`harmonic_rolloff_hz`), and persistent narrowband chassis/comb peaks from voiced residuals. Pure additive/sine-derived voices (high periodicity, low crest, clean upper rolloff) receive **restrained** default metallic/comb/quantize seeds (`default_pitch_quantize <= 0.15`, `default_metallic_resonance ~ 0.18–0.28`, damped comb, low `chassis_mix`) so their natural harmonic purity and deep vowel canyons stay intact instead of being drowned in comb-filter ringing.

### Stage 4 — Phone Aggregation, Cross-Lingual Warp & Optional AbS Polish
1. **Speaker Timbre Fit:** Computes robust medians across voiced segments for `f0_mean_hz`, `spectral_tilt`, `harmonic_rolloff_hz`, restrained metallic seeds, pitch-adaptive `register` defaults (anchored at `f0_mean_hz` with high/low core stabilization), charismatic `prosody` defaults, and an optimal global **vocal-tract warp** `tract_warp ∈ [-0.35, +0.35]` minimizing spectral distance between observed vowels and canonical priors.
2. **Observed Phones (`observed: true`):** Aggregates steady-region **LSP vectors** (robust component-wise median—guaranteed strictly ordered after sorting/spacing clamp!) and 5-band `aperiodicity` medians; optionally captures `lsp_glide` for diphthongs and performs a lightweight bounded refinement pass through `ms_engine` to minimize log-spectral distortion (LSD) between synthesized and reference audio.
3. **Unobserved / Cross-Lingual Phones (`observed: false`, `REQ-05`):** Projects canonical prior LSP vectors through the fitted bilinear `tract_warp` (`doc/synthesis-dsp.md` §4.2), ensuring a single-language corpus (or partial multilingual corpus) speaks `en`, `ja`, and `es` cleanly.
4. **Coarticulation & Personality Presets:** Measures manner-class transition times (`manner_tau_ms`), saves up to `4096` sparse diphone midpoint LSPs from frequent CV/VC pairs, and exports the full charismatic preset bank (`neutral`, `expressive`, `cheerful_high`, `cool_low`, `deadpan`, `soft`, `singing`, `robotic`).

### Stage 5 — Audit & `.msv.json` Export
- Synthesizes built-in `en`, `ja`, and `es` audit phrases through `ms_engine`, checking zero `NaN`/clipping and stable energy bounds.
- Writes standalone `.msv.json` (`doc/model-format.md`), verifying size `<= 2 MB` (`NFR-02`) and zero embedded file paths or PCM data (`REQ-05`, `NFR-04`).

## 3. Synthetic Round-Trip Verification (`NFR-06`)
Offline `cargo test -p ms_fitter` suite (runs with `artifacts/` empty):
1. Construct a ground-truth `VoiceModel` with known `tract_warp` (e.g. `-0.14`) and distinct vowel/consonant LSP envelopes.
2. Render synthetic mono WAV clips + a native `corpus.json` manifest in memory via `ms_engine`.
3. Run Stages 1 → 5 of `ms_fitter`.
4. Assert zero errors/NaNs, low log-spectral distortion (LSD) between fitted and ground-truth envelopes on observed vowels, recovered `tract_warp` within `±0.06`, and valid `.msv.json` round-trip export.

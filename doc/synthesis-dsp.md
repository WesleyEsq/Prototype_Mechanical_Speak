# Modern LSP/LPC Source-Filter DSP — Mechanical_Speak

- **Covers:** `REQ-01`, `REQ-02`, `REQ-03`, `REQ-07`, `NFR-01`, `NFR-05`, `NFR-06`
- **Parent:** `doc/srs.md`

## 1. Design Philosophy: Pleasant + Mechanical (No Neural Net)
Classic 1980s LPC sounds harsh and muffled because it uses raw impulse trains, binary voiced/unvoiced switches, and unshaped filters. **Mechanical_Speak** uses **modern non-neural speech codec techniques** (inspired by CELP/SILK and WORLD-style parametric vocoders) paired with controllable Adachi Rei–style metallic coloration:

1. **LSP (Line Spectral Pairs) vocal-tract filter** — guaranteed stable, smooth interpolation across phonemes, captures realistic vocal-tract curves of high-pitched synthetic voicebanks.
2. **5-band mixed excitation** — blends periodic harmonic pulse/saw energy with shaped noise **independently per frequency band**, keeping vowels crisp while giving consonants and breath natural air.
3. **Adaptive spectral postfilter** — subtle CELP-style formant sharpening + tilt correction that removes LPC "muffle" and makes speech genuinely nice to listen to.
4. **Consonant-safe metallic stage** — keytracked comb and subtle chassis resonance are automatically ducked on unvoiced/transient phones so speech stays crisp and intelligible.

## 2. Framing & Control Rates
- **Audio rates:** `24_000 Hz` default (`480` samples / `20 ms` frame) or `48_000 Hz` (`960` samples / `20 ms` frame), matching Opus native framing with zero resampling.
- **Sub-frame control rate:** LSP interpolation, LSP→LPC conversion, excitation gains, and band aperiodicities update every `2.5 ms` (`60` samples @ `24 kHz`, 8 sub-blocks per frame) with linear parameter ramping to eliminate zipper noise while keeping Cortex-A53 CPU well under `RTF < 0.20` (`NFR-01`).

## 3. Multilingual G2P & Prosody Planner (`REQ-01`, `REQ-03`)
Maps UTF-8 input into `Vec<PhoneEvent>` over the 56-phone inventory (`doc/model-format.md`):
- **English (`en`, primary):** Text normalizer (numbers, abbreviations, punctuation pauses) → **compact embedded CMUdict-derived lexicon** (BSD-style open source data, packed offline) + simple deterministic LTS fallback for OOV words → 56-phone IDs + primary/secondary/reduced (`/ə/`) stress tags.
- **Japanese (`ja`):** Hiragana/Katakana/Romaji → mora tokenizer → 56-phone IDs (`M`, `N\`, `Q`, `C`, `p\`, `4`, palatal `j` glides) + mora pitch-accent H/L contour. Optional `ja-kanji` Cargo feature adds an offline Kanji-to-Kana dictionary pass prior to mora tokenization.
- **Spanish (`es`):** Deterministic orthographic rules (`ñ -> J`, `ll/y -> j`, `ch -> tS`, `j/g -> x`, single `r -> 4`, initial/double `rr -> rr`) + penultimate/written-accent syllable stress.

### Runtime `ProsodyParams` Contract
| Field | Range | Default | Effect |
| :--- | :--- | :--- | :--- |
| `emotion_preset` | `Option<String>` | `"neutral"` | Base multipliers loaded from `.msv.json` before overrides |
| `pitch_shift_semitones` | `[-12.0, +12.0]` | `0.0` | Global `F0` transposition |
| `pitch_quantize` | `[0.0, 1.0]` | model default | Blends smooth `F0` glide (`0.0`) with 12-TET semitone steps (`1.0`) |
| `speed` | `[0.5, 2.0]` | `1.0` | Scales phoneme durations (`1 / speed`, vowels stretched more than plosives) |
| `volume` | `[0.0, 1.5]` | `1.0` | Post-filter master gain before soft limiter |
| `vibrato_depth` | `[0.0, 1.0]` | `0.0` | Up to `±1.0` semitone sinusoidal `F0` LFO |
| `vibrato_rate_hz` | `[3.0, 8.0]` | `5.5` | Vibrato LFO frequency |
| `jitter` / `shimmer` | `[0.0, 1.0]` | model default | Deterministic PRNG cycle pitch (`<= 1.5%`) / amplitude (`<= 6%`) micro-variation |
| `breathiness` | `[0.0, 1.0]` | model default | Raises high-band aperiodicity (airiness) & softens voiced pulse edge |
| `tract_warp` | `[-0.35, +0.35]` | `0.0` | Runtime all-pass LSP frequency warp (larger ↔ smaller vocal tract) |
| `clarity` | `[0.0, 1.0]` | model default | Controls adaptive CELP-style spectral postfilter strength |
| `metallic_resonance` | `[0.0, 1.0]` | model default | Scales PolyBLEP saw mix, keytracked comb feedback, and chassis shimmer |

**Pitch-quantization law (`REQ-03`):**
`f0_step = 440.0 * 2.0^((round(12.0 * log2(f0_cont / 440.0))) / 12.0)`
`f0_eff  = (1.0 - pitch_quantize) * f0_cont + pitch_quantize * f0_step`

## 4. DSP Signal Graph (`REQ-02`)

```text
  [Periodic Source: Soft Glottal Pulse <-> PolyBLEP Saw] ──┐
                                                           ├── [5-Band Mixed Excitation]
  [xorshift32 Noise -> 5-Band Bark/ERB Crossover] ─────────┘         (per-band aperiodicity a_0..a_4)
                                                                            │
                                                                            ▼
  [Gain / Plosive Burst Envelope] ──> [All-Pole LPC Synthesis Filter 1 / A(z) (from interpolated LSP)]
                                                                            │
                                                                            ▼
  [Adaptive Spectral Postfilter (A(z/gamma_n) / A(z/gamma_d) + Tilt)]
                                                                            │
                                                                            ▼
  [Voicing-Gated Metallic Stage: Keytracked Comb + Subtle Chassis Resonators]
                                                                            │
                                                                            ▼
  [20 Hz DC Blocker -> Soft Waveshaper/Limiter [-1.0, 1.0]] ──> mono f32 PCM
```

### 4.1 5-Band Mixed Excitation (Pleasantness Core)
- **5 crossover bands (@ `24 kHz`):** `[0–1000, 1000–2500, 2500–4500, 4500–7500, 7500–12000] Hz` (fixed 2nd-order Linkwitz-Riley / Butterworth biquad split; scales proportionally at `48 kHz`).
- Each band `b` mixes periodic voiced signal `p_b[n]` and noise `w_b[n]` using interpolated aperiodicity `a_b ∈ [0.0, 1.0]`:
  `e_b[n] = sqrt(1 - a_b) * p_b[n] + sqrt(a_b) * w_b[n]`
- **Periodic source:** Blends a warm bandlimited glottal pulse (smooth Rosenberg/LF-lite shape with adjustable `open_quotient` and low-pass brightness) with an anti-aliased **PolyBLEP sawtooth** weighted by `metallic_source_mix * metallic_resonance` for clean, harmonic robotic sparkle.
- **Noise source:** Per-stream deterministic `xorshift32` PRNG (no syscalls), giving identical deterministic renders for identical inputs.

### 4.2 LSP Interpolation & All-Pole Synthesis Filter
- Each frame interpolates **even-order LSP angles** `ω[0..M]` (default `M = 24` @ `24 kHz`, max `M = 32` pre-allocated) between phoneme targets using manner-class smoothing `tau_ms` plus optional sparse diphone midpoint targets.
- **Runtime Vocal-Tract Warp:** Applies a single-parameter bilinear all-pass warp to each `ω_i` using `α = clamp(speaker.tract_warp + params.tract_warp, -0.35, 0.35)`:
  `ω'_i = ω_i + 2 * atan((α * sin(ω_i)) / (1 - α * cos(ω_i)))`
- **Stability Invariant (`NFR-05`):** Before converting LSP → LPC polynomial `A(z) = 0.5 * (P(z) + Q(z))`, enforce `ω'_0 >= 0.004`, `ω'_{M-1} <= π - 0.004`, and `ω'_i - ω'_{i-1} >= 0.004`. This guarantees every root of `A(z)` stays strictly inside the unit circle (`|p| < 1`), making unstable filter explosions mathematically impossible.
- **Evaluation:** Sub-block linear interpolation of `a_k` coefficients (or reflection/PARCOR form) with a `1 / A(z)` direct-form synthesis loop (`M = 24` multiply-adds/sample). Optional pre-emphasis de-emphasis pair (`1 / (1 - 0.90 z^-1)` or tuned `deemph_coeff`) matches the fitter's analysis pre-emphasis.
- **Trill & Plosives:** Spanish trill (`rr`) applies a `28 Hz` amplitude/aperiodicity modulation; plosives (`p, b, t, d, k, g`) execute a short silence/closure dip followed by a brief burst gain ramp into vowel onset.

### 4.3 Adaptive Spectral Postfilter (Modern Codec Polish)
Classic CELP/SILK postfilter applied to the synthesized output with strength controlled by `clarity`:
- Pole-zero shaping `H_pf(z) = A(z / γ_n) / A(z / γ_d)` with `γ_n = 0.5 * clarity`, `γ_d = 0.8 * clarity`, gently accentuating formant peaks and attenuating noisy valleys between harmonics.
- First-order tilt compensation `1 - μ z^-1` keeps high frequencies bright and natural without sounding boomy.

### 4.4 Consonant-Safe Metallic Stage
- Driven by a smooth `voiced_gate ∈ [0.0, 1.0]` (high on voiced vowels/sonorants, automatically attenuated toward `0.0` on unvoiced fricatives/plosives) so sibilants (`s`, `S`, `f`, `tS`) stay crisp.
- **Keytracked Comb:** Fractional-delay comb tuned to `fs / (f0_eff * metallic_comb_detune)` with feedback `g = clamp(metallic_comb_gain * metallic_resonance * voiced_gate, 0.0, 0.78)`.
- **Subtle Chassis Biquads:** Two parallel fixed high-Q band-pass resonators (`chassis_freqs_hz`, `chassis_bw_hz`) mixed gently (`* metallic_resonance * voiced_gate`) for a signature mechanical "speaker body" sheen.
- **Output Conditioning:** `20 Hz` 1-pole DC blocker + gentle soft limiter `y / (1 + 0.15 * |y|)` clamped to `[-1.0, 1.0]`.

## 5. Numerical Stability Guarantees (`NFR-05`)
- Clamp all loaded floats to finite bounds on model load; sanitize any `NaN`/`Inf` in `ProsodyParams` to safe defaults.
- Strict LSP angle ordering + minimum separation `Δω >= 0.004 rad` guarantees all synthesis and postfilter poles remain strictly inside the unit circle.
- Subnormal flush: state variables with `|s| < 1e-20` snap to `0.0` to prevent ARM/x86 denormal CPU spikes during silence.

## 6. DSP Invariant Tests (`NFR-06`)
- **Stability fuzzing:** 10,000 random LSP vectors (including near-colliding angles) and extreme `ProsodyParams` assert `!sample.is_nan() && sample.abs() <= 1.0` and decay `< -60 dBFS` within `100 ms` of `SIL`.
- **LSP round-trip:** `LPC -> LSP -> LPC` preserves coefficients within `1e-4` on synthetic stable all-pole filters.
- **Chunk continuity:** `20 x 20 ms` frame calls match a single `400 ms` render within `1e-7` absolute sample tolerance.
- **Acoustic accuracy:** Synthesizing a vowel with known LSP envelope reproduces target spectral peaks (within `±10%` LPC envelope error) and target `F0` within `±2 Hz`.

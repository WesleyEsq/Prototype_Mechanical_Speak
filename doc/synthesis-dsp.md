# Modern LSP/LPC Source-Filter DSP — Mechanical_Speak

- **Covers:** `REQ-01`, `REQ-02`, `REQ-03`, `REQ-07`, `NFR-01`, `NFR-05`, `NFR-06`
- **Parent:** `doc/srs.md`

## 1. Design Philosophy: Charismatic Synthetic Personality (No Neural Net)
Classic 1980s LPC sounds lifeless and harsh because it pairs raw buzzy impulse trains with flat monotone pitch and brick-wall amplitude envelopes. Conversely, piling heavy comb filters and aggressive pitch quantization onto a voicebank turns it into a hollow tin-can vocoder instead of a charismatic synthetic character.

**Mechanical_Speak** aims for a deliberate step back from neural realism paired with a major leap forward in **style, personality, crystalline tone, and expressive musicality**—benchmarked against **Adachi Rei** (pure additive sine-wave vowel clarity, crisp percussive consonants, wide high-to-low register agility, and expressive pitch/dynamic phrasing):

1. **LSP (Line Spectral Pairs) vocal-tract filter** — guaranteed stable, smooth interpolation across phonemes, capturing sculpted vocal-tract curves and deep inter-formant canyons of pure synthetic voicebanks.
2. **Crystalline 5-band mixed excitation** — blends low-crest, clean harmonic excitation with shaped noise **independently per frequency band**, preserving glass-clear vowels and natural upper rolloff (without harsh `> 6 kHz` sawtooth fizz) while giving consonants crisp percussive bite.
3. **Adaptive spectral postfilter** — CELP-style formant sharpening + tilt correction that removes LPC "muffle" without flattening dynamic loudness arcs.
4. **Pitch-adaptive high/low register coupling** — continuously adapts vocal-tract core (`tract_warp`), glottal warmth, and upper-harmonic tilt as `F0` moves into high (`> 340 Hz`) or low (`< 245 Hz`) registers (analogous to UTAU `g`-flag tuning), keeping soaring highs ringing/never shrill and cool lows grounded/never muddy.
5. **Expressive prosody & dynamic contour engine** — intra-syllable pitch curves (onset scoops, melodic peaks, portamento glides), syllable/phrase loudness arcs, exclamation/question/statement melodies, and charismatic personality presets.
6. **Subtle, consonant-safe metallic stage** — optional keytracked comb and chassis resonance kept restrained by default (so pure synthetic voices stay crystal-clear) and dialable upward for overt mechanical/sci-fi styles, always ducked on unvoiced consonants.

## 2. Framing & Control Rates
- **Audio rates:** `24_000 Hz` default (`480` samples / `20 ms` frame) or `48_000 Hz` (`960` samples / `20 ms` frame), matching Opus native framing with zero resampling.
- **Sub-frame control rate:** LSP interpolation, LSP→LPC conversion, PARCOR gain normalization, excitation gains, and band aperiodicities update every `2.5 ms` (`60` samples @ `24 kHz`, 8 sub-blocks per frame; optionally `1.25 ms` on fast transients). **Direct-form `a_k` coefficients are held constant inside each sub-block**—never linearly interpolated between sub-blocks—to guarantee stability while eliminating zipper noise (`RTF < 0.20`, `NFR-01`).

## 3. Multilingual G2P & Prosody Planner (`REQ-01`, `REQ-03`)
Maps UTF-8 input into `Vec<PhoneEvent>` over the 56-phone inventory (`doc/model-format.md`):
- **English (`en`, primary):** Text normalizer (numbers, abbreviations, punctuation pauses) → **compact embedded CMUdict-derived lexicon** (BSD-style open source data, packed offline) + simple deterministic LTS fallback for OOV words → 56-phone IDs + primary/secondary/reduced (`/ə/`) stress tags.
- **Japanese (`ja`):** Hiragana/Katakana/Romaji → mora tokenizer → 56-phone IDs (`M`, `N\`, `Q`, `C`, `p\`, `4`, palatal `j` glides) + mora pitch-accent H/L contour. Optional `ja-kanji` Cargo feature adds an offline Kanji-to-Kana dictionary pass prior to mora tokenization.
- **Spanish (`es`):** Deterministic orthographic rules (`ñ -> J`, `ll/y -> j`, `ch -> tS`, `j/g -> x`, single `r -> 4`, initial/double `rr -> rr`) + penultimate/written-accent syllable stress.

### Runtime `ProsodyParams` Contract
| Field | Range | Default | Effect |
| :--- | :--- | :--- | :--- |
| `emotion_preset` | `Option<String>` | `"neutral"` | Absolute override values merged in order: `speaker` defaults → `emotion_preset` overrides → request `ProsodyParams` overrides (`neutral`, `expressive`, `cheerful_high`, `cool_low`, `deadpan`, `soft`, `singing`, `robotic`) |
| `pitch_shift_semitones` | `[-12.0, +12.0]` | `0.0` | Global `F0` transposition (also engages pitch-adaptive register coupling) |
| `pitch_quantize` | `[0.0, 1.0]` | model default (`<= 0.15` for charismatic speech) | Blends smooth expressive `F0` curves (`0.0`) with 12-TET semitone steps (`1.0`); reserved primarily for `robotic`/`singing` modes |
| `expressiveness` | `[0.0, 2.0]` | model default (`1.0`) | Scales pitch contour excursion, onset scoops, phrase-final melodies, and syllable loudness dynamics (`0.0` = deadpan/flat, `1.0` = charismatic default, `1.5+` = lively anime/theatrical) |
| `speed` | `[0.5, 2.0]` | `1.0` | Scales phoneme durations (`1 / speed`, vowels stretched more than plosives) |
| `volume` | `[0.0, 1.5]` | `1.0` | Post-filter master gain before soft limiter |
| `vibrato_depth` | `[0.0, 1.0]` | `0.0` | Up to `±1.0` semitone sinusoidal `F0` LFO (delayed gently on sustained vowels for natural/musical onset) |
| `vibrato_rate_hz` | `[3.0, 8.0]` | `5.5` | Vibrato LFO frequency |
| `jitter` / `shimmer` | `[0.0, 1.0]` | model default | Deterministic PRNG cycle pitch (`<= 1.5%`) / amplitude (`<= 6%`) micro-variation |
| `breathiness` | `[0.0, 1.0]` | model default | Raises high-band aperiodicity (airiness) & softens voiced pulse edge |
| `tract_warp` | `[-0.35, +0.35]` | `0.0` | Runtime all-pass LSP frequency warp (larger ↔ smaller vocal tract; adds atop pitch-adaptive register warp) |
| `clarity` | `[0.0, 1.0]` | model default | Controls adaptive CELP-style spectral postfilter strength |
| `metallic_resonance` | `[0.0, 1.0]` | model default (`0.15–0.30` clean synthetic) | Scales optional keytracked comb sheen and chassis resonators without destroying vowel clarity |

### 3.1 Charismatic Prosody & Dynamic Contours (`REQ-01`, `REQ-03`)
- **Boundary-aware intonation:** Distinguishes `Boundary::None`, `Word`, `Clause` (`, ; :` slight continuation lift), `Statement` (`.` confident fall), `Question` (`?` crisp rising inflection), and `Exclamation` (`!` high energetic lift + accented peak + punchier gain).
- **Intra-phone `F0` trajectory (`PhoneEvent`):** Rather than jumping between flat scalar `f0_hz` stairs, each `PhoneEvent` carries `(f0_start_hz, f0_mid_hz, f0_end_hz)` (or smooth 3-point quadratic/cubic Bezier interpolation across phone progress) so stressed vowels scoop up cleanly, sustained nuclei arch naturally, and phrase endings glide expressively.
- **Dynamic loudness & cadence arcs:** Each `PhoneEvent` carries envelope shaping (`gain_start`, `gain_peak`, `gain_end`) so syllables breathe with a crisp onset, warm peak, and gentle taper instead of flat rectangular amplitude blocks, with phrase-level prominence on content words and graceful phrase-final decay.
- **Pitch-adaptive register coupling (`register_adapt`):** As instantaneous `F0` shifts away from `speaker.f0_mean_hz` (measured in semitones `Δst = 12 * log2(f0 / f0_ref)`):
  - **High register (`Δst > 0`, e.g. `+3..+12 st`, `340–600 Hz`):** Applies gentle core stabilization (small negative formant/core offset analogous to UTAU `g+` so highs stay full and ringing rather than thin/pinched) and smooths extreme upper-band harshness (`> 5.5 kHz`) while preserving Adachi Rei's crystalline `3–4.5 kHz` sparkle.
  - **Low register (`Δst < 0`, e.g. `-3..-9 st`, `170–240 Hz`):** Applies subtle downward vocal-tract warmth and firmer harmonic body so low notes sound cool, deadpan, and present rather than hollow or muddy.
  - Controlled by speaker parameters (`high_register_warp`, `low_register_warp`, `high_register_tilt`, `low_register_tilt`) and guaranteed strictly bounded inside `warp ∈ [-0.35, +0.35]` (`NFR-05`).

**Pitch-quantization law (`REQ-03`):**
Computed in **log-frequency (semitones)** with a small `~10 ms` hysteresis/slew limiter to prevent pitch chatter near half-semitone boundaries:
`semi_cont = 12.0 * log2(f0_cont / 440.0)`
`semi_step = round_with_hysteresis(semi_cont)` *(e.g. `±0.08` semitone deadband)*
`semi_eff  = (1.0 - pitch_quantize) * semi_cont + pitch_quantize * semi_step`
`f0_eff    = 440.0 * 2.0^(slew_limit(semi_eff) / 12.0)`

## 4. DSP Signal Graph (`REQ-02`)

```text
  [Periodic Source: Soft Glottal Pulse <-> PolyBLEP Saw] ──┐
                                                           ├── [5-Band Mixed Excitation]
  [xorshift32 Noise -> 5-Band Bark/ERB Crossover] ─────────┘         (per-band aperiodicity a_0..a_4)
                                                                            │
                                                                            ▼
  [Gain Norm sqrt(∏(1-k_i²)) / Burst Env] ──> [All-Pole LPC 1/A(z) (constant per sub-block)]
                                                                            │
                                                                            ▼
  [De-emphasis 1/(1 - deemph_coeff*z^-1) -> Adaptive Postfilter + RMS AGC + Adaptive Tilt]
                                                                            │
                                                                            ▼
  [Voicing-Gated Metallic Stage: Keytracked Comb + Subtle Chassis Resonators]
                                                                            │
                                                                            ▼
  [20 Hz DC Blocker -> Soft Waveshaper/Limiter [-1.0, 1.0]] ──> mono f32 PCM
```

### 4.1 5-Band Mixed Excitation & Pre-Emphasis Budget (Pleasantness Core)
- **5 perceptual Bark/ERB bands:** Band edges are **anchored in Hz** at `[1000, 2500, 4500, 7500] Hz` regardless of sample rate—Band 0..3 stay fixed (`[0–1, 1–2.5, 2.5–4.5, 4.5–7.5] kHz`) and only Band 4 extends to Nyquist (`7.5–12 kHz` @ `24 kHz`, `7.5–24 kHz` @ `48 kHz`).
- **Phase-aligned crossover:** Uses **4th-order Linkwitz-Riley (LR4)** crossover pairs with **matched all-pass phase alignment** along lower branches so re-summing with `a_b = 0` across all 5 bands is flat with zero crossover notches.
- Each band `b` mixes periodic voiced signal `p_b[n]` and noise `w_b[n]` using interpolated aperiodicity `a_b ∈ [0.0, 1.0]`:
  `e_b[n] = sqrt(1 - a_b) * p_b[n] + sqrt(a_b) * w_b[n]`
- **Pre-emphasis / excitation tilt alignment:** Because analysis applies pre-emphasis `1 - deemph_coeff * z^-1` (removing the natural `-6 dB/oct` glottal + lip-radiation slope) and synthesis applies matching de-emphasis `1 / (1 - deemph_coeff * z^-1)`, the periodic excitation is generated **spectrally flat / differentiated** by blending an anti-aliased **PolyBLEP sawtooth impulse train** with a bandlimited **bipolar duty-cycle pulse** (`diff(saw(t) - saw(t - OQ))`), weighted by `glottal_open_quotient`, `odd_even_balance`, `harmonic_tilt`, and **pure-sine upper smoothing** (`harmonic_rolloff_hz`, gently attenuating harsh non-vocal `> 5.5–7.5 kHz` sawtooth fizz on voiced phones so pure synthetic voices keep Adachi Rei's smooth, low-crest sine clarity), then passed through a 3-stage unity-gain all-pass phase disperser.
- **Speaker Prosody & Attack Bite:** `ProsodyStyle` scales phrase declination, stress boost, exclamation lift, question rise, intra-syllable contour depth, dynamic loudness contrast, smoothing passes, onset pitch scoop (`onset_scoop_st`), and transient vowel-onset amplitude punch (`attack_bite`).
- **Noise source:** Per-stream deterministic `xorshift32` PRNG (no syscalls), giving identical deterministic renders for identical inputs.

### 4.2 LSP Interpolation, All-Pole Filter & Free Gain Normalization
- Each sub-block interpolates **even-order LSP angles** `ω[0..M]` (default `M = 24`, up to `M = 48` pre-allocated for crisp high-order upper shelves) between phoneme targets using manner-class smoothing `tau_ms` plus optional sparse diphone midpoint targets.
- **Runtime Vocal-Tract Warp:** Applies a tilt-free formant excess CDF bilinear warp (`warp_lsp_formants`) using `α = clamp(speaker.tract_warp + params.tract_warp, -0.35, 0.35)`, shifting `F1..F4` without injecting parasitic tilt into flat spectra.
- **Stability Invariant (`NFR-05`):** Before converting LSP → LPC polynomial `A(z) = 0.5 * (P(z) + Q(z))`, enforce `ω'_0 >= 0.004`, `ω'_{M-1} <= π - 0.004`, and `ω'_i - ω'_{i-1} >= 0.004`. This guarantees every root of `A(z)` stays strictly inside the unit circle (`|p| < 1`).
- **Constant Sub-Block Evaluation:** `a_k` coefficients are **never linearly interpolated** directly across sub-blocks (which could momentarily push poles outside the unit circle). Hold `a_k` constant within each `2.5 ms` (or `1.25 ms` on transients) sub-block, or use lattice/PARCOR evaluation if per-sample interpolation is desired.
- **Free Step-Down Gain Normalization & `k_1`:** Once per sub-block, a lightweight backward Levinson step-down converts `a_k` to PARCOR reflection coefficients `k_1..k_M` (clamped `|k_i| <= 0.995`). Multiplying the excitation by `g_norm = sqrt(prod(1 - k_i^2))` normalizes `1 / A(z)` to **constant unit white-noise RMS** across sharp vowels and flat fricatives without storing extra energy fields in `.msv.json`, and exposes `k_1` for adaptive postfilter tilt.

### 4.3 Sub-Segment Phoneme Mechanics
- **Plosives (`p, b, t, d, k, g`):** 3-phase state machine across `base_duration_ms`: (1) **Closure** (silence for voiceless, low-amplitude muffled voice-bar for voiced), (2) **Burst** (`burst_duration_ms` shaped noise impulse through target LPC), (3) **VOT Aspiration** (brief fading high-aperiodicity ramp into the next vowel).
- **Affricates (`tS, dZ, ts, dz`):** Same closure + burst, transitioning immediately into a sustained frication tail instead of pure aspiration.
- **Diphthongs (`eI, aI, OI, aU, oU`):** Hold `lsp_steady` for ~30% of duration, linearly interpolate LSP angles to `lsp_glide` across the middle ~50%, and settle on `lsp_glide` for the final ~20%.
- **Trill (`rr`):** Applies a `28 Hz` amplitude/aperiodicity modulation across steady frames.

### 4.4 Adaptive Spectral Postfilter & RMS AGC (Modern Codec Polish)
Classic CELP/SILK postfilter applied after de-emphasis with strength controlled by `clarity`:
- Pole-zero shaping `H_pf(z) = A(z / γ_n) / A(z / γ_d)` with `γ_n = 0.5 * clarity`, `γ_d = 0.8 * clarity`, gently accentuating formant peaks and attenuating inter-harmonic noise valleys.
- **Adaptive Tilt Compensation:** First-order FIR `1 - μ z^-1` where `μ` scales from the step-down reflection coefficient `k_1` (`μ = clamp(0.4 * clarity * (-k_1), -0.35, 0.50)`), brightening voiced vowels while preventing unvoiced fricatives (`s`, `S`, `f`) from turning shrill.
- **Smoothed Block RMS AGC:** Matches postfiltered sub-block RMS to pre-postfilter sub-block RMS via a gently smoothed gain multiplier (`0.988 / 0.012`) so sweeping `clarity` avoids loudness jumps without flattening vowel-onset attack bite or consonant-to-vowel punch.

### 4.5 Consonant-Safe Metallic Stage
- Driven by a smooth `voiced_gate ∈ [0.0, 1.0]` (high on voiced vowels/sonorants, automatically attenuated toward `0.0` on unvoiced fricatives/plosives) so sibilants (`s`, `S`, `f`, `tS`) stay crisp.
- **Keytracked Comb:** Fractional-delay comb tuned to `fs / (metallic_comb_harmonic * f0_eff * metallic_comb_detune)` (`1.0` full harmonic series, `2.0` octave-bright even harmonics) with feedback `g = clamp(metallic_comb_gain * metallic_resonance * voiced_gate, 0.0, 0.82)`, configurable 1-pole feedback damping (`metallic_comb_damp`, lower = brighter ring), and `(1 - g)` wet normalization so resonant peaks never clip.
- **Fitted Chassis Biquads:** Two parallel high-Q band-pass resonators (`chassis_freqs_hz`, speaker-estimated `chassis_bw_hz`) mixed gently (`* chassis_mix * metallic_resonance * voiced_gate`) for a signature mechanical "speaker body" sheen.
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

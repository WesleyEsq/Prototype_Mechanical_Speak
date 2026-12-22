# Voice Model Format (`.msv.json`) — Mechanical_Speak

- **Covers:** `REQ-01`, `REQ-04`, `REQ-05`, `NFR-02`, `NFR-04`, `NFR-05`, `NFR-06`
- **Parent:** `doc/srs.md`

## 1. Design Goals
- **One clean native format:** No compatibility hacks for legacy synth formats.
- **JSON-first (`.msv.json`):** Human-readable, diffable, easy to hand-tune while iterating on the DSP (`40–120 KB` typical, well under the `<= 512 KB` target and `<= 2 MB` hard cap, `NFR-02`). A compact little-endian binary `.msv` packer can be added later *only after* the DSP schema stops evolving.
- **Audio-free (`REQ-05`, `NFR-04`):** Stores only numeric synthesis parameters—zero PCM samples, WAV paths, or corpus metadata.
- **Cross-lingual (`REQ-01`, `REQ-05`):** Decouples **Speaker Timbre** from **56 shared phoneme targets** so a single-language voice can speak `en`, `ja`, and `es` using bilinear LSP vocal-tract warping for unobserved phones.

## 2. Shared 56-Phone Core Inventory (`PhoneId: u8 = 0..=55`)
ASCII X-SAMPA symbols used uniformly across G2P (`en`/`ja`/`es`), `ms_engine`, `ms_fitter`, `.msv.json`, `corpus.json`, and the Tauri IDE:

| ID Range | Class | `PhoneId: Symbol` |
| :--- | :--- | :--- |
| `0..=1` | Special (2) | `0: SIL` (silence), `1: BR` (breath) |
| `2..=16` | Monophthongs (15) | `2: i`, `3: I`, `4: e`, `5: E`, `6: {` (/æ/), `7: a`, `8: A` (/ɑ/), `9: O` (/ɔ/), `10: o`, `11: U`, `12: u`, `13: M` (/ɯ/ ja), `14: @` (/ə/), `15: V` (/ʌ/), `16: 3` (/ɝ/) |
| `17..=21` | Diphthongs (5) | `17: eI`, `18: aI`, `19: OI`, `20: aU`, `21: oU` |
| `22..=27` | Plosives (6) | `22: p`, `23: b`, `24: t`, `25: d`, `26: k`, `27: g` |
| `28..=31` | Affricates (4) | `28: tS` (/tʃ/), `29: dZ` (/dʒ/), `30: ts`, `31: dz` |
| `32..=43` | Fricatives (12) | `32: f`, `33: v`, `34: T` (/θ/), `35: D` (/ð/), `36: s`, `37: z`, `38: S` (/ʃ/), `39: Z` (/ʒ/), `40: C` (/ç/ ja *hi*), `41: p\` (/ɸ/ ja *fu*), `42: x` (es *j*), `43: h` |
| `44..=48` | Nasals (5) | `44: m`, `45: n`, `46: J` (/ɲ/ es *ñ*, ja *ny*), `47: N` (/ŋ/), `48: N\` (ja moraic *ん*) |
| `49..=52` | Liquids/Rhotics (4) | `49: l`, `50: r\` (/ɹ/ en), `51: 4` (/ɾ/ ja *r*, es tap), `52: rr` (/r/ es trill) |
| `53..=55` | Glides & Geminate (3) | `53: j`, `54: w`, `55: Q` (ja sokuon *っ* / glottal hold) |

*Language compound mappings:* Spanish `ch` -> `tS`; Japanese palatalized syllables (`kya`) -> consonant + `j` glide (`k` + `j` + `a`); Japanese long vowels -> doubled vowel duration.

## 3. `.msv.json` Schema (`version: 1`)

```json
{
  "format": "msv",
  "version": 1,
  "voice_id": "mech_starter_v1",
  "display_name": "Mechanical Starter v1",
  "base_lang": "en",
  "sample_rate": 24000,
  "lsp_order": 24,
  "aperiodicity_bands": 5,
  "deemph_coeff": 0.90,
  "speaker": {
    "f0_mean_hz": 245.0,
    "f0_min_hz": 160.0,
    "f0_max_hz": 520.0,
    "tract_warp": 0.0,
    "glottal_open_quotient": 0.55,
    "spectral_tilt": -0.35,
    "metallic_source_mix": 0.45,
    "metallic_comb_gain": 0.28,
    "metallic_comb_detune": 1.0,
    "metallic_comb_harmonic": 2.0,
    "metallic_comb_damp": 0.25,
    "harmonic_tilt": 0.0,
    "odd_even_balance": 0.0,
    "voiced_ap_floor": 0.0,
    "harmonic_rolloff_hz": 6800.0,
    "chassis_freqs_hz": [1650.0, 3150.0],
    "chassis_bw_hz": [240.0, 360.0],
    "chassis_mix": 0.10,
    "default_pitch_quantize": 0.08,
    "default_expressiveness": 1.0,
    "default_jitter": 0.04,
    "default_shimmer": 0.04,
    "default_breathiness": 0.04,
    "default_clarity": 0.65,
    "default_metallic_resonance": 0.22,
    "register": {
      "ref_f0_hz": 278.0,
      "high_tract_warp": -0.04,
      "low_tract_warp": -0.05,
      "high_tilt": -0.18,
      "low_tilt": 0.12
    },
    "prosody": {
      "pitch_range_scale": 1.35,
      "declination_st": 1.8,
      "stress_boost_st": 2.4,
      "exclamation_boost_st": 3.0,
      "question_rise_st": 4.8,
      "onset_scoop_st": -1.2,
      "attack_bite": 0.28,
      "dynamic_range": 0.45,
      "smooth_passes": 1
    }
  },
  "phones": {
    "a": {
      "observed": true,
      "lsp_steady": [0.18, 0.24, "... (24 strictly ascending rad in (0, pi))"],
      "lsp_glide": null,
      "aperiodicity": [0.02, 0.03, 0.08, 0.22, 0.40],
      "gain_db": 0.0,
      "base_duration_ms": 125,
      "burst_duration_ms": 0,
      "flags": ["voiced"]
    }
  },
  "coarticulation": {
    "manner_tau_ms": {
      "vowel": 22.0,
      "diphthong": 26.0,
      "plosive": 10.0,
      "affricate": 14.0,
      "fricative": 14.0,
      "nasal": 20.0,
      "liquid": 24.0,
      "glide": 22.0
    },
    "diphones": [
      {
        "prev": "k",
        "next": "a",
        "boundary_dur_scale": 1.0,
        "lsp_mid": [0.19, 0.27, "..."]
      }
    ]
  },
  "emotion_presets": {
    "neutral": {},
    "expressive": {
      "expressiveness": 1.45,
      "pitch_shift_semitones": 1.5,
      "pitch_quantize": 0.0,
      "vibrato_depth": 0.14
    },
    "cheerful_high": {
      "pitch_shift_semitones": 5.0,
      "expressiveness": 1.5,
      "pitch_quantize": 0.0,
      "speed": 1.06,
      "clarity": 0.72,
      "metallic_resonance": 0.22
    },
    "cool_low": {
      "pitch_shift_semitones": -4.0,
      "expressiveness": 0.75,
      "pitch_quantize": 0.08,
      "speed": 0.94,
      "clarity": 0.68,
      "metallic_resonance": 0.25
    },
    "deadpan": {
      "pitch_shift_semitones": -2.0,
      "expressiveness": 0.30,
      "pitch_quantize": 0.25,
      "vibrato_depth": 0.0,
      "metallic_resonance": 0.28
    },
    "soft": {
      "expressiveness": 0.85,
      "pitch_quantize": 0.0,
      "breathiness": 0.22,
      "metallic_resonance": 0.10,
      "clarity": 0.48,
      "vibrato_depth": 0.18
    },
    "singing": {
      "pitch_shift_semitones": 4.0,
      "expressiveness": 1.25,
      "pitch_quantize": 0.80,
      "vibrato_depth": 0.35,
      "vibrato_rate_hz": 5.8,
      "clarity": 0.75,
      "metallic_resonance": 0.25
    },
    "robotic": {
      "expressiveness": 0.35,
      "pitch_quantize": 0.95,
      "metallic_resonance": 0.82,
      "clarity": 0.78,
      "breathiness": 0.0,
      "jitter": 0.0,
      "shimmer": 0.0,
      "vibrato_depth": 0.0
    }
  }
}
```

### Key Field Rules
- `lsp_order`: Even integer in `12..=48` (`24` baseline, `32–40` recommended for sharp metallic upper shelves; `36–48` supported at both `24 kHz` and `48 kHz`).
- `speaker` optional timbre extensions (all `#[serde(default)]` for backwards compatibility):
  - `glottal_open_quotient` (`0.15..=0.95`, wired into `VoicedSource` duty-cycle pulse + pressed/open tilt).
  - `metallic_comb_harmonic` (`1.0..=4.0`, default `2.0`; `1.0` reinforces all harmonics `k*F0`, `2.0` reinforces even harmonics `2k*F0`).
  - `metallic_comb_damp` (`0.0..=0.85`, default `0.25`; lower values preserve brighter, crisper metallic feedback).
  - `harmonic_tilt` (`-1.0..=1.0`, default `0.0`; positive boosts upper harmonics for sharper buzz, negative warms).
  - `odd_even_balance` (`0.0..=1.0`, default `0.0`; blends PolyBLEP saw impulse with bipolar duty-cycle pulse for hollow/odd-harmonic character).
  - `voiced_ap_floor` (`0.0..=0.25`, default `0.0`; pure synthetic voices keep `0.0` so harmonics stay razor-clean).
  - `harmonic_rolloff_hz` (`2500.0..=12000.0`, default `0.0` = disabled; gentle voiced-source low-pass corner removing harsh non-vocal upper sawtooth fizz while preserving sine-pure vowel clarity).
  - `default_expressiveness` (`0.0..=2.0`, default `1.0`; baseline dynamic/intonation expressiveness when not overridden by preset or request).
  - `register`: optional `RegisterParams` (`ref_f0_hz`, `high_tract_warp`, `low_tract_warp`, `high_tilt`, `low_tilt`) for pitch-adaptive high/low vocal-tract and spectral core stabilization.
  - `prosody`: optional `ProsodyStyle` (`pitch_range_scale`, `declination_st`, `stress_boost_st`, `exclamation_boost_st`, `question_rise_st`, `onset_scoop_st`, `attack_bite`, `dynamic_range`, `smooth_passes`).
- `aperiodicity_bands`: Fixed `5` for `version: 1` (values in `[0.0, 1.0]`).
- `phones`: Keyed by exact X-SAMPA symbol string (`0..=55` above); all 56 phones must be present after load (unlisted entries fall back to built-in canonical LSP priors warped by `speaker.tract_warp` so starter hand-authored models can be concise!). **Special phones `SIL` and `BR` also carry valid strictly ordered neutral LSP vectors** so model validation remains uniform without special-case exemptions.
- `lsp_glide`: Optional end-of-phone LSP vector (used for diphthongs `eI`, `aI`, `OI`, `aU`, `oU` and transition-heavy segments).
- `flags`: Subset of `["voiced", "nasal", "plosive", "fricative", "trill_mod"]`.
- `observed`: `true` when fitted from a corpus, `false` when projected from canonical priors via `speaker.tract_warp`.
- `diphones`: Optional sparse transitions (`200–800` recommended to stay comfortably under `512 KB`, hard cap `<= 4096` entries; export rounds floats to 4 decimal places) storing midpoint LSP envelopes for smoother fitted CV/VC moves.
- `emotion_presets`: Named **absolute override objects** matching `ProsodyParams` fields, merged in order: `speaker` defaults → `emotion_preset` overrides → request `ProsodyParams` overrides.

## 4. Future Binary Packing (`.msv`, Post-v1)
Once the DSP schema freezes, an optional binary encoder/decoder may pack the exact same logical structs into a little-endian `MSV1` file with CRC32 (`~10–40 KB` typical) without changing `ms_engine` synthesis code.

## 5. Validation & Versioning Rules (`NFR-05`)
Loader rejects `.msv.json` with typed `EngineError::InvalidModel` if:
1. File exceeds `2_097_152` bytes (`2 MB`, `NFR-02`) or contains invalid JSON / UTF-8.
2. `format != "msv"`, `version != 1`, unsupported `sample_rate` (not `24000` or `48000`), or `lsp_order` is odd / outside `12..=48`.
3. Any `lsp_*` array length mismatches `lsp_order`, or any float is `NaN`/`Inf`.
4. Out-of-order LSP angles are rejected on strict load (or sanitized with minimum gap `Δω >= 0.004 rad` only via explicit repair helper in `ms_fitter`).

## 6. Verification Hooks (`NFR-06`)
- Round-trip serialization test (`VoiceModel -> JSON -> VoiceModel` preserves exact numeric fields).
- Canonical starter preset loads cleanly and passes all 56-phone lookups.
- Corruption tests: oversized payloads, wrong `version`, odd `lsp_order`, mismatched array lengths, and unsorted LSP angles return `Err(EngineError::InvalidModel)` without panicking.

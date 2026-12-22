//! Core data model, 56-phone inventory, prosody params, and `.msv.json` loader (`REQ-05`, `NFR-02`, `NFR-05`).

use std::collections::BTreeMap;
use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::EngineError;

/// Hard maximum `.msv.json` payload size (`2 MiB`, `NFR-02`).
pub const MAX_MODEL_BYTES: usize = 2_097_152;
/// Minimum allowed even LSP order.
pub const MIN_LSP_ORDER: usize = 12;
/// Maximum allowed even LSP order (also sizes fixed DSP buffers in `UtteranceStream`).
pub const MAX_LSP_ORDER: usize = 32;
/// Fixed number of aperiodicity bands in model version 1.
pub const APERIODICITY_BANDS: usize = 5;
/// Maximum number of sparse diphone transition entries.
pub const MAX_DIPHONES: usize = 4_096;

/// Shared 56-phone ASCII X-SAMPA inventory (`PhoneId: 0..=55`).
pub const PHONE_SYMBOLS: [&str; 56] = [
    // 0..=1: Special (2)
    "SIL", "BR",
    // 2..=16: Monophthongs (15)
    "i", "I", "e", "E", "{", "a", "A", "O", "o", "U", "u", "M", "@", "V", "3",
    // 17..=21: Diphthongs (5)
    "eI", "aI", "OI", "aU", "oU",
    // 22..=27: Plosives (6)
    "p", "b", "t", "d", "k", "g",
    // 28..=31: Affricates (4)
    "tS", "dZ", "ts", "dz",
    // 32..=43: Fricatives (12)
    "f", "v", "T", "D", "s", "z", "S", "Z", "C", "p\\", "x", "h",
    // 44..=48: Nasals (5)
    "m", "n", "J", "N", "N\\",
    // 49..=52: Liquids/Rhotics (4)
    "l", "r\\", "4", "rr",
    // 53..=55: Glides & Geminate (3)
    "j", "w", "Q",
];

/// Compact phoneme identifier indexing `PHONE_SYMBOLS` (`0..=55`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PhoneId(u8);

impl PhoneId {
    pub const SIL: Self = Self(0);
    pub const BR: Self = Self(1);
    pub const COUNT: usize = PHONE_SYMBOLS.len();

    /// Look up a `PhoneId` by exact X-SAMPA symbol.
    pub fn from_symbol(symbol: &str) -> Option<Self> {
        PHONE_SYMBOLS
            .iter()
            .position(|&s| s == symbol)
            .map(|idx| Self(idx as u8))
    }

    /// Construct from a raw ID in `0..=55`.
    pub const fn from_raw(id: u8) -> Option<Self> {
        if (id as usize) < Self::COUNT {
            Some(Self(id))
        } else {
            None
        }
    }

    pub const fn as_raw(self) -> u8 {
        self.0
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub fn as_symbol(self) -> &'static str {
        PHONE_SYMBOLS[self.index()]
    }
}

/// Supported synthesis languages (`REQ-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    En,
    Ja,
    Es,
}

impl Language {
    pub fn parse(code: &str) -> Result<Self, EngineError> {
        match code {
            "en" => Ok(Self::En),
            "ja" => Ok(Self::Ja),
            "es" => Ok(Self::Es),
            other => Err(EngineError::UnsupportedLang(other.to_owned())),
        }
    }

    pub const fn as_code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Ja => "ja",
            Self::Es => "es",
        }
    }
}

/// Version 1 `.msv.json` voice model (`REQ-05`, `NFR-02`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoiceModel {
    pub format: String,
    pub version: u32,
    pub voice_id: String,
    pub display_name: String,
    pub base_lang: Language,
    pub sample_rate: u32,
    pub lsp_order: usize,
    pub aperiodicity_bands: usize,
    pub deemph_coeff: f32,
    pub speaker: SpeakerParams,
    pub phones: BTreeMap<String, PhoneData>,
    #[serde(default)]
    pub coarticulation: CoarticulationParams,
    #[serde(default)]
    pub emotion_presets: BTreeMap<String, ProsodyOverrides>,
}

/// Speaker-level timbre and default synthesis settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerParams {
    pub f0_mean_hz: f32,
    pub f0_min_hz: f32,
    pub f0_max_hz: f32,
    pub tract_warp: f32,
    pub glottal_open_quotient: f32,
    pub spectral_tilt: f32,
    pub metallic_source_mix: f32,
    pub metallic_comb_gain: f32,
    pub metallic_comb_detune: f32,
    pub chassis_freqs_hz: [f32; 2],
    pub chassis_bw_hz: [f32; 2],
    pub chassis_mix: f32,
    pub default_pitch_quantize: f32,
    pub default_jitter: f32,
    pub default_shimmer: f32,
    pub default_breathiness: f32,
    pub default_clarity: f32,
    pub default_metallic_resonance: f32,
}

/// Per-phoneme LSP target and excitation properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhoneData {
    pub observed: bool,
    pub lsp_steady: Vec<f32>,
    #[serde(default)]
    pub lsp_glide: Option<Vec<f32>>,
    pub aperiodicity: [f32; APERIODICITY_BANDS],
    pub gain_db: f32,
    pub base_duration_ms: f32,
    #[serde(default)]
    pub burst_duration_ms: f32,
    #[serde(default)]
    pub flags: Vec<String>,
}

/// Coarticulation timing and optional sparse diphone midpoint overrides.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CoarticulationParams {
    #[serde(default)]
    pub manner_tau_ms: MannerTauMs,
    #[serde(default)]
    pub diphones: Vec<DiphoneEntry>,
}

/// Transition smoothing time constants per phonetic manner class (ms).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MannerTauMs {
    pub vowel: f32,
    pub diphthong: f32,
    pub plosive: f32,
    pub affricate: f32,
    pub fricative: f32,
    pub nasal: f32,
    pub liquid: f32,
    pub glide: f32,
}

impl Default for MannerTauMs {
    fn default() -> Self {
        Self {
            vowel: 22.0,
            diphthong: 26.0,
            plosive: 10.0,
            affricate: 14.0,
            fricative: 14.0,
            nasal: 20.0,
            liquid: 24.0,
            glide: 22.0,
        }
    }
}

/// Optional sparse midpoint LSP envelope for a `(prev, next)` phone transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiphoneEntry {
    pub prev: String,
    pub next: String,
    pub boundary_dur_scale: f32,
    pub lsp_mid: Vec<f32>,
}

/// Partial runtime overrides used inside `emotion_presets` and JSON requests.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ProsodyOverrides {
    pub pitch_shift_semitones: Option<f32>,
    pub pitch_quantize: Option<f32>,
    pub speed: Option<f32>,
    pub volume: Option<f32>,
    pub vibrato_depth: Option<f32>,
    pub vibrato_rate_hz: Option<f32>,
    pub jitter: Option<f32>,
    pub shimmer: Option<f32>,
    pub breathiness: Option<f32>,
    pub tract_warp: Option<f32>,
    pub clarity: Option<f32>,
    pub metallic_resonance: Option<f32>,
}

/// Fully resolved, clamped runtime synthesis controls (`REQ-03`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProsodyParams {
    pub emotion_preset: Option<String>,
    pub pitch_shift_semitones: f32,
    pub pitch_quantize: f32,
    pub speed: f32,
    pub volume: f32,
    pub vibrato_depth: f32,
    pub vibrato_rate_hz: f32,
    pub jitter: f32,
    pub shimmer: f32,
    pub breathiness: f32,
    pub tract_warp: f32,
    pub clarity: f32,
    pub metallic_resonance: f32,
}

impl ProsodyParams {
    /// Build default controls from a loaded speaker's defaults.
    pub fn from_speaker(speaker: &SpeakerParams) -> Self {
        Self {
            emotion_preset: Some("neutral".to_owned()),
            pitch_shift_semitones: 0.0,
            pitch_quantize: speaker.default_pitch_quantize,
            speed: 1.0,
            volume: 1.0,
            vibrato_depth: 0.0,
            vibrato_rate_hz: 5.5,
            jitter: speaker.default_jitter,
            shimmer: speaker.default_shimmer,
            breathiness: speaker.default_breathiness,
            tract_warp: 0.0,
            clarity: speaker.default_clarity,
            metallic_resonance: speaker.default_metallic_resonance,
        }
        .sanitized()
    }

    /// Replace non-finite values with safe defaults and clamp all fields to contract bounds.
    pub fn sanitized(self) -> Self {
        Self {
            emotion_preset: self.emotion_preset,
            pitch_shift_semitones: clamp_finite(self.pitch_shift_semitones, -12.0, 12.0, 0.0),
            pitch_quantize: clamp_finite(self.pitch_quantize, 0.0, 1.0, 0.0),
            speed: clamp_finite(self.speed, 0.5, 2.0, 1.0),
            volume: clamp_finite(self.volume, 0.0, 1.5, 1.0),
            vibrato_depth: clamp_finite(self.vibrato_depth, 0.0, 1.0, 0.0),
            vibrato_rate_hz: clamp_finite(self.vibrato_rate_hz, 3.0, 8.0, 5.5),
            jitter: clamp_finite(self.jitter, 0.0, 1.0, 0.0),
            shimmer: clamp_finite(self.shimmer, 0.0, 1.0, 0.0),
            breathiness: clamp_finite(self.breathiness, 0.0, 1.0, 0.0),
            tract_warp: clamp_finite(self.tract_warp, -0.35, 0.35, 0.0),
            clarity: clamp_finite(self.clarity, 0.0, 1.0, 0.65),
            metallic_resonance: clamp_finite(self.metallic_resonance, 0.0, 1.0, 0.5),
        }
    }
}

impl VoiceModel {
    /// Parse and strictly validate a `.msv.json` payload (`NFR-02`, `NFR-05`).
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, EngineError> {
        if bytes.len() > MAX_MODEL_BYTES {
            return Err(EngineError::InvalidModel(format!(
                "payload exceeds {MAX_MODEL_BYTES} bytes (got {})",
                bytes.len()
            )));
        }
        let text = std::str::from_utf8(bytes)
            .map_err(|err| EngineError::InvalidModel(format!("invalid UTF-8: {err}")))?;
        Self::from_json_str(text)
    }

    /// Parse and strictly validate a `.msv.json` string (`NFR-02`, `NFR-05`).
    pub fn from_json_str(json: &str) -> Result<Self, EngineError> {
        if json.len() > MAX_MODEL_BYTES {
            return Err(EngineError::InvalidModel(format!(
                "payload exceeds {MAX_MODEL_BYTES} bytes (got {})",
                json.len()
            )));
        }
        let model: Self = serde_json::from_str(json)
            .map_err(|err| EngineError::InvalidModel(format!("JSON parse error: {err}")))?;
        model.validate()?;
        Ok(model)
    }

    /// Serialize this model to `.msv.json`.
    pub fn to_json_pretty(&self) -> Result<String, EngineError> {
        self.validate()?;
        serde_json::to_string_pretty(self)
            .map_err(|err| EngineError::InvalidModel(format!("JSON serialize error: {err}")))
    }

    /// Validate structural invariants, bounds, phone keys, and LSP ordering.
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.format != "msv" {
            return Err(EngineError::InvalidModel(format!(
                "unsupported format '{}', expected 'msv'",
                self.format
            )));
        }
        if self.version != 1 {
            return Err(EngineError::InvalidModel(format!(
                "unsupported version {}, expected 1",
                self.version
            )));
        }
        if self.sample_rate != 24_000 && self.sample_rate != 48_000 {
            return Err(EngineError::InvalidModel(format!(
                "unsupported sample_rate {}, expected 24000 or 48000",
                self.sample_rate
            )));
        }
        if self.lsp_order < MIN_LSP_ORDER
            || self.lsp_order > MAX_LSP_ORDER
            || self.lsp_order % 2 != 0
        {
            return Err(EngineError::InvalidModel(format!(
                "lsp_order {} must be even and in {MIN_LSP_ORDER}..={MAX_LSP_ORDER}",
                self.lsp_order
            )));
        }
        if self.aperiodicity_bands != APERIODICITY_BANDS {
            return Err(EngineError::InvalidModel(format!(
                "aperiodicity_bands must be {APERIODICITY_BANDS}, got {}",
                self.aperiodicity_bands
            )));
        }
        if !self.deemph_coeff.is_finite() || self.deemph_coeff < 0.0 || self.deemph_coeff >= 1.0 {
            return Err(EngineError::InvalidModel(
                "deemph_coeff must be finite and in [0.0, 1.0)".to_owned(),
            ));
        }

        validate_speaker(&self.speaker)?;

        if self.coarticulation.diphones.len() > MAX_DIPHONES {
            return Err(EngineError::InvalidModel(format!(
                "diphones count {} exceeds {MAX_DIPHONES}",
                self.coarticulation.diphones.len()
            )));
        }

        for (symbol, phone) in &self.phones {
            if PhoneId::from_symbol(symbol).is_none() {
                return Err(EngineError::InvalidModel(format!(
                    "unknown X-SAMPA phone symbol '{symbol}'"
                )));
            }
            validate_lsp_vector(&phone.lsp_steady, self.lsp_order, &format!("phones.{symbol}.lsp_steady"))?;
            if let Some(glide) = &phone.lsp_glide {
                validate_lsp_vector(glide, self.lsp_order, &format!("phones.{symbol}.lsp_glide"))?;
            }
            for (idx, &ap) in phone.aperiodicity.iter().enumerate() {
                if !ap.is_finite() || !(0.0..=1.0).contains(&ap) {
                    return Err(EngineError::InvalidModel(format!(
                        "phones.{symbol}.aperiodicity[{idx}] must be finite in [0.0, 1.0]"
                    )));
                }
            }
            if !phone.gain_db.is_finite()
                || !phone.base_duration_ms.is_finite()
                || phone.base_duration_ms < 0.0
                || !phone.burst_duration_ms.is_finite()
                || phone.burst_duration_ms < 0.0
            {
                return Err(EngineError::InvalidModel(format!(
                    "phones.{symbol} has invalid non-finite or negative scalar field"
                )));
            }
        }

        for (idx, diphone) in self.coarticulation.diphones.iter().enumerate() {
            if PhoneId::from_symbol(&diphone.prev).is_none()
                || PhoneId::from_symbol(&diphone.next).is_none()
            {
                return Err(EngineError::InvalidModel(format!(
                    "diphones[{idx}] references unknown phone symbol"
                )));
            }
            if !diphone.boundary_dur_scale.is_finite() || diphone.boundary_dur_scale <= 0.0 {
                return Err(EngineError::InvalidModel(format!(
                    "diphones[{idx}].boundary_dur_scale must be finite and > 0"
                )));
            }
            validate_lsp_vector(
                &diphone.lsp_mid,
                self.lsp_order,
                &format!("diphones[{idx}].lsp_mid"),
            )?;
        }

        Ok(())
    }
}

fn validate_speaker(s: &SpeakerParams) -> Result<(), EngineError> {
    let all_finite = [
        s.f0_mean_hz,
        s.f0_min_hz,
        s.f0_max_hz,
        s.tract_warp,
        s.glottal_open_quotient,
        s.spectral_tilt,
        s.metallic_source_mix,
        s.metallic_comb_gain,
        s.metallic_comb_detune,
        s.chassis_freqs_hz[0],
        s.chassis_freqs_hz[1],
        s.chassis_bw_hz[0],
        s.chassis_bw_hz[1],
        s.chassis_mix,
        s.default_pitch_quantize,
        s.default_jitter,
        s.default_shimmer,
        s.default_breathiness,
        s.default_clarity,
        s.default_metallic_resonance,
    ]
    .iter()
    .all(|v| v.is_finite());

    if !all_finite {
        return Err(EngineError::InvalidModel(
            "speaker contains non-finite float".to_owned(),
        ));
    }
    if s.f0_min_hz <= 0.0 || s.f0_min_hz > s.f0_mean_hz || s.f0_mean_hz > s.f0_max_hz {
        return Err(EngineError::InvalidModel(
            "speaker F0 range must satisfy 0 < f0_min_hz <= f0_mean_hz <= f0_max_hz".to_owned(),
        ));
    }
    Ok(())
}

fn validate_lsp_vector(angles: &[f32], expected_order: usize, field: &str) -> Result<(), EngineError> {
    if angles.len() != expected_order {
        return Err(EngineError::InvalidModel(format!(
            "{field} length {} does not match lsp_order {expected_order}",
            angles.len()
        )));
    }
    let mut prev = 0.0_f32;
    for (idx, &angle) in angles.iter().enumerate() {
        if !angle.is_finite() || angle <= 0.0 || angle >= PI {
            return Err(EngineError::InvalidModel(format!(
                "{field}[{idx}] must be finite and strictly inside (0, pi)"
            )));
        }
        if angle <= prev {
            return Err(EngineError::InvalidModel(format!(
                "{field} is not strictly ascending at index {idx}"
            )));
        }
        prev = angle;
    }
    Ok(())
}

fn clamp_finite(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

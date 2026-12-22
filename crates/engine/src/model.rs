//! Core data model, 56-phone inventory, prosody params, and `.msv.json` loader (`REQ-05`, `NFR-02`, `NFR-05`).

use std::collections::BTreeMap;
use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::dsp::poles_to_lsp;
use crate::error::EngineError;

/// Hard maximum `.msv.json` payload size (`2 MiB`, `NFR-02`).
pub const MAX_MODEL_BYTES: usize = 2_097_152;
/// Minimum allowed even LSP order.
pub const MIN_LSP_ORDER: usize = 12;
/// Maximum allowed even LSP order (also sizes fixed DSP buffers in `UtteranceStream`).
pub const MAX_LSP_ORDER: usize = 48;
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

    /// Phonetic manner class for coarticulation timing lookup (`manner_tau_ms`).
    pub const fn manner(self) -> PhoneManner {
        match self.0 {
            0 | 1 | 55 => PhoneManner::Silence,
            2..=16 => PhoneManner::Vowel,
            17..=21 => PhoneManner::Diphthong,
            22..=27 => PhoneManner::Plosive,
            28..=31 => PhoneManner::Affricate,
            32..=43 => PhoneManner::Fricative,
            44..=48 => PhoneManner::Nasal,
            49..=52 => PhoneManner::Liquid,
            _ => PhoneManner::Glide,
        }
    }
}

/// Phonetic manner class corresponding to `MannerTauMs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhoneManner {
    Silence,
    Vowel,
    Diphthong,
    Plosive,
    Affricate,
    Fricative,
    Nasal,
    Liquid,
    Glide,
}

/// Resolved per-phone acoustic parameters (loaded from `.msv.json` or built-in canonical prior).
#[derive(Debug, Clone)]
pub struct ResolvedPhone {
    pub observed: bool,
    pub lsp_steady: [f32; MAX_LSP_ORDER],
    pub lsp_glide: Option<[f32; MAX_LSP_ORDER]>,
    pub aperiodicity: [f32; APERIODICITY_BANDS],
    pub gain_db: f32,
    pub base_duration_ms: f32,
    pub burst_duration_ms: f32,
    pub is_voiced: bool,
    pub is_nasal: bool,
    pub is_plosive: bool,
    pub is_fricative: bool,
    pub is_trill: bool,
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

/// Default metallic comb harmonic multiplier (`2.0` = octave-bright even harmonics).
fn default_comb_harmonic() -> f32 {
    2.0
}

/// Default metallic comb feedback low-pass damping (`0.0` = bright/undamped, `0.85` = warm).
fn default_comb_damp() -> f32 {
    0.25
}

/// Default runtime expressiveness scale (`1.0` = charismatic default, `0.0` = flat/deadpan).
fn default_expressiveness() -> f32 {
    1.0
}

/// Pitch-adaptive high/low vocal-tract and spectral-tilt register tuning (`REQ-02`, `REQ-03`).
///
/// Analogous to UTAU `g`-flag tuning: as instantaneous `F0` shifts above or below `ref_f0_hz`,
/// applies smooth bounded vocal-tract core stabilization and upper-harmonic tilt compensation so
/// soaring highs stay full/never shrill and cool lows stay grounded/never muddy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegisterParams {
    /// Reference F0 anchor in Hz (`<= 0.0` falls back to `speaker.f0_mean_hz`).
    pub ref_f0_hz: f32,
    /// Vocal-tract warp offset reached at `+8` semitones above `ref_f0_hz` (`-0.25..=0.25`).
    pub high_tract_warp: f32,
    /// Vocal-tract warp offset reached at `-6` semitones below `ref_f0_hz` (`-0.25..=0.25`).
    pub low_tract_warp: f32,
    /// Harmonic tilt offset reached at `+8` semitones above `ref_f0_hz` (`-0.60..=0.60`).
    pub high_tilt: f32,
    /// Harmonic tilt offset reached at `-6` semitones below `ref_f0_hz` (`-0.60..=0.60`).
    pub low_tilt: f32,
}

impl Default for RegisterParams {
    /// Neutral no-op defaults so legacy v1 `.msv.json` files without a `register` block
    /// retain exact historical vocal-tract behavior.
    fn default() -> Self {
        Self {
            ref_f0_hz: 0.0,
            high_tract_warp: 0.0,
            low_tract_warp: 0.0,
            high_tilt: 0.0,
            low_tilt: 0.0,
        }
    }
}

impl RegisterParams {
    /// Recommended pitch-adaptive register tuning anchored at `ref_f0_hz`:
    /// gently stabilizes high-register core (preventing thinness/shrillness) and
    /// deepens/firms low-register body (preventing hollowness/muddiness).
    pub fn charismatic(ref_f0_hz: f32) -> Self {
        Self {
            ref_f0_hz,
            high_tract_warp: -0.03,
            low_tract_warp: -0.04,
            high_tilt: -0.08,
            low_tilt: 0.18,
        }
    }
}

/// Per-speaker prosodic character defaults (nested optional block in `.msv.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProsodyStyle {
    /// Multiplier on phrase intonation & stress excursion (`0.2..=2.5`, default `1.0`).
    pub pitch_range_scale: f32,
    /// Calm base declination across a phrase in semitones (`0.0..=6.0`, default `2.0`).
    pub declination_st: f32,
    /// Lexical primary stress hill height in semitones (`0.0..=5.0`, default `1.5`).
    pub stress_boost_st: f32,
    /// Exclamation phrase lift and peak accent boost in semitones (`0.0..=6.0`, default `2.6`).
    pub exclamation_boost_st: f32,
    /// Phrase-final question rise in semitones (`0.0..=8.0`, default `3.2`).
    pub question_rise_st: f32,
    /// Optional brief pitch scoop on vowel onset after silence/consonants (`-3.0..=2.0` st).
    pub onset_scoop_st: f32,
    /// Transient amplitude bite on voiced vowel onsets (`0.0..=1.0`, default `0.0`).
    pub attack_bite: f32,
    /// Syllable & phrase dynamic loudness contrast (`0.0..=1.0`, default `0.38`).
    pub dynamic_range: f32,
    /// F0 contour smoothing passes (`0..=4`; fewer passes keep crisper anime/synth steps).
    pub smooth_passes: u8,
}

impl Default for ProsodyStyle {
    fn default() -> Self {
        Self {
            pitch_range_scale: 1.0,
            declination_st: 2.0,
            stress_boost_st: 1.5,
            exclamation_boost_st: 2.6,
            question_rise_st: 3.2,
            onset_scoop_st: 0.0,
            attack_bite: 0.0,
            dynamic_range: 0.38,
            smooth_passes: 2,
        }
    }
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
    #[serde(default = "default_comb_harmonic")]
    pub metallic_comb_harmonic: f32,
    #[serde(default = "default_comb_damp")]
    pub metallic_comb_damp: f32,
    #[serde(default)]
    pub harmonic_tilt: f32,
    #[serde(default)]
    pub odd_even_balance: f32,
    #[serde(default)]
    pub voiced_ap_floor: f32,
    /// Optional voiced-source upper harmonic smoothing corner in Hz (`0.0` = disabled,
    /// `2500..=12000 Hz` gently strips harsh non-vocal sawtooth fizz for sine-pure clarity).
    #[serde(default)]
    pub harmonic_rolloff_hz: f32,
    pub chassis_freqs_hz: [f32; 2],
    pub chassis_bw_hz: [f32; 2],
    pub chassis_mix: f32,
    pub default_pitch_quantize: f32,
    #[serde(default = "default_expressiveness")]
    pub default_expressiveness: f32,
    pub default_jitter: f32,
    pub default_shimmer: f32,
    pub default_breathiness: f32,
    pub default_clarity: f32,
    pub default_metallic_resonance: f32,
    #[serde(default)]
    pub register: RegisterParams,
    #[serde(default)]
    pub prosody: ProsodyStyle,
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

impl MannerTauMs {
    /// Look up transition smoothing time constant (ms) for a phonetic manner class.
    pub fn for_manner(&self, manner: PhoneManner) -> f32 {
        let raw = match manner {
            PhoneManner::Silence => 12.0,
            PhoneManner::Vowel => self.vowel,
            PhoneManner::Diphthong => self.diphthong,
            PhoneManner::Plosive => self.plosive,
            PhoneManner::Affricate => self.affricate,
            PhoneManner::Fricative => self.fricative,
            PhoneManner::Nasal => self.nasal,
            PhoneManner::Liquid => self.liquid,
            PhoneManner::Glide => self.glide,
        };
        if raw.is_finite() {
            raw.clamp(4.0, 80.0)
        } else {
            18.0
        }
    }
}

impl Default for MannerTauMs {
    fn default() -> Self {
        Self {
            vowel: 16.0,
            diphthong: 20.0,
            plosive: 7.0,
            affricate: 10.0,
            fricative: 10.0,
            nasal: 14.0,
            liquid: 14.0,
            glide: 14.0,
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
    #[serde(default)]
    pub expressiveness: Option<f32>,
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
    pub expressiveness: f32,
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
            expressiveness: speaker.default_expressiveness,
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

    /// Resolve runtime controls in exact precedence order:
    /// `speaker defaults -> emotion_preset overrides -> request overrides` (`REQ-03`).
    pub fn resolve(
        model: &VoiceModel,
        emotion_preset: Option<&str>,
        request: &ProsodyOverrides,
    ) -> Result<Self, EngineError> {
        let mut params = Self::from_speaker(&model.speaker);
        match emotion_preset {
            Some(name) => {
                let preset = model.emotion_presets.get(name).ok_or_else(|| {
                    EngineError::InvalidParam(format!("unknown emotion preset '{name}'"))
                })?;
                params.emotion_preset = Some(name.to_owned());
                params.apply_overrides(preset);
            }
            None => {
                if let Some(neutral) = model.emotion_presets.get("neutral") {
                    params.apply_overrides(neutral);
                }
            }
        }
        params.apply_overrides(request);
        Ok(params.sanitized())
    }

    /// Apply any `Some(...)` fields from a partial override object onto `self`.
    pub fn apply_overrides(&mut self, ov: &ProsodyOverrides) {
        if let Some(v) = ov.pitch_shift_semitones {
            self.pitch_shift_semitones = v;
        }
        if let Some(v) = ov.pitch_quantize {
            self.pitch_quantize = v;
        }
        if let Some(v) = ov.expressiveness {
            self.expressiveness = v;
        }
        if let Some(v) = ov.speed {
            self.speed = v;
        }
        if let Some(v) = ov.volume {
            self.volume = v;
        }
        if let Some(v) = ov.vibrato_depth {
            self.vibrato_depth = v;
        }
        if let Some(v) = ov.vibrato_rate_hz {
            self.vibrato_rate_hz = v;
        }
        if let Some(v) = ov.jitter {
            self.jitter = v;
        }
        if let Some(v) = ov.shimmer {
            self.shimmer = v;
        }
        if let Some(v) = ov.breathiness {
            self.breathiness = v;
        }
        if let Some(v) = ov.tract_warp {
            self.tract_warp = v;
        }
        if let Some(v) = ov.clarity {
            self.clarity = v;
        }
        if let Some(v) = ov.metallic_resonance {
            self.metallic_resonance = v;
        }
    }

    /// Replace non-finite values with safe defaults and clamp all fields to contract bounds.
    pub fn sanitized(self) -> Self {
        Self {
            emotion_preset: self.emotion_preset,
            pitch_shift_semitones: clamp_finite(self.pitch_shift_semitones, -12.0, 12.0, 0.0),
            pitch_quantize: clamp_finite(self.pitch_quantize, 0.0, 1.0, 0.0),
            expressiveness: clamp_finite(self.expressiveness, 0.0, 2.0, 1.0),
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

    /// Return default base duration (ms) for any of the 56 phones, falling back to canonical priors.
    pub fn base_duration_ms(&self, phone: PhoneId) -> f32 {
        if let Some(pd) = self.phones.get(phone.as_symbol()) {
            pd.base_duration_ms
        } else {
            CANONICAL_PRIORS[phone.index()].base_duration_ms
        }
    }

    /// Resolve a phone from `.msv.json`, or synthesize its built-in canonical prior for
    /// this model's `(sample_rate, lsp_order)` when omitted (`REQ-05`).
    pub fn resolve_phone(&self, phone: PhoneId) -> ResolvedPhone {
        let ord = self.lsp_order;
        if let Some(pd) = self.phones.get(phone.as_symbol()) {
            let mut lsp_steady = [0.0_f32; MAX_LSP_ORDER];
            lsp_steady[..ord].copy_from_slice(&pd.lsp_steady[..ord]);

            let lsp_glide = pd.lsp_glide.as_ref().map(|g| {
                let mut arr = [0.0_f32; MAX_LSP_ORDER];
                arr[..ord].copy_from_slice(&g[..ord]);
                arr
            });

            let has = |flag: &str| pd.flags.iter().any(|f| f == flag);
            return ResolvedPhone {
                observed: pd.observed,
                lsp_steady,
                lsp_glide,
                aperiodicity: pd.aperiodicity,
                gain_db: pd.gain_db,
                base_duration_ms: pd.base_duration_ms,
                burst_duration_ms: pd.burst_duration_ms,
                is_voiced: has("voiced"),
                is_nasal: has("nasal"),
                is_plosive: has("plosive"),
                is_fricative: has("fricative"),
                is_trill: has("trill_mod"),
            };
        }

        let spec = &CANONICAL_PRIORS[phone.index()];
        let mut lsp_steady = [0.0_f32; MAX_LSP_ORDER];
        poles_to_lsp(&spec.poles, self.sample_rate, ord, &mut lsp_steady[..ord]);

        let lsp_glide = spec.glide_poles.map(|gp| {
            let mut arr = [0.0_f32; MAX_LSP_ORDER];
            poles_to_lsp(&gp, self.sample_rate, ord, &mut arr[..ord]);
            arr
        });

        ResolvedPhone {
            observed: false,
            lsp_steady,
            lsp_glide,
            aperiodicity: spec.aperiodicity,
            gain_db: spec.gain_db,
            base_duration_ms: spec.base_duration_ms,
            burst_duration_ms: spec.burst_duration_ms,
            is_voiced: (spec.flags & FLAG_VOICED) != 0,
            is_nasal: (spec.flags & FLAG_NASAL) != 0,
            is_plosive: (spec.flags & FLAG_PLOSIVE) != 0,
            is_fricative: (spec.flags & FLAG_FRICATIVE) != 0,
            is_trill: (spec.flags & FLAG_TRILL) != 0,
        }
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
        s.metallic_comb_harmonic,
        s.metallic_comb_damp,
        s.harmonic_tilt,
        s.odd_even_balance,
        s.voiced_ap_floor,
        s.harmonic_rolloff_hz,
        s.chassis_freqs_hz[0],
        s.chassis_freqs_hz[1],
        s.chassis_bw_hz[0],
        s.chassis_bw_hz[1],
        s.chassis_mix,
        s.default_pitch_quantize,
        s.default_expressiveness,
        s.default_jitter,
        s.default_shimmer,
        s.default_breathiness,
        s.default_clarity,
        s.default_metallic_resonance,
        s.register.ref_f0_hz,
        s.register.high_tract_warp,
        s.register.low_tract_warp,
        s.register.high_tilt,
        s.register.low_tilt,
        s.prosody.pitch_range_scale,
        s.prosody.declination_st,
        s.prosody.stress_boost_st,
        s.prosody.exclamation_boost_st,
        s.prosody.question_rise_st,
        s.prosody.onset_scoop_st,
        s.prosody.attack_bite,
        s.prosody.dynamic_range,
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

const FLAG_VOICED: u8 = 1 << 0;
const FLAG_NASAL: u8 = 1 << 1;
const FLAG_PLOSIVE: u8 = 1 << 2;
const FLAG_FRICATIVE: u8 = 1 << 3;
const FLAG_TRILL: u8 = 1 << 4;

struct PhonePriorSpec {
    poles: [(f32, f32); 4],
    glide_poles: Option<[(f32, f32); 4]>,
    aperiodicity: [f32; APERIODICITY_BANDS],
    gain_db: f32,
    base_duration_ms: f32,
    burst_duration_ms: f32,
    flags: u8,
}

const VOWEL_AP: [f32; 5] = [0.001, 0.004, 0.02, 0.08, 0.22];
const NASAL_AP: [f32; 5] = [0.002, 0.01, 0.04, 0.14, 0.30];
const LIQUID_AP: [f32; 5] = [0.002, 0.008, 0.04, 0.12, 0.28];
const UNVOICED_FRIC_AP: [f32; 5] = [1.0, 1.0, 1.0, 1.0, 1.0];
const VOICED_FRIC_AP: [f32; 5] = [0.10, 0.40, 0.85, 0.94, 0.98];
const UNVOICED_STOP_AP: [f32; 5] = [0.85, 0.92, 0.98, 1.0, 1.0];
const VOICED_STOP_AP: [f32; 5] = [0.20, 0.65, 0.90, 0.96, 1.0];

const fn prior(
    poles: [(f32, f32); 4],
    glide_poles: Option<[(f32, f32); 4]>,
    aperiodicity: [f32; 5],
    gain_db: f32,
    base_duration_ms: f32,
    burst_duration_ms: f32,
    flags: u8,
) -> PhonePriorSpec {
    PhonePriorSpec {
        poles,
        glide_poles,
        aperiodicity,
        gain_db,
        base_duration_ms,
        burst_duration_ms,
        flags,
    }
}

/// Built-in canonical acoustic priors for all 56 X-SAMPA phones (`0..=55`).
/// Converted dynamically to `(sample_rate, lsp_order)` on load/stream init.
const CANONICAL_PRIORS: [PhonePriorSpec; 56] = [
    // 0: SIL (silence)
    prior([(550.0, 300.0), (1650.0, 400.0), (2750.0, 500.0), (3850.0, 600.0)], None, [1.0; 5], -60.0, 80.0, 0.0, 0),
    // 1: BR (breath)
    prior([(650.0, 350.0), (1700.0, 450.0), (2850.0, 550.0), (4200.0, 650.0)], None, [0.75, 0.85, 0.92, 0.96, 1.0], -16.0, 110.0, 0.0, FLAG_FRICATIVE),

    // 2..=16: Monophthongs (15) — bright female/synthetic vocal tract
    // 2: i (/i/)
    prior([(310.0, 65.0), (2550.0, 110.0), (3300.0, 150.0), (4100.0, 190.0)], None, VOWEL_AP, 0.0, 108.0, 0.0, FLAG_VOICED),
    // 3: I (/ɪ/)
    prior([(440.0, 75.0), (2180.0, 110.0), (2980.0, 150.0), (3950.0, 190.0)], None, VOWEL_AP, 0.0, 86.0, 0.0, FLAG_VOICED),
    // 4: e (/e/)
    prior([(500.0, 75.0), (2150.0, 105.0), (2950.0, 145.0), (3900.0, 185.0)], None, VOWEL_AP, 0.0, 108.0, 0.0, FLAG_VOICED),
    // 5: E (/ɛ/)
    prior([(610.0, 80.0), (1950.0, 110.0), (2850.0, 150.0), (3850.0, 185.0)], None, VOWEL_AP, 0.0, 96.0, 0.0, FLAG_VOICED),
    // 6: { (/æ/)
    prior([(760.0, 85.0), (1850.0, 115.0), (2750.0, 150.0), (3850.0, 190.0)], None, VOWEL_AP, 0.5, 112.0, 0.0, FLAG_VOICED),
    // 7: a (/a/)
    prior([(800.0, 80.0), (1320.0, 100.0), (2850.0, 140.0), (3900.0, 180.0)], None, VOWEL_AP, 0.0, 110.0, 0.0, FLAG_VOICED),
    // 8: A (/ɑ/)
    prior([(780.0, 85.0), (1180.0, 100.0), (2750.0, 145.0), (3800.0, 185.0)], None, VOWEL_AP, 0.0, 115.0, 0.0, FLAG_VOICED),
    // 9: O (/ɔ/)
    prior([(620.0, 80.0), (960.0, 95.0), (2700.0, 145.0), (3780.0, 185.0)], None, VOWEL_AP, 0.0, 112.0, 0.0, FLAG_VOICED),
    // 10: o (/o/)
    prior([(510.0, 75.0), (960.0, 95.0), (2650.0, 140.0), (3750.0, 180.0)], None, VOWEL_AP, 0.0, 108.0, 0.0, FLAG_VOICED),
    // 11: U (/ʊ/)
    prior([(460.0, 75.0), (1120.0, 100.0), (2600.0, 145.0), (3750.0, 185.0)], None, VOWEL_AP, -0.5, 86.0, 0.0, FLAG_VOICED),
    // 12: u (/u/)
    prior([(350.0, 70.0), (920.0, 95.0), (2550.0, 140.0), (3700.0, 180.0)], None, VOWEL_AP, -0.5, 108.0, 0.0, FLAG_VOICED),
    // 13: M (/ɯ/ ja unrounded u)
    prior([(370.0, 70.0), (1380.0, 105.0), (2550.0, 145.0), (3750.0, 185.0)], None, VOWEL_AP, -0.5, 98.0, 0.0, FLAG_VOICED),
    // 14: @ (/ə/ schwa)
    prior([(550.0, 85.0), (1580.0, 115.0), (2700.0, 155.0), (3800.0, 190.0)], None, VOWEL_AP, -1.5, 65.0, 0.0, FLAG_VOICED),
    // 15: V (/ʌ/)
    prior([(670.0, 85.0), (1350.0, 105.0), (2720.0, 150.0), (3820.0, 185.0)], None, VOWEL_AP, 0.0, 92.0, 0.0, FLAG_VOICED),
    // 16: 3 (/ɝ/ r-colored)
    prior([(520.0, 80.0), (1450.0, 105.0), (1850.0, 130.0), (3650.0, 185.0)], None, VOWEL_AP, -0.5, 112.0, 0.0, FLAG_VOICED),

    // 17..=21: Diphthongs (5)
    // 17: eI
    prior([(520.0, 75.0), (2100.0, 105.0), (2950.0, 145.0), (3900.0, 185.0)], Some([(330.0, 70.0), (2500.0, 110.0), (3250.0, 150.0), (4050.0, 190.0)]), VOWEL_AP, 0.0, 160.0, 0.0, FLAG_VOICED),
    // 18: aI
    prior([(800.0, 80.0), (1320.0, 100.0), (2850.0, 140.0), (3900.0, 180.0)], Some([(340.0, 70.0), (2480.0, 110.0), (3220.0, 150.0), (4050.0, 190.0)]), VOWEL_AP, 0.0, 165.0, 0.0, FLAG_VOICED),
    // 19: OI
    prior([(580.0, 80.0), (960.0, 95.0), (2680.0, 145.0), (3760.0, 185.0)], Some([(350.0, 70.0), (2420.0, 110.0), (3180.0, 150.0), (4000.0, 190.0)]), VOWEL_AP, 0.0, 165.0, 0.0, FLAG_VOICED),
    // 20: aU
    prior([(800.0, 80.0), (1320.0, 100.0), (2850.0, 140.0), (3900.0, 180.0)], Some([(380.0, 75.0), (960.0, 95.0), (2580.0, 145.0), (3720.0, 185.0)]), VOWEL_AP, 0.0, 165.0, 0.0, FLAG_VOICED),
    // 21: oU
    prior([(530.0, 75.0), (980.0, 95.0), (2650.0, 145.0), (3750.0, 185.0)], Some([(360.0, 70.0), (900.0, 95.0), (2550.0, 140.0), (3700.0, 180.0)]), VOWEL_AP, 0.0, 160.0, 0.0, FLAG_VOICED),

    // 22..=27: Plosives (6)
    // 22: p
    prior([(900.0, 350.0), (1850.0, 450.0), (3200.0, 550.0), (4800.0, 650.0)], None, UNVOICED_STOP_AP, -3.5, 64.0, 13.0, FLAG_PLOSIVE),
    // 23: b
    prior([(260.0, 95.0), (1100.0, 300.0), (2200.0, 400.0), (3500.0, 550.0)], None, VOICED_STOP_AP, -2.5, 58.0, 12.0, FLAG_VOICED | FLAG_PLOSIVE),
    // 24: t
    prior([(3400.0, 450.0), (4900.0, 550.0), (6600.0, 650.0), (8400.0, 750.0)], None, UNVOICED_STOP_AP, -5.5, 64.0, 14.0, FLAG_PLOSIVE),
    // 25: d
    prior([(280.0, 95.0), (2400.0, 350.0), (3900.0, 480.0), (5800.0, 600.0)], None, VOICED_STOP_AP, -2.5, 58.0, 12.0, FLAG_VOICED | FLAG_PLOSIVE),
    // 26: k
    prior([(1900.0, 320.0), (3100.0, 420.0), (4600.0, 550.0), (6400.0, 650.0)], None, UNVOICED_STOP_AP, -4.0, 68.0, 15.0, FLAG_PLOSIVE),
    // 27: g
    prior([(280.0, 95.0), (1950.0, 300.0), (3150.0, 420.0), (4800.0, 580.0)], None, VOICED_STOP_AP, -2.5, 60.0, 12.0, FLAG_VOICED | FLAG_PLOSIVE),

    // 28..=31: Affricates (4)
    // 28: tS (/tʃ/)
    prior([(2700.0, 380.0), (4000.0, 480.0), (5600.0, 600.0), (7400.0, 700.0)], None, UNVOICED_FRIC_AP, -4.5, 84.0, 14.0, FLAG_PLOSIVE | FLAG_FRICATIVE),
    // 29: dZ (/dʒ/)
    prior([(280.0, 95.0), (2650.0, 380.0), (4000.0, 480.0), (5700.0, 600.0)], None, VOICED_FRIC_AP, -4.0, 78.0, 12.0, FLAG_VOICED | FLAG_PLOSIVE | FLAG_FRICATIVE),
    // 30: ts
    prior([(5000.0, 450.0), (6600.0, 550.0), (8200.0, 650.0), (9600.0, 750.0)], None, UNVOICED_FRIC_AP, -5.0, 80.0, 13.0, FLAG_PLOSIVE | FLAG_FRICATIVE),
    // 31: dz
    prior([(280.0, 95.0), (4600.0, 450.0), (6300.0, 550.0), (8000.0, 650.0)], None, VOICED_FRIC_AP, -4.5, 74.0, 12.0, FLAG_VOICED | FLAG_PLOSIVE | FLAG_FRICATIVE),

    // 32..=43: Fricatives (12)
    // 32: f
    prior([(2200.0, 650.0), (4500.0, 800.0), (6800.0, 850.0), (9000.0, 900.0)], None, UNVOICED_FRIC_AP, -7.0, 74.0, 0.0, FLAG_FRICATIVE),
    // 33: v
    prior([(280.0, 95.0), (2100.0, 550.0), (4400.0, 750.0), (6800.0, 850.0)], None, VOICED_FRIC_AP, -6.5, 68.0, 0.0, FLAG_VOICED | FLAG_FRICATIVE),
    // 34: T (/θ/)
    prior([(2800.0, 700.0), (5200.0, 800.0), (7400.0, 850.0), (9400.0, 900.0)], None, UNVOICED_FRIC_AP, -7.5, 72.0, 0.0, FLAG_FRICATIVE),
    // 35: D (/ð/)
    prior([(290.0, 95.0), (2400.0, 600.0), (4800.0, 750.0), (7200.0, 85.0)], None, VOICED_FRIC_AP, -7.0, 62.0, 0.0, FLAG_VOICED | FLAG_FRICATIVE),
    // 36: s
    prior([(5400.0, 420.0), (6900.0, 520.0), (8400.0, 620.0), (9800.0, 720.0)], None, UNVOICED_FRIC_AP, -6.5, 70.0, 0.0, FLAG_FRICATIVE),
    // 37: z
    prior([(280.0, 95.0), (5000.0, 450.0), (6700.0, 550.0), (8300.0, 650.0)], None, VOICED_FRIC_AP, -5.5, 70.0, 0.0, FLAG_VOICED | FLAG_FRICATIVE),
    // 38: S (/ʃ/)
    prior([(2650.0, 380.0), (3950.0, 480.0), (5500.0, 580.0), (7300.0, 680.0)], None, UNVOICED_FRIC_AP, -5.0, 74.0, 0.0, FLAG_FRICATIVE),
    // 39: Z (/ʒ/)
    prior([(280.0, 95.0), (2600.0, 380.0), (3900.0, 480.0), (5500.0, 580.0)], None, VOICED_FRIC_AP, -5.0, 70.0, 0.0, FLAG_VOICED | FLAG_FRICATIVE),
    // 40: C (/ç/ ja hi)
    prior([(3100.0, 400.0), (4600.0, 500.0), (6400.0, 600.0), (8200.0, 700.0)], None, UNVOICED_FRIC_AP, -5.5, 70.0, 0.0, FLAG_FRICATIVE),
    // 41: p\ (/ɸ/ ja fu)
    prior([(1350.0, 480.0), (2600.0, 600.0), (4400.0, 750.0), (6800.0, 850.0)], None, UNVOICED_FRIC_AP, -6.5, 70.0, 0.0, FLAG_FRICATIVE),
    // 42: x (es j)
    prior([(1650.0, 380.0), (2950.0, 480.0), (4500.0, 600.0), (6600.0, 720.0)], None, UNVOICED_FRIC_AP, -5.5, 72.0, 0.0, FLAG_FRICATIVE),
    // 43: h
    prior([(750.0, 320.0), (1750.0, 420.0), (2950.0, 520.0), (4300.0, 650.0)], None, [0.75, 0.85, 0.92, 0.97, 1.0], -8.0, 68.0, 0.0, FLAG_FRICATIVE),

    // 44..=48: Nasals (5)
    // 44: m
    prior([(270.0, 75.0), (1150.0, 220.0), (2450.0, 280.0), (3650.0, 340.0)], None, NASAL_AP, -4.5, 72.0, 0.0, FLAG_VOICED | FLAG_NASAL),
    // 45: n
    prior([(280.0, 75.0), (1650.0, 220.0), (2650.0, 280.0), (3750.0, 340.0)], None, NASAL_AP, -4.0, 68.0, 0.0, FLAG_VOICED | FLAG_NASAL),
    // 46: J (/ɲ/ es ñ, ja ny)
    prior([(280.0, 75.0), (2150.0, 210.0), (2950.0, 260.0), (3900.0, 320.0)], None, NASAL_AP, -4.0, 76.0, 0.0, FLAG_VOICED | FLAG_NASAL),
    // 47: N (/ŋ/)
    prior([(280.0, 75.0), (1250.0, 240.0), (2350.0, 290.0), (3600.0, 350.0)], None, NASAL_AP, -4.5, 76.0, 0.0, FLAG_VOICED | FLAG_NASAL),
    // 48: N\ (ja moraic ん)
    prior([(290.0, 80.0), (1450.0, 230.0), (2550.0, 280.0), (3700.0, 340.0)], None, NASAL_AP, -4.5, 92.0, 0.0, FLAG_VOICED | FLAG_NASAL),

    // 49..=52: Liquids/Rhotics (4)
    // 49: l
    prior([(360.0, 80.0), (1150.0, 140.0), (2850.0, 200.0), (3850.0, 260.0)], None, LIQUID_AP, -2.5, 66.0, 0.0, FLAG_VOICED),
    // 50: r\ (/ɹ/ en)
    prior([(420.0, 85.0), (1380.0, 140.0), (1780.0, 160.0), (3550.0, 250.0)], None, LIQUID_AP, -2.5, 68.0, 0.0, FLAG_VOICED),
    // 51: 4 (/ɾ/ ja r, es tap)
    prior([(390.0, 95.0), (1680.0, 190.0), (2720.0, 240.0), (3780.0, 300.0)], None, [0.08, 0.16, 0.30, 0.50, 0.70], -3.0, 38.0, 0.0, FLAG_VOICED),
    // 52: rr (es trill)
    prior([(390.0, 90.0), (1680.0, 180.0), (2720.0, 230.0), (3780.0, 290.0)], None, [0.06, 0.14, 0.28, 0.48, 0.68], -3.0, 108.0, 0.0, FLAG_VOICED | FLAG_TRILL),

    // 53..=55: Glides & Geminate (3)
    // 53: j
    prior([(320.0, 70.0), (2480.0, 120.0), (3200.0, 160.0), (4050.0, 200.0)], None, LIQUID_AP, -1.5, 56.0, 0.0, FLAG_VOICED),
    // 54: w
    prior([(360.0, 75.0), (880.0, 105.0), (2500.0, 160.0), (3680.0, 210.0)], None, LIQUID_AP, -1.5, 58.0, 0.0, FLAG_VOICED),
    // 55: Q (ja sokuon / glottal hold)
    prior([(550.0, 300.0), (1650.0, 400.0), (2750.0, 500.0), (3850.0, 600.0)], None, [1.0; 5], -60.0, 78.0, 0.0, 0),
];

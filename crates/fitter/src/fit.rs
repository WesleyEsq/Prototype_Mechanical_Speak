//! Stage 4: Phone aggregation, relative `gain_db`, global `prior_tract_warp` fitting,
//! cross-lingual projection, and coarticulation extraction (`REQ-04`, `REQ-05`).

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;

use ms_engine::dsp::{enforce_lsp_stability, lsp_to_lpc, warp_lsp_formants};
use ms_engine::model::MAX_DIPHONES;
use ms_engine::{
    CoarticulationParams, DiphoneEntry, MannerTauMs, PhoneData, PhoneId, PhoneManner,
    ProsodyOverrides, ProsodyStyle, SpeakerParams, VoiceModel, APERIODICITY_BANDS, MAX_LSP_ORDER,
    PHONE_SYMBOLS,
};

use crate::align::{AlignedSegment, Stage2Segments};
use crate::analyze::{load_stage3_features, FrameFeatures, Stage3Features};
use crate::corpus::{
    fnv1a_hex, load_or_init_project_meta, save_project_meta, ConditionedClip, Stage1Manifest,
};
use crate::error::FitterError;

/// Result summary from Stage 4 model fitting.
#[derive(Debug, Clone)]
pub struct Stage4Summary {
    pub fitted_prior_tract_warp: f32,
    pub observed_phones: usize,
    pub diphone_count: usize,
    pub mean_vowel_lsd_db: f32,
    pub model: VoiceModel,
}

struct PhoneAccumulator<'a> {
    steady_frames: Vec<&'a FrameFeatures>,
    glide_frames: Vec<&'a FrameFeatures>,
    true_rms_dbs: Vec<f32>,
    durations_ms: Vec<f32>,
    burst_durations_ms: Vec<f32>,
}

impl<'a> PhoneAccumulator<'a> {
    fn new() -> Self {
        Self {
            steady_frames: Vec::new(),
            glide_frames: Vec::new(),
            true_rms_dbs: Vec::new(),
            durations_ms: Vec::new(),
            burst_durations_ms: Vec::new(),
        }
    }
}

/// Runs Stage 4 aggregation, global `prior_tract_warp` search, cross-lingual projection, and
/// coarticulation extraction, writing `<project_dir>/stage4_model.msv.json`.
pub fn run_stage4(
    project_dir: &Path,
    voice_id: &str,
    display_name: &str,
) -> Result<Stage4Summary, FitterError> {
    let stage1: Stage1Manifest = serde_json::from_str(
        &fs::read_to_string(project_dir.join("stage1_manifest.json")).map_err(|_| {
            FitterError::StagePrecondition(
                "stage1_manifest.json missing; run Stage 1 first".to_owned(),
            )
        })?,
    )?;
    let stage2: Stage2Segments = serde_json::from_str(
        &fs::read_to_string(project_dir.join("stage2_segments.json")).map_err(|_| {
            FitterError::StagePrecondition(
                "stage2_segments.json missing; run Stage 2 first".to_owned(),
            )
        })?,
    )?;
    let stage3: Stage3Features = load_stage3_features(project_dir)?;

    let stage1_by_id: HashMap<&str, &ConditionedClip> =
        stage1.clips.iter().map(|c| (c.id.as_str(), c)).collect();
    let stage3_by_id: HashMap<&str, &[FrameFeatures]> = stage3
        .clips
        .iter()
        .map(|c| (c.id.as_str(), c.frames.as_slice()))
        .collect();

    let lsp_order = stage3.lsp_order;
    let sample_rate = stage3.sample_rate;

    // 1. Accumulate steady frames, true pre-normalization RMS, durations, and bursts per phone.
    let mut accum: HashMap<PhoneId, PhoneAccumulator<'_>> = HashMap::new();
    let mut vowel_f0s: Vec<f32> = Vec::new();
    let mut vowel_tilts: Vec<f32> = Vec::new();
    let mut vowel_periodicities: Vec<f32> = Vec::new();
    let mut vowel_breath_aps: Vec<f32> = Vec::new();
    let mut vowel_jitters: Vec<f32> = Vec::new();
    let mut vowel_shimmers: Vec<f32> = Vec::new();
    let mut vowel_true_rms_dbs: Vec<f32> = Vec::new();

    // Collect sparse diphone transition midpoints from adjacent non-silent segments.
    let mut diphone_lsps: BTreeMap<(String, String), Vec<Vec<f32>>> = BTreeMap::new();

    for aligned_clip in &stage2.clips {
        let Some(&cond) = stage1_by_id.get(aligned_clip.id.as_str()) else {
            continue;
        };
        let Some(&frames) = stage3_by_id.get(aligned_clip.id.as_str()) else {
            continue;
        };
        let norm_gain_db = cond.stats.norm_gain_db;

        for (seg_idx, seg) in aligned_clip.segments.iter().enumerate() {
            let Some(pid) = PhoneId::from_symbol(&seg.phone) else {
                continue;
            };
            if pid == PhoneId::SIL {
                continue;
            }
            let manner = pid.manner();
            let selected = select_segment_frames(frames, seg);
            if selected.is_empty() {
                continue;
            }

            let entry = accum.entry(pid).or_insert_with(PhoneAccumulator::new);
            entry.durations_ms.push((seg.release_ms - seg.onset_ms).max(12.0));
            if seg.burst_duration_ms > 0.0 {
                entry.burst_durations_ms.push(seg.burst_duration_ms);
            }

            if manner == PhoneManner::Diphthong && selected.len() >= 4 {
                let head_end = (selected.len() * 2 / 5).max(1);
                let tail_start = (selected.len() * 2 / 3).min(selected.len() - 1);
                entry.steady_frames.extend_from_slice(&selected[..head_end]);
                entry.glide_frames.extend_from_slice(&selected[tail_start..]);
            } else {
                entry.steady_frames.extend_from_slice(&selected);
            }

            for f in &selected {
                let true_rms_db = f.rms_db - norm_gain_db;
                entry.true_rms_dbs.push(true_rms_db);
                if matches!(manner, PhoneManner::Vowel | PhoneManner::Diphthong) {
                    vowel_true_rms_dbs.push(true_rms_db);
                    if f.voiced && f.f0_hz > 55.0 {
                        vowel_f0s.push(f.f0_hz);
                        vowel_tilts.push(f.spectral_tilt);
                        vowel_periodicities.push(f.periodicity);
                        vowel_breath_aps.push(0.5 * (f.aperiodicity[2] + f.aperiodicity[3]));
                    }
                }
            }

            // Estimate cycle/frame-level jitter & shimmer on steady vowel interiors.
            if matches!(manner, PhoneManner::Vowel | PhoneManner::Diphthong) && selected.len() >= 3 {
                for pair in selected.windows(2) {
                    if pair[0].voiced && pair[1].voiced && pair[0].f0_hz > 55.0 {
                        let df0 = (pair[1].f0_hz - pair[0].f0_hz).abs() / pair[0].f0_hz;
                        if df0 < 0.08 {
                            vowel_jitters.push(df0);
                        }
                        let drms = (pair[1].rms_db - pair[0].rms_db).abs();
                        if drms < 4.0 {
                            vowel_shimmers.push(drms);
                        }
                    }
                }
            }

            // Capture boundary midpoint LSP for sparse diphone coarticulation.
            if let Some(next_seg) = aligned_clip.segments.get(seg_idx + 1) {
                if let Some(next_pid) = PhoneId::from_symbol(&next_seg.phone) {
                    if next_pid != PhoneId::SIL && (next_seg.onset_ms - seg.release_ms).abs() <= 20.0 {
                        let boundary_ms = 0.5 * (seg.release_ms + next_seg.onset_ms);
                        let near: Vec<&FrameFeatures> = frames
                            .iter()
                            .filter(|f| (f.center_ms - boundary_ms).abs() <= 10.0)
                            .collect();
                        if !near.is_empty() {
                            let mid_lsp = median_lsp(&near, lsp_order);
                            diphone_lsps
                                .entry((seg.phone.clone(), next_seg.phone.clone()))
                                .or_default()
                                .push(mid_lsp);
                        }
                    }
                }
            }
        }
    }

    // 2. Compute speaker-level pitch, timbre, and metallic seeds.
    let f0_mean_hz = median_f32(&mut vowel_f0s)
        .unwrap_or(245.0)
        .clamp(70.0, 650.0);
    let f0_min_hz = (f0_mean_hz * 0.65).clamp(55.0, (f0_mean_hz - 20.0).max(55.0));
    let f0_max_hz = (f0_mean_hz * 1.95).clamp(f0_mean_hz + 60.0, 900.0);
    let spectral_tilt = median_f32(&mut vowel_tilts)
        .unwrap_or(-0.30)
        .clamp(-0.85, 0.45);
    let med_periodicity = median_f32(&mut vowel_periodicities).unwrap_or(0.92);
    let med_jitter = median_f32(&mut vowel_jitters).unwrap_or(0.004);
    let med_shimmer_db = median_f32(&mut vowel_shimmers).unwrap_or(0.25);
    let med_breath = median_f32(&mut vowel_breath_aps).unwrap_or(0.10);

    // Pure synthetic voices (high periodicity, near-zero jitter) get crystalline, sine-pure
    // defaults (low quantization, restrained comb/chassis shimmer, gentle upper fizz rolloff)
    // paired with expressive prosody and pitch-adaptive high/low register tuning.
    let sc = stage3.source_character;
    let synthetic_factor = ((med_periodicity - 0.90) / 0.09).clamp(0.0, 1.0);
    let default_jitter = (med_jitter * 10.0).clamp(0.0, 0.14);
    let default_shimmer = (med_shimmer_db * 0.20).clamp(0.0, 0.14);
    let default_breathiness = if synthetic_factor > 0.65 {
        (med_breath * 0.18).clamp(0.0, 0.03)
    } else {
        (med_breath * 0.50).clamp(0.0, 0.24)
    };
    let default_pitch_quantize = (0.04 + 0.04 * synthetic_factor).clamp(0.0, 0.10);
    let default_metallic_resonance = (0.16 + 0.08 * synthetic_factor).clamp(0.14, 0.25);
    let harmonic_rolloff_hz = if synthetic_factor > 0.55 { 7_800.0 } else { 0.0 };

    let prosody = ProsodyStyle {
        pitch_range_scale: (1.05 + 0.12 * synthetic_factor).clamp(1.0, 1.22),
        declination_st: 1.6,
        stress_boost_st: (1.7 + 0.25 * synthetic_factor).clamp(1.6, 2.0),
        exclamation_boost_st: 2.4,
        question_rise_st: (3.6 + 0.45 * synthetic_factor).clamp(3.6, 4.2),
        onset_scoop_st: (-0.55 - 0.25 * synthetic_factor).clamp(-0.85, -0.45),
        attack_bite: (0.14 + 0.12 * synthetic_factor).clamp(0.12, 0.28),
        dynamic_range: 0.42,
        smooth_passes: if synthetic_factor > 0.45 { 1 } else { 2 },
    };

    let speaker = SpeakerParams {
        f0_mean_hz,
        f0_min_hz,
        f0_max_hz,
        // Always 0.0 at runtime: observed phones already sit in speaker coordinates and
        // unobserved phones are pre-projected below via `fitted_prior_tract_warp`.
        tract_warp: 0.0,
        glottal_open_quotient: sc.open_quotient.clamp(0.32, 0.68),
        spectral_tilt,
        metallic_source_mix: (0.65 + 0.29 * synthetic_factor).clamp(0.60, 0.94),
        metallic_comb_gain: (0.24 + 0.12 * synthetic_factor).clamp(0.22, 0.38),
        metallic_comb_detune: 1.0,
        metallic_comb_harmonic: 2.0,
        metallic_comb_damp: (0.38 - 0.10 * synthetic_factor).clamp(0.24, 0.42),
        harmonic_tilt: sc.harmonic_tilt.clamp(-0.08, 0.20),
        odd_even_balance: (sc.odd_even_balance * 0.55).clamp(0.0, 0.45),
        voiced_ap_floor: 0.0,
        harmonic_rolloff_hz,
        chassis_freqs_hz: stage3.chassis_freqs_hz,
        chassis_bw_hz: sc.chassis_bw_hz,
        chassis_mix: (0.08 + 0.04 * synthetic_factor).clamp(0.06, 0.14),
        default_pitch_quantize,
        default_expressiveness: 1.0,
        default_jitter,
        default_shimmer,
        default_breathiness,
        default_clarity: (0.68 + 0.08 * synthetic_factor).clamp(0.66, 0.78),
        default_metallic_resonance,
        register: ms_engine::RegisterParams::charismatic(f0_mean_hz),
        prosody,
    };

    // Baseline canonical model with empty `phones` & `tract_warp = 0.0` for prior lookup and warp search.
    let baseline_model = VoiceModel {
        format: "msv".to_owned(),
        version: 1,
        voice_id: voice_id.to_owned(),
        display_name: display_name.to_owned(),
        base_lang: stage1.base_lang,
        sample_rate,
        lsp_order,
        aperiodicity_bands: APERIODICITY_BANDS,
        deemph_coeff: stage3.preemph,
        speaker: speaker.clone(),
        phones: BTreeMap::new(),
        coarticulation: CoarticulationParams::default(),
        emotion_presets: BTreeMap::new(),
    };

    let ref_vowel_rms_db = median_f32(&mut vowel_true_rms_dbs).unwrap_or(-14.0);

    // 3. Build observed PhoneData map (`observed: true`).
    let mut phones: BTreeMap<String, PhoneData> = BTreeMap::new();
    let mut observed_vowels: Vec<(PhoneId, Vec<f32>)> = Vec::new();
    let mut observed_phones_count = 0usize;

    for (pid, mut acc) in accum {
        if acc.steady_frames.is_empty() {
            continue;
        }
        let sym = pid.as_symbol().to_owned();
        let canonical = baseline_model.resolve_phone(pid);
        let lsp_steady = median_lsp(&acc.steady_frames, lsp_order);
        let lsp_glide = if !acc.glide_frames.is_empty() {
            Some(median_lsp(&acc.glide_frames, lsp_order))
        } else {
            None
        };

        let mut ap = median_aperiodicity(&acc.steady_frames);
        let manner = pid.manner();
        if !canonical.is_voiced {
            // Preserve unvoiced character on voiceless obstruents even if slight bleed occurred.
            for b in 0..APERIODICITY_BANDS {
                ap[b] = ap[b].max(0.85);
            }
        } else if canonical.is_fricative {
            // Voiced fricatives (z, Z, v, D, dZ, dz) need crisp upper-band frication alongside low voicing.
            ap[0] = ap[0].clamp(0.02, 0.28);
            ap[1] = ap[1].clamp(0.10, 0.55);
            ap[2] = ap[2].max(0.68);
            ap[3] = ap[3].max(0.82);
            ap[4] = ap[4].max(0.88);
        } else if synthetic_factor > 0.55
            && matches!(
                manner,
                PhoneManner::Vowel
                    | PhoneManner::Diphthong
                    | PhoneManner::Nasal
                    | PhoneManner::Liquid
                    | PhoneManner::Glide
            )
        {
            // Pure-synthetic vowel/sonorant canyon guardrail: prevents deep spectral valleys
            // (e.g. /i/ -48 dB canyon) from mis-triggering white-noise aperiodicity in bands 2..3.
            let caps = [0.03_f32, 0.05, 0.12, 0.18, 0.25];
            for b in 0..APERIODICITY_BANDS {
                ap[b] = ap[b].min(caps[b]);
            }
        }

        // Perceptual class gain windows keep isolated consonant WAVs crisp and intelligible
        // relative to vowels while preserving fitted relative dynamics inside each class.
        let true_rms_med = median_f32(&mut acc.true_rms_dbs).unwrap_or(ref_vowel_rms_db);
        let raw_gain_db = true_rms_med - ref_vowel_rms_db;
        let rel_gain_db = match manner {
            PhoneManner::Vowel | PhoneManner::Diphthong => raw_gain_db.clamp(-3.0, 2.5),
            PhoneManner::Nasal | PhoneManner::Liquid | PhoneManner::Glide => {
                raw_gain_db.clamp(-4.5, 1.0)
            }
            PhoneManner::Plosive => raw_gain_db.clamp(-4.8, -1.0),
            PhoneManner::Affricate => raw_gain_db.clamp(-5.5, -1.5),
            PhoneManner::Fricative => {
                if matches!(sym.as_str(), "s" | "S" | "z" | "Z") {
                    raw_gain_db.clamp(-6.5, -3.5)
                } else {
                    raw_gain_db.clamp(-8.0, -4.5)
                }
            }
            PhoneManner::Silence => raw_gain_db.clamp(-18.0, 0.0),
        };

        // If segments come from sustained isolated singing/UTAU notes (> 2.2x canonical length),
        // preserve natural speaking cadence directly; otherwise keep conversational ratios.
        let canon_dur = canonical.base_duration_ms.max(24.0);
        let meas_dur = median_f32(&mut acc.durations_ms).unwrap_or(canon_dur);
        let base_duration_ms = if meas_dur > canon_dur * 2.2 {
            canon_dur
        } else {
            meas_dur.clamp(canon_dur * 0.78, canon_dur * 1.18)
        };

        let burst_duration_ms = if canonical.is_plosive {
            median_f32(&mut acc.burst_durations_ms)
                .unwrap_or(canonical.burst_duration_ms.max(12.0))
                .clamp(10.0, 16.0)
        } else {
            0.0
        };

        let flags = flags_for_canonical(&canonical);

        if pid.manner() == PhoneManner::Vowel {
            observed_vowels.push((pid, lsp_steady.clone()));
        }

        phones.insert(
            sym,
            PhoneData {
                observed: true,
                lsp_steady,
                lsp_glide,
                aperiodicity: ap,
                gain_db: rel_gain_db,
                base_duration_ms,
                burst_duration_ms,
                flags,
            },
        );
        observed_phones_count += 1;
    }

    // 4. Search global `prior_tract_warp ∈ [-0.35, +0.35]` minimizing spectral LSD on observed vowels.
    let (fitted_prior_tract_warp, mean_vowel_lsd_db) =
        fit_global_tract_warp(&baseline_model, &observed_vowels);

    // 5. Project all remaining unobserved phones (`observed: false`).
    // First, synthesize any missing English diphthongs directly from observed endpoint vowels
    // so glides (e.g. "Rei", "hello", "online") stay 100% inside the fitted speaker's timbre.
    let diphthong_endpoints: [(&str, &[&str], &[&str]); 5] = [
        ("eI", &["e", "E"], &["i", "I"]),
        ("aI", &["a", "A"], &["i", "I"]),
        ("OI", &["O", "o"], &["i", "I"]),
        ("aU", &["a", "A"], &["u", "M", "U"]),
        ("oU", &["o", "O"], &["u", "M", "U"]),
    ];
    for (diph, start_cands, end_cands) in diphthong_endpoints {
        if phones.contains_key(diph) {
            continue;
        }
        let start_p = start_cands
            .iter()
            .find_map(|&s| phones.get(s).filter(|p| p.observed).cloned());
        let end_p = end_cands
            .iter()
            .find_map(|&s| phones.get(s).filter(|p| p.observed).cloned());
        if let (Some(sp), Some(ep)) = (start_p, end_p) {
            let pid = PhoneId::from_symbol(diph).expect("diphthong symbol");
            let canonical = baseline_model.resolve_phone(pid);
            let mut ap = [0.0_f32; APERIODICITY_BANDS];
            for b in 0..APERIODICITY_BANDS {
                ap[b] = 0.5 * (sp.aperiodicity[b] + ep.aperiodicity[b]);
            }
            phones.insert(
                diph.to_owned(),
                PhoneData {
                    observed: false,
                    lsp_steady: sp.lsp_steady,
                    lsp_glide: Some(ep.lsp_steady),
                    aperiodicity: ap,
                    gain_db: 0.5 * (sp.gain_db + ep.gain_db),
                    base_duration_ms: canonical.base_duration_ms,
                    burst_duration_ms: 0.0,
                    flags: flags_for_canonical(&canonical),
                },
            );
        }
    }

    for &sym in &PHONE_SYMBOLS {
        if phones.contains_key(sym) {
            continue;
        }
        let Some(pid) = PhoneId::from_symbol(sym) else {
            continue;
        };
        let canonical = baseline_model.resolve_phone(pid);
        let mut warped_steady = vec![0.0_f32; lsp_order];
        warp_lsp_formants(
            &canonical.lsp_steady[..lsp_order],
            fitted_prior_tract_warp,
            &mut warped_steady,
        );
        let warped_glide = canonical.lsp_glide.map(|g| {
            let mut dst = vec![0.0_f32; lsp_order];
            warp_lsp_formants(&g[..lsp_order], fitted_prior_tract_warp, &mut dst);
            dst
        });

        phones.insert(
            sym.to_owned(),
            PhoneData {
                observed: false,
                lsp_steady: warped_steady,
                lsp_glide: warped_glide,
                aperiodicity: canonical.aperiodicity,
                gain_db: canonical.gain_db,
                base_duration_ms: canonical.base_duration_ms,
                burst_duration_ms: canonical.burst_duration_ms,
                flags: flags_for_canonical(&canonical),
            },
        );
    }

    // 6. Build sparse diphone table (capped at MAX_DIPHONES = 4096).
    let mut diphones = Vec::new();
    for ((prev, next), samples) in diphone_lsps {
        if diphones.len() >= MAX_DIPHONES {
            break;
        }
        let lsp_mid = median_lsp_vecs(&samples, lsp_order);
        diphones.push(DiphoneEntry {
            prev,
            next,
            boundary_dur_scale: 1.0,
            lsp_mid,
        });
    }
    let diphone_count = diphones.len();

    // 7. Author full 8-mode charismatic personality & register preset bank (`REQ-03`).
    let mut emotion_presets = BTreeMap::new();
    emotion_presets.insert(
        "neutral".to_owned(),
        ProsodyOverrides {
            speed: Some(1.0),
            vibrato_depth: Some(0.08),
            ..ProsodyOverrides::default()
        },
    );
    emotion_presets.insert(
        "expressive".to_owned(),
        ProsodyOverrides {
            pitch_shift_semitones: Some(1.5),
            pitch_quantize: Some(0.0),
            expressiveness: Some(1.30),
            speed: Some(1.0),
            clarity: Some(0.78),
            vibrato_depth: Some(0.10),
            ..ProsodyOverrides::default()
        },
    );
    emotion_presets.insert(
        "cheerful_high".to_owned(),
        ProsodyOverrides {
            pitch_shift_semitones: Some(5.0),
            pitch_quantize: Some(0.0),
            expressiveness: Some(1.35),
            speed: Some(1.03),
            vibrato_depth: Some(0.12),
            clarity: Some(0.80),
            metallic_resonance: Some(0.22),
            ..ProsodyOverrides::default()
        },
    );
    emotion_presets.insert(
        "cool_low".to_owned(),
        ProsodyOverrides {
            pitch_shift_semitones: Some(-4.0),
            pitch_quantize: Some(0.04),
            expressiveness: Some(0.85),
            speed: Some(0.95),
            vibrato_depth: Some(0.05),
            clarity: Some(0.78),
            metallic_resonance: Some(0.24),
            ..ProsodyOverrides::default()
        },
    );
    emotion_presets.insert(
        "deadpan".to_owned(),
        ProsodyOverrides {
            pitch_shift_semitones: Some(-2.0),
            pitch_quantize: Some(0.25),
            expressiveness: Some(0.30),
            speed: Some(0.98),
            vibrato_depth: Some(0.0),
            metallic_resonance: Some(0.28),
            ..ProsodyOverrides::default()
        },
    );
    emotion_presets.insert(
        "soft".to_owned(),
        ProsodyOverrides {
            pitch_quantize: Some(0.0),
            expressiveness: Some(0.85),
            speed: Some(0.94),
            breathiness: Some(0.22),
            jitter: Some(0.08),
            shimmer: Some(0.08),
            clarity: Some(0.48),
            metallic_resonance: Some(0.10),
            vibrato_depth: Some(0.18),
            ..ProsodyOverrides::default()
        },
    );
    emotion_presets.insert(
        "singing".to_owned(),
        ProsodyOverrides {
            pitch_shift_semitones: Some(4.0),
            pitch_quantize: Some(0.80),
            expressiveness: Some(1.25),
            speed: Some(0.92),
            vibrato_depth: Some(0.35),
            vibrato_rate_hz: Some(5.8),
            clarity: Some(0.74),
            metallic_resonance: Some(0.24),
            ..ProsodyOverrides::default()
        },
    );
    emotion_presets.insert(
        "robotic".to_owned(),
        ProsodyOverrides {
            pitch_quantize: Some(0.95),
            expressiveness: Some(0.35),
            metallic_resonance: Some(0.82),
            clarity: Some(0.78),
            breathiness: Some(0.0),
            jitter: Some(0.0),
            shimmer: Some(0.0),
            vibrato_depth: Some(0.0),
            ..ProsodyOverrides::default()
        },
    );

    let model = VoiceModel {
        format: "msv".to_owned(),
        version: 1,
        voice_id: voice_id.to_owned(),
        display_name: display_name.to_owned(),
        base_lang: stage1.base_lang,
        sample_rate,
        lsp_order,
        aperiodicity_bands: APERIODICITY_BANDS,
        deemph_coeff: stage3.preemph,
        speaker,
        phones,
        coarticulation: CoarticulationParams {
            manner_tau_ms: MannerTauMs::default(),
            diphones,
        },
        emotion_presets,
    };
    model.validate()?;

    let serialized = serde_json::to_string_pretty(&model)?;
    fs::write(project_dir.join("stage4_model.msv.json"), &serialized)?;

    let mut meta = load_or_init_project_meta(project_dir, stage1.base_lang, sample_rate);
    meta.record_stage(4, fnv1a_hex(serialized.as_bytes()));
    save_project_meta(project_dir, &meta)?;

    Ok(Stage4Summary {
        fitted_prior_tract_warp,
        observed_phones: observed_phones_count,
        diphone_count,
        mean_vowel_lsd_db,
        model,
    })
}

fn select_segment_frames<'a>(
    frames: &'a [FrameFeatures],
    seg: &AlignedSegment,
) -> Vec<&'a FrameFeatures> {
    let steady: Vec<&FrameFeatures> = frames
        .iter()
        .filter(|f| f.center_ms >= seg.steady_start_ms && f.center_ms <= seg.steady_end_ms)
        .collect();
    if !steady.is_empty() {
        return steady;
    }
    frames
        .iter()
        .filter(|f| f.center_ms >= seg.onset_ms && f.center_ms <= seg.release_ms)
        .collect()
}

fn fit_global_tract_warp(
    baseline: &VoiceModel,
    observed_vowels: &[(PhoneId, Vec<f32>)],
) -> (f32, f32) {
    if observed_vowels.is_empty() {
        return (0.0, 0.0);
    }

    let order = baseline.lsp_order;
    let sr = baseline.sample_rate;
    let canonical_pairs: Vec<(Vec<f32>, &[f32])> = observed_vowels
        .iter()
        .map(|(pid, obs)| {
            let canon = baseline.resolve_phone(*pid);
            (canon.lsp_steady[..order].to_vec(), obs.as_slice())
        })
        .collect();

    let eval_alpha = |alpha: f32| -> f32 {
        let mut warped = [0.0_f32; MAX_LSP_ORDER];
        let mut sum = 0.0_f32;
        for (canon, obs) in &canonical_pairs {
            warp_lsp_formants(canon, alpha, &mut warped[..order]);
            sum += spectral_lsd_db(&warped[..order], obs, sr);
        }
        sum / (canonical_pairs.len() as f32)
    };

    // Coarse grid over [-0.35, +0.35] step 0.01.
    let mut best_alpha = 0.0_f32;
    let mut best_lsd = f32::INFINITY;
    for step in -35..=35 {
        let alpha = (step as f32) * 0.01;
        let lsd = eval_alpha(alpha);
        if lsd < best_lsd {
            best_lsd = lsd;
            best_alpha = alpha;
        }
    }

    // Fine grid around best_alpha step 0.002.
    let center = best_alpha;
    for step in -6..=6 {
        let alpha = (center + (step as f32) * 0.002).clamp(-0.35, 0.35);
        let lsd = eval_alpha(alpha);
        if lsd < best_lsd {
            best_lsd = lsd;
            best_alpha = alpha;
        }
    }

    (best_alpha, best_lsd)
}

fn spectral_lsd_db(lsp_a: &[f32], lsp_b: &[f32], sr: u32) -> f32 {
    let order = lsp_a.len().min(lsp_b.len()).min(MAX_LSP_ORDER);
    let mut a1 = [0.0_f32; MAX_LSP_ORDER];
    let mut a2 = [0.0_f32; MAX_LSP_ORDER];
    lsp_to_lpc(&lsp_a[..order], &mut a1[..order]);
    lsp_to_lpc(&lsp_b[..order], &mut a2[..order]);

    // Compare tilt-removed log-magnitude envelopes on a log-frequency (octave-balanced) grid
    // across 220..4500 Hz so F1, F2, and F3 carry equal perceptual weight.
    const N: usize = 40;
    let f_min = 220.0_f32;
    let f_ratio = 4500.0_f32 / f_min;
    let mut v1 = [0.0_f32; N];
    let mut v2 = [0.0_f32; N];
    for idx in 0..N {
        let hz = f_min * f_ratio.powf((idx as f32) / ((N - 1) as f32));
        let w = 2.0 * PI * hz / (sr as f32);
        v1[idx] = eval_lpc_db(&a1[..order], w);
        v2[idx] = eval_lpc_db(&a2[..order], w);
    }
    detrend_in_place(&mut v1);
    detrend_in_place(&mut v2);

    let mut mse = 0.0_f32;
    for idx in 0..N {
        let d = v1[idx] - v2[idx];
        mse += d * d;
    }
    (mse / (N as f32)).sqrt()
}

fn detrend_in_place(vals: &mut [f32]) {
    let n = vals.len() as f32;
    if n < 2.0 {
        return;
    }
    let x_mean = 0.5 * (n - 1.0);
    let y_mean = vals.iter().sum::<f32>() / n;
    let mut num = 0.0_f32;
    let mut den = 0.0_f32;
    for (i, &y) in vals.iter().enumerate() {
        let dx = (i as f32) - x_mean;
        num += dx * (y - y_mean);
        den += dx * dx;
    }
    let slope = if den > 1e-9 { num / den } else { 0.0 };
    for (i, y) in vals.iter_mut().enumerate() {
        let dx = (i as f32) - x_mean;
        *y -= y_mean + slope * dx;
    }
}

fn eval_lpc_db(a: &[f32], omega: f32) -> f32 {
    let mut re = 1.0_f32;
    let mut im = 0.0_f32;
    for (k, &ak) in a.iter().enumerate() {
        let ang = omega * ((k + 1) as f32);
        re += ak * ang.cos();
        im -= ak * ang.sin();
    }
    -10.0 * (re * re + im * im).max(1e-12).log10()
}

fn median_lsp(frames: &[&FrameFeatures], order: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; order];
    let mut col = Vec::with_capacity(frames.len());
    for i in 0..order {
        col.clear();
        for f in frames {
            if let Some(&v) = f.lsp.get(i) {
                if v.is_finite() {
                    col.push(v);
                }
            }
        }
        out[i] = median_f32(&mut col)
            .unwrap_or_else(|| PI * ((i + 1) as f32) / ((order + 1) as f32));
    }
    enforce_lsp_stability(&mut out);
    out
}

fn median_lsp_vecs(vecs: &[Vec<f32>], order: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; order];
    let mut col = Vec::with_capacity(vecs.len());
    for i in 0..order {
        col.clear();
        for v in vecs {
            if let Some(&x) = v.get(i) {
                if x.is_finite() {
                    col.push(x);
                }
            }
        }
        out[i] = median_f32(&mut col)
            .unwrap_or_else(|| PI * ((i + 1) as f32) / ((order + 1) as f32));
    }
    enforce_lsp_stability(&mut out);
    out
}

fn median_aperiodicity(frames: &[&FrameFeatures]) -> [f32; APERIODICITY_BANDS] {
    let mut ap = [0.5_f32; APERIODICITY_BANDS];
    let mut col = Vec::with_capacity(frames.len());
    for b in 0..APERIODICITY_BANDS {
        col.clear();
        for f in frames {
            if f.aperiodicity[b].is_finite() {
                col.push(f.aperiodicity[b]);
            }
        }
        ap[b] = median_f32(&mut col).unwrap_or(0.5).clamp(0.0, 1.0);
    }
    ap
}

fn median_f32(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(0.5 * (vals[mid - 1] + vals[mid]))
    }
}

fn flags_for_canonical(c: &ms_engine::ResolvedPhone) -> Vec<String> {
    let mut flags = Vec::new();
    if c.is_voiced {
        flags.push("voiced".to_owned());
    }
    if c.is_nasal {
        flags.push("nasal".to_owned());
    }
    if c.is_plosive {
        flags.push("plosive".to_owned());
    }
    if c.is_fricative {
        flags.push("fricative".to_owned());
    }
    if c.is_trill {
        flags.push("trill".to_owned());
    }
    flags
}

//! Stage 2: 5 ms-hop boundary & plosive-burst refinement with `user_locked` preservation (`REQ-04`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use ms_engine::{PhoneId, PhoneManner};
use serde::{Deserialize, Serialize};

use crate::corpus::{
    fnv1a_hex, load_corpus, load_or_init_project_meta, read_f32_cache, save_project_meta,
    CorpusSegment, Stage1Manifest,
};
use crate::error::FitterError;

/// Fixed analysis hop for Stage 2 energy/ZCR/flux curves (`5 ms`).
const HOP_MS: f32 = 5.0;
/// Analysis window length for Stage 2 frame features (`10 ms`).
const WIN_MS: f32 = 10.0;

/// Refined timing boundaries for one phoneme segment (`stage2_segments.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedSegment {
    pub phone: String,
    pub onset_ms: f32,
    pub steady_start_ms: f32,
    pub steady_end_ms: f32,
    pub release_ms: f32,
    #[serde(default)]
    pub burst_peak_ms: Option<f32>,
    pub burst_duration_ms: f32,
    #[serde(default)]
    pub user_locked: bool,
}

/// Refined segments for one clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedClip {
    pub id: String,
    pub segments: Vec<AlignedSegment>,
}

/// Complete Stage 2 checkpoint written to `<project_dir>/stage2_segments.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stage2Segments {
    pub sample_rate: u32,
    pub clips: Vec<AlignedClip>,
}

struct FrameFeature {
    center_ms: f32,
    rms: f32,
    hf_rms: f32,
    zcr: f32,
    flux: f32,
}

/// Refines segment boundaries (`onset`, `steady_start`, `steady_end`, `release`) and locates
/// plosive/affricate burst peaks using 5 ms-hop RMS, ZCR, and transient flux.
#[must_use]
pub fn refine_clip_segments(
    pcm: &[f32],
    sample_rate: u32,
    segments: &[CorpusSegment],
) -> Vec<AlignedSegment> {
    let duration_ms = if sample_rate > 0 {
        (pcm.len() as f32) * 1000.0 / (sample_rate as f32)
    } else {
        0.0
    };
    let features = extract_5ms_features(pcm, sample_rate);
    let mut out = Vec::with_capacity(segments.len());

    for seg in segments {
        let start = seg.start_ms.clamp(0.0, duration_ms);
        let end = seg.end_ms.clamp(start, duration_ms);
        let span = (end - start).max(1.0);

        if seg.user_locked {
            let steady_start = seg
                .steady_start_ms
                .unwrap_or(start + 0.25 * span)
                .clamp(start, end);
            let steady_end = seg
                .steady_end_ms
                .unwrap_or(start + 0.75 * span)
                .clamp(steady_start, end);
            out.push(AlignedSegment {
                phone: seg.phone.clone(),
                onset_ms: start,
                steady_start_ms: steady_start,
                steady_end_ms: steady_end,
                release_ms: end,
                burst_peak_ms: None,
                burst_duration_ms: 0.0,
                user_locked: true,
            });
            continue;
        }

        let manner = PhoneId::from_symbol(&seg.phone)
            .map(PhoneId::manner)
            .unwrap_or(PhoneManner::Vowel);

        let local: Vec<&FrameFeature> = features
            .iter()
            .filter(|f| f.center_ms >= start && f.center_ms <= end)
            .collect();

        if matches!(manner, PhoneManner::Plosive | PhoneManner::Affricate) {
            out.push(refine_plosive_segment(seg, start, end, &local));
        } else {
            out.push(refine_sustained_segment(seg, start, end, &local));
        }
    }

    out
}

fn refine_plosive_segment(
    seg: &CorpusSegment,
    start: f32,
    end: f32,
    local: &[&FrameFeature],
) -> AlignedSegment {
    let span = (end - start).max(1.0);
    if local.is_empty() {
        let peak = start + 0.65 * span;
        return AlignedSegment {
            phone: seg.phone.clone(),
            onset_ms: start,
            steady_start_ms: (peak - 6.0).max(start),
            steady_end_ms: (peak + 8.0).min(end),
            release_ms: end,
            burst_peak_ms: Some(peak),
            burst_duration_ms: 14.0,
            user_locked: false,
        };
    }

    // Score each frame for burst transient: positive energy jump + high-frequency burst energy.
    let mut best_idx = 0usize;
    let mut best_score = -1.0_f32;
    for (idx, f) in local.iter().enumerate() {
        let score = f.flux * 1.4 + f.hf_rms * 0.9 + f.rms * 0.4 + f.zcr * 0.05;
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }

    let peak_f = local[best_idx];
    let burst_peak_ms = peak_f.center_ms;
    let thresh = (peak_f.rms * 0.35).max(1e-4);

    // Measure burst width around the transient peak (bounded to 8..=26 ms).
    let mut left_idx = best_idx;
    while left_idx > 0 && local[left_idx - 1].rms >= thresh && (best_idx - left_idx) < 3 {
        left_idx -= 1;
    }
    let mut right_idx = best_idx;
    while right_idx + 1 < local.len()
        && local[right_idx + 1].rms >= thresh
        && (right_idx - best_idx) < 4
    {
        right_idx += 1;
    }

    let steady_start = (local[left_idx].center_ms - 0.5 * HOP_MS).clamp(start, end);
    let steady_end = (local[right_idx].center_ms + 0.5 * HOP_MS)
        .max(steady_start + 8.0)
        .clamp(steady_start, end);
    let burst_duration_ms = (steady_end - steady_start).clamp(8.0, 26.0);

    AlignedSegment {
        phone: seg.phone.clone(),
        onset_ms: start,
        steady_start_ms: steady_start,
        steady_end_ms: steady_end,
        release_ms: end,
        burst_peak_ms: Some(burst_peak_ms),
        burst_duration_ms,
        user_locked: false,
    }
}

fn refine_sustained_segment(
    seg: &CorpusSegment,
    start: f32,
    end: f32,
    local: &[&FrameFeature],
) -> AlignedSegment {
    let span = (end - start).max(1.0);
    if local.len() < 3 {
        let ss = seg
            .steady_start_ms
            .unwrap_or(start + 0.20 * span)
            .clamp(start, end);
        let se = seg
            .steady_end_ms
            .unwrap_or(start + 0.80 * span)
            .clamp(ss, end);
        return AlignedSegment {
            phone: seg.phone.clone(),
            onset_ms: start,
            steady_start_ms: ss,
            steady_end_ms: se,
            release_ms: end,
            burst_peak_ms: None,
            burst_duration_ms: 0.0,
            user_locked: false,
        };
    }

    let max_rms = local.iter().map(|f| f.rms).fold(0.0_f32, f32::max);
    let active_thresh = (max_rms * 0.18).max(1e-4);

    let first_active = local
        .iter()
        .position(|f| f.rms >= active_thresh)
        .unwrap_or(0);
    let last_active = local
        .iter()
        .rposition(|f| f.rms >= active_thresh)
        .unwrap_or(local.len() - 1)
        .max(first_active);

    let onset_ms = (local[first_active].center_ms - 0.5 * HOP_MS).clamp(start, end);
    let release_ms = (local[last_active].center_ms + 0.5 * HOP_MS).clamp(onset_ms, end);
    let active_span = (release_ms - onset_ms).max(1.0);

    // Steady region covers the stable inner core (default 22%..78% of active span,
    // respecting explicit steady hints if provided in corpus.json).
    let default_ss = onset_ms + 0.22 * active_span;
    let default_se = onset_ms + 0.78 * active_span;
    let steady_start_ms = seg
        .steady_start_ms
        .unwrap_or(default_ss)
        .clamp(onset_ms, release_ms);
    let steady_end_ms = seg
        .steady_end_ms
        .unwrap_or(default_se)
        .clamp(steady_start_ms, release_ms);

    AlignedSegment {
        phone: seg.phone.clone(),
        onset_ms,
        steady_start_ms,
        steady_end_ms,
        release_ms,
        burst_peak_ms: None,
        burst_duration_ms: 0.0,
        user_locked: false,
    }
}

fn extract_5ms_features(pcm: &[f32], sample_rate: u32) -> Vec<FrameFeature> {
    if pcm.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let hop = ((sample_rate as f32) * HOP_MS / 1000.0).round().max(1.0) as usize;
    let win = ((sample_rate as f32) * WIN_MS / 1000.0).round().max(4.0) as usize;

    let mut out = Vec::with_capacity(pcm.len() / hop + 1);
    let mut prev_rms = 0.0_f32;
    let mut prev_hf = 0.0_f32;

    let mut pos = 0usize;
    while pos < pcm.len() {
        let end = (pos + win).min(pcm.len());
        let slice = &pcm[pos..end];
        let len = slice.len().max(1) as f32;

        let mut sum_sq = 0.0_f32;
        let mut diff_sq = 0.0_f32;
        let mut crossings = 0usize;
        let mut prev_x = slice[0];
        for &x in slice {
            sum_sq += x * x;
            let dx = x - prev_x;
            diff_sq += dx * dx;
            if (x >= 0.0) != (prev_x >= 0.0) {
                crossings += 1;
            }
            prev_x = x;
        }
        let rms = (sum_sq / len).sqrt();
        let hf_rms = (diff_sq / len).sqrt();
        let zcr = (crossings as f32) / len;
        let flux = (rms - prev_rms).max(0.0) + 0.75 * (hf_rms - prev_hf).max(0.0);

        let center_ms = ((pos as f32) + 0.5 * len) * 1000.0 / (sample_rate as f32);
        out.push(FrameFeature {
            center_ms,
            rms,
            hf_rms,
            zcr,
            flux,
        });

        prev_rms = rms;
        prev_hf = hf_rms;
        pos += hop;
    }

    out
}

/// Executes Stage 2 boundary & burst refinement across all Stage 1 conditioned clips,
/// preserving any existing `user_locked: true` overrides and writing `stage2_segments.json`.
pub fn run_stage2(project_dir: &Path) -> Result<Stage2Segments, FitterError> {
    let (corpus, _) = load_corpus(project_dir)?;
    let stage1_path = project_dir.join("stage1_manifest.json");
    let stage1_raw = fs::read_to_string(&stage1_path).map_err(|_| {
        FitterError::StagePrecondition("stage1_manifest.json missing; run Stage 1 first".to_owned())
    })?;
    let stage1: Stage1Manifest = serde_json::from_str(&stage1_raw)?;

    // Preserve any existing user_locked segments from an earlier Stage 2 run (IDE edits).
    let mut locked_overrides: HashMap<(String, usize), AlignedSegment> = HashMap::new();
    let stage2_path = project_dir.join("stage2_segments.json");
    if let Ok(existing_raw) = fs::read_to_string(&stage2_path) {
        if let Ok(existing) = serde_json::from_str::<Stage2Segments>(&existing_raw) {
            for clip in existing.clips {
                for (idx, seg) in clip.segments.into_iter().enumerate() {
                    if seg.user_locked {
                        locked_overrides.insert((clip.id.clone(), idx), seg);
                    }
                }
            }
        }
    }

    let stage1_by_id: HashMap<&str, &crate::corpus::ConditionedClip> =
        stage1.clips.iter().map(|c| (c.id.as_str(), c)).collect();

    let mut aligned_clips = Vec::with_capacity(corpus.clips.len());
    for clip in &corpus.clips {
        let cond = stage1_by_id.get(clip.id.as_str()).ok_or_else(|| {
            FitterError::StagePrecondition(format!(
                "clip '{}' missing from stage1_manifest.json; re-run Stage 1",
                clip.id
            ))
        })?;
        let pcm = read_f32_cache(&project_dir.join(&cond.cache_path))?;
        let mut refined = refine_clip_segments(&pcm, cond.sample_rate, &clip.segments);

        // Re-apply prior user_locked overrides if corpus didn't already lock the segment.
        for (idx, seg) in refined.iter_mut().enumerate() {
            if !seg.user_locked {
                if let Some(prev_locked) = locked_overrides.get(&(clip.id.clone(), idx)) {
                    if prev_locked.phone == seg.phone {
                        *seg = prev_locked.clone();
                    }
                }
            }
        }

        aligned_clips.push(AlignedClip {
            id: clip.id.clone(),
            segments: refined,
        });
    }

    let output = Stage2Segments {
        sample_rate: stage1.sample_rate,
        clips: aligned_clips,
    };
    let serialized = serde_json::to_string_pretty(&output)?;
    fs::write(&stage2_path, &serialized)?;

    let mut meta = load_or_init_project_meta(project_dir, stage1.base_lang, stage1.sample_rate);
    meta.record_stage(2, fnv1a_hex(serialized.as_bytes()));
    save_project_meta(project_dir, &meta)?;

    Ok(output)
}

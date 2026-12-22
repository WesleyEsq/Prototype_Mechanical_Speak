//! Stage 1: Native `corpus.json` validation, pure-Rust mono WAV reader,
//! anti-aliased windowed-sinc resampling, audio conditioning, and project checkpointing (`REQ-04`).

use std::collections::HashSet;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use ms_engine::{Language, PhoneId};
use serde::{Deserialize, Serialize};

use crate::error::FitterError;

/// Expected native corpus manifest format tag (`doc/voice-fitting.md` §1).
pub const CORPUS_FORMAT: &str = "ms_corpus";
/// Expected native corpus manifest version.
pub const CORPUS_VERSION: u32 = 1;
/// Minimum accepted WAV input sample rate (Hz).
pub const MIN_INPUT_SAMPLE_RATE: u32 = 16_000;
/// Maximum accepted WAV input sample rate (Hz).
pub const MAX_INPUT_SAMPLE_RATE: u32 = 48_000;
/// Peak normalization target (`-1 dBFS`).
const TARGET_PEAK_LINEAR: f32 = 0.891_250_9;
/// Clipped sample ratio warning threshold (`> 0.5%`).
const CLIP_WARNING_RATIO: f32 = 0.005;
/// Low-SNR warning threshold (`< 18 dB`).
const LOW_SNR_WARNING_DB: f32 = 18.0;

/// Native corpus manifest (`corpus.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusManifest {
    pub format: String,
    pub version: u32,
    pub base_lang: Language,
    pub sample_rate: u32,
    pub clips: Vec<CorpusClip>,
}

/// One mono WAV clip and its ordered X-SAMPA phoneme segments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusClip {
    pub id: String,
    pub wav: String,
    pub segments: Vec<CorpusSegment>,
}

/// One labeled X-SAMPA phoneme interval inside a clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusSegment {
    pub phone: String,
    pub start_ms: f32,
    pub end_ms: f32,
    #[serde(default)]
    pub steady_start_ms: Option<f32>,
    #[serde(default)]
    pub steady_end_ms: Option<f32>,
    #[serde(default)]
    pub user_locked: bool,
}

/// Resumable project checkpoint metadata (`project.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectMetadata {
    pub base_lang: Language,
    pub sample_rate: u32,
    pub lsp_order: usize,
    pub stage_hashes: [Option<String>; 5],
}

impl ProjectMetadata {
    /// Creates default project metadata for `base_lang` and `sample_rate`.
    #[must_use]
    pub fn new(base_lang: Language, sample_rate: u32) -> Self {
        let lsp_order = if sample_rate >= 48_000 { 32 } else { 24 };
        Self {
            base_lang,
            sample_rate,
            lsp_order,
            stage_hashes: [None, None, None, None, None],
        }
    }

    /// Marks `stage` (1..=5) complete with `hash` and invalidates all downstream stages `> stage`.
    pub fn record_stage(&mut self, stage: usize, hash: String) {
        if (1..=5).contains(&stage) {
            self.stage_hashes[stage - 1] = Some(hash);
            for slot in &mut self.stage_hashes[stage..] {
                *slot = None;
            }
        }
    }
}

/// Conditioning statistics computed on a clip before peak normalization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AudioStats {
    pub raw_peak: f32,
    pub raw_rms: f32,
    pub norm_gain_db: f32,
    pub dc_offset: f32,
    pub clipped_ratio: f32,
    pub snr_db: f32,
}

/// Stage 1 output entry for one conditioned clip (`stage1_manifest.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionedClip {
    pub id: String,
    pub source_wav: String,
    pub cache_path: String,
    pub src_sample_rate: u32,
    pub sample_rate: u32,
    pub num_samples: usize,
    pub duration_ms: f32,
    pub stats: AudioStats,
    pub warnings: Vec<String>,
}

/// Complete Stage 1 manifest written to `<project_dir>/stage1_manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stage1Manifest {
    pub base_lang: Language,
    pub sample_rate: u32,
    pub corpus_hash: String,
    pub clips: Vec<ConditionedClip>,
}

/// Deterministic 64-bit FNV-1a hex hash used for stage checkpoint invalidation.
#[must_use]
pub fn fnv1a_hex(data: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Validates structural invariants of `corpus.json` (format, sample rate, clip IDs, X-SAMPA phones,
/// and timestamp ordering). Clip duration bounds are checked once WAV files are read.
pub fn validate_corpus_manifest(corpus: &CorpusManifest) -> Result<(), FitterError> {
    if corpus.format != CORPUS_FORMAT {
        return Err(FitterError::InvalidCorpus(format!(
            "unsupported corpus format '{}', expected '{CORPUS_FORMAT}'",
            corpus.format
        )));
    }
    if corpus.version != CORPUS_VERSION {
        return Err(FitterError::InvalidCorpus(format!(
            "unsupported corpus version {}, expected {CORPUS_VERSION}",
            corpus.version
        )));
    }
    if corpus.sample_rate != 24_000 && corpus.sample_rate != 48_000 {
        return Err(FitterError::InvalidCorpus(format!(
            "unsupported project sample_rate {}, expected 24000 or 48000",
            corpus.sample_rate
        )));
    }
    if corpus.clips.is_empty() {
        return Err(FitterError::InvalidCorpus(
            "corpus must contain at least one clip".to_owned(),
        ));
    }

    let mut seen_ids = HashSet::with_capacity(corpus.clips.len());
    for clip in &corpus.clips {
        if clip.id.trim().is_empty() {
            return Err(FitterError::InvalidCorpus(
                "clip id must not be empty".to_owned(),
            ));
        }
        if !seen_ids.insert(clip.id.as_str()) {
            return Err(FitterError::InvalidCorpus(format!(
                "duplicate clip id '{}'",
                clip.id
            )));
        }
        if clip.wav.trim().is_empty() {
            return Err(FitterError::InvalidCorpus(format!(
                "clip '{}' has empty wav path",
                clip.id
            )));
        }
        if clip.segments.is_empty() {
            return Err(FitterError::InvalidCorpus(format!(
                "clip '{}' must define at least one segment",
                clip.id
            )));
        }
        for (idx, seg) in clip.segments.iter().enumerate() {
            if PhoneId::from_symbol(&seg.phone).is_none() {
                return Err(FitterError::InvalidCorpus(format!(
                    "clip '{}' segment[{idx}] has unknown X-SAMPA phone '{}'",
                    clip.id, seg.phone
                )));
            }
            if !seg.start_ms.is_finite()
                || !seg.end_ms.is_finite()
                || seg.start_ms < 0.0
                || seg.end_ms <= seg.start_ms
            {
                return Err(FitterError::InvalidCorpus(format!(
                    "clip '{}' segment[{idx}] has invalid time range {}..{} ms",
                    clip.id, seg.start_ms, seg.end_ms
                )));
            }
            if let (Some(ss), Some(se)) = (seg.steady_start_ms, seg.steady_end_ms) {
                if !ss.is_finite()
                    || !se.is_finite()
                    || ss < seg.start_ms - 0.5
                    || se > seg.end_ms + 0.5
                    || se <= ss
                {
                    return Err(FitterError::InvalidCorpus(format!(
                        "clip '{}' segment[{idx}] has invalid steady range {ss}..{se} ms",
                        clip.id
                    )));
                }
            }
        }
    }

    Ok(())
}

/// Pure-Rust mono WAV reader supporting 16-bit PCM, 24-bit PCM, and 32-bit IEEE float
/// (`16–48 kHz`), skipping auxiliary RIFF chunks (`JUNK`, `LIST`, `fact`, etc.) safely.
pub fn read_mono_wav(path: &Path) -> Result<(u32, Vec<f32>), FitterError> {
    let bytes = fs::read(path).map_err(|e| {
        FitterError::InvalidWav(format!("failed to read '{}': {e}", path.display()))
    })?;
    if bytes.len() < 44 {
        return Err(FitterError::InvalidWav(format!(
            "'{}' is too small to be a valid WAV file ({} bytes)",
            path.display(),
            bytes.len()
        )));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(FitterError::InvalidWav(format!(
            "'{}' missing RIFF/WAVE header",
            path.display()
        )));
    }

    let mut fmt_audio: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(chunk_len);
        if payload_end > bytes.len() {
            return Err(FitterError::InvalidWav(format!(
                "'{}' has truncated chunk at byte {pos}",
                path.display()
            )));
        }
        let payload = &bytes[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err(FitterError::InvalidWav(format!(
                    "'{}' has truncated fmt chunk",
                    path.display()
                )));
            }
            fmt_audio = Some(u16::from_le_bytes([payload[0], payload[1]]));
            channels = Some(u16::from_le_bytes([payload[2], payload[3]]));
            sample_rate = Some(u32::from_le_bytes([
                payload[4], payload[5], payload[6], payload[7],
            ]));
            bits_per_sample = Some(u16::from_le_bytes([payload[14], payload[15]]));
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }

        // RIFF chunks are word-aligned (padded to even byte boundary).
        pos = payload_end + (chunk_len & 1);
    }

    let fmt = fmt_audio.ok_or_else(|| {
        FitterError::InvalidWav(format!("'{}' missing fmt chunk", path.display()))
    })?;
    let ch = channels.unwrap_or(0);
    let sr = sample_rate.unwrap_or(0);
    let bps = bits_per_sample.unwrap_or(0);
    let data = data_slice.ok_or_else(|| {
        FitterError::InvalidWav(format!("'{}' missing data chunk", path.display()))
    })?;

    if ch != 1 {
        return Err(FitterError::InvalidWav(format!(
            "'{}' must be mono (1 channel), found {ch} channels",
            path.display()
        )));
    }
    if !(MIN_INPUT_SAMPLE_RATE..=MAX_INPUT_SAMPLE_RATE).contains(&sr) {
        return Err(FitterError::InvalidWav(format!(
            "'{}' sample rate {sr} Hz outside supported range {MIN_INPUT_SAMPLE_RATE}..={MAX_INPUT_SAMPLE_RATE} Hz",
            path.display()
        )));
    }

    let samples = match (fmt, bps) {
        (1, 16) => {
            if data.len() % 2 != 0 {
                return Err(FitterError::InvalidWav(format!(
                    "'{}' 16-bit PCM data length not divisible by 2",
                    path.display()
                )));
            }
            let mut out = Vec::with_capacity(data.len() / 2);
            for frame in data.chunks_exact(2) {
                let s = i16::from_le_bytes([frame[0], frame[1]]);
                out.push(f32::from(s) / 32_768.0);
            }
            out
        }
        (1, 24) => {
            if data.len() % 3 != 0 {
                return Err(FitterError::InvalidWav(format!(
                    "'{}' 24-bit PCM data length not divisible by 3",
                    path.display()
                )));
            }
            let mut out = Vec::with_capacity(data.len() / 3);
            for frame in data.chunks_exact(3) {
                // Sign-extend 24-bit little-endian integer into i32.
                let raw = (i32::from(frame[0]))
                    | (i32::from(frame[1]) << 8)
                    | (i32::from(frame[2]) << 16);
                let signed = (raw << 8) >> 8;
                out.push((signed as f32) / 8_388_608.0);
            }
            out
        }
        (3, 32) => {
            if data.len() % 4 != 0 {
                return Err(FitterError::InvalidWav(format!(
                    "'{}' 32-bit float data length not divisible by 4",
                    path.display()
                )));
            }
            let mut out = Vec::with_capacity(data.len() / 4);
            for frame in data.chunks_exact(4) {
                let v = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
                out.push(if v.is_finite() { v } else { 0.0 });
            }
            out
        }
        _ => {
            return Err(FitterError::InvalidWav(format!(
                "'{}' unsupported WAV format={fmt}, bits_per_sample={bps} (expected 16/24-bit PCM or 32-bit float)",
                path.display()
            )));
        }
    };

    if samples.is_empty() {
        return Err(FitterError::InvalidWav(format!(
            "'{}' contains zero audio samples",
            path.display()
        )));
    }

    Ok((sr, samples))
}

/// Writes mono 16-bit PCM WAV to `path` (creates parent directories if needed).
pub fn write_pcm16_wav(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<(), FitterError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        let q = (clamped * 32_767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, buf)?;
    Ok(())
}

/// Anti-aliased Blackman-windowed sinc resampler (exact copy when `src_rate == dst_rate`).
#[must_use]
pub fn resample_windowed_sinc(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }

    let ratio = (dst_rate as f64) / (src_rate as f64);
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let half_width: isize = 20;
    // Anti-aliasing low-pass cutoff below the lower Nyquist when downsampling.
    let cutoff = if ratio < 1.0 { 0.90 * ratio } else { 0.96 };
    let kernel_half = ((half_width as f64) / cutoff.min(1.0)).ceil() as isize;
    let inv_kernel_half = 1.0 / (kernel_half as f64);

    let mut out = Vec::with_capacity(out_len);
    let n_in = input.len() as isize;

    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let center = src_pos.floor() as isize;
        let mut acc = 0.0_f64;
        let mut weight_sum = 0.0_f64;

        let start = center - kernel_half;
        let end = center + kernel_half;
        for tap in start..=end {
            let d = (tap as f64) - src_pos;
            let u = d * inv_kernel_half;
            if u.abs() >= 1.0 {
                continue;
            }
            // Blackman window over [-1, 1].
            let win = 0.42 + 0.50 * (PI * u).cos() + 0.08 * (2.0 * PI * u).cos();
            let x = PI * cutoff * d;
            let sinc = if x.abs() < 1e-12 {
                cutoff
            } else {
                cutoff * x.sin() / x
            };
            let w = sinc * win;
            weight_sum += w;
            if tap >= 0 && tap < n_in {
                acc += f64::from(input[tap as usize]) * w;
            }
        }

        let sample = if weight_sum.abs() > 1e-12 {
            (acc / weight_sum) as f32
        } else {
            0.0
        };
        out.push(if sample.is_finite() { sample } else { 0.0 });
    }

    out
}

/// Removes DC offset, measures raw peak/RMS/clipping/SNR, and peak-normalizes to `-1 dBFS`
/// while returning `norm_gain_db` so downstream Stage 4 preserves true relative loudness.
pub fn condition_audio(samples: &mut [f32], sample_rate: u32) -> AudioStats {
    if samples.is_empty() {
        return AudioStats {
            raw_peak: 0.0,
            raw_rms: 0.0,
            norm_gain_db: 0.0,
            dc_offset: 0.0,
            clipped_ratio: 0.0,
            snr_db: 0.0,
        };
    }

    let n = samples.len() as f64;
    let clipped_count = samples
        .iter()
        .filter(|&&s| !s.is_finite() || s.abs() >= 0.999)
        .count();
    let clipped_ratio = (clipped_count as f64 / n) as f32;

    let dc = (samples
        .iter()
        .map(|&s| if s.is_finite() { f64::from(s) } else { 0.0 })
        .sum::<f64>()
        / n) as f32;

    let mut sum_sq = 0.0_f64;
    let mut raw_peak = 0.0_f32;
    for s in samples.iter_mut() {
        let v = if s.is_finite() { *s - dc } else { 0.0 };
        *s = v;
        raw_peak = raw_peak.max(v.abs());
        sum_sq += f64::from(v) * f64::from(v);
    }
    let raw_rms = (sum_sq / n).sqrt() as f32;

    // Estimate clip SNR from 10 ms frame RMS distribution (90th vs 10th percentile).
    let win = ((sample_rate as usize) / 100).max(16);
    let mut frame_rms = Vec::with_capacity(samples.len() / win + 1);
    for chunk in samples.chunks(win) {
        if chunk.len() < win / 2 && !frame_rms.is_empty() {
            break;
        }
        let rms = (chunk.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>()
            / chunk.len() as f64)
            .sqrt() as f32;
        frame_rms.push(rms);
    }
    frame_rms.sort_by(|a, b| a.total_cmp(b));
    let snr_db = if frame_rms.len() >= 4 {
        let p90 = frame_rms[(frame_rms.len() * 9) / 10].max(1e-7);
        let p10 = frame_rms[frame_rms.len() / 10].max(1e-7);
        if p10 >= 0.35 * p90 {
            // Continuous steady vowel with no silence gap: estimate against 16-bit noise floor.
            20.0 * (p90 / 1e-4).log10()
        } else {
            20.0 * (p90 / p10).log10()
        }
    } else if raw_rms > 1e-6 {
        40.0
    } else {
        0.0
    };

    let (scale, norm_gain_db) = if raw_peak > 1e-6 {
        let g = TARGET_PEAK_LINEAR / raw_peak;
        (g, 20.0 * g.log10())
    } else {
        (1.0, 0.0)
    };

    for s in samples.iter_mut() {
        *s *= scale;
    }

    AudioStats {
        raw_peak,
        raw_rms,
        norm_gain_db,
        dc_offset: dc,
        clipped_ratio,
        snr_db: snr_db.clamp(0.0, 96.0),
    }
}

/// Writes conditioned mono `f32le` PCM to `<project_dir>/cache/<clip_id>.f32`.
pub fn write_f32_cache(path: &Path, samples: &[f32]) -> Result<(), FitterError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

/// Reads conditioned mono `f32le` PCM from `<project_dir>/cache/<clip_id>.f32`.
pub fn read_f32_cache(path: &Path) -> Result<Vec<f32>, FitterError> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(FitterError::InvalidWav(format!(
            "corrupt f32 cache '{}' (length {} not divisible by 4)",
            path.display(),
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Loads `corpus.json` from `project_dir`.
pub fn load_corpus(project_dir: &Path) -> Result<(CorpusManifest, String), FitterError> {
    let path = project_dir.join("corpus.json");
    let raw = fs::read_to_string(&path).map_err(|e| {
        FitterError::InvalidCorpus(format!("failed to read '{}': {e}", path.display()))
    })?;
    let hash = fnv1a_hex(raw.as_bytes());
    let manifest: CorpusManifest = serde_json::from_str(&raw)?;
    validate_corpus_manifest(&manifest)?;
    Ok((manifest, hash))
}

/// Loads `project.json` if present, otherwise initializes a fresh [`ProjectMetadata`].
pub fn load_or_init_project_meta(
    project_dir: &Path,
    base_lang: Language,
    sample_rate: u32,
) -> ProjectMetadata {
    let path = project_dir.join("project.json");
    if let Ok(raw) = fs::read_to_string(&path) {
        if let Ok(meta) = serde_json::from_str::<ProjectMetadata>(&raw) {
            if meta.sample_rate == sample_rate && meta.base_lang == base_lang {
                return meta;
            }
        }
    }
    ProjectMetadata::new(base_lang, sample_rate)
}

/// Persists `project.json` inside `project_dir`.
pub fn save_project_meta(project_dir: &Path, meta: &ProjectMetadata) -> Result<(), FitterError> {
    let path = project_dir.join("project.json");
    fs::write(path, serde_json::to_string_pretty(meta)?)?;
    Ok(())
}

/// Executes Stage 1 (`corpus.json` validation -> WAV load -> resample -> condition -> cache),
/// writing `stage1_manifest.json` and updating `project.json` stage hashes.
pub fn run_stage1(project_dir: &Path) -> Result<Stage1Manifest, FitterError> {
    let (corpus, corpus_hash) = load_corpus(project_dir)?;
    let cache_dir = project_dir.join("cache");
    fs::create_dir_all(&cache_dir)?;

    let mut conditioned = Vec::with_capacity(corpus.clips.len());

    for clip in &corpus.clips {
        let wav_path = resolve_clip_wav_path(project_dir, &clip.wav);
        let (src_sr, raw_samples) = read_mono_wav(&wav_path)?;
        let mut samples = resample_windowed_sinc(&raw_samples, src_sr, corpus.sample_rate);
        let duration_ms = (samples.len() as f32) * 1000.0 / (corpus.sample_rate as f32);

        // Validate every segment timestamp lies inside the actual WAV duration.
        for (idx, seg) in clip.segments.iter().enumerate() {
            if seg.end_ms > duration_ms + 2.0 {
                return Err(FitterError::InvalidCorpus(format!(
                    "clip '{}' segment[{idx}] end_ms ({:.1}) exceeds WAV duration ({:.1} ms)",
                    clip.id, seg.end_ms, duration_ms
                )));
            }
        }

        let stats = condition_audio(&mut samples, corpus.sample_rate);
        let mut warnings = Vec::new();
        if stats.clipped_ratio > CLIP_WARNING_RATIO {
            warnings.push(format!(
                "clipped samples {:.2}% (> 0.50%)",
                stats.clipped_ratio * 100.0
            ));
        }
        if stats.snr_db < LOW_SNR_WARNING_DB {
            warnings.push(format!("low estimated SNR {:.1} dB (< 18 dB)", stats.snr_db));
        }
        if stats.raw_peak < 1e-4 {
            warnings.push("near-silent clip".to_owned());
        }

        let safe_id: String = clip
            .id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let rel_cache = format!("cache/{safe_id}.f32");
        write_f32_cache(&project_dir.join(&rel_cache), &samples)?;

        conditioned.push(ConditionedClip {
            id: clip.id.clone(),
            source_wav: clip.wav.clone(),
            cache_path: rel_cache,
            src_sample_rate: src_sr,
            sample_rate: corpus.sample_rate,
            num_samples: samples.len(),
            duration_ms,
            stats,
            warnings,
        });
    }

    let manifest = Stage1Manifest {
        base_lang: corpus.base_lang,
        sample_rate: corpus.sample_rate,
        corpus_hash: corpus_hash.clone(),
        clips: conditioned,
    };
    let serialized = serde_json::to_string_pretty(&manifest)?;
    fs::write(project_dir.join("stage1_manifest.json"), &serialized)?;

    let mut meta = load_or_init_project_meta(project_dir, corpus.base_lang, corpus.sample_rate);
    meta.record_stage(1, fnv1a_hex(serialized.as_bytes()));
    save_project_meta(project_dir, &meta)?;

    Ok(manifest)
}

fn resolve_clip_wav_path(project_dir: &Path, wav: &str) -> PathBuf {
    let p = Path::new(wav);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        project_dir.join(p)
    }
}

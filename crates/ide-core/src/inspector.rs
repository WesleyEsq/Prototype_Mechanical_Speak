//! Pure-Rust Canvas 2D spectrogram tile, waveform min/max envelope, and LSP envelope helpers
//! for the Phase 4 Voice Authoring IDE (`REQ-06`).

use std::f64::consts::PI;

use ms_engine::dsp::lsp_to_lpc;
use ms_engine::{APERIODICITY_BANDS, MAX_LSP_ORDER};
use ms_fitter::analyze::{fft_in_place, FrameFeatures};
use ms_fitter::align::AlignedSegment;
use serde::{Deserialize, Serialize};

/// Per-frame acoustic curve sample returned to the IDE's Canvas 2D overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameOverlayDto {
    pub center_ms: f32,
    pub f0_hz: f32,
    pub voiced: bool,
    pub rms_db: f32,
    pub aperiodicity: [f32; APERIODICITY_BANDS],
    /// Smoothed LPC log-magnitude envelope sampled across `0..=12 kHz` (dB, relative to peak).
    pub env_db: Vec<f32>,
}

/// Complete clip inspector bundle returned by `get_clip_inspector_data`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipInspectorDto {
    pub clip_id: String,
    pub sample_rate: u32,
    pub duration_ms: f32,
    /// Number of STFT time columns in `spec_u8`.
    pub spec_frames: usize,
    /// Number of STFT frequency rows (low -> high, `0..=min(12 kHz, Nyquist)`) in `spec_u8`.
    pub spec_bins: usize,
    pub max_freq_hz: f32,
    /// Quantized `[0..=255]` log-magnitude spectrogram (`spec_frames * spec_bins`, frame-major).
    pub spec_u8: Vec<u8>,
    /// Min/max waveform peak pairs `[min0, max0, min1, max1, ...]` downsampled for Canvas 2D.
    pub waveform_peaks: Vec<f32>,
    pub segments: Vec<AlignedSegment>,
    pub frames: Vec<FrameOverlayDto>,
    /// Raw mono `f32le` reference clip PCM bytes for zero-disk-IO A/B auditioning.
    pub reference_pcm_f32le: Vec<u8>,
}

/// Computes a Hann-windowed log-magnitude spectrogram tile quantized to `u8` (`[0..=255]`)
/// capped at `12 kHz` (or Nyquist), with `5 ms` hop and `20 ms` window.
pub fn compute_spectrogram_u8(pcm: &[f32], sample_rate: u32) -> (usize, usize, f32, Vec<u8>) {
    if pcm.is_empty() || sample_rate == 0 {
        return (0, 0, 12_000.0, Vec::new());
    }

    let n_fft = if sample_rate <= 24_000 { 512usize } else { 1024usize };
    let win_len = (((sample_rate as f32) * 0.020).round() as usize).clamp(32, n_fft);
    let hop = (((sample_rate as f32) * 0.005).round() as usize).max(16);

    let nyquist = 0.5 * (sample_rate as f32);
    let max_freq_hz = nyquist.min(12_000.0);
    let spec_bins = ((n_fft / 2) as f32 * (max_freq_hz / nyquist))
        .round()
        .clamp(16.0, (n_fft / 2 + 1) as f32) as usize;

    let mut padded = pcm.to_vec();
    if padded.len() < win_len {
        padded.resize(win_len, 0.0);
    }
    let spec_frames = 1 + (padded.len() - win_len) / hop;

    let win: Vec<f64> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((win_len - 1).max(1) as f64)).cos()))
        .collect();
    let win_norm = win.iter().sum::<f64>() * 0.5;

    let mut db_vals = Vec::with_capacity(spec_frames * spec_bins);
    let mut re = vec![0.0_f64; n_fft];
    let mut im = vec![0.0_f64; n_fft];
    let mut global_peak_db = -120.0_f64;

    for f_idx in 0..spec_frames {
        let start = f_idx * hop;
        re.fill(0.0);
        im.fill(0.0);
        for i in 0..win_len {
            re[i] = f64::from(padded[start + i]) * win[i];
        }
        fft_in_place(&mut re, &mut im, false);
        for b in 0..spec_bins {
            let mag = (re[b] * re[b] + im[b] * im[b]).sqrt() / win_norm.max(1e-12);
            let db = 20.0 * mag.max(1e-6).log10();
            if db > global_peak_db {
                global_peak_db = db;
            }
            db_vals.push(db);
        }
    }

    // Map `[peak - 75 dB, peak]` -> `[0..=255]`.
    let floor_db = global_peak_db - 75.0;
    let inv_span = 255.0 / 75.0;
    let spec_u8 = db_vals
        .into_iter()
        .map(|db| ((db - floor_db) * inv_span).round().clamp(0.0, 255.0) as u8)
        .collect();

    (spec_frames, spec_bins, max_freq_hz, spec_u8)
}

/// Computes downsampled `[min, max]` waveform pairs targeting ~`target_buckets` columns.
pub fn compute_waveform_peaks(pcm: &[f32], target_buckets: usize) -> Vec<f32> {
    if pcm.is_empty() || target_buckets == 0 {
        return Vec::new();
    }
    let buckets = target_buckets.min(pcm.len());
    let mut out = Vec::with_capacity(buckets * 2);
    for b in 0..buckets {
        let start = (b * pcm.len()) / buckets;
        let end = (((b + 1) * pcm.len()) / buckets).max(start + 1).min(pcm.len());
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &s in &pcm[start..end] {
            let v = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            lo = lo.min(v);
            hi = hi.max(v);
        }
        out.push(lo);
        out.push(hi);
    }
    out
}

/// Converts Stage 3 frame features into compact UI overlay DTOs with 64-bin LPC envelope curves.
pub fn frames_to_overlays(frames: &[FrameFeatures], sample_rate: u32, max_freq_hz: f32) -> Vec<FrameOverlayDto> {
    const ENV_POINTS: usize = 64;
    let mut a = [0.0_f32; MAX_LSP_ORDER];

    frames
        .iter()
        .map(|f| {
            let ord = f.lsp.len().min(MAX_LSP_ORDER);
            let mut env_db = vec![0.0_f32; ENV_POINTS];
            if ord >= 2 && ord % 2 == 0 {
                lsp_to_lpc(&f.lsp[..ord], &mut a[..ord]);
                let mut peak = f32::NEG_INFINITY;
                for (i, slot) in env_db.iter_mut().enumerate() {
                    let freq = max_freq_hz * (i as f32) / ((ENV_POINTS - 1) as f32);
                    let w = 2.0 * std::f32::consts::PI * freq / (sample_rate as f32);
                    let mut re = 1.0_f32;
                    let mut im = 0.0_f32;
                    for (k, &ak) in a[..ord].iter().enumerate() {
                        let ang = w * ((k + 1) as f32);
                        re += ak * ang.cos();
                        im -= ak * ang.sin();
                    }
                    let db = -10.0 * (re * re + im * im).max(1e-12).log10();
                    if db > peak {
                        peak = db;
                    }
                    *slot = db;
                }
                for slot in &mut env_db {
                    *slot = (*slot - peak).max(-65.0);
                }
            }
            FrameOverlayDto {
                center_ms: f.center_ms,
                f0_hz: f.f0_hz,
                voiced: f.voiced,
                rms_db: f.rms_db,
                aperiodicity: f.aperiodicity,
                env_db,
            }
        })
        .collect()
}

/// Encodes mono `f32` PCM samples as little-endian bytes (`tauri::ipc::Response` compatible).
pub fn encode_pcm_f32le(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 4);
    for &s in samples {
        let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
        bytes.extend_from_slice(&clamped.to_le_bytes());
    }
    bytes
}

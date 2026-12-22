//! Stage 3: Pitch-adaptive acoustic analysis (`REQ-04`).
//!
//! Pure-Rust radix-2 FFT, YIN `F0` (60–800 Hz) with octave-error median filtering,
//! harmonic-safe pitch-adaptive True Envelope cepstral liftering, Levinson-Durbin LPC → LSP,
//! 5-band harmonic-vs-trough aperiodicity, metallic chassis peak seeding, and compact
//! `stage3_features.bin` checkpointing.

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use ms_engine::dsp::{enforce_lsp_stability, lpc_to_lsp};
use ms_engine::{APERIODICITY_BANDS, MAX_LSP_ORDER};

use crate::corpus::{
    fnv1a_hex, load_or_init_project_meta, read_f32_cache, save_project_meta, Stage1Manifest,
};
use crate::error::FitterError;

/// Default Stage 3 pre-emphasis coefficient paired 1-to-1 with exported `model.deemph_coeff`.
pub const DEFAULT_PREEMPH: f32 = 0.80;
/// Analysis frame hop (`5 ms`, matching Stage 2).
pub const ANALYSIS_HOP_MS: f32 = 5.0;
/// Analysis window length (`40 ms` = 960 @ 24 kHz, 1920 @ 48 kHz: > 2 cycles @ 60 Hz & crisp Hann lobe).
pub const ANALYSIS_WIN_MS: f32 = 40.0;
/// Gentle sample-rate-scaled LPC stabilization bandwidth (Hz).
const LPC_BW_EXPANSION_HZ: f64 = 4.0;
/// True Envelope dynamic floor below frame peak (`-65 dB`: preserves deep 50+ dB Rei canyons).
const TRUE_ENV_FLOOR_DB: f64 = -65.0;
/// Binary checkpoint magic & version.
const STAGE3_MAGIC: &[u8; 4] = b"MSF3";
const STAGE3_VERSION: u32 = 2;
/// Perceptual 5-band upper edges (Hz); Band 4 extends to Nyquist.
const BAND_EDGES_HZ: [f64; 4] = [1000.0, 2500.0, 4500.0, 7500.0];

/// Acoustic features extracted for a single `5 ms`-hop analysis frame.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameFeatures {
    pub center_ms: f32,
    pub f0_hz: f32,
    pub periodicity: f32,
    pub rms_db: f32,
    pub spectral_tilt: f32,
    pub voiced: bool,
    pub aperiodicity: [f32; APERIODICITY_BANDS],
    pub lsp: Vec<f32>,
}

/// Extracted frame sequence for one conditioned clip.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipFeatures {
    pub id: String,
    pub frames: Vec<FrameFeatures>,
}

/// Aggregate speaker-level excitation & metallic-body descriptors estimated from voiced frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceCharacter {
    pub odd_even_balance: f32,
    pub harmonic_tilt: f32,
    pub open_quotient: f32,
    pub crest_db: f32,
    pub chassis_bw_hz: [f32; 2],
}

impl Default for SourceCharacter {
    fn default() -> Self {
        Self {
            odd_even_balance: 0.0,
            harmonic_tilt: 0.0,
            open_quotient: 0.55,
            crest_db: 10.0,
            chassis_bw_hz: [140.0, 220.0],
        }
    }
}

/// Complete Stage 3 output stored in `<project_dir>/stage3_features.bin`.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage3Features {
    pub sample_rate: u32,
    pub lsp_order: usize,
    pub preemph: f32,
    pub chassis_freqs_hz: [f32; 2],
    pub source_character: SourceCharacter,
    pub clips: Vec<ClipFeatures>,
}

/// In-place radix-2 Cooley-Tukey FFT (`re.len() == im.len()`, power of two).
pub fn fft_in_place(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    if n <= 1 || n != im.len() || !n.is_power_of_two() {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();

        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;

                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;

                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// YIN fundamental frequency estimator (`60–800 Hz`) returning `(f0_hz, periodicity, voiced)`.
#[must_use]
pub fn estimate_f0_yin(frame: &[f32], sample_rate: u32) -> (f32, f32, bool) {
    if frame.len() < 64 || sample_rate == 0 {
        return (0.0, 0.0, false);
    }

    // Silence gate (-55 dBFS).
    let rms = (frame
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        / frame.len() as f64)
        .sqrt();
    if rms < 0.0018 {
        return (0.0, 0.0, false);
    }

    let tau_min = ((sample_rate as usize) / 800).max(2);
    let tau_max = ((sample_rate as usize) / 60).min(frame.len() / 2);
    if tau_max <= tau_min + 2 {
        return (0.0, 0.0, false);
    }
    let w = frame.len() - tau_max;
    if w < 16 {
        return (0.0, 0.0, false);
    }

    let mut cmnd = vec![1.0_f64; tau_max + 1];
    let mut running_sum = 0.0_f64;
    for tau in 1..=tau_max {
        let mut diff = 0.0_f64;
        for j in 0..w {
            let d = f64::from(frame[j]) - f64::from(frame[j + tau]);
            diff += d * d;
        }
        running_sum += diff;
        cmnd[tau] = if running_sum > 1e-18 {
            diff * (tau as f64) / running_sum
        } else {
            1.0
        };
    }

    // Prefer first local minimum below strict YIN threshold 0.15 to prevent sub-harmonic locking.
    let mut best_tau = None;
    let mut tau = tau_min;
    while tau < tau_max {
        if cmnd[tau] < 0.15 {
            while tau + 1 < tau_max && cmnd[tau + 1] < cmnd[tau] {
                tau += 1;
            }
            best_tau = Some(tau);
            break;
        }
        tau += 1;
    }

    // Fallback: global minimum inside [tau_min, tau_max).
    let chosen_tau = match best_tau {
        Some(t) => t,
        None => {
            let mut min_t = tau_min;
            let mut min_v = cmnd[tau_min];
            for t in (tau_min + 1)..tau_max {
                if cmnd[t] < min_v {
                    min_v = cmnd[t];
                    min_t = t;
                }
            }
            min_t
        }
    };

    let min_cmnd = cmnd[chosen_tau];
    let periodicity = (1.0 - min_cmnd).clamp(0.0, 1.0) as f32;
    if min_cmnd >= 0.28 || periodicity < 0.72 {
        return (0.0, periodicity, false);
    }

    // Parabolic refinement around chosen_tau for sub-sample F0 precision.
    let refined_tau = if chosen_tau > 1 && chosen_tau + 1 <= tau_max {
        let s0 = cmnd[chosen_tau - 1];
        let s1 = cmnd[chosen_tau];
        let s2 = cmnd[chosen_tau + 1];
        let denom = 2.0 * (2.0 * s1 - s2 - s0);
        if denom.abs() > 1e-12 {
            let delta = ((s2 - s0) / denom).clamp(-0.5, 0.5);
            (chosen_tau as f64) + delta
        } else {
            chosen_tau as f64
        }
    } else {
        chosen_tau as f64
    };

    let f0 = ((sample_rate as f64) / refined_tau.max(1.0)) as f32;
    if (55.0..=850.0).contains(&f0) {
        (f0, periodicity, true)
    } else {
        (0.0, periodicity, false)
    }
}

/// Applies a 5-frame sliding median filter across voiced F0 frames to suppress isolated octave jumps.
pub fn smooth_f0_track(frames: &mut [FrameFeatures]) {
    let n = frames.len();
    if n < 3 {
        return;
    }
    let orig: Vec<(bool, f32)> = frames.iter().map(|f| (f.voiced, f.f0_hz)).collect();
    let mut buf = [0.0_f32; 5];

    for i in 0..n {
        if !orig[i].0 {
            continue;
        }
        let mut count = 0usize;
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(n - 1);
        for &(v, f0) in &orig[lo..=hi] {
            if v && f0 > 0.0 {
                buf[count] = f0;
                count += 1;
            }
        }
        if count >= 3 {
            let slice = &mut buf[..count];
            slice.sort_by(|a, b| a.total_cmp(b));
            frames[i].f0_hz = slice[count / 2];
        }
    }
}

/// Extracts strictly ordered LSP angles `ω[0..order]` for one frame using:
/// - **Voiced (`Some(f0_hz)`):** pitch-adaptive True Envelope cepstral liftering (harmonic-safe,
///   preserves deep Adachi Rei–style formant canyons without harmonic locking).
/// - **Unvoiced (`None`):** direct windowed autocorrelation LPC.
#[must_use]
pub fn extract_frame_lsp(
    frame: &[f32],
    sample_rate: u32,
    order: usize,
    f0_opt: Option<f32>,
    preemph: f32,
) -> Vec<f32> {
    let m = order.clamp(12, MAX_LSP_ORDER);
    let m = m - (m % 2);
    let fft_len = fft_len_for_rate(sample_rate);
    let n = frame.len().min(fft_len);
    if n < 16 {
        return neutral_lsp_vec(m);
    }

    let mut re = vec![0.0_f64; fft_len];
    let mut im = vec![0.0_f64; fft_len];
    let pre = f64::from(preemph.clamp(0.0, 0.95));
    let denom = (n.saturating_sub(1)).max(1) as f64;
    let mut prev = f64::from(frame[0]);

    for i in 0..n {
        let cur = f64::from(frame[i]);
        let emph = if i == 0 { cur } else { cur - pre * prev };
        prev = cur;
        let win = 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos());
        re[i] = emph * win;
    }

    fft_in_place(&mut re, &mut im, false);

    let mut power = vec![0.0_f64; fft_len];
    let mut max_p = 0.0_f64;
    for k in 0..fft_len {
        let p = re[k] * re[k] + im[k] * im[k];
        power[k] = p;
        if p > max_p {
            max_p = p;
        }
    }

    if max_p < 1e-18 {
        return neutral_lsp_vec(m);
    }

    // Voiced: pitch-adaptive True Envelope; Unvoiced: direct power spectrum -> autocorrelation.
    let smoothed_power = if let Some(f0) = f0_opt {
        if f0 > 50.0 {
            true_envelope_power(&power, max_p, sample_rate, f0)
        } else {
            power
        }
    } else {
        power
    };

    // Inverse FFT of power spectrum gives exact autocorrelation r[0..=m].
    let mut ac_re = smoothed_power;
    let mut ac_im = vec![0.0_f64; fft_len];
    fft_in_place(&mut ac_re, &mut ac_im, true);

    let mut r = vec![0.0_f64; m + 1];
    for lag in 0..=m {
        r[lag] = ac_re[lag];
    }
    // Tiny diagonal white-noise floor (-60 dB) keeps Toeplitz positive-definite while preserving
    // deep 45-55 dB inter-formant canyons (e.g., Adachi Rei's /i/).
    r[0] = r[0].max(1e-12) * (1.0 + 1e-6);

    let mut a_f64 = levinson_durbin(&r, m);
    // Sample-rate-scaled bandwidth expansion (~12 Hz) keeps poles safely inside the unit circle
    // without over-broadening sharp 65 Hz vowel formants at 24/48 kHz.
    let bw_gamma = (-PI * LPC_BW_EXPANSION_HZ / f64::from(sample_rate.max(8_000))).exp();
    let mut gamma_pow = bw_gamma;
    for coeff in &mut a_f64 {
        *coeff *= gamma_pow;
        gamma_pow *= bw_gamma;
    }

    let a_f32: Vec<f32> = a_f64.into_iter().map(|v| v as f32).collect();
    let mut lsp = neutral_lsp_vec(m);
    if !lpc_to_lsp(&a_f32, &mut lsp) {
        // Fallback: gently widen bandwidth once more if extreme poles caused root miss.
        let mut softer = a_f32;
        let mut g = 0.96_f32;
        for c in &mut softer {
            *c *= g;
            g *= 0.96;
        }
        if !lpc_to_lsp(&softer, &mut lsp) {
            lsp = neutral_lsp_vec(m);
        }
    }
    enforce_lsp_stability(&mut lsp);
    lsp
}

fn true_envelope_power(power: &[f64], max_p: f64, sample_rate: u32, f0_hz: f32) -> Vec<f64> {
    let n = power.len();
    let half = n / 2;
    let floor_p = max_p * 10.0_f64.powf(TRUE_ENV_FLOOR_DB / 10.0);
    let bin_hz = f64::from(sample_rate) / (n as f64);
    let f0 = f64::from(f0_hz);

    // 1. Sample exact log-magnitude peak at each harmonic m * F0 (eliminating deep inter-harmonic
    //    valleys immediately without needing 100+ slow True Envelope iterations).
    let max_h = ((f64::from(sample_rate) * 0.5) / f0).floor() as usize;
    let mut harm_freqs = Vec::with_capacity(max_h + 2);
    let mut harm_log_mags = Vec::with_capacity(max_h + 2);
    let search_half = (0.35 * f0 / bin_hz).round().max(1.0) as usize;

    for m in 1..=max_h {
        let center_bin = ((m as f64) * f0 / bin_hz).round() as usize;
        if center_bin > half {
            break;
        }
        let lo = center_bin.saturating_sub(search_half).max(1);
        let hi = (center_bin + search_half).min(half);
        let mut best_p = floor_p;
        for k in lo..=hi {
            if power[k] > best_p {
                best_p = power[k];
            }
        }
        harm_freqs.push((m as f64) * f0);
        harm_log_mags.push(0.5 * best_p.ln());
    }

    if harm_freqs.len() < 2 {
        return power.to_vec();
    }

    // 2. Piecewise-linear log-magnitude envelope across harmonic peaks (DC mirrors h=1, Nyquist mirrors last).
    let mut env = vec![0.0_f64; n];
    let mut h_idx = 0usize;
    for k in 0..=half {
        let freq = (k as f64) * bin_hz;
        while h_idx + 1 < harm_freqs.len() && harm_freqs[h_idx + 1] < freq {
            h_idx += 1;
        }
        let val = if freq <= harm_freqs[0] {
            harm_log_mags[0]
        } else if h_idx + 1 >= harm_freqs.len() {
            *harm_log_mags.last().unwrap_or(&harm_log_mags[0])
        } else {
            let f0_a = harm_freqs[h_idx];
            let f0_b = harm_freqs[h_idx + 1];
            let t = ((freq - f0_a) / (f0_b - f0_a).max(1e-9)).clamp(0.0, 1.0);
            harm_log_mags[h_idx] + t * (harm_log_mags[h_idx + 1] - harm_log_mags[h_idx])
        };
        env[k] = val;
        if k > 0 && k < half {
            env[n - k] = val;
        }
    }

    // 3. Pitch-adaptive cepstral low-pass (with 3 light True Envelope passes) smooths the
    //    piecewise corners while strictly preserving formant peaks & deep canyons.
    let cep_order = ((f64::from(sample_rate) / (2.05 * f0)).floor() as usize)
        .clamp(14, 72)
        .min(n / 4);

    let base = env.clone();
    let mut cur = env;
    let mut re = vec![0.0_f64; n];
    let mut im = vec![0.0_f64; n];

    for _ in 0..3 {
        re.copy_from_slice(&cur);
        im.fill(0.0);
        fft_in_place(&mut re, &mut im, true);
        for q in (cep_order + 1)..(n - cep_order) {
            re[q] = 0.0;
            im[q] = 0.0;
        }
        fft_in_place(&mut re, &mut im, false);
        for k in 0..n {
            cur[k] = base[k].max(re[k]);
        }
    }

    re.copy_from_slice(&cur);
    im.fill(0.0);
    fft_in_place(&mut re, &mut im, true);
    for q in (cep_order + 1)..(n - cep_order) {
        re[q] = 0.0;
        im[q] = 0.0;
    }
    fft_in_place(&mut re, &mut im, false);

    re.into_iter().map(|v| (2.0 * v).exp()).collect()
}

/// Levinson-Durbin recursion returning `a[0..order]` for `A(z) = 1 + sum a[k] z^{-(k+1)}`.
fn levinson_durbin(r: &[f64], order: usize) -> Vec<f64> {
    let mut a = vec![0.0_f64; order + 1];
    let mut a_prev = vec![0.0_f64; order + 1];
    let mut err = r[0].max(1e-12);

    for m in 1..=order {
        let mut acc = r[m];
        for j in 1..m {
            acc += a_prev[j] * r[m - j];
        }
        let k = (-acc / err).clamp(-0.9995, 0.9995);
        a[m] = k;
        for j in 1..m {
            a[j] = a_prev[j] + k * a_prev[m - j];
        }
        err *= (1.0 - k * k).max(1e-12);
        a_prev[1..=m].copy_from_slice(&a[1..=m]);
    }

    a[1..=order].to_vec()
}

/// Estimates 5-band aperiodicity `[0..1]^5` across `[0-1k, 1-2.5k, 2.5-4.5k, 4.5-7.5k, 7.5k-Nyq]`
/// by comparing inter-harmonic trough spectral density to total band spectral density.
#[must_use]
pub fn estimate_5band_aperiodicity(
    frame: &[f32],
    sample_rate: u32,
    f0_opt: Option<f32>,
) -> [f32; APERIODICITY_BANDS] {
    let Some(f0) = f0_opt else {
        return [1.0; APERIODICITY_BANDS];
    };
    if f0 < 55.0 || frame.len() < 64 || sample_rate == 0 {
        return [1.0; APERIODICITY_BANDS];
    }

    let fft_len = fft_len_for_rate(sample_rate);
    let n = frame.len().min(fft_len);
    let mut re = vec![0.0_f64; fft_len];
    let mut im = vec![0.0_f64; fft_len];
    let denom = (n.saturating_sub(1)).max(1) as f64;
    for i in 0..n {
        let win = 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos());
        re[i] = f64::from(frame[i]) * win;
    }
    fft_in_place(&mut re, &mut im, false);

    let half = fft_len / 2;
    let bin_hz = f64::from(sample_rate) / (fft_len as f64);
    let f0_ref = refine_f0_from_harmonics(&re, &im, half, bin_hz, f64::from(f0));

    let mut total_sum = [0.0_f64; APERIODICITY_BANDS];
    let mut total_cnt = [0usize; APERIODICITY_BANDS];
    let mut trough_sum = [0.0_f64; APERIODICITY_BANDS];
    let mut trough_cnt = [0usize; APERIODICITY_BANDS];

    for k in 1..=half {
        let freq = (k as f64) * bin_hz;
        let band = band_index_for_hz(freq);
        let p = re[k] * re[k] + im[k] * im[k];

        total_sum[band] += p;
        total_cnt[band] += 1;

        if freq >= 0.5 * f0_ref {
            let phase = (freq / f0_ref).fract();
            let dist = phase.min(1.0 - phase);
            if dist >= 0.34 {
                trough_sum[band] += p;
                trough_cnt[band] += 1;
            }
        }
    }

    let mut mean_totals = [0.0_f64; APERIODICITY_BANDS];
    let mut max_band_mean = 0.0_f64;
    for b in 0..APERIODICITY_BANDS {
        if total_cnt[b] > 0 {
            mean_totals[b] = total_sum[b] / (total_cnt[b] as f64);
            if mean_totals[b] > max_band_mean {
                max_band_mean = mean_totals[b];
            }
        }
    }

    // If a band sits > 22 dB below the dominant band (e.g., deep formant canyon or empty
    // upper band on pure additive synthesis), do not treat numerical floor as 100% noise.
    let quiet_band_floor = max_band_mean * 10.0_f64.powf(-22.0 / 10.0);

    let mut ap = [0.5_f32; APERIODICITY_BANDS];
    for b in 0..APERIODICITY_BANDS {
        if total_cnt[b] == 0 || trough_cnt[b] == 0 || mean_totals[b] < 1e-18 {
            ap[b] = if b == 0 { 0.01 } else { ap[b - 1].min(0.10) };
            continue;
        }
        if mean_totals[b] < quiet_band_floor {
            ap[b] = if b == 0 { 0.01 } else { (ap[b - 1] + 0.02).min(0.10) };
            continue;
        }
        let mean_trough = trough_sum[b] / (trough_cnt[b] as f64);
        ap[b] = (mean_trough / mean_totals[b].max(1e-18)).clamp(0.0, 1.0) as f32;
    }
    ap
}

/// Refines a coarse YIN `f0_est` to sub-0.1% accuracy using actual FFT harmonic peaks
/// (`h = 2..=12` with parabolic bin interpolation) so high-order harmonics (`h = 18..35`)
/// stay locked inside the harmonic comb instead of leaking into the inter-harmonic trough bucket.
fn refine_f0_from_harmonics(
    re: &[f64],
    im: &[f64],
    half: usize,
    bin_hz: f64,
    f0_est: f64,
) -> f64 {
    if f0_est < 55.0 || bin_hz <= 0.0 {
        return f0_est;
    }
    let mut estimates = Vec::with_capacity(12);
    let mut peak_powers = Vec::with_capacity(12);
    for h in 2..=12 {
        let center_f = (h as f64) * f0_est;
        let center_bin = (center_f / bin_hz).round() as usize;
        if center_bin >= half.saturating_sub(2) {
            break;
        }
        let search = ((0.06 * center_f) / bin_hz).round().max(2.0) as usize;
        let lo = center_bin.saturating_sub(search).max(1);
        let hi = (center_bin + search).min(half.saturating_sub(1));
        let mut best_k = lo;
        let mut best_p = 0.0_f64;
        for k in lo..=hi {
            let p = re[k] * re[k] + im[k] * im[k];
            if p > best_p {
                best_p = p;
                best_k = k;
            }
        }
        if best_p < 1e-14 {
            continue;
        }
        let p0 = (re[best_k.saturating_sub(1)].powi(2) + im[best_k.saturating_sub(1)].powi(2))
            .max(1e-24)
            .ln();
        let p1 = best_p.max(1e-24).ln();
        let p2 = (re[(best_k + 1).min(half)].powi(2) + im[(best_k + 1).min(half)].powi(2))
            .max(1e-24)
            .ln();
        let denom = 2.0 * (p0 - 2.0 * p1 + p2);
        let delta = if denom.abs() > 1e-12 {
            ((p0 - p2) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let cand = (((best_k as f64) + delta) * bin_hz) / (h as f64);
        if (cand - f0_est).abs() <= 0.05 * f0_est {
            estimates.push(cand);
            peak_powers.push(best_p);
        }
    }
    let max_pk = peak_powers.iter().copied().fold(0.0_f64, f64::max);
    let mut strong: Vec<f64> = estimates
        .into_iter()
        .zip(peak_powers)
        .filter(|&(_, p)| p >= max_pk * 1e-3)
        .map(|(c, _)| c)
        .collect();
    if strong.len() < 2 {
        return f0_est;
    }
    strong.sort_by(|a, b| a.total_cmp(b));
    strong[strong.len() / 2]
}

/// Estimates speaker excitation character (`odd_even_balance`, `harmonic_tilt`,
/// `open_quotient`, `crest_db`, and metallic `chassis_bw_hz`) from voiced corpus frames.
#[must_use]
pub fn estimate_source_character(
    clips: &[(&str, &[f32], &ClipFeatures)],
    sample_rate: u32,
) -> SourceCharacter {
    let fft_len = fft_len_for_rate(sample_rate);
    let half = fft_len / 2;
    let bin_hz = f64::from(sample_rate) / (fft_len as f64);
    let win_len = ((sample_rate as f32) * ANALYSIS_WIN_MS / 1000.0).round().max(64.0) as usize;

    let mut oe_ratios_db = Vec::new();
    let mut hi_lo_dbs = Vec::new();
    let mut crests_db = Vec::new();
    let mut tight_gaps = Vec::new();

    let mut re = vec![0.0_f64; fft_len];
    let mut im = vec![0.0_f64; fft_len];

    for &(_id, pcm, feat) in clips {
        if pcm.len() < 64 {
            continue;
        }
        // Sample up to ~24 evenly spaced voiced frames per clip for fast deterministic profiling.
        let voiced_frames: Vec<&FrameFeatures> = feat
            .frames
            .iter()
            .filter(|f| f.voiced && f.f0_hz >= 65.0 && f.rms_db > -36.0)
            .collect();
        if voiced_frames.is_empty() {
            continue;
        }
        let step = (voiced_frames.len() / 24).max(1);
        for frame in voiced_frames.into_iter().step_by(step) {
            if frame.lsp.len() >= 4 {
                for pair in frame.lsp.windows(2) {
                    let gap = pair[1] - pair[0];
                    if gap > 0.004 && gap < 0.075 {
                        tight_gaps.push(gap);
                    }
                }
            }

            let center = ((frame.center_ms / 1000.0) * (sample_rate as f32)).round() as usize;
            let start = center.saturating_sub(win_len / 2);
            let end = (start + win_len).min(pcm.len());
            let start = end.saturating_sub(win_len);
            let slice = &pcm[start..end];
            if slice.len() < 64 {
                continue;
            }

            let peak = slice.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
            let rms = (slice
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                / slice.len() as f64)
                .sqrt() as f32;
            if rms > 1e-4 {
                crests_db.push(20.0 * (peak / rms).max(1.0).log10());
            }

            re.fill(0.0);
            im.fill(0.0);
            let n = slice.len().min(fft_len);
            let denom = (n.saturating_sub(1)).max(1) as f64;
            for i in 0..n {
                let w = 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos());
                re[i] = f64::from(slice[i]) * w;
            }
            fft_in_place(&mut re, &mut im, false);

            let mut f0 = refine_f0_from_harmonics(&re, &im, half, bin_hz, f64::from(frame.f0_hz));
            // Sub-harmonic guard: if nearly all energy sits on even multiples of `f0`,
            // YIN locked onto `0.5 * F0` — double it back to the true fundamental.
            let measure_oe = |fund: f64| -> (f64, f64) {
                let (mut oe, mut ee) = (0.0_f64, 0.0_f64);
                let mh = ((f64::from(sample_rate) * 0.45) / fund).floor() as usize;
                for h in 1..=mh.min(20) {
                    let fh = (h as f64) * fund;
                    let k0 = (fh / bin_hz).round() as usize;
                    let srch = (0.18 * fund / bin_hz).round().max(1.0) as usize;
                    let mut hp = 0.0_f64;
                    for k in k0.saturating_sub(srch).max(1)..=(k0 + srch).min(half) {
                        hp = hp.max(re[k] * re[k] + im[k] * im[k]);
                    }
                    if h % 2 == 1 {
                        oe += hp;
                    } else {
                        ee += hp;
                    }
                }
                (oe, ee)
            };
            let (oe_chk, ee_chk) = measure_oe(f0);
            if ee_chk > 1e-10 && oe_chk < ee_chk * 0.05 && f0 * 2.0 < f64::from(sample_rate) * 0.25
            {
                f0 *= 2.0;
            }
            let mut odd_e = 0.0_f64;
            let mut even_e = 0.0_f64;
            let mut low_e = 0.0_f64;
            let mut hi_e = 0.0_f64;
            let mut low_n = 0usize;
            let mut hi_n = 0usize;

            let max_h = ((f64::from(sample_rate) * 0.45) / f0).floor() as usize;
            for h in 2..=max_h.min(36) {
                let fh = (h as f64) * f0;
                let k0 = (fh / bin_hz).round() as usize;
                let srch = (0.18 * f0 / bin_hz).round().max(1.0) as usize;
                let lo = k0.saturating_sub(srch).max(1);
                let hi = (k0 + srch).min(half);
                let mut hp = 0.0_f64;
                for k in lo..=hi {
                    hp = hp.max(re[k] * re[k] + im[k] * im[k]);
                }
                if (3..=16).contains(&h) {
                    if h % 2 == 1 {
                        odd_e += hp;
                    } else {
                        even_e += hp;
                    }
                }
                if (400.0..=1800.0).contains(&fh) {
                    low_e += hp;
                    low_n += 1;
                } else if (3500.0..=9500.0).contains(&fh) {
                    hi_e += hp;
                    hi_n += 1;
                }
            }

            if odd_e > 1e-10 {
                let even_safe = even_e.max(odd_e * 1e-3);
                oe_ratios_db.push((10.0 * (odd_e / even_safe).log10()) as f32);
            }
            if low_n > 0 && hi_n > 0 && low_e > 1e-12 {
                let mean_lo = low_e / (low_n as f64);
                let mean_hi = (hi_e / (hi_n as f64)).max(1e-18);
                hi_lo_dbs.push((10.0 * (mean_hi / mean_lo).log10()) as f32);
            }
        }
    }

    let med = |xs: &mut [f32], fallback: f32| -> f32 {
        if xs.is_empty() {
            return fallback;
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        xs[xs.len() / 2]
    };

    let oe_db = med(&mut oe_ratios_db, 0.0);
    let odd_even_balance = ((oe_db - 1.5) / 14.0).clamp(0.0, 0.70);

    let hi_lo_db = med(&mut hi_lo_dbs, -22.0);
    // Natural warm post-tract vowels average -26..-32 dB (3.5-9.5k vs 0.4-1.8k),
    // while crisp metallic/synthetic vowels sit around -12..-21 dB (higher = brighter excitation).
    // Clamp harmonic_tilt from post-tract measurements so bright voices stay >= 0.0 (never LP-damped).
    let harmonic_tilt = ((hi_lo_db + 23.0) / 16.0).clamp(-0.65, 0.75);

    let crest_db = med(&mut crests_db, 10.0);
    // Lower crest + brighter top end -> crisper, lower open quotient (pressed synthetic voice).
    let open_quotient = (0.36 + 0.022 * (crest_db - 6.0) - 0.12 * harmonic_tilt).clamp(0.24, 0.80);

    let med_gap = med(&mut tight_gaps, 0.045);
    let bw0 = (med_gap * (sample_rate as f32) / (2.0 * std::f32::consts::PI) * 0.65)
        .clamp(65.0, 160.0);
    let bw1 = (bw0 * 1.45).clamp(95.0, 230.0);

    SourceCharacter {
        odd_even_balance,
        harmonic_tilt,
        open_quotient,
        crest_db,
        chassis_bw_hz: [bw0, bw1],
    }
}

fn band_index_for_hz(freq_hz: f64) -> usize {
    for (idx, &edge) in BAND_EDGES_HZ.iter().enumerate() {
        if freq_hz < edge {
            return idx;
        }
    }
    APERIODICITY_BANDS - 1
}

fn fft_len_for_rate(sample_rate: u32) -> usize {
    if sample_rate >= 48_000 {
        4096
    } else {
        2048
    }
}

fn neutral_lsp_vec(order: usize) -> Vec<f32> {
    (0..order)
        .map(|i| std::f32::consts::PI * ((i + 1) as f32) / ((order + 1) as f32))
        .collect()
}

/// Computes spectral tilt (dB/band difference between `2.5–6 kHz` and `0–1 kHz`) and RMS dB.
fn frame_rms_and_tilt(frame: &[f32], sample_rate: u32) -> (f32, f32) {
    if frame.is_empty() {
        return (-120.0, 0.0);
    }
    let rms = (frame
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        / frame.len() as f64)
        .sqrt();
    let rms_db = (20.0 * rms.max(1e-6).log10()) as f32;

    let fft_len = fft_len_for_rate(sample_rate);
    let n = frame.len().min(fft_len);
    let mut re = vec![0.0_f64; fft_len];
    let mut im = vec![0.0_f64; fft_len];
    let denom = (n.saturating_sub(1)).max(1) as f64;
    for i in 0..n {
        let win = 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos());
        re[i] = f64::from(frame[i]) * win;
    }
    fft_in_place(&mut re, &mut im, false);

    let bin_hz = f64::from(sample_rate) / (fft_len as f64);
    let mut low_e = 1e-12_f64;
    let mut hi_e = 1e-12_f64;
    for k in 1..=(fft_len / 2) {
        let freq = (k as f64) * bin_hz;
        let p = re[k] * re[k] + im[k] * im[k];
        if (100.0..1000.0).contains(&freq) {
            low_e += p;
        } else if (2500.0..6000.0).contains(&freq) {
            hi_e += p;
        }
    }
    // Normalized spectral tilt in [-1.0, 1.0].
    let tilt_db = 10.0 * (hi_e / low_e).log10();
    let tilt = (tilt_db / 30.0).clamp(-1.0, 1.0) as f32;
    (rms_db, tilt)
}

/// Estimates two persistent narrowband metallic/chassis frequencies in `1100..4400 Hz`
/// from average LSP density across voiced frames (falling back to `[1650.0, 3150.0]`).
fn estimate_chassis_freqs(clips: &[ClipFeatures], sample_rate: u32) -> [f32; 2] {
    let mut hist = [0u32; 68]; // 50 Hz bins from 1000..4400 Hz
    let nyq = (sample_rate as f32) * 0.5;
    for clip in clips {
        for frame in &clip.frames {
            if !frame.voiced || frame.lsp.len() < 4 {
                continue;
            }
            // Tight adjacent LSP pairs indicate sharp formant/chassis resonances.
            for pair in frame.lsp.windows(2) {
                let gap = pair[1] - pair[0];
                if gap < 0.08 {
                    let mid_hz = 0.5 * (pair[0] + pair[1]) * nyq / std::f32::consts::PI;
                    if (1100.0..4300.0).contains(&mid_hz) {
                        let bin = ((mid_hz - 1000.0) / 50.0) as usize;
                        if bin < hist.len() {
                            hist[bin] += 1;
                        }
                    }
                }
            }
        }
    }

    // Pick strongest peak in 1100..2500 Hz and strongest peak in 2500..4300 Hz.
    let mut best_low = (0u32, 1650.0_f32);
    let mut best_hi = (0u32, 3150.0_f32);
    for (bin, &cnt) in hist.iter().enumerate() {
        let hz = 1025.0 + (bin as f32) * 50.0;
        if hz < 2500.0 {
            if cnt > best_low.0 {
                best_low = (cnt, hz);
            }
        } else if cnt > best_hi.0 {
            best_hi = (cnt, hz);
        }
    }
    [best_low.1, best_hi.1]
}

/// Analyzes one conditioned clip into `5 ms`-hop frames with octave-smoothed YIN `F0`,
/// True Envelope LSPs, and 5-band aperiodicity.
#[must_use]
pub fn analyze_clip_pcm(
    clip_id: &str,
    pcm: &[f32],
    sample_rate: u32,
    lsp_order: usize,
    preemph: f32,
) -> ClipFeatures {
    let hop = ((sample_rate as f32) * ANALYSIS_HOP_MS / 1000.0).round().max(1.0) as usize;
    let win = ((sample_rate as f32) * ANALYSIS_WIN_MS / 1000.0).round().max(64.0) as usize;

    let mut frames = Vec::with_capacity(pcm.len() / hop + 1);
    let mut slices: Vec<(usize, usize)> = Vec::with_capacity(pcm.len() / hop + 1);

    // Pass 1: extract raw YIN F0, voicing, RMS, and spectral tilt per 5 ms hop.
    let mut center = 0usize;
    while center < pcm.len() {
        let start = center.saturating_sub(win / 2);
        let end = (start + win).min(pcm.len());
        let start = end.saturating_sub(win);
        let slice = &pcm[start..end];

        let (f0_hz, periodicity, voiced) = estimate_f0_yin(slice, sample_rate);
        let (rms_db, spectral_tilt) = frame_rms_and_tilt(slice, sample_rate);
        let center_ms = (center as f32) * 1000.0 / (sample_rate as f32);

        frames.push(FrameFeatures {
            center_ms,
            f0_hz,
            periodicity,
            rms_db,
            spectral_tilt,
            voiced,
            aperiodicity: [1.0; APERIODICITY_BANDS],
            lsp: Vec::new(),
        });
        slices.push((start, end));
        center += hop;
    }

    // Pass 2: median-filter voiced F0 to eliminate isolated octave errors before True Envelope.
    smooth_f0_track(&mut frames);

    // Pass 3: extract pitch-adaptive True Envelope LSPs + 5-band aperiodicity per frame.
    for (frame, &(start, end)) in frames.iter_mut().zip(&slices) {
        let slice = &pcm[start..end];
        let f0_opt = if frame.voiced && frame.f0_hz > 50.0 {
            Some(frame.f0_hz)
        } else {
            None
        };
        frame.lsp = extract_frame_lsp(slice, sample_rate, lsp_order, f0_opt, preemph);
        frame.aperiodicity = estimate_5band_aperiodicity(slice, sample_rate, f0_opt);
    }

    ClipFeatures {
        id: clip_id.to_owned(),
        frames,
    }
}

/// Executes Stage 3 acoustic analysis across all Stage 1 conditioned clips, writing compact
/// `<project_dir>/stage3_features.bin` and updating `project.json`.
pub fn run_stage3(project_dir: &Path) -> Result<Stage3Features, FitterError> {
    run_stage3_with_preemph(project_dir, DEFAULT_PREEMPH)
}

/// Executes Stage 3 with an explicit pre-emphasis coefficient (`preemph ∈ [0.0, 0.95)`)
/// and optional `lsp_order_override` (`Some(12..=48)` even).
pub fn run_stage3_with_options(
    project_dir: &Path,
    preemph: f32,
    lsp_order_override: Option<usize>,
) -> Result<Stage3Features, FitterError> {
    let stage1_raw = fs::read_to_string(project_dir.join("stage1_manifest.json")).map_err(|_| {
        FitterError::StagePrecondition("stage1_manifest.json missing; run Stage 1 first".to_owned())
    })?;
    let stage1: Stage1Manifest = serde_json::from_str(&stage1_raw)?;
    let mut meta = load_or_init_project_meta(project_dir, stage1.base_lang, stage1.sample_rate);
    if let Some(ord) = lsp_order_override {
        let clamped = ord.clamp(12, MAX_LSP_ORDER);
        meta.lsp_order = clamped - (clamped % 2);
    }
    let lsp_order = meta.lsp_order;

    let mut pcms: Vec<Vec<f32>> = Vec::with_capacity(stage1.clips.len());
    let mut clips = Vec::with_capacity(stage1.clips.len());
    for cond in &stage1.clips {
        let pcm = read_f32_cache(&project_dir.join(&cond.cache_path))?;
        let feat = analyze_clip_pcm(&cond.id, &pcm, cond.sample_rate, lsp_order, preemph);
        pcms.push(pcm);
        clips.push(feat);
    }

    let chassis_freqs_hz = estimate_chassis_freqs(&clips, stage1.sample_rate);
    let sc_inputs: Vec<(&str, &[f32], &ClipFeatures)> = stage1
        .clips
        .iter()
        .zip(pcms.iter())
        .zip(clips.iter())
        .map(|((cond, pcm), feat)| (cond.id.as_str(), pcm.as_slice(), feat))
        .collect();
    let source_character = estimate_source_character(&sc_inputs, stage1.sample_rate);

    let features = Stage3Features {
        sample_rate: stage1.sample_rate,
        lsp_order,
        preemph,
        chassis_freqs_hz,
        source_character,
        clips,
    };

    let blob = encode_stage3_bin(&features);
    fs::write(project_dir.join("stage3_features.bin"), &blob)?;
    meta.record_stage(3, fnv1a_hex(&blob));
    save_project_meta(project_dir, &meta)?;

    Ok(features)
}

/// Executes Stage 3 with an explicit pre-emphasis coefficient (`preemph ∈ [0.0, 0.95)`).
pub fn run_stage3_with_preemph(
    project_dir: &Path,
    preemph: f32,
) -> Result<Stage3Features, FitterError> {
    run_stage3_with_options(project_dir, preemph, None)
}

/// Loads previously computed Stage 3 features from `<project_dir>/stage3_features.bin`.
pub fn load_stage3_features(project_dir: &Path) -> Result<Stage3Features, FitterError> {
    let path = project_dir.join("stage3_features.bin");
    let bytes = fs::read(&path).map_err(|_| {
        FitterError::StagePrecondition("stage3_features.bin missing; run Stage 3 first".to_owned())
    })?;
    decode_stage3_bin(&bytes)
}

fn encode_stage3_bin(feat: &Stage3Features) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 * 1024);
    out.extend_from_slice(STAGE3_MAGIC);
    out.extend_from_slice(&STAGE3_VERSION.to_le_bytes());
    out.extend_from_slice(&feat.sample_rate.to_le_bytes());
    out.extend_from_slice(&(feat.lsp_order as u32).to_le_bytes());
    out.extend_from_slice(&feat.preemph.to_le_bytes());
    out.extend_from_slice(&feat.chassis_freqs_hz[0].to_le_bytes());
    out.extend_from_slice(&feat.chassis_freqs_hz[1].to_le_bytes());
    out.extend_from_slice(&feat.source_character.odd_even_balance.to_le_bytes());
    out.extend_from_slice(&feat.source_character.harmonic_tilt.to_le_bytes());
    out.extend_from_slice(&feat.source_character.open_quotient.to_le_bytes());
    out.extend_from_slice(&feat.source_character.crest_db.to_le_bytes());
    out.extend_from_slice(&feat.source_character.chassis_bw_hz[0].to_le_bytes());
    out.extend_from_slice(&feat.source_character.chassis_bw_hz[1].to_le_bytes());
    out.extend_from_slice(&(feat.clips.len() as u32).to_le_bytes());

    for clip in &feat.clips {
        let id_bytes = clip.id.as_bytes();
        out.extend_from_slice(&(id_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(id_bytes);
        out.extend_from_slice(&(clip.frames.len() as u32).to_le_bytes());
        for f in &clip.frames {
            out.extend_from_slice(&f.center_ms.to_le_bytes());
            out.extend_from_slice(&f.f0_hz.to_le_bytes());
            out.extend_from_slice(&f.periodicity.to_le_bytes());
            out.extend_from_slice(&f.rms_db.to_le_bytes());
            out.extend_from_slice(&f.spectral_tilt.to_le_bytes());
            out.push(u8::from(f.voiced));
            for &ap in &f.aperiodicity {
                out.extend_from_slice(&ap.to_le_bytes());
            }
            for i in 0..feat.lsp_order {
                let val = f.lsp.get(i).copied().unwrap_or(0.0);
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }

    out
}

fn decode_stage3_bin(bytes: &[u8]) -> Result<Stage3Features, FitterError> {
    let mut cur = 0usize;
    let take = |cur: &mut usize, len: usize| -> Result<&[u8], FitterError> {
        let end = cur.saturating_add(len);
        if end > bytes.len() {
            return Err(FitterError::InvalidCorpus(
                "truncated stage3_features.bin".to_owned(),
            ));
        }
        let slice = &bytes[*cur..end];
        *cur = end;
        Ok(slice)
    };
    let read_u32 = |cur: &mut usize| -> Result<u32, FitterError> {
        let b = take(cur, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let read_f32 = |cur: &mut usize| -> Result<f32, FitterError> {
        let b = take(cur, 4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };

    if take(&mut cur, 4)? != STAGE3_MAGIC {
        return Err(FitterError::InvalidCorpus(
            "invalid stage3_features.bin magic".to_owned(),
        ));
    }
    let ver = read_u32(&mut cur)?;
    if ver != STAGE3_VERSION {
        return Err(FitterError::InvalidCorpus(format!(
            "unsupported stage3_features.bin version {ver}"
        )));
    }
    let sample_rate = read_u32(&mut cur)?;
    let lsp_order = read_u32(&mut cur)? as usize;
    if lsp_order == 0 || lsp_order > MAX_LSP_ORDER || lsp_order % 2 != 0 {
        return Err(FitterError::InvalidCorpus(format!(
            "invalid lsp_order {lsp_order} in stage3_features.bin"
        )));
    }
    let preemph = read_f32(&mut cur)?;
    let ch0 = read_f32(&mut cur)?;
    let ch1 = read_f32(&mut cur)?;
    let source_character = SourceCharacter {
        odd_even_balance: read_f32(&mut cur)?,
        harmonic_tilt: read_f32(&mut cur)?,
        open_quotient: read_f32(&mut cur)?,
        crest_db: read_f32(&mut cur)?,
        chassis_bw_hz: [read_f32(&mut cur)?, read_f32(&mut cur)?],
    };
    let num_clips = read_u32(&mut cur)? as usize;

    let mut clips = Vec::with_capacity(num_clips);
    for _ in 0..num_clips {
        let id_len = read_u32(&mut cur)? as usize;
        let id_bytes = take(&mut cur, id_len)?;
        let id = String::from_utf8(id_bytes.to_vec())
            .map_err(|e| FitterError::InvalidCorpus(format!("invalid UTF-8 clip id: {e}")))?;
        let num_frames = read_u32(&mut cur)? as usize;
        let mut frames = Vec::with_capacity(num_frames);
        for _ in 0..num_frames {
            let center_ms = read_f32(&mut cur)?;
            let f0_hz = read_f32(&mut cur)?;
            let periodicity = read_f32(&mut cur)?;
            let rms_db = read_f32(&mut cur)?;
            let spectral_tilt = read_f32(&mut cur)?;
            let voiced = take(&mut cur, 1)?[0] != 0;
            let mut aperiodicity = [0.0_f32; APERIODICITY_BANDS];
            for slot in &mut aperiodicity {
                *slot = read_f32(&mut cur)?;
            }
            let mut lsp = Vec::with_capacity(lsp_order);
            for _ in 0..lsp_order {
                lsp.push(read_f32(&mut cur)?);
            }
            frames.push(FrameFeatures {
                center_ms,
                f0_hz,
                periodicity,
                rms_db,
                spectral_tilt,
                voiced,
                aperiodicity,
                lsp,
            });
        }
        clips.push(ClipFeatures { id, frames });
    }

    Ok(Stage3Features {
        sample_rate,
        lsp_order,
        preemph,
        chassis_freqs_hz: [ch0, ch1],
        source_character,
        clips,
    })
}

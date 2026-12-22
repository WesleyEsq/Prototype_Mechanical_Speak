//! DSP primitives for LSP/LPC source-filter synthesis (`REQ-02`, `NFR-05`).
//!
//! All per-sample and per-sub-block routines are allocation-free and enforce
//! strict stability invariants so filters never produce `NaN`/`Inf` blowups.

use std::f32::consts::{PI, SQRT_2};

use crate::model::{RegisterParams, APERIODICITY_BANDS, MAX_LSP_ORDER};

/// Minimum allowed separation between adjacent LSP angles (radians) for pole stability.
pub const MIN_LSP_GAP_RAD: f32 = 0.004;

/// Maximum magnitude allowed for PARCOR reflection coefficients `|k_i|`.
/// High enough to preserve exact `f64` step-down on low-frequency pole clusters
/// after bandwidth expansion, while keeping every lattice stage strictly passive.
pub const MAX_PARCOR_ABS: f32 = 0.9999;

/// Flush tiny subnormal values to zero to prevent ARM/x86 denormal slowdowns.
#[inline]
pub fn flush_subnormal(value: f32) -> f32 {
    if value.abs() < 1e-20 {
        0.0
    } else {
        value
    }
}

/// Smooth asymptotic soft limiter bounding output strictly inside `[-1.0, 1.0]`
/// without hard-clipping corners on high-crest voiced impulses.
#[inline]
pub fn soft_limit(y: f32) -> f32 {
    if !y.is_finite() {
        return 0.0;
    }
    y.tanh().clamp(-1.0, 1.0)
}

/// In-place, zero-allocation LSP stability clamp (`NFR-05`).
///
/// Replaces non-finite entries, sorts strictly ascending, and enforces
/// `MIN_LSP_GAP_RAD <= w[0]`, `w[i] - w[i-1] >= MIN_LSP_GAP_RAD`, and
/// `w[last] <= PI - MIN_LSP_GAP_RAD`.
pub fn enforce_lsp_stability(angles: &mut [f32]) {
    let n = angles.len();
    if n == 0 {
        return;
    }

    let step = PI / ((n + 1) as f32);
    for (i, w) in angles.iter_mut().enumerate() {
        if !w.is_finite() {
            *w = step * ((i + 1) as f32);
        }
    }

    angles.sort_unstable_by(f32::total_cmp);

    let min_edge = MIN_LSP_GAP_RAD;
    let max_edge = PI - MIN_LSP_GAP_RAD;

    angles[0] = angles[0].clamp(min_edge, max_edge);
    for i in 1..n {
        let lower = angles[i - 1] + MIN_LSP_GAP_RAD;
        if angles[i] < lower {
            angles[i] = lower;
        }
    }

    if angles[n - 1] > max_edge {
        angles[n - 1] = max_edge;
        for i in (0..n - 1).rev() {
            let upper = angles[i + 1] - MIN_LSP_GAP_RAD;
            if angles[i] > upper {
                angles[i] = upper;
            }
        }
    }
}

/// Bilinear all-pass frequency warp applied to LSP angles (`REQ-03`).
///
/// Positive `alpha` shifts frequencies upward (smaller vocal tract); negative
/// `alpha` shifts downward (larger vocal tract). Clamped to `[-0.35, 0.35]`.
pub fn warp_lsp(src: &[f32], alpha: f32, dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let a = if alpha.is_finite() {
        alpha.clamp(-0.35, 0.35)
    } else {
        0.0
    };
    if a == 0.0 {
        dst[..n].copy_from_slice(&src[..n]);
        enforce_lsp_stability(&mut dst[..n]);
        return;
    }

    for i in 0..n {
        let w = src[i];
        if w.is_finite() {
            let num = a * w.sin();
            let den = 1.0 - a * w.cos();
            dst[i] = w + 2.0 * num.atan2(den);
        } else {
            dst[i] = f32::NAN;
        }
    }
    enforce_lsp_stability(&mut dst[..n]);
}

/// Tilt-free bilinear vocal-tract formant warp applied to LSP angles (`REQ-03`, `REQ-05`).
///
/// Unlike raw angle warping (which crowds flat-spectrum roots and injects massive parasitic
/// spectral tilt), this warps only the formant excess CDF above the uniform flat baseline
/// in `O(M)` with zero heap allocations: flat spectra stay `0.00 dB` flat while vocal-tract
/// formants `(F1..F4)` shift cleanly to `W_alpha(F_k)`.
pub fn warp_lsp_formants(src: &[f32], alpha: f32, dst: &mut [f32]) {
    let n = src.len().min(dst.len()).min(MAX_LSP_ORDER);
    let a = if alpha.is_finite() {
        alpha.clamp(-0.35, 0.35)
    } else {
        0.0
    };
    if n == 0 {
        return;
    }
    if a == 0.0 {
        dst[..n].copy_from_slice(&src[..n]);
        enforce_lsp_stability(&mut dst[..n]);
        return;
    }

    let mut clean = [0.0_f32; MAX_LSP_ORDER];
    clean[..n].copy_from_slice(&src[..n]);
    enforce_lsp_stability(&mut clean[..n]);

    // Knots: w[0..=n+1] = [0, clean[0..n], pi]; mapped angles u[j] = W_a(w[j]).
    let m1 = (n + 1) as f32;
    let mut u = [0.0_f32; MAX_LSP_ORDER + 2];
    let mut v = [0.0_f32; MAX_LSP_ORDER + 2];
    u[0] = 0.0;
    v[0] = 0.0;
    for i in 0..n {
        let w = clean[i];
        let uw = (w + 2.0 * (a * w.sin()).atan2(1.0 - a * w.cos())).clamp(1e-4, PI - 1e-4);
        u[i + 1] = uw;
        let delta = ((i + 1) as f32) - m1 * (w / PI);
        let raw_v = m1 * (uw / PI) + delta;
        let min_v = v[i] + 1e-4;
        let max_v = m1 - 1e-4 * ((n - i) as f32);
        v[i + 1] = raw_v.clamp(min_v, max_v);
    }
    u[n + 1] = PI;
    v[n + 1] = m1;

    // Single linear pass inverting piecewise-linear (v[j] -> u[j]) at targets 1..=n.
    let mut j = 0usize;
    for k in 0..n {
        let target = (k + 1) as f32;
        while j + 1 < n + 1 && v[j + 1] < target {
            j += 1;
        }
        let dv = (v[j + 1] - v[j]).max(1e-6);
        let t = ((target - v[j]) / dv).clamp(0.0, 1.0);
        dst[k] = u[j] + t * (u[j + 1] - u[j]);
    }
    enforce_lsp_stability(&mut dst[..n]);
}

/// Convert even-order LSP angles directly to PARCOR reflection coefficients in `f64`,
/// avoiding intermediate `f32` LPC quantization loss on tightly clustered angles.
///
/// Returns the white-noise RMS gain factor `g_norm = sqrt(prod(1 - k_i^2))`.
pub fn lsp_to_parcor(lsp: &[f32], k_out: &mut [f32]) -> f32 {
    let mut a_unused = [0.0_f32; MAX_LSP_ORDER];
    lsp_to_lpc_and_parcor(lsp, &mut a_unused, k_out)
}

/// Convert even-order LSP angles in `f64` into both bandwidth-expanded direct-form
/// LPC coefficients `a_out[0..M]` (for postfilter shaping) and PARCOR reflection
/// coefficients `k_out[0..M]` (for normalized lattice synthesis) at `24 kHz` default scale.
pub fn lsp_to_lpc_and_parcor(lsp: &[f32], a_out: &mut [f32], k_out: &mut [f32]) -> f32 {
    lsp_to_lpc_and_parcor_at_rate(lsp, 24_000, a_out, k_out)
}

/// Sample-rate-scaled LSP -> (LPC, PARCOR) conversion (`~18 Hz` pole stabilization across
/// `24 kHz` and `48 kHz`) so high-order (`36..48`) sharp formants and deep inter-formant
/// canyons stay crisp without over-broadening poles at `48 kHz`.
pub fn lsp_to_lpc_and_parcor_at_rate(
    lsp: &[f32],
    sample_rate: u32,
    a_out: &mut [f32],
    k_out: &mut [f32],
) -> f32 {
    let m = lsp
        .len()
        .min(a_out.len())
        .min(k_out.len())
        .min(MAX_LSP_ORDER);
    if m == 0 || m % 2 != 0 {
        a_out.fill(0.0);
        k_out.fill(0.0);
        return 1.0;
    }
    let mut a_f64 = [0.0_f64; MAX_LSP_ORDER];
    lsp_to_lpc_f64(&lsp[..m], &mut a_f64[..m]);
    let fs = f64::from(sample_rate.max(8_000));
    // Sample-rate-invariant ~34 Hz minimum pole decay bandwidth (sharper formants than legacy
    // 38 Hz while guaranteeing < -60 dB decay within 100 ms even on near-colliding fuzz clusters).
    let bw_gamma = (-std::f64::consts::PI * 34.0 / fs).exp().clamp(0.990, 0.9982);
    let mut gamma = bw_gamma;
    for (k, coeff) in a_f64[..m].iter_mut().enumerate() {
        *coeff *= gamma;
        a_out[k] = *coeff as f32;
        gamma *= bw_gamma;
    }
    lpc_f64_to_parcor(&a_f64[..m], &mut k_out[..m])
}

/// Build an even-order LSP vector for any `(sample_rate, order)` from defining
/// `(freq_hz, bw_hz)` conjugate pole pairs (`a[2*pairs..order] = 0`, exact transfer
/// function with well-separated LSP roots across `(0, pi)`).
pub fn poles_to_lsp(poles_hz_bw: &[(f32, f32)], sample_rate: u32, order: usize, lsp_out: &mut [f32]) {
    let m = order.min(lsp_out.len()).min(MAX_LSP_ORDER);
    if m == 0 || m % 2 != 0 {
        return;
    }
    let fs = (sample_rate.max(8_000)) as f64;
    let nyq = 0.5 * fs;
    let max_pairs = m / 2;

    let mut poly = [0.0_f64; MAX_LSP_ORDER + 1];
    poly[0] = 1.0;
    let mut deg = 0usize;

    let used_defined = poles_hz_bw.len().min(max_pairs);
    for &(f_hz, bw_hz) in &poles_hz_bw[..used_defined] {
        let f = (f_hz as f64).clamp(60.0, nyq * 0.96);
        let bw = (bw_hz as f64).clamp(40.0, nyq * 0.4);
        mul_pole_pair(&mut poly, &mut deg, f, bw, fs);
    }

    let mut a_f32 = [0.0_f32; MAX_LSP_ORDER];
    for k in 0..m {
        a_f32[k] = poly[k + 1] as f32;
    }
    if !lpc_to_lsp(&a_f32[..m], &mut lsp_out[..m]) {
        let step = PI / ((m + 1) as f32);
        for (i, w) in lsp_out[..m].iter_mut().enumerate() {
            *w = step * ((i + 1) as f32);
        }
    }
    enforce_lsp_stability(&mut lsp_out[..m]);
}

fn mul_pole_pair(poly: &mut [f64; MAX_LSP_ORDER + 1], deg: &mut usize, f_hz: f64, bw_hz: f64, fs: f64) {
    let r = (-std::f64::consts::PI * bw_hz / fs).exp().clamp(0.1, 0.9975);
    let w = 2.0 * std::f64::consts::PI * f_hz / fs;
    let c1 = -2.0 * r * w.cos();
    let c2 = r * r;

    let cur_deg = *deg;
    for i in (0..=cur_deg).rev() {
        let v = poly[i];
        poly[i + 2] += v * c2;
        poly[i + 1] += v * c1;
    }
    *deg = cur_deg + 2;
}

fn lsp_to_lpc_f64(lsp: &[f32], a_out: &mut [f64]) {
    let m = lsp.len();
    let half = m / 2;

    // Expand P'(z) from even-indexed LSPs and Q'(z) from odd-indexed LSPs in f64.
    let mut p = [0.0_f64; MAX_LSP_ORDER + 2];
    let mut q = [0.0_f64; MAX_LSP_ORDER + 2];
    p[0] = 1.0;
    q[0] = 1.0;

    for k in 0..half {
        let cp = -2.0 * (lsp[2 * k] as f64).cos();
        let cq = -2.0 * (lsp[2 * k + 1] as f64).cos();
        let deg = 2 * (k + 1);
        for j in (2..=deg).rev() {
            p[j] += cp * p[j - 1] + p[j - 2];
            q[j] += cq * q[j - 1] + q[j - 2];
        }
        p[1] += cp * p[0];
        q[1] += cq * q[0];
    }

    // Multiply P'(z) by (1 + z^-1) and Q'(z) by (1 - z^-1), then A(z) = 0.5 * (P(z) + Q(z)).
    for j in (1..=m + 1).rev() {
        p[j] += p[j - 1];
        q[j] -= q[j - 1];
    }
    for k in 0..m {
        a_out[k] = 0.5 * (p[k + 1] + q[k + 1]);
    }
}

/// Convert even-order LSP angles `w[0..M]` into direct-form LPC coefficients `a[0..M]`
/// where `A(z) = 1 + a[0] z^-1 + ... + a[M-1] z^-M`. Zero heap allocations.
pub fn lsp_to_lpc(lsp: &[f32], a_out: &mut [f32]) {
    let m = lsp.len().min(a_out.len()).min(MAX_LSP_ORDER);
    if m == 0 || m % 2 != 0 {
        a_out.fill(0.0);
        return;
    }
    let mut a_f64 = [0.0_f64; MAX_LSP_ORDER];
    lsp_to_lpc_f64(&lsp[..m], &mut a_f64[..m]);
    for k in 0..m {
        a_out[k] = a_f64[k] as f32;
    }
}

/// Convert direct-form even-order LPC coefficients `a[0..M]` (`A(z) = 1 + sum a[k] z^{-(k+1)}`)
/// into strictly ascending LSP angles `lsp_out[0..M]` in `(0, pi)`.
///
/// Returns `true` if all `M` roots were found cleanly (filter is minimum-phase/stable).
pub fn lpc_to_lsp(a: &[f32], lsp_out: &mut [f32]) -> bool {
    let m = a.len().min(lsp_out.len()).min(MAX_LSP_ORDER);
    if m == 0 || m % 2 != 0 {
        return false;
    }
    let half = m / 2;

    // Build symmetric reduced polynomials p'[0..=half] and q'[0..=half].
    let mut p = [0.0_f64; MAX_LSP_ORDER / 2 + 1];
    let mut q = [0.0_f64; MAX_LSP_ORDER / 2 + 1];
    p[0] = 1.0;
    q[0] = 1.0;
    for k in 1..=half {
        let a_k = a[k - 1] as f64;
        let a_rev = a[m - k] as f64;
        p[k] = (a_k + a_rev) - p[k - 1];
        q[k] = (a_k - a_rev) + q[k - 1];
    }

    let mut roots_p = [0.0_f64; MAX_LSP_ORDER / 2];
    let mut roots_q = [0.0_f64; MAX_LSP_ORDER / 2];
    let found_p = find_chebyshev_roots(&p[..=half], half, &mut roots_p);
    let found_q = find_chebyshev_roots(&q[..=half], half, &mut roots_q);

    if found_p != half || found_q != half {
        return false;
    }

    for k in 0..half {
        lsp_out[2 * k] = roots_p[k] as f32;
        lsp_out[2 * k + 1] = roots_q[k] as f32;
    }
    lsp_out[..m].sort_unstable_by(f32::total_cmp);
    true
}

fn eval_chebyshev_poly(c: &[f64], x: f64) -> f64 {
    let half = c.len() - 1;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    for m in (1..=half).rev() {
        let b0 = 2.0 * x * b1 - b2 + 2.0 * c[half - m];
        b2 = b1;
        b1 = b0;
    }
    x * b1 - b2 + c[half]
}

fn find_chebyshev_roots(c: &[f64], expected: usize, out: &mut [f64]) -> usize {
    const GRID: usize = 1024;
    let mut found = 0usize;
    let w_start = 1e-6_f64;
    let w_end = std::f64::consts::PI - 1e-6_f64;
    let step = (w_end - w_start) / (GRID as f64);

    let mut w_prev = w_start;
    let mut f_prev = eval_chebyshev_poly(c, w_prev.cos());

    for i in 1..=GRID {
        let w_curr = w_start + step * (i as f64);
        let f_curr = eval_chebyshev_poly(c, w_curr.cos());

        if f_prev == 0.0 || (f_prev > 0.0) != (f_curr > 0.0) {
            let mut lo = w_prev;
            let mut hi = w_curr;
            let mut f_lo = f_prev;
            for _ in 0..36 {
                let mid = 0.5 * (lo + hi);
                let f_mid = eval_chebyshev_poly(c, mid.cos());
                if f_mid == 0.0 {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if (f_lo > 0.0) != (f_mid > 0.0) {
                    hi = mid;
                } else {
                    lo = mid;
                    f_lo = f_mid;
                }
            }
            if found < expected {
                out[found] = 0.5 * (lo + hi);
                found += 1;
            }
        }
        w_prev = w_curr;
        f_prev = f_curr;
    }
    found
}

/// Backward Levinson step-down from direct-form LPC `a[0..M]` to PARCOR reflection
/// coefficients `k_out[0..M]`.
///
/// Clamps `|k_i| <= MAX_PARCOR_ABS` and returns the white-noise RMS normalization
/// gain `g_norm = sqrt(prod(1 - k_i^2))` for `1 / A(z)`.
pub fn lpc_to_parcor(a: &[f32], k_out: &mut [f32]) -> f32 {
    let m = a.len().min(k_out.len()).min(MAX_LSP_ORDER);
    if m == 0 {
        return 1.0;
    }
    let mut a_f64 = [0.0_f64; MAX_LSP_ORDER];
    for i in 0..m {
        a_f64[i] = if a[i].is_finite() { a[i] as f64 } else { 0.0 };
    }
    lpc_f64_to_parcor(&a_f64[..m], &mut k_out[..m])
}

fn lpc_f64_to_parcor(a: &[f64], k_out: &mut [f32]) -> f32 {
    let m = a.len();
    let mut cur = [0.0_f64; MAX_LSP_ORDER];
    let mut prev = [0.0_f64; MAX_LSP_ORDER];
    cur[..m].copy_from_slice(a);

    let mut gain_sq = 1.0_f64;
    let max_k = MAX_PARCOR_ABS as f64;

    for order in (1..=m).rev() {
        let km = cur[order - 1].clamp(-max_k, max_k);
        k_out[order - 1] = km as f32;
        let denom = (1.0 - km * km).max(1e-6);
        gain_sq *= denom;

        if order > 1 {
            for i in 0..(order - 1) {
                prev[i] = (cur[i] - km * cur[order - 2 - i]) / denom;
            }
            cur[..(order - 1)].copy_from_slice(&prev[..(order - 1)]);
        }
    }

    gain_sq.clamp(1e-8, 1.0).sqrt() as f32
}

/// Power-normalized (Gray-Markel) all-pole vocal-tract lattice filter `g_norm / A(z)`.
///
/// Each stage applies an orthogonal Givens rotation (`c_m^2 + k_m^2 = 1`), guaranteeing:
/// 1. Exact unit white-noise RMS normalization (`g_norm = sqrt(prod(1 - k_m^2))` built in).
/// 2. Passive time-varying BIBO stability even across rapid `k` transitions (`|k_m| < 1`).
#[derive(Debug, Clone)]
pub struct LatticeFilter {
    order: usize,
    b: [f32; MAX_LSP_ORDER],
}

impl LatticeFilter {
    pub fn new(order: usize) -> Self {
        Self {
            order: order.min(MAX_LSP_ORDER),
            b: [0.0; MAX_LSP_ORDER],
        }
    }

    pub fn reset(&mut self) {
        self.b.fill(0.0);
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32, k: &[f32]) -> f32 {
        let mut f = x;
        for m in (0..self.order).rev() {
            let km = k[m].clamp(-MAX_PARCOR_ABS, MAX_PARCOR_ABS);
            let cm = (1.0 - km * km).max(0.0).sqrt();
            let b_prev = self.b[m];
            let f_next = cm * f - km * b_prev;
            if m + 1 < self.order {
                self.b[m + 1] = flush_subnormal(cm * b_prev + km * f);
            }
            f = f_next;
        }
        self.b[0] = flush_subnormal(f);
        f
    }
}

/// Deterministic `xorshift32` PRNG for reproducible noise excitation.
#[derive(Debug, Clone, Copy)]
pub struct Xorshift32 {
    state: u32,
}

impl Xorshift32 {
    pub const fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x6D2B_79F5 } else { seed },
        }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Uniform random float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32_01(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// Zero-mean, unit-RMS white noise (`[-sqrt(3), +sqrt(3)]`).
    #[inline]
    pub fn next_unit_noise(&mut self) -> f32 {
        (self.next_f32_01() * 2.0 - 1.0) * 1.732_050_8
    }
}

/// Pitch-adaptive high/low register tuning (`REQ-02`, `REQ-03`).
///
/// Computes bounded `(tract_warp_delta, harmonic_tilt_delta)` from instantaneous `f0_hz`
/// relative to `reg.ref_f0_hz` (falling back to `fallback_ref_f0_hz`). Analogous to UTAU
/// `g`-flag tuning: stabilizes high registers against shrillness and deepens/firms low
/// registers against muddiness.
pub fn register_adaptation(
    f0_hz: f32,
    reg: &RegisterParams,
    fallback_ref_f0_hz: f32,
) -> (f32, f32) {
    let ref_raw = if reg.ref_f0_hz.is_finite() && reg.ref_f0_hz > 40.0 {
        reg.ref_f0_hz
    } else if fallback_ref_f0_hz.is_finite() && fallback_ref_f0_hz > 40.0 {
        fallback_ref_f0_hz
    } else {
        260.0
    };
    let ref_f0 = ref_raw.clamp(70.0, 600.0);
    let f0 = if f0_hz.is_finite() {
        f0_hz.clamp(50.0, 1_200.0)
    } else {
        ref_f0
    };

    let delta_st = 12.0 * (f0 / ref_f0).log2();
    // Gentle +/- 1.5 st neutral deadband keeps anchor-register vowels untouched and engages
    // register compensation smoothly as pitch enters true high (> +1.5 st) or low (< -1.5 st) range.
    if delta_st > 1.5 {
        let t = ((delta_st - 1.5) / 6.5).clamp(0.0, 1.0);
        let warp = if reg.high_tract_warp.is_finite() {
            reg.high_tract_warp.clamp(-0.25, 0.25) * t
        } else {
            0.0
        };
        let tilt = if reg.high_tilt.is_finite() {
            reg.high_tilt.clamp(-0.60, 0.60) * t
        } else {
            0.0
        };
        (warp, tilt)
    } else if delta_st < -1.5 {
        let t = (((-delta_st) - 1.5) / 4.5).clamp(0.0, 1.0);
        let warp = if reg.low_tract_warp.is_finite() {
            reg.low_tract_warp.clamp(-0.25, 0.25) * t
        } else {
            0.0
        };
        let tilt = if reg.low_tilt.is_finite() {
            reg.low_tilt.clamp(-0.60, 0.60) * t
        } else {
            0.0
        };
        (warp, tilt)
    } else {
        (0.0, 0.0)
    }
}

/// Per-speaker voiced excitation shaping parameters passed to [`VoicedSource`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceParams {
    /// Glottal open quotient / pulse duty cycle in `[0.15, 0.95]` (`0.50` emphasizes odd harmonics).
    pub open_quotient: f32,
    /// Source spectral tilt adjustment in `[-1.0, 1.0]` (`> 0` razor-bright buzz, `< 0` warm).
    pub harmonic_tilt: f32,
    /// Blend between saw impulse train (`0.0`) and bipolar duty-cycle pulse (`1.0`).
    pub odd_even_balance: f32,
    /// Optional 2nd-order Butterworth LP corner in Hz (`0.0` = disabled; `2500..=11000 Hz`
    /// removes harsh non-vocal upper sawtooth fizz for sine-pure vowel clarity).
    pub harmonic_rolloff_hz: f32,
}

impl Default for SourceParams {
    fn default() -> Self {
        Self {
            open_quotient: 0.55,
            harmonic_tilt: 0.0,
            odd_even_balance: 0.0,
            harmonic_rolloff_hz: 0.0,
        }
    }
}

/// Bandlimited, flat-PSD, `F0`-RMS-normalized periodic voiced excitation source.
///
/// Blends a differentiated PolyBLEP sawtooth impulse train with a bandlimited bipolar
/// duty-cycle pulse (controlled by `glottal_open_quotient` and `odd_even_balance`),
/// plus speaker `harmonic_tilt`, optional sine-pure upper harmonic smoothing, and a
/// 3-stage unity-gain all-pass phase disperser.
#[derive(Debug, Clone)]
pub struct VoicedSource {
    phase: f32,
    prev_saw: f32,
    prev_pulse: f32,
    prev_impulse: f32,
    prev_tilt_in: f32,
    initialized: bool,
    soft_lp: f32,
    cycle_pitch_mult: f32,
    cycle_amp_mult: f32,
    disperser: [Biquad; 3],
    rolloff_lp: Biquad,
    rolloff_fc_hz: f32,
}

impl VoicedSource {
    pub fn new() -> Self {
        Self::with_sample_rate(24_000)
    }

    /// Construct a `VoicedSource` with a 3-stage unity-gain all-pass harmonic phase disperser
    /// tuned to `sample_rate` (reduces spiky zero-phase impulse crest by ~4 dB for full,
    /// punchy vocal body with `0.00 dB` magnitude coloration).
    pub fn with_sample_rate(sample_rate: u32) -> Self {
        let fs = (sample_rate.max(16_000)) as f32;
        Self {
            phase: 0.0,
            prev_saw: 0.0,
            prev_pulse: 0.0,
            prev_impulse: 0.0,
            prev_tilt_in: 0.0,
            initialized: false,
            soft_lp: 0.0,
            cycle_pitch_mult: 1.0,
            cycle_amp_mult: 1.0,
            disperser: [
                Biquad::allpass_q(520.0, 1.4, fs),
                Biquad::allpass_q(1_350.0, 1.7, fs),
                Biquad::allpass_q(3_100.0, 1.9, fs),
            ],
            rolloff_lp: Biquad::butterworth_lp(6_500.0, fs),
            rolloff_fc_hz: 6_500.0,
        }
    }

    #[inline]
    pub fn next_sample(&mut self, f0_hz: f32, sample_rate: f32, metallic_mix: f32) -> f32 {
        let mut unused_rng = Xorshift32::new(1);
        self.next_sample_modulated_shaped(
            f0_hz,
            sample_rate,
            metallic_mix,
            0.0,
            0.0,
            &mut unused_rng,
            SourceParams::default(),
        )
    }

    #[inline]
    pub fn next_sample_shaped(
        &mut self,
        f0_hz: f32,
        sample_rate: f32,
        metallic_mix: f32,
        sp: SourceParams,
    ) -> f32 {
        let mut unused_rng = Xorshift32::new(1);
        self.next_sample_modulated_shaped(f0_hz, sample_rate, metallic_mix, 0.0, 0.0, &mut unused_rng, sp)
    }

    /// Generate one periodic sample with deterministic cycle-by-cycle jitter (`<= 1.5%`)
    /// and shimmer (`<= 6%`) updated on each glottal phase wrap (`REQ-03`).
    #[inline]
    pub fn next_sample_modulated(
        &mut self,
        f0_hz: f32,
        sample_rate: f32,
        metallic_mix: f32,
        jitter: f32,
        shimmer: f32,
        rng: &mut Xorshift32,
    ) -> f32 {
        self.next_sample_modulated_shaped(
            f0_hz,
            sample_rate,
            metallic_mix,
            jitter,
            shimmer,
            rng,
            SourceParams::default(),
        )
    }

    /// Generate one periodic sample with full speaker glottal/harmonic shaping (`REQ-02`, `REQ-03`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn next_sample_modulated_shaped(
        &mut self,
        f0_hz: f32,
        sample_rate: f32,
        metallic_mix: f32,
        jitter: f32,
        shimmer: f32,
        rng: &mut Xorshift32,
        sp: SourceParams,
    ) -> f32 {
        let f0_eff = (f0_hz * self.cycle_pitch_mult).clamp(40.0, sample_rate * 0.45);
        let dt = (f0_eff / sample_rate).clamp(1e-5, 0.45);

        self.phase += dt;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            let j = jitter.clamp(0.0, 1.0);
            let s = shimmer.clamp(0.0, 1.0);
            if j > 0.0 {
                self.cycle_pitch_mult = 1.0 + 0.015 * j * (rng.next_f32_01() * 2.0 - 1.0);
            } else {
                self.cycle_pitch_mult = 1.0;
            }
            if s > 0.0 {
                self.cycle_amp_mult = 1.0 + 0.06 * s * (rng.next_f32_01() * 2.0 - 1.0);
            } else {
                self.cycle_amp_mult = 1.0;
            }
        }

        let oq = if sp.open_quotient.is_finite() {
            sp.open_quotient.clamp(0.15, 0.95)
        } else {
            0.55
        };
        let oe = if sp.odd_even_balance.is_finite() {
            sp.odd_even_balance.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let ht = if sp.harmonic_tilt.is_finite() {
            sp.harmonic_tilt.clamp(-1.0, 1.0)
        } else {
            0.0
        };

        // Sawtooth branch (all harmonics equal in derivative) + shifted saw difference
        // (analytic bandlimited bipolar pulse: |H_k| = 2|sin(pi*k*oq)| -> pure odd at oq=0.5).
        let saw = 2.0 * self.phase - 1.0 - polyblep(self.phase, dt);
        let mut p2 = self.phase - oq;
        if p2 < 0.0 {
            p2 += 1.0;
        }
        let saw_shifted = 2.0 * p2 - 1.0 - polyblep(p2, dt);
        let pulse_wave = (saw - saw_shifted) * 0.707_106_77;

        if !self.initialized {
            self.prev_saw = saw;
            self.prev_pulse = pulse_wave;
            self.initialized = true;
        }

        let scale = 0.5 * (sample_rate / f0_eff).sqrt();
        let saw_imp = (saw - self.prev_saw) * scale;
        let pulse_imp = (pulse_wave - self.prev_pulse) * scale;
        self.prev_saw = saw;
        self.prev_pulse = pulse_wave;

        let raw_imp = (1.0 - oe) * saw_imp + oe * pulse_imp;
        let impulse = raw_imp + 0.14 * (raw_imp - self.prev_impulse);
        self.prev_impulse = flush_subnormal(raw_imp);

        // Combine glottal open quotient (pressed < 0.5 -> brighter, open > 0.5 -> softer)
        // with explicit speaker harmonic_tilt and runtime metallic_mix.
        let oq_tilt = ((0.55 - oq) * 0.85).clamp(-0.35, 0.35);
        let eff_tilt = (ht + oq_tilt).clamp(-1.0, 1.0);
        let tilted = if eff_tilt > 0.0 {
            let k = 0.85 * eff_tilt;
            let boost = impulse + k * (impulse - self.prev_tilt_in);
            self.prev_tilt_in = flush_subnormal(impulse);
            boost / (1.0 + 0.45 * k * k).sqrt()
        } else {
            self.prev_tilt_in = flush_subnormal(impulse);
            impulse
        };

        // Glottal warmth LP only applies when speaker tilt is negative or metallic_mix is low;
        // clean/synthetic voices (mix >= 0.88) stay 100% open and articulate without muffling.
        let mix = metallic_mix.clamp(0.0, 1.0);
        let warm_from_tilt = (-eff_tilt).max(0.0) * 0.52;
        let warm_from_mix = (0.48 * (0.88 - mix) / 0.88).clamp(0.0, 0.48);
        let alpha = warm_from_tilt
            .max(if eff_tilt > 0.12 { 0.0 } else { warm_from_mix })
            .clamp(0.0, 0.65);
        self.soft_lp = flush_subnormal(alpha * self.soft_lp + (1.0 - alpha) * tilted);
        let lp_norm = self.soft_lp * ((1.0 + 0.30 * alpha) / (1.0 - 0.30 * alpha)).sqrt();

        // All-pass harmonic phase dispersion: exact unity magnitude across 0..Nyquist,
        // spreading harmonic phases across the glottal period for punchy, un-muted vocal body.
        let d0 = self.disperser[0].process(lp_norm);
        let d1 = self.disperser[1].process(d0);
        let dispersed = self.disperser[2].process(d1);

        // Optional sine-pure upper harmonic smoothing: strips harsh >6 kHz sawtooth fizz
        // while keeping 0..4.5 kHz vowel formants flat and crystal-clear.
        let shaped = if sp.harmonic_rolloff_hz.is_finite()
            && sp.harmonic_rolloff_hz >= 2_500.0
            && sp.harmonic_rolloff_hz < sample_rate * 0.46
        {
            if (sp.harmonic_rolloff_hz - self.rolloff_fc_hz).abs() > 1.0 {
                self.rolloff_lp
                    .update_butterworth_lp(sp.harmonic_rolloff_hz, sample_rate);
                self.rolloff_fc_hz = sp.harmonic_rolloff_hz;
            }
            self.rolloff_lp.process(dispersed)
        } else {
            dispersed
        };

        shaped * self.cycle_amp_mult
    }
}

impl Default for VoicedSource {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn polyblep(t: f32, dt: f32) -> f32 {
    if t < dt {
        let u = t / dt;
        u + u - u * u - 1.0
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt;
        u * u + u + u + 1.0
    } else {
        0.0
    }
}

/// First-order de-emphasis filter `1 / (1 - coeff * z^-1)` paired with analysis pre-emphasis.
#[derive(Debug, Clone)]
pub struct DeemphFilter {
    coeff: f32,
    norm: f32,
    state: f32,
}

impl DeemphFilter {
    pub fn new(coeff: f32) -> Self {
        let c = if coeff.is_finite() {
            coeff.clamp(0.0, 0.95)
        } else {
            0.0
        };
        Self {
            coeff: c,
            norm: (1.0 - c * c).sqrt(),
            state: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = flush_subnormal(x * self.norm + self.coeff * self.state);
        self.state = y;
        y
    }
}

/// `20 Hz` 1-pole DC blocker.
#[derive(Debug, Clone)]
pub struct DcBlocker {
    r: f32,
    x_prev: f32,
    y_prev: f32,
}

impl DcBlocker {
    pub fn new(sample_rate: u32) -> Self {
        let fs = (sample_rate.max(8_000)) as f32;
        let r = (-2.0 * PI * 20.0 / fs).exp();
        Self {
            r,
            x_prev: 0.0,
            y_prev: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = flush_subnormal(x - self.x_prev + self.r * self.y_prev);
        self.x_prev = x;
        self.y_prev = y;
        y
    }
}

/// Direct Form II Transposed 2nd-order IIR biquad (zero heap allocations).
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn butterworth_lp(fc_hz: f32, fs: f32) -> Self {
        let mut bq = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        bq.update_butterworth_lp(fc_hz, fs);
        bq
    }

    fn update_butterworth_lp(&mut self, fc_hz: f32, fs: f32) {
        let k = (PI * fc_hz.clamp(20.0, fs * 0.45) / fs).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        self.b0 = k2 * norm;
        self.b1 = 2.0 * k2 * norm;
        self.b2 = k2 * norm;
        self.a1 = 2.0 * (k2 - 1.0) * norm;
        self.a2 = (1.0 - SQRT_2 * k + k2) * norm;
    }

    fn butterworth_hp(fc_hz: f32, fs: f32) -> Self {
        let k = (PI * fc_hz.clamp(20.0, fs * 0.45) / fs).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        Self {
            b0: norm,
            b1: -2.0 * norm,
            b2: norm,
            a1: 2.0 * (k2 - 1.0) * norm,
            a2: (1.0 - SQRT_2 * k + k2) * norm,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Exact 2nd-order all-pass matching `LP4(z) + HP4(z)` of an LR4 split at `fc_hz`.
    fn lr4_allpass(fc_hz: f32, fs: f32) -> Self {
        let k = (PI * fc_hz.clamp(20.0, fs * 0.45) / fs).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + SQRT_2 * k + k2);
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - SQRT_2 * k + k2) * norm;
        Self {
            b0: a2,
            b1: a1,
            b2: 1.0,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Unity-gain 2nd-order all-pass biquad with configurable `Q` for harmonic phase dispersion.
    fn allpass_q(fc_hz: f32, q: f32, fs: f32) -> Self {
        let fc = fc_hz.clamp(40.0, fs * 0.45);
        let q_safe = q.clamp(0.3, 12.0);
        let w0 = 2.0 * PI * fc / fs;
        let alpha = w0.sin() / (2.0 * q_safe);
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        let b0 = (1.0 - alpha) / a0;
        let b1 = (-2.0 * cos_w0) / a0;
        let b2 = 1.0;
        Self {
            b0,
            b1,
            b2,
            a1: b1,
            a2: b0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Constant-0 dB-peak band-pass biquad for parallel chassis resonance.
    fn bandpass(fc_hz: f32, bw_hz: f32, fs: f32) -> Self {
        let fc = fc_hz.clamp(80.0, fs * 0.45);
        let bw = bw_hz.clamp(25.0, fs * 0.40);
        let w0 = 2.0 * PI * fc / fs;
        let q = (fc / bw).clamp(0.5, 25.0);
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * w0.cos()) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Peaking EQ biquad (`gain_db == 0` -> exact unity bypass) for voiced F2/F3 speech presence.
    fn peaking_eq(fc_hz: f32, q: f32, gain_db: f32, fs: f32) -> Self {
        let mut bq = Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        };
        bq.update_peaking_eq(fc_hz, q, gain_db, fs);
        bq
    }

    fn update_peaking_eq(&mut self, fc_hz: f32, q: f32, gain_db: f32, fs: f32) {
        let g = gain_db.clamp(-6.0, 9.0);
        if g.abs() < 0.02 {
            self.b0 = 1.0;
            self.b1 = 0.0;
            self.b2 = 0.0;
            self.a1 = 0.0;
            self.a2 = 0.0;
            return;
        }
        let fc = fc_hz.clamp(120.0, fs * 0.44);
        let q_safe = q.clamp(0.35, 8.0);
        let a = 10.0_f32.powf(g / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q_safe);
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cos_w0) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cos_w0) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_subnormal(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_subnormal(self.b2 * x - self.a2 * y);
        y
    }
}

/// 4th-order Linkwitz-Riley (LR4) two-way crossover (`LP4 + HP4 = AP2`).
#[derive(Debug, Clone, Copy)]
struct Lr4Split {
    lp1: Biquad,
    lp2: Biquad,
    hp1: Biquad,
    hp2: Biquad,
}

impl Lr4Split {
    fn new(fc_hz: f32, fs: f32) -> Self {
        let lp = Biquad::butterworth_lp(fc_hz, fs);
        let hp = Biquad::butterworth_hp(fc_hz, fs);
        Self {
            lp1: lp,
            lp2: lp,
            hp1: hp,
            hp2: hp,
        }
    }

    #[inline]
    fn split(&mut self, x: f32) -> (f32, f32) {
        let lo = self.lp2.process(self.lp1.process(x));
        let hi = self.hp2.process(self.hp1.process(x));
        (lo, hi)
    }
}

/// Phase-aligned 5-band perceptual Bark/ERB LR4 crossover bank (`REQ-02`).
///
/// Band edges are anchored in Hz at `[1000, 2500, 4500, 7500] Hz` regardless of sample rate:
/// Band 0..3 stay fixed and Band 4 extends to Nyquist (`12 kHz` @ `24 kHz`, `24 kHz` @ `48 kHz`).
/// Summing all 5 output bands yields an exact all-pass (`|H(e^{jw})| == 1.0`) with zero notches.
#[derive(Debug, Clone)]
pub struct FiveBandBank {
    split_2500: Lr4Split,
    split_1000: Lr4Split,
    split_4500: Lr4Split,
    split_7500: Lr4Split,
    ap_4500_low: Biquad,
    ap_7500_low: Biquad,
    ap_1000_high: Biquad,
    ap_7500_b2: Biquad,
}

impl FiveBandBank {
    pub fn new(sample_rate: u32) -> Self {
        let fs = (sample_rate.max(16_000)) as f32;
        Self {
            split_2500: Lr4Split::new(2_500.0, fs),
            split_1000: Lr4Split::new(1_000.0, fs),
            split_4500: Lr4Split::new(4_500.0, fs),
            split_7500: Lr4Split::new(7_500.0, fs),
            ap_4500_low: Biquad::lr4_allpass(4_500.0, fs),
            ap_7500_low: Biquad::lr4_allpass(7_500.0, fs),
            ap_1000_high: Biquad::lr4_allpass(1_000.0, fs),
            ap_7500_b2: Biquad::lr4_allpass(7_500.0, fs),
        }
    }

    #[inline]
    pub fn split(&mut self, x: f32) -> [f32; APERIODICITY_BANDS] {
        let (low_half, high_half) = self.split_2500.split(x);

        let low_aligned = self.ap_7500_low.process(self.ap_4500_low.process(low_half));
        let (b0, b1) = self.split_1000.split(low_aligned);

        let high_aligned = self.ap_1000_high.process(high_half);
        let (b2_raw, top) = self.split_4500.split(high_aligned);
        let b2 = self.ap_7500_b2.process(b2_raw);
        let (b3, b4) = self.split_7500.split(top);

        [b0, b1, b2, b3, b4]
    }
}

/// Prepare sample-rate-scaled CELP adaptive postfilter coefficients (`A(z/gamma_n)`,
/// PARCOR `k` for `1 / A(z/gamma_d)`, tilt `mu`, and `1 / g_den` to undo the normalized
/// lattice's `g_den` factor so `H_pf(z) = A(z/gamma_n) / A(z/gamma_d)` stays near unity gain).
pub fn prepare_postfilter(
    a_lpc: &[f32],
    k1: f32,
    clarity: f32,
    sample_rate: u32,
    a_num_out: &mut [f32],
    k_den_out: &mut [f32],
) -> (f32, f32) {
    let m = a_lpc
        .len()
        .min(a_num_out.len())
        .min(k_den_out.len())
        .min(MAX_LSP_ORDER);
    let c = if clarity.is_finite() {
        clarity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if m == 0 || c <= 1e-4 {
        a_num_out[..m].fill(0.0);
        k_den_out[..m].fill(0.0);
        return (0.0, 1.0);
    }

    // Perceptually invariant bandwidth expansion across 24 kHz and 48 kHz:
    // denominator expands poles by ~180 Hz, numerator expands up to ~750 Hz as clarity -> 1.
    let fs = (sample_rate.max(8_000)) as f32;
    let gamma_d = (-PI * 180.0 / fs).exp();
    let gamma_n_max = (-PI * 750.0 / fs).exp();
    let gamma_n = gamma_d + c * (gamma_n_max - gamma_d);

    let mut gn_pow = gamma_n;
    let mut gd_pow = gamma_d;
    let mut a_den = [0.0_f32; MAX_LSP_ORDER];

    for i in 0..m {
        a_num_out[i] = a_lpc[i] * gn_pow;
        a_den[i] = a_lpc[i] * gd_pow;
        gn_pow *= gamma_n;
        gd_pow *= gamma_d;
    }
    let g_den = lpc_to_parcor(&a_den[..m], &mut k_den_out[..m]);
    let inv_g_den = (1.0 / g_den.max(1e-4)).min(1_000.0);

    // In our convention A_1(z) = 1 + k_1 z^-1: low-heavy vowels have k_1 < 0 -> mu > 0
    // (restores crisp F2/F3 vocal intelligibility presence), while high-heavy fricatives
    // have k_1 > 0 -> mu <= 0 (keeps sibilants crisp and never shrill).
    let k1_safe = if k1.is_finite() { k1 } else { 0.0 };
    let mu = (0.68 * c * (-k1_safe)).clamp(-0.22, 0.65);
    (mu, inv_g_den)
}

/// Adaptive CELP-style spectral postfilter with adaptive tilt, voiced `2.6 kHz` F2/F3
/// speech-intelligibility presence EQ, and smoothed RMS AGC.
#[derive(Debug, Clone)]
pub struct PostFilter {
    order: usize,
    sample_rate: f32,
    fir_state: [f32; MAX_LSP_ORDER],
    pole_lattice: LatticeFilter,
    tilt_prev: f32,
    presence_eq: Biquad,
    presence_db: f32,
    p_in: f32,
    p_out: f32,
    agc_gain: f32,
}

impl PostFilter {
    pub fn new(order: usize) -> Self {
        Self::with_sample_rate(order, 24_000)
    }

    pub fn with_sample_rate(order: usize, sample_rate: u32) -> Self {
        let ord = order.min(MAX_LSP_ORDER);
        let fs = (sample_rate.max(8_000)) as f32;
        Self {
            order: ord,
            sample_rate: fs,
            fir_state: [0.0; MAX_LSP_ORDER],
            pole_lattice: LatticeFilter::new(ord),
            tilt_prev: 0.0,
            presence_eq: Biquad::peaking_eq(2_600.0, 0.85, 0.0, fs),
            presence_db: 0.0,
            p_in: 0.0,
            p_out: 0.0,
            agc_gain: 1.0,
        }
    }

    #[inline]
    pub fn process(
        &mut self,
        x: f32,
        a_num: &[f32],
        k_den: &[f32],
        mu: f32,
        inv_g_den: f32,
        clarity: f32,
    ) -> f32 {
        if clarity <= 1e-4 {
            // Keep FIR state tracking input cleanly if clarity is toggled off.
            for i in (1..self.order).rev() {
                self.fir_state[i] = self.fir_state[i - 1];
            }
            if self.order > 0 {
                self.fir_state[0] = flush_subnormal(x);
            }
            self.tilt_prev = flush_subnormal(x);
            return x;
        }

        // 1. Numerator FIR: y_fir = x + sum a_num[i] * x[n - 1 - i]
        let mut y_fir = x;
        for i in 0..self.order {
            y_fir += a_num[i] * self.fir_state[i];
        }
        for i in (1..self.order).rev() {
            self.fir_state[i] = self.fir_state[i - 1];
        }
        if self.order > 0 {
            self.fir_state[0] = flush_subnormal(x);
        }

        // 2. Denominator all-pole lattice scaled by 1 / g_den -> exact 1 / A(z / gamma_d).
        let y_pole = self.pole_lattice.process_sample(y_fir, k_den) * inv_g_den;

        // 3. Adaptive first-order tilt compensation: 1 - mu z^-1
        let y_tilt = y_pole - mu * self.tilt_prev;
        self.tilt_prev = flush_subnormal(y_pole);

        // 3b. Voiced speech-intelligibility presence EQ (2.6 kHz, Q=0.85): engages ONLY when
        //     mu > 0 (low-heavy vowels, k1 < 0) so F2/F3 articulate crisply without boosting
        //     unvoiced sibilants or >7.5 kHz sawtooth fizz.
        let target_pres_db = (mu.max(0.0) * 9.5).clamp(0.0, 5.5);
        if (target_pres_db - self.presence_db).abs() > 0.12 {
            self.presence_db += 0.25 * (target_pres_db - self.presence_db);
            self.presence_eq
                .update_peaking_eq(2_600.0, 0.85, self.presence_db, self.sample_rate);
        }
        let y_pres = self.presence_eq.process(y_tilt);

        // 4. Smoothed per-sample RMS AGC matching pre-postfilter signal level (slower time
        //    constant preserves consonant-to-vowel punch and vowel onset attack bite).
        self.p_in = flush_subnormal(0.994 * self.p_in + 0.006 * x * x);
        self.p_out = flush_subnormal(0.994 * self.p_out + 0.006 * y_pres * y_pres);
        let target_gain = ((self.p_in + 1e-7) / (self.p_out + 1e-7))
            .sqrt()
            .clamp(0.25, 4.0);
        self.agc_gain = 0.988 * self.agc_gain + 0.012 * target_gain;

        y_pres * self.agc_gain
    }
}

/// Log-frequency 12-TET pitch quantizer with `±0.08` semitone hysteresis deadband
/// and `~10 ms` slew limiter (`REQ-03`).
#[derive(Debug, Clone)]
pub struct PitchQuantizer {
    initialized: bool,
    locked_semi: f32,
    slew_semi: f32,
}

impl PitchQuantizer {
    pub fn new() -> Self {
        Self {
            initialized: false,
            locked_semi: 0.0,
            slew_semi: 0.0,
        }
    }

    /// Quantize continuous `f0_cont` (Hz) at sub-block rate (`2.5 ms`) toward 12-TET semitones.
    pub fn process(&mut self, f0_cont: f32, pitch_quantize: f32) -> f32 {
        let f0 = if f0_cont.is_finite() {
            f0_cont.clamp(40.0, 2_000.0)
        } else {
            240.0
        };
        let q = if pitch_quantize.is_finite() {
            pitch_quantize.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let semi_cont = 12.0 * (f0 / 440.0).log2();
        if !self.initialized {
            self.locked_semi = semi_cont.round();
            let target = (1.0 - q) * semi_cont + q * self.locked_semi;
            self.slew_semi = target;
            self.initialized = true;
            return 440.0 * 2.0_f32.powf(self.slew_semi / 12.0);
        }

        // Hysteresis deadband (+/- 0.08 semitone beyond the +/- 0.50 midpoint).
        if (semi_cont - self.locked_semi).abs() > 0.58 {
            self.locked_semi = semi_cont.round();
        }

        let target_semi = (1.0 - q) * semi_cont + q * self.locked_semi;
        // ~10 ms exponential slew at 2.5 ms sub-block update rate: 1 - exp(-2.5 / 10) ~= 0.221.
        self.slew_semi += 0.221 * (target_semi - self.slew_semi);
        440.0 * 2.0_f32.powf(self.slew_semi / 12.0)
    }
}

impl Default for PitchQuantizer {
    fn default() -> Self {
        Self::new()
    }
}

/// Consonant-safe, voicing-gated metallic coloration stage (`REQ-02`, `REQ-03`).
///
/// Feeds a high-passed (`> 900 Hz`) copy of the voiced signal into a damped
/// metallic comb resonator and two high-Q chassis resonators in parallel with
/// the dry path—preserving full `F0`/`F1` warmth and pitch-RMS balance while
/// adding unmistakable upper-harmonic metallic sheen. Bypasses completely when
/// `voiced_gate == 0.0` (unvoiced fricatives/plosives) or `metallic_resonance == 0.0`.
#[derive(Debug, Clone)]
pub struct MetallicStage {
    sample_rate: f32,
    hp_in: Biquad,
    comb_buf: [f32; 2048],
    write_idx: usize,
    comb_lp: f32,
    chassis: [Biquad; 2],
}

impl MetallicStage {
    pub fn new(sample_rate: u32, chassis_freqs_hz: [f32; 2], chassis_bw_hz: [f32; 2]) -> Self {
        let fs = (sample_rate.max(8_000)) as f32;
        Self {
            sample_rate: fs,
            hp_in: Biquad::butterworth_hp(950.0, fs),
            comb_buf: [0.0; 2048],
            write_idx: 0,
            comb_lp: 0.0,
            chassis: [
                Biquad::bandpass(chassis_freqs_hz[0], chassis_bw_hz[0], fs),
                Biquad::bandpass(chassis_freqs_hz[1], chassis_bw_hz[1], fs),
            ],
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn process(
        &mut self,
        x: f32,
        f0_hz: f32,
        comb_gain: f32,
        comb_detune: f32,
        chassis_mix: f32,
        metallic_resonance: f32,
        voiced_gate: f32,
    ) -> f32 {
        self.process_tuned(
            x,
            f0_hz,
            comb_gain,
            comb_detune,
            2.0,
            0.25,
            chassis_mix,
            metallic_resonance,
            voiced_gate,
        )
    }

    /// Tuned metallic coloration supporting speaker-specific comb harmonic mode (`1.0` full
    /// harmonic series, `2.0` octave-bright even harmonics) and feedback damping (`0.0..=0.85`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn process_tuned(
        &mut self,
        x: f32,
        f0_hz: f32,
        comb_gain: f32,
        comb_detune: f32,
        comb_harmonic: f32,
        comb_damp: f32,
        chassis_mix: f32,
        metallic_resonance: f32,
        voiced_gate: f32,
    ) -> f32 {
        let eff = (metallic_resonance.clamp(0.0, 1.0) * voiced_gate.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let g = (comb_gain.clamp(0.0, 0.95) * eff).clamp(0.0, 0.82);

        let hi = self.hp_in.process(x);

        let detune = if comb_detune.is_finite() {
            comb_detune.clamp(0.25, 4.0)
        } else {
            1.0
        };
        let harm = if comb_harmonic.is_finite() {
            comb_harmonic.clamp(1.0, 4.0)
        } else {
            2.0
        };
        let damp = if comb_damp.is_finite() {
            comb_damp.clamp(0.0, 0.85)
        } else {
            0.25
        };

        let delay = (self.sample_rate / (harm * f0_hz.max(40.0) * detune)).clamp(2.0, 2044.0);
        let d0 = delay.floor() as usize;
        let frac = delay - (d0 as f32);

        let idx0 = (self.write_idx + 2048 - d0) & 2047;
        let idx1 = (self.write_idx + 2048 - d0 - 1) & 2047;
        let delayed = self.comb_buf[idx0] * (1.0 - frac) + self.comb_buf[idx1] * frac;

        self.comb_lp = flush_subnormal(damp * self.comb_lp + (1.0 - damp) * delayed);

        // Passive comb state update (peak <= 1.0), mixed in parallel for crisp metallic presence.
        let y_comb = (1.0 - g) * hi + g * self.comb_lp;
        self.comb_buf[self.write_idx] = flush_subnormal(y_comb);
        self.write_idx = (self.write_idx + 1) & 2047;

        let c0 = self.chassis[0].process(hi);
        let c1 = self.chassis[1].process(hi);

        let comb_wet = 0.95 * g;
        let chassis_wet = (chassis_mix.clamp(0.0, 1.0) * eff * 1.55).clamp(0.0, 0.95);
        let metallic_layer = comb_wet * y_comb + chassis_wet * (c0 + c1);

        // Exact dry bypass when eff == 0.0 (unvoiced /s/ or metallic_resonance == 0).
        (1.0 - 0.12 * eff) * x + metallic_layer
    }
}

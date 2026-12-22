//! DSP primitives for LSP/LPC source-filter synthesis (`REQ-02`, `NFR-05`).
//!
//! Full synthesis kernels (5-band excitation, LSP->LPC conversion, postfilter,
//! and consonant-safe metallic stage) are added iteratively under TDD.

use std::f32::consts::PI;

/// Minimum allowed separation between adjacent LSP angles (radians) for pole stability.
pub const MIN_LSP_GAP_RAD: f32 = 0.004;

/// Flush tiny subnormal values to zero to prevent ARM/x86 denormal slowdowns.
#[inline]
pub fn flush_subnormal(value: f32) -> f32 {
    if value.abs() < 1e-20 {
        0.0
    } else {
        value
    }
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

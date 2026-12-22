//! DSP invariant tests for Milestone 1.1 (`REQ-02`, `REQ-03`, `NFR-05`, `NFR-06`).

use std::f32::consts::PI;
use std::sync::Arc;

use ms_engine::dsp::{
    enforce_lsp_stability, lpc_to_lsp, lpc_to_parcor, lsp_to_lpc, lsp_to_parcor, warp_lsp,
    FiveBandBank, LatticeFilter, MetallicStage, PitchQuantizer, Xorshift32,
};
use ms_engine::{
    EngineError, PhoneEvent, PhoneId, ProsodyOverrides, ProsodyParams, UtteranceStream, VoiceModel,
    PHONE_SYMBOLS,
};

const STARTER_MODEL_JSON: &str = include_str!("../../../voices/mech_starter.msv.json");

fn make_stable_test_lpc(order: usize) -> Vec<f32> {
    // Build a guaranteed-stable all-pole filter from conjugate pole pairs.
    let mut poly = vec![1.0_f64];
    let pairs = order / 2;
    for k in 0..pairs {
        let freq = PI as f64 * (k as f64 + 0.6) / (pairs as f64 + 0.5);
        let radius = 0.72 + 0.18 * ((k % 3) as f64 / 2.0);
        let c1 = -2.0 * radius * freq.cos();
        let c2 = radius * radius;
        let mut next = vec![0.0_f64; poly.len() + 2];
        for (i, &v) in poly.iter().enumerate() {
            next[i] += v;
            next[i + 1] += v * c1;
            next[i + 2] += v * c2;
        }
        poly = next;
    }
    poly[1..].iter().map(|&v| v as f32).collect()
}

#[test]
fn lpc_to_lsp_to_lpc_round_trips_within_tolerance() {
    for order in [12usize, 24, 32] {
        let a_orig = make_stable_test_lpc(order);
        let mut lsp = vec![0.0_f32; order];
        assert!(lpc_to_lsp(&a_orig, &mut lsp), "lpc_to_lsp failed for order {order}");

        for pair in lsp.windows(2) {
            assert!(pair[0] > 0.0 && pair[1] < PI && pair[1] > pair[0]);
        }

        let mut a_back = vec![0.0_f32; order];
        lsp_to_lpc(&lsp, &mut a_back);

        for (i, (&orig, &back)) in a_orig.iter().zip(a_back.iter()).enumerate() {
            let err = (orig - back).abs();
            assert!(
                err < 1e-4,
                "order {order} coeff {i}: orig={orig}, back={back}, err={err}"
            );
        }
    }
}

#[test]
fn parcor_stepdown_normalizes_lattice_white_noise_energy() {
    let a = make_stable_test_lpc(24);
    let mut k = [0.0_f32; 24];
    let g_norm = lpc_to_parcor(&a, &mut k);

    assert!(g_norm.is_finite() && g_norm > 0.0 && g_norm <= 1.0);
    for &ki in &k {
        assert!(ki.is_finite() && ki.abs() < 1.0);
    }

    // Impulse response squared sum of normalized lattice g_norm / A(z) must equal 1.0.
    let mut filter = LatticeFilter::new(24);
    let mut energy = 0.0_f64;
    for n in 0..4096 {
        let x = if n == 0 { 1.0 } else { 0.0 };
        let y = filter.process_sample(x, &k);
        energy += (y as f64) * (y as f64);
    }
    assert!(
        (energy - 1.0).abs() < 1e-2,
        "expected unit white-noise gain, got impulse energy {energy}"
    );
}

#[test]
fn bilinear_warp_shifts_direction_and_inverts() {
    let base: Vec<f32> = (1..=24).map(|i| PI * (i as f32) / 25.0).collect();
    let mut up = [0.0_f32; 24];
    let mut back = [0.0_f32; 24];

    warp_lsp(&base, 0.20, &mut up);
    assert!(up[10] > base[10], "positive warp should shift frequencies up");

    warp_lsp(&up, -0.20, &mut back);
    for (i, (&b, &r)) in base.iter().zip(back.iter()).enumerate() {
        assert!((b - r).abs() < 1e-4, "warp inverse mismatch at {i}: {b} vs {r}");
    }
}

#[test]
fn stability_fuzz_10000_random_lsp_vectors() {
    let mut rng = Xorshift32::new(0x5EED_1234);
    let mut filter = LatticeFilter::new(24);
    let mut lsp = [0.0_f32; 24];
    let mut k = [0.0_f32; 24];

    for iter in 0..10_000 {
        for (i, w) in lsp.iter_mut().enumerate() {
            // Mix wide random angles and near-colliding clusters.
            if iter % 5 == 0 {
                *w = 1.2 + 0.0005 * (i as f32) + 0.001 * rng.next_unit_noise();
            } else {
                *w = (rng.next_f32_01() * 1.2 - 0.1) * PI;
            }
        }
        enforce_lsp_stability(&mut lsp);
        let _g = lsp_to_parcor(&lsp, &mut k);

        for _ in 0..4 {
            let y = filter.process_sample(rng.next_unit_noise() * 0.25, &k);
            assert!(y.is_finite(), "NaN/Inf on fuzz iteration {iter}");
            assert!(y.abs() < 25.0, "runaway amplitude {y} on fuzz iteration {iter}");
        }
    }

    // Verify clean decay to silence (< -60 dBFS) within 100 ms (2400 samples @ 24 kHz).
    let mut peak_tail = 0.0_f32;
    for n in 0..2400 {
        let y = filter.process_sample(0.0, &k);
        assert!(y.is_finite());
        if n >= 2160 {
            peak_tail = peak_tail.max(y.abs());
        }
    }
    assert!(
        peak_tail < 1e-3,
        "expected decay < -60 dBFS (1e-3), got {peak_tail}"
    );
}

#[test]
fn chunk_continuity_20ms_frames_match_contiguous_render() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::from_speaker(&model.speaker);
    let events = vec![
        PhoneEvent::steady(PhoneId::from_symbol("a").expect("a"), 200.0, 245.0, 1.0),
        PhoneEvent::steady(PhoneId::from_symbol("i").expect("i"), 200.0, 260.0, 1.0),
    ];

    let mut chunked_stream =
        UtteranceStream::new(Arc::clone(&model), events.clone(), params.clone()).expect("chunked");
    let mut chunked = Vec::new();
    let mut frame = [0.0_f32; 480];
    while !chunked_stream.is_finished() {
        let n = chunked_stream.render_frame(&mut frame);
        chunked.extend_from_slice(&frame[..n]);
    }

    let mut single_stream = UtteranceStream::new(model, events, params).expect("single");
    let mut single = vec![0.0_f32; chunked.len()];
    let mut offset = 0;
    while offset < single.len() {
        let n = single_stream.render_frame(&mut single[offset..]);
        assert!(n > 0);
        offset += n;
    }

    assert_eq!(chunked.len(), 9_600); // 400 ms @ 24 kHz
    for (i, (&c, &s)) in chunked.iter().zip(single.iter()).enumerate() {
        assert!(
            (c - s).abs() <= 1e-7,
            "chunk mismatch at sample {i}: {c} vs {s}"
        );
    }
}

#[test]
fn acoustic_target_vowel_has_audible_energy_and_accurate_f0() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let mut params = ProsodyParams::from_speaker(&model.speaker);
    params.jitter = 0.0;
    params.shimmer = 0.0;
    params.pitch_quantize = 0.0;
    params.breathiness = 0.0;

    let target_f0 = 240.0_f32;
    let events = vec![
        PhoneEvent::steady(PhoneId::from_symbol("a").expect("a"), 300.0, target_f0, 1.0),
        PhoneEvent::steady(PhoneId::SIL, 120.0, target_f0, 1.0),
    ];

    let mut stream = UtteranceStream::new(model, events, params).expect("stream");
    let mut pcm = Vec::new();
    let mut frame = [0.0_f32; 480];
    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        pcm.extend_from_slice(&frame[..n]);
    }

    assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

    // Steady region of vowel (100 ms..260 ms -> samples 2400..6240 @ 24 kHz).
    let steady = &pcm[2400..6240];
    let rms = (steady.iter().map(|&s| s * s).sum::<f32>() / steady.len() as f32).sqrt();
    assert!(rms > 0.02 && rms < 0.8, "unexpected vowel RMS: {rms}");

    // Estimate F0 via normalized autocorrelation across [100 Hz..450 Hz] (lags 53..240).
    let fs = 24_000.0_f32;
    let mut best_lag = 0usize;
    let mut best_corr = f32::NEG_INFINITY;
    for lag in 53..=240 {
        let mut sum = 0.0_f32;
        for i in 0..(steady.len() - lag) {
            sum += steady[i] * steady[i + lag];
        }
        if sum > best_corr {
            best_corr = sum;
            best_lag = lag;
        }
    }
    let est_f0 = fs / (best_lag as f32);
    assert!(
        (est_f0 - target_f0).abs() <= 2.5,
        "expected F0 near {target_f0} Hz, estimated {est_f0} Hz (lag={best_lag})"
    );

    // Silence tail (last 20 ms of 120 ms SIL) must decay below -60 dBFS.
    let tail = &pcm[pcm.len() - 480..];
    let tail_peak = tail.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    assert!(
        tail_peak < 1e-3,
        "expected SIL tail < -60 dBFS (1e-3), got {tail_peak}"
    );
}

fn band_power(samples: &[f32], fs: f32, f_lo: f32, f_hi: f32) -> f32 {
    // Simple Goertzel/DFT power sum across 40 Hz bins for deterministic spectral checks.
    let n = samples.len();
    let mut total = 0.0_f64;
    let mut f = f_lo;
    while f <= f_hi {
        let w = 2.0 * std::f64::consts::PI * (f as f64) / (fs as f64);
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &s) in samples.iter().enumerate() {
            let ang = w * (i as f64);
            re += (s as f64) * ang.cos();
            im -= (s as f64) * ang.sin();
        }
        total += (re * re + im * im) / ((n * n) as f64);
        f += 40.0;
    }
    total as f32
}

#[test]
fn vowel_spectral_envelopes_distinguish_a_and_i_and_keep_f0_rms_balanced() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));

    let render_vowel = |sym: &str, f0: f32| -> Vec<f32> {
        let mut params = ProsodyParams::from_speaker(&model.speaker);
        params.breathiness = 0.0;
        let events = vec![PhoneEvent::steady(
            PhoneId::from_symbol(sym).expect("vowel"),
            200.0,
            f0,
            1.0,
        )];
        let mut stream = UtteranceStream::new(Arc::clone(&model), events, params).expect("stream");
        let mut out = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            out.extend_from_slice(&frame[..n]);
        }
        out
    };

    let pcm_a = render_vowel("a", 240.0);
    let pcm_i = render_vowel("i", 240.0);
    let steady_a = &pcm_a[1920..4320];
    let steady_i = &pcm_i[1920..4320];

    // /a/ has strong F1/F2 in [700..1600 Hz]; /i/ has strong F2/F3 in [2200..3500 Hz].
    let a_mid = band_power(steady_a, 24_000.0, 700.0, 1600.0);
    let a_hi = band_power(steady_a, 24_000.0, 2200.0, 3500.0);
    let i_mid = band_power(steady_i, 24_000.0, 700.0, 1600.0);
    let i_hi = band_power(steady_i, 24_000.0, 2200.0, 3500.0);

    assert!(
        (i_hi / i_mid.max(1e-12)) > 4.0 * (a_hi / a_mid.max(1e-12)),
        "expected /i/ to have much higher F2-high/mid ratio than /a/: a=({a_mid},{a_hi}), i=({i_mid},{i_hi})"
    );

    // F0-RMS balance check across 160 Hz vs 480 Hz (3x pitch span) stays within +-3 dB.
    let low_f0 = render_vowel("a", 160.0);
    let high_f0 = render_vowel("a", 480.0);
    let rms = |xs: &[f32]| (xs.iter().map(|&s| s * s).sum::<f32>() / xs.len() as f32).sqrt();
    let ratio = rms(&high_f0[1920..4320]) / rms(&low_f0[1920..4320]).max(1e-6);
    assert!(
        (0.65..=1.55).contains(&ratio),
        "expected balanced RMS across 160..480 Hz, got ratio {ratio}"
    );
}

#[test]
fn five_band_crossover_sums_flat_across_spectrum() {
    for fs in [24_000_u32, 48_000_u32] {
        let mut bank = FiveBandBank::new(fs);
        let n = 2048usize;
        let mut sum_ir = vec![0.0_f32; n];
        for (i, slot) in sum_ir.iter_mut().enumerate() {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let bands = bank.split(x);
            *slot = bands.iter().sum();
        }

        // Verify all-pass flat magnitude across every crossover frequency and band center.
        let test_freqs = [
            100.0_f32, 500.0, 1000.0, 1750.0, 2500.0, 3500.0, 4500.0, 6000.0, 7500.0, 10000.0,
        ];
        for &f in &test_freqs {
            let w = 2.0 * std::f64::consts::PI * (f as f64) / (fs as f64);
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (i, &s) in sum_ir.iter().enumerate() {
                let ang = w * (i as f64);
                re += (s as f64) * ang.cos();
                im -= (s as f64) * ang.sin();
            }
            let mag = (re * re + im * im).sqrt();
            assert!(
                (mag - 1.0).abs() < 2e-3,
                "crossover sum magnitude mismatch at {f} Hz (fs={fs}): got {mag}"
            );
        }
    }
}

#[test]
fn all_56_phones_render_cleanly_from_starter_model() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::from_speaker(&model.speaker);

    for (idx, &sym) in PHONE_SYMBOLS.iter().enumerate() {
        let phone = PhoneId::from_raw(idx as u8).expect("valid id");
        let events = vec![
            PhoneEvent::steady(phone, 140.0, 240.0, 1.0),
            PhoneEvent::steady(PhoneId::SIL, 40.0, 240.0, 1.0),
        ];

        let mut stream = UtteranceStream::new(Arc::clone(&model), events, params.clone())
            .expect("stream init");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }

        assert!(
            pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0),
            "non-finite or out-of-range sample on phone '{sym}'"
        );

        let peak = pcm.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
        if sym == "SIL" || sym == "Q" {
            assert!(peak < 1e-4, "expected silent phone '{sym}', got peak {peak}");
        } else {
            assert!(
                peak > 0.005,
                "expected audible signal for phone '{sym}', got peak {peak}"
            );
        }
    }
}

#[test]
fn voiced_vs_unvoiced_fricatives_separate_low_and_high_bands() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let render = |sym: &str| -> Vec<f32> {
        let mut params = ProsodyParams::from_speaker(&model.speaker);
        params.breathiness = 0.0;
        let events = vec![PhoneEvent::steady(
            PhoneId::from_symbol(sym).expect("phone"),
            200.0,
            240.0,
            1.0,
        )];
        let mut stream = UtteranceStream::new(Arc::clone(&model), events, params).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }
        pcm
    };

    let s_pcm = render("s");
    let z_pcm = render("z");
    let s_mid = &s_pcm[1920..4320];
    let z_mid = &z_pcm[1920..4320];

    let s_low = band_power(s_mid, 24_000.0, 120.0, 900.0);
    let s_hi = band_power(s_mid, 24_000.0, 4200.0, 9000.0);
    let z_low = band_power(z_mid, 24_000.0, 120.0, 900.0);
    let z_hi = band_power(z_mid, 24_000.0, 4200.0, 9000.0);

    // /s/ should be overwhelmingly high-frequency sibilant; /z/ adds strong low-band voicing.
    assert!(
        s_hi > 5.0 * s_low,
        "expected /s/ high-band > 5x low-band: low={s_low}, hi={s_hi}"
    );
    assert!(
        z_low > 3.0 * s_low && z_hi > 0.0,
        "expected /z/ low-band voicing > 3x /s/: s_low={s_low}, z_low={z_low}, z_hi={z_hi}"
    );
}

#[test]
fn plosives_have_closure_dip_and_diphthongs_shift_formants() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::from_speaker(&model.speaker);

    // Plosive /k/ followed by /a/ should be quiet during closure and energetic during burst.
    let ka_events = vec![
        PhoneEvent::steady(PhoneId::from_symbol("k").expect("k"), 90.0, 240.0, 1.0),
        PhoneEvent::steady(PhoneId::from_symbol("a").expect("a"), 140.0, 240.0, 1.0),
    ];
    let mut stream = UtteranceStream::new(Arc::clone(&model), ka_events, params.clone()).expect("ka");
    let mut ka_pcm = Vec::new();
    let mut frame = [0.0_f32; 480];
    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        ka_pcm.extend_from_slice(&frame[..n]);
    }
    let rms = |xs: &[f32]| (xs.iter().map(|&s| s * s).sum::<f32>() / xs.len() as f32).sqrt();
    let closure_rms = rms(&ka_pcm[120..960]); // 5..40 ms (closure)
    let burst_rms = rms(&ka_pcm[1200..1920]); // 50..80 ms (burst + VOT)
    assert!(
        burst_rms > 3.0 * closure_rms.max(1e-5),
        "expected plosive burst louder than closure: closure={closure_rms}, burst={burst_rms}"
    );

    // Diphthong /aI/ starts near /a/ (strong 700..1600 Hz) and glides to /i/ (strong 2200..3500 Hz).
    let ai_events = vec![PhoneEvent::steady(
        PhoneId::from_symbol("aI").expect("aI"),
        260.0,
        240.0,
        1.0,
    )];
    let mut ai_stream = UtteranceStream::new(model, ai_events, params).expect("aI");
    let mut ai_pcm = Vec::new();
    while !ai_stream.is_finished() {
        let n = ai_stream.render_frame(&mut frame);
        ai_pcm.extend_from_slice(&frame[..n]);
    }
    let start_slice = &ai_pcm[480..1680]; // 20..70 ms
    let end_slice = &ai_pcm[4560..5760]; // 190..240 ms
    let start_ratio = band_power(start_slice, 24_000.0, 2200.0, 3500.0)
        / band_power(start_slice, 24_000.0, 700.0, 1600.0).max(1e-12);
    let end_ratio = band_power(end_slice, 24_000.0, 2200.0, 3500.0)
        / band_power(end_slice, 24_000.0, 700.0, 1600.0).max(1e-12);
    assert!(
        end_ratio > 2.5 * start_ratio,
        "expected /aI/ high/mid ratio to rise across glide: start={start_ratio}, end={end_ratio}"
    );
}

#[test]
fn parameter_sweeps_clarity_breathiness_warp_speed_volume() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let render_with = |mutator: fn(&mut ProsodyParams)| -> Vec<f32> {
        let mut params = ProsodyParams::from_speaker(&model.speaker);
        params.breathiness = 0.0;
        params.clarity = 0.0;
        params.pitch_quantize = 0.0;
        params.jitter = 0.0;
        params.shimmer = 0.0;
        params.metallic_resonance = 0.0;
        mutator(&mut params);
        let events = vec![PhoneEvent::steady(
            PhoneId::from_symbol("a").expect("a"),
            200.0,
            240.0,
            1.0,
        )];
        let mut stream = UtteranceStream::new(Arc::clone(&model), events, params).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }
        assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        pcm
    };

    let rms = |xs: &[f32]| (xs.iter().map(|&s| s * s).sum::<f32>() / xs.len() as f32).sqrt();

    let base = render_with(|_| {});
    let clear = render_with(|p| p.clarity = 1.0);
    let breathy = render_with(|p| p.breathiness = 0.85);
    let warped = render_with(|p| p.tract_warp = 0.25);
    let fast = render_with(|p| p.speed = 2.0);
    let quiet = render_with(|p| p.volume = 0.4);

    // Speed scales output duration cleanly.
    assert_eq!(fast.len(), base.len() / 2);

    // Volume reduces RMS cleanly.
    let base_rms = rms(&base[1920..4320]);
    let quiet_rms = rms(&quiet[1920..4320]);
    assert!(quiet_rms < 0.6 * base_rms);

    // Postfilter AGC keeps RMS balanced (within +-3 dB) while measurably changing waveform.
    let clear_rms = rms(&clear[1920..4320]);
    let agc_ratio = clear_rms / base_rms.max(1e-6);
    assert!(
        (0.70..=1.45).contains(&agc_ratio),
        "postfilter AGC out of bounds: ratio={agc_ratio}"
    );
    let clear_diff: f32 = base[1920..4320]
        .iter()
        .zip(&clear[1920..4320])
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / 2400.0;
    assert!(clear_diff > 0.005, "clarity=1.0 had negligible effect: {clear_diff}");

    // Breathiness raises inter-harmonic aperiodic noise in high bands (4.5..9.5 kHz)
    // measured halfway between 240 Hz harmonics at (k + 0.5) * 240 Hz.
    let interharmonic_power = |samples: &[f32]| -> f32 {
        let n = samples.len();
        let mut total = 0.0_f64;
        for k in 19..=39 {
            let f = (k as f64 + 0.5) * 240.0;
            let w = 2.0 * std::f64::consts::PI * f / 24_000.0;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (i, &s) in samples.iter().enumerate() {
                let ang = w * (i as f64);
                re += (s as f64) * ang.cos();
                im -= (s as f64) * ang.sin();
            }
            total += (re * re + im * im) / ((n * n) as f64);
        }
        total as f32
    };
    let base_air = interharmonic_power(&base[1920..4320]);
    let breathy_air = interharmonic_power(&breathy[1920..4320]);
    assert!(
        breathy_air > 2.5 * base_air,
        "expected breathiness to raise high-band inter-harmonic noise: base={base_air}, breathy={breathy_air}"
    );

    // Tract warp shifts spectral balance upward.
    let base_hi = band_power(&base[1920..4320], 24_000.0, 1800.0, 5000.0);
    let warped_hi = band_power(&warped[1920..4320], 24_000.0, 1800.0, 5000.0);
    assert!(
        (warped_hi - base_hi).abs() / base_hi.max(1e-12) > 0.20,
        "expected tract_warp to measurably shift spectrum: base={base_hi}, warped={warped_hi}"
    );
}

#[test]
fn no_subblock_click_discontinuities_across_syllable_transitions() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let mut params = ProsodyParams::from_speaker(&model.speaker);
    params.clarity = 0.65;

    let phrases = [
        &["o", "l", "a", "SIL", "p", "e", "rr", "o", "SIL"][..],
        &["h", "@", "l", "oU", "SIL", "w", "3", "l", "d", "SIL"][..],
        &["k", "o", "N\\", "n", "i", "tS", "i", "w", "a", "SIL"][..],
    ];

    for phrase in phrases {
        let events: Vec<PhoneEvent> = phrase
            .iter()
            .map(|&sym| {
                let phone = PhoneId::from_symbol(sym).expect("phone");
                PhoneEvent::steady(phone, model.base_duration_ms(phone), 245.0, 1.0)
            })
            .collect();

        let mut stream =
            UtteranceStream::new(Arc::clone(&model), events, params.clone()).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }

        // Compare max |dx| right on 2.5 ms sub-block edges (i % 60 == 0) against interior samples.
        let mut max_edge_dx = 0.0_f32;
        let mut max_interior_dx = 0.0_f32;
        for i in 1..pcm.len() {
            let dx = (pcm[i] - pcm[i - 1]).abs();
            if i % 60 == 0 {
                max_edge_dx = max_edge_dx.max(dx);
            } else {
                max_interior_dx = max_interior_dx.max(dx);
            }
        }
        assert!(
            max_edge_dx <= max_interior_dx * 1.35 + 0.02,
            "sub-block edge click detected on {:?}: edge_dx={max_edge_dx:.4}, interior_dx={max_interior_dx:.4}",
            phrase
        );
    }
}

#[test]
fn emotion_preset_merge_order_speaker_then_preset_then_override() {
    let model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model");

    // 1. Default ("neutral") inherits speaker defaults.
    let neutral = ProsodyParams::resolve(&model, None, &ProsodyOverrides::default())
        .expect("neutral resolve");
    assert!((neutral.pitch_quantize - model.speaker.default_pitch_quantize).abs() < 1e-6);
    assert!((neutral.metallic_resonance - model.speaker.default_metallic_resonance).abs() < 1e-6);

    // 2. Named preset ("robotic") overrides speaker defaults.
    let robotic = ProsodyParams::resolve(&model, Some("robotic"), &ProsodyOverrides::default())
        .expect("robotic resolve");
    assert!((robotic.pitch_quantize - 0.95).abs() < 1e-6);
    assert!((robotic.metallic_resonance - 0.95).abs() < 1e-6);
    assert!((robotic.jitter - 0.0).abs() < 1e-6);
    // Unspecified preset fields still fall back to speaker defaults.
    assert!((robotic.speed - 1.0).abs() < 1e-6);

    // 3. Request overrides win over preset values and are sanitized/clamped.
    let req = ProsodyOverrides {
        metallic_resonance: Some(0.42),
        pitch_shift_semitones: Some(99.0), // clamps to +12.0
        ..Default::default()
    };
    let merged = ProsodyParams::resolve(&model, Some("robotic"), &req).expect("merged resolve");
    assert!((merged.pitch_quantize - 0.95).abs() < 1e-6);
    assert!((merged.metallic_resonance - 0.42).abs() < 1e-6);
    assert!((merged.pitch_shift_semitones - 12.0).abs() < 1e-6);

    // 4. Unknown preset returns typed EngineError::InvalidParam without panicking.
    assert!(matches!(
        ProsodyParams::resolve(&model, Some("nonexistent"), &ProsodyOverrides::default()),
        Err(EngineError::InvalidParam(_))
    ));
}

#[test]
fn pitch_quantizer_locks_to_12tet_with_hysteresis_and_slew() {
    let mut pq = PitchQuantizer::new();

    // Feed 257.0 Hz (slightly flat of C4 = 261.6256 Hz) with full quantization.
    let mut f0_out = 257.0_f32;
    for _ in 0..40 {
        f0_out = pq.process(257.0, 1.0);
    }
    let c4_hz = 440.0 * 2.0_f32.powf(-9.0 / 12.0); // 261.6256 Hz
    assert!(
        (f0_out - c4_hz).abs() < 0.5,
        "expected quantizer to lock to C4 ({c4_hz:.2} Hz), got {f0_out:.2} Hz"
    );

    // Dither +/- 0.04 semitones around the exact midpoint between B3 (-10) and C4 (-9):
    // hysteresis (+/- 0.08 semitone deadband) must prevent rapid back-and-forth chatter.
    let mut pq_hyst = PitchQuantizer::new();
    let mid_semi = -9.5_f32;
    let init_f0 = 440.0 * 2.0_f32.powf(-9.4 / 12.0); // locks to -9 (C4)
    for _ in 0..20 {
        pq_hyst.process(init_f0, 1.0);
    }
    let mut min_f = f32::INFINITY;
    let mut max_f = f32::NEG_INFINITY;
    for i in 0..20 {
        let offset = if i % 2 == 0 { 0.04 } else { -0.04 };
        let f_in = 440.0 * 2.0_f32.powf((mid_semi + offset) / 12.0);
        let f = pq_hyst.process(f_in, 1.0);
        min_f = min_f.min(f);
        max_f = max_f.max(f);
    }
    assert!(
        (max_f - min_f) < 1.0,
        "pitch quantizer chattered across midpoint: min={min_f:.2}, max={max_f:.2}"
    );
}

#[test]
fn metallic_stage_colors_voiced_vowels_and_leaves_unvoiced_s_clean() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));

    let render = |sym: &str, metallic: f32| -> Vec<f32> {
        let mut params = ProsodyParams::from_speaker(&model.speaker);
        params.jitter = 0.0;
        params.shimmer = 0.0;
        params.breathiness = 0.0;
        params.metallic_resonance = metallic;
        let events = vec![PhoneEvent::steady(
            PhoneId::from_symbol(sym).expect("phone"),
            200.0,
            245.0,
            1.0,
        )];
        let mut stream = UtteranceStream::new(Arc::clone(&model), events, params).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }
        assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        pcm
    };

    // Voiced vowel /a/ shows genuine spectral coloration (not just phase shift) under metallic=0.90:
    // upper-mid brightness (1.5..4 kHz vs 0.2..1 kHz) rises and odd/even harmonic ratio shifts.
    let a_dry = render("a", 0.0);
    let a_metal = render("a", 0.90);
    let dry_bright = band_power(&a_dry[1920..4320], 24_000.0, 1400.0, 4000.0)
        / band_power(&a_dry[1920..4320], 24_000.0, 200.0, 1000.0).max(1e-12);
    let metal_bright = band_power(&a_metal[1920..4320], 24_000.0, 1400.0, 4000.0)
        / band_power(&a_metal[1920..4320], 24_000.0, 200.0, 1000.0).max(1e-12);
    assert!(
        metal_bright > 1.8 * dry_bright,
        "expected metallic=0.90 to clearly brighten/color /a/ spectrum: dry={dry_bright:.4}, metal={metal_bright:.4}"
    );

    // Unvoiced sibilant /s/ must stay completely untouched by comb/chassis (voiced_gate == 0).
    let s_dry = render("s", 0.0);
    let s_metal = render("s", 0.90);
    let s_diff: f32 = s_dry[1920..4320]
        .iter()
        .zip(&s_metal[1920..4320])
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / 2400.0;
    assert!(
        s_diff < 1e-4,
        "expected consonant-safe /s/ untouched by metallic stage, got diff={s_diff}"
    );

    // Standalone MetallicStage passivity check: peak never blows up on loud impulses.
    let mut stage = MetallicStage::new(24_000, [1650.0, 3150.0], [240.0, 360.0]);
    for n in 0..2400 {
        let x = if n % 96 == 0 { 0.9 } else { 0.0 };
        let y = stage.process(x, 250.0, 0.78, 1.0, 0.35, 1.0, 1.0);
        assert!(y.is_finite() && y.abs() < 3.0, "MetallicStage unstable at {n}: {y}");
    }
}

#[test]
fn vibrato_jitter_shimmer_are_audible_and_deterministic() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));

    let render = |mutator: fn(&mut ProsodyParams)| -> Vec<f32> {
        let mut params = ProsodyParams::from_speaker(&model.speaker);
        params.jitter = 0.0;
        params.shimmer = 0.0;
        params.vibrato_depth = 0.0;
        params.pitch_quantize = 0.0;
        mutator(&mut params);
        let events = vec![PhoneEvent::steady(
            PhoneId::from_symbol("a").expect("a"),
            400.0,
            245.0,
            1.0,
        )];
        let mut stream = UtteranceStream::new(Arc::clone(&model), events, params).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }
        assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        pcm
    };

    let dry = render(|_| {});
    let vib1 = render(|p| {
        p.vibrato_depth = 0.85;
        p.vibrato_rate_hz = 5.5;
    });
    let vib2 = render(|p| {
        p.vibrato_depth = 0.85;
        p.vibrato_rate_hz = 5.5;
    });
    let jit = render(|p| {
        p.jitter = 0.8;
        p.shimmer = 0.8;
    });

    // Strict determinism across identical renders.
    assert_eq!(vib1, vib2, "renders with identical params must be bit-identical");

    let mean_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / (a.len() as f32)
    };
    assert!(
        mean_diff(&dry[2400..], &vib1[2400..]) > 0.02,
        "expected vibrato to measurably modulate sustained vowel"
    );
    assert!(
        mean_diff(&dry[2400..], &jit[2400..]) > 0.01,
        "expected jitter/shimmer to measurably modulate sustained vowel"
    );
}

#[test]
fn high_order_40_at_48khz_renders_sharp_deep_canyon_vowels_cleanly() {
    let mut model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    model.sample_rate = 48_000;
    model.lsp_order = 40;
    model.speaker.chassis_mix = 0.0; // Measure pure vocal-tract canyon without 1650 Hz chassis peak
    model.phones.clear(); // Resolve dynamic 48 kHz order-40 canonical priors
    model.validate().expect("lsp_order=40 at 48 kHz must validate");

    let arc = Arc::new(model);
    let mut params = ProsodyParams::from_speaker(&arc.speaker);
    params.breathiness = 0.0;
    params.jitter = 0.0;
    params.shimmer = 0.0;
    params.metallic_resonance = 0.6;
    params.clarity = 0.5;

    let events = vec![PhoneEvent::steady(
        PhoneId::from_symbol("i").unwrap(),
        220.0,
        277.36,
        1.0,
    )];
    let mut stream = UtteranceStream::new(arc, events, params).expect("48k order-40 stream");
    assert_eq!(stream.frame_samples(), 960);

    let mut pcm = Vec::new();
    let mut frame = [0.0_f32; 960];
    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        pcm.extend_from_slice(&frame[..n]);
    }
    assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

    let steady = &pcm[2400..8400];
    let p_canyon = band_power(steady, 48_000.0, 1300.0, 2000.0) / 700.0;
    let p_f2f3 = band_power(steady, 48_000.0, 2450.0, 4150.0) / 1700.0;
    let contrast_db = 10.0 * (p_f2f3 / p_canyon.max(1e-12)).log10();
    assert!(
        contrast_db > 15.0,
        "expected sharp /i/ F2/F3-vs-canyon PSD contrast (> 15.0 dB after deemph) at 48 kHz order 40, got {contrast_db:.2} dB"
    );
}

#[test]
fn voiced_source_phase_dispersion_reduces_spiky_crest_factor_and_keeps_flat_top_end() {
    let sr = 24_000.0_f32;
    let mut src = ms_engine::dsp::VoicedSource::with_sample_rate(24_000);
    let mut out = Vec::with_capacity(9600);
    for _ in 0..9600 {
        out.push(src.next_sample(277.36, sr, 1.0));
    }
    let steady = &out[2400..];
    let peak = steady.iter().fold(0.0_f32, |a, &x| a.max(x.abs()));
    let rms = (steady.iter().map(|&x| x * x).sum::<f32>() / steady.len() as f32).sqrt();
    let crest_db = 20.0 * (peak / rms.max(1e-6)).log10();
    assert!(
        crest_db < 15.8,
        "expected all-pass phase dispersion to reduce spiky impulse crest (< 15.8 dB), got {crest_db:.2} dB"
    );

    // At metallic_mix = 1.0, high band (3..7 kHz) must stay near flat relative to low band (0.5..2 kHz).
    let p_low = band_power(steady, sr, 500.0, 2000.0) / 1500.0;
    let p_hi = band_power(steady, sr, 3000.0, 7000.0) / 4000.0;
    let tilt_db = 10.0 * (p_hi / p_low.max(1e-12)).log10();
    assert!(
        tilt_db > -1.5,
        "VoicedSource at mix=1.0 rolled off high frequencies too much: {tilt_db:.2} dB"
    );
}

#[test]
fn metallic_comb_reinforces_integer_harmonics_without_inharmonic_subharmonics() {
    let mut model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    model.speaker.metallic_comb_detune = 1.0;
    model.speaker.metallic_comb_gain = 0.72;
    let arc = Arc::new(model);

    let mut params = ProsodyParams::from_speaker(&arc.speaker);
    params.breathiness = 0.0;
    params.jitter = 0.0;
    params.shimmer = 0.0;
    params.vibrato_depth = 0.0;
    params.pitch_quantize = 0.0;
    params.metallic_resonance = 0.90;

    let f0 = 250.0_f32;
    let events = vec![PhoneEvent::steady(
        PhoneId::from_symbol("a").unwrap(),
        260.0,
        f0,
        1.0,
    )];
    let mut stream = UtteranceStream::new(arc, events, params).expect("stream");
    let mut pcm = Vec::new();
    let mut frame = [0.0_f32; 480];
    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        pcm.extend_from_slice(&frame[..n]);
    }
    // Exact integer number of 96-sample pitch periods (38 * 96 = 3648) avoids rectangular DFT leakage.
    let steady = &pcm[1824..5472];

    // Measure DFT energy right at true harmonics (6*F0 = 1500 Hz) vs inter-harmonic (5.5*F0 = 1375 Hz, 4.5*F0 = 1125 Hz).
    let dft_power = |hz: f32| -> f32 {
        let w = 2.0 * PI * hz / 24_000.0;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (i, &x) in steady.iter().enumerate() {
            let ang = (w * i as f32) as f64;
            re += (x as f64) * ang.cos();
            im -= (x as f64) * ang.sin();
        }
        ((re * re + im * im) / (steady.len() as f64)) as f32
    };

    let p_harm = dft_power(6.0 * f0) + dft_power(8.0 * f0);
    let p_inter = dft_power(4.5 * f0) + dft_power(7.5 * f0);
    let hnr_comb_db = 10.0 * (p_harm / p_inter.max(1e-12)).log10();
    assert!(
        hnr_comb_db > 24.0,
        "expected clean harmonic purity (> 24 dB over 4.5/7.5*F0), got {hnr_comb_db:.2} dB"
    );
}

#[test]
fn voiced_source_character_controls_shape_harmonics_and_brightness() {
    use ms_engine::dsp::{SourceParams, VoicedSource};

    let sr = 24_000.0_f32;
    let f0 = 250.0_f32; // exact 96-sample period
    let render = |sp: SourceParams| -> Vec<f32> {
        let mut src = VoicedSource::with_sample_rate(24_000);
        let mut buf = Vec::with_capacity(9600);
        for _ in 0..9600 {
            buf.push(src.next_sample_shaped(f0, sr, 1.0, sp));
        }
        buf[1824..5472].to_vec() // 38 exact periods
    };
    let dft_power = |sig: &[f32], hz: f32| -> f32 {
        let w = 2.0 * PI * hz / sr;
        let (mut re, mut im) = (0.0_f64, 0.0_f64);
        for (i, &x) in sig.iter().enumerate() {
            let ang = (w * i as f32) as f64;
            re += (x as f64) * ang.cos();
            im -= (x as f64) * ang.sin();
        }
        ((re * re + im * im) / (sig.len() as f64)) as f32
    };

    let saw = render(SourceParams {
        open_quotient: 0.50,
        harmonic_tilt: 0.0,
        odd_even_balance: 0.0,
        harmonic_rolloff_hz: 0.0,
    });
    let hollow = render(SourceParams {
        open_quotient: 0.50,
        harmonic_tilt: 0.0,
        odd_even_balance: 0.85,
        harmonic_rolloff_hz: 0.0,
    });
    let odd_even_ratio_db = |sig: &[f32]| -> f32 {
        let odd = dft_power(sig, 3.0 * f0) + dft_power(sig, 5.0 * f0) + dft_power(sig, 7.0 * f0);
        let even = dft_power(sig, 4.0 * f0) + dft_power(sig, 6.0 * f0) + dft_power(sig, 8.0 * f0);
        10.0 * (odd / even.max(1e-12)).log10()
    };
    let oe_delta = odd_even_ratio_db(&hollow) - odd_even_ratio_db(&saw);
    assert!(
        oe_delta > 6.0,
        "expected odd_even_balance=0.85 to boost odd/even ratio by > 6 dB, got {oe_delta:.2} dB"
    );

    let warm = render(SourceParams {
        open_quotient: 0.72,
        harmonic_tilt: -0.75,
        odd_even_balance: 0.0,
        harmonic_rolloff_hz: 0.0,
    });
    let razor = render(SourceParams {
        open_quotient: 0.25,
        harmonic_tilt: 0.80,
        odd_even_balance: 0.0,
        harmonic_rolloff_hz: 0.0,
    });
    let brightness_db = |sig: &[f32]| -> f32 {
        let lo = band_power(sig, sr, 400.0, 1800.0) / 1400.0;
        let hi = band_power(sig, sr, 3500.0, 9000.0) / 5500.0;
        10.0 * (hi / lo.max(1e-12)).log10()
    };
    let bright_delta = brightness_db(&razor) - brightness_db(&warm);
    assert!(
        bright_delta > 4.0,
        "expected razor pressed source to be > 4 dB brighter in 3.5..9 kHz than warm, got {bright_delta:.2} dB"
    );
}

#[test]
fn metallic_stage_supports_full_harmonic_mode_and_bright_undamped_ring() {
    let sr = 24_000_u32;
    let f0 = 250.0_f32;
    let run_comb = |harmonic: f32, damp: f32| -> Vec<f32> {
        let mut stage = MetallicStage::new(sr, [1800.0, 3900.0], [70.0, 100.0]);
        let mut src = ms_engine::dsp::VoicedSource::with_sample_rate(sr);
        let mut out = Vec::with_capacity(9600);
        for _ in 0..9600 {
            let x = src.next_sample(f0, sr as f32, 1.0) * 0.25;
            out.push(stage.process_tuned(x, f0, 0.72, 1.0, harmonic, damp, 0.0, 0.90, 1.0));
        }
        out[2400..].to_vec()
    };

    let odd_even_even_comb = run_comb(2.0, 0.25);
    let full_comb = run_comb(1.0, 0.25);
    let bright_comb = run_comb(2.0, 0.02);
    let damped_comb = run_comb(2.0, 0.80);

    let odd_energy = |sig: &[f32]| -> f32 {
        band_power(sig, sr as f32, 1180.0, 1320.0) + band_power(sig, sr as f32, 1680.0, 1820.0)
    };
    assert!(
        odd_energy(&full_comb) > odd_energy(&odd_even_even_comb) * 1.25,
        "comb_harmonic=1.0 should reinforce odd harmonics (5*F0, 7*F0) above 2.0 mode"
    );

    let hi_bright = band_power(&bright_comb, sr as f32, 4500.0, 10_000.0);
    let hi_damped = band_power(&damped_comb, sr as f32, 4500.0, 10_000.0);
    assert!(
        hi_bright > hi_damped * 1.15,
        "lower comb_damp should retain brighter 4.5..10 kHz energy (bright={hi_bright:.5} vs damped={hi_damped:.5})"
    );
}

#[test]
fn vowel_onset_attack_bite_creates_crisper_initial_punch() {
    let mut flat_model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    flat_model.speaker.prosody.attack_bite = 0.0;
    let mut bite_model = flat_model.clone();
    bite_model.speaker.prosody.attack_bite = 0.90;

    let render = |m: VoiceModel| -> Vec<f32> {
        let arc = Arc::new(m);
        let mut p = ProsodyParams::from_speaker(&arc.speaker);
        p.breathiness = 0.0;
        p.jitter = 0.0;
        p.shimmer = 0.0;
        let evs = vec![
            PhoneEvent::steady(PhoneId::SIL, 40.0, 260.0, 1.0),
            PhoneEvent::steady(PhoneId::from_symbol("a").unwrap(), 220.0, 260.0, 1.0),
        ];
        let mut stream = UtteranceStream::new(arc, evs, p).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }
        pcm
    };

    let rms_of = |s: &[f32]| -> f32 {
        (s.iter().map(|&x| x * x).sum::<f32>() / s.len().max(1) as f32).sqrt()
    };

    let flat = render(flat_model);
    let bite = render(bite_model);
    // Vowel starts at sample 960 (40 ms); compare onset [960..1440] vs steady [3600..5040].
    let flat_ratio = rms_of(&flat[960..1440]) / rms_of(&flat[3600..5040]).max(1e-6);
    let bite_ratio = rms_of(&bite[960..1440]) / rms_of(&bite[3600..5040]).max(1e-6);
    assert!(
        bite_ratio > flat_ratio * 1.15,
        "expected attack_bite=0.90 to boost vowel onset ratio over 0.0 ({bite_ratio:.3} vs {flat_ratio:.3})"
    );
}

#[test]
fn speaker_extended_fields_round_trip_and_validate() {
    let mut model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter legacy loads");
    model.speaker.metallic_comb_harmonic = 1.0;
    model.speaker.metallic_comb_damp = 0.08;
    model.speaker.harmonic_tilt = 0.45;
    model.speaker.odd_even_balance = 0.30;
    model.speaker.voiced_ap_floor = 0.0;
    model.speaker.prosody.pitch_range_scale = 1.4;
    model.speaker.prosody.attack_bite = 0.55;
    model.speaker.prosody.smooth_passes = 1;

    let json = model.to_json_pretty().expect("serialize");
    let reloaded = VoiceModel::from_json_str(&json).expect("reload");
    assert_eq!(reloaded.speaker.metallic_comb_harmonic, 1.0);
    assert_eq!(reloaded.speaker.harmonic_tilt, 0.45);
    assert_eq!(reloaded.speaker.prosody.pitch_range_scale, 1.4);
    assert_eq!(reloaded.speaker.prosody.smooth_passes, 1);

    let mut bad = model;
    bad.speaker.harmonic_tilt = f32::NAN;
    assert!(matches!(bad.validate(), Err(EngineError::InvalidModel(_))));
}

#[test]
fn harmonic_rolloff_purifies_upper_fizz_while_preserving_vowel_core() {
    use ms_engine::dsp::{SourceParams, VoicedSource};

    let sr = 24_000_u32;
    let f0 = 278.0_f32;
    let render_src = |rolloff_hz: f32| -> Vec<f32> {
        let mut src = VoicedSource::with_sample_rate(sr);
        let sp = SourceParams {
            open_quotient: 0.45,
            harmonic_tilt: 0.0,
            odd_even_balance: 0.35,
            harmonic_rolloff_hz: rolloff_hz,
        };
        let mut out = Vec::with_capacity(4800);
        for _ in 0..4800 {
            out.push(src.next_sample_shaped(f0, sr as f32, 0.85, sp));
        }
        out[1200..].to_vec()
    };

    let raw = render_src(0.0);
    let pure = render_src(5500.0);

    let raw_core = band_power(&raw, sr as f32, 250.0, 4200.0);
    let pure_core = band_power(&pure, sr as f32, 250.0, 4200.0);
    let raw_fizz = band_power(&raw, sr as f32, 7500.0, 11_500.0);
    let pure_fizz = band_power(&pure, sr as f32, 7500.0, 11_500.0);

    // Core vowel harmonics stay strong while >7.5 kHz harsh sawtooth fizz drops dramatically.
    assert!(
        pure_core > 0.65 * raw_core,
        "harmonic_rolloff_hz over-damped 0.25..4.2 kHz core: raw={raw_core:.5}, pure={pure_core:.5}"
    );
    assert!(
        pure_fizz < 0.25 * raw_fizz,
        "expected harmonic_rolloff_hz=5500 to cut >7.5 kHz fizz by >= 6 dB: raw={raw_fizz:.5}, pure={pure_fizz:.5}"
    );
}

#[test]
fn pitch_adaptive_register_tuning_adapts_high_and_low_registers_cleanly() {
    use ms_engine::dsp::register_adaptation;
    use ms_engine::RegisterParams;

    let reg = RegisterParams {
        ref_f0_hz: 278.0,
        high_tract_warp: -0.06,
        low_tract_warp: -0.07,
        high_tilt: -0.25,
        low_tilt: 0.16,
    };

    // At reference F0, adaptation is 0.
    let (w_ref, t_ref) = register_adaptation(278.0, &reg, 278.0);
    assert!(w_ref.abs() < 1e-4 && t_ref.abs() < 1e-4);

    // High register (+8 st ~ 441 Hz): stabilizes core with negative warp and softer tilt.
    let (w_hi, t_hi) = register_adaptation(441.3, &reg, 278.0);
    assert!(w_hi < -0.04, "expected negative high-register core warp, got {w_hi}");
    assert!(t_hi < -0.18, "expected softer high-register tilt, got {t_hi}");

    // Low register (-6 st ~ 197 Hz): deepens vocal tract and firms low-register presence.
    let (w_lo, t_lo) = register_adaptation(196.6, &reg, 278.0);
    assert!(w_lo < -0.05, "expected downward low-register warp, got {w_lo}");
    assert!(t_lo > 0.10, "expected firmer low-register tilt, got {t_lo}");

    // End-to-end synthesis at high (+7 st) vs neutral (0 st) vs low (-5 st) stays stable,
    // click-free, balanced, and reflects register tilt adaptation.
    let mut model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    model.speaker.register = reg;
    model.speaker.harmonic_rolloff_hz = 6200.0;
    let arc = Arc::new(model);

    for shift in [-5.0_f32, 0.0, 7.0] {
        let mut p = ProsodyParams::from_speaker(&arc.speaker);
        p.pitch_shift_semitones = shift;
        p.pitch_quantize = 0.0;
        let events = vec![
            PhoneEvent::steady(PhoneId::from_symbol("a").unwrap(), 180.0, 278.0, 1.0),
            PhoneEvent::steady(PhoneId::from_symbol("i").unwrap(), 180.0, 278.0, 1.0),
        ];
        let mut stream = UtteranceStream::new(Arc::clone(&arc), events, p).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }
        assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        let rms = (pcm.iter().map(|&s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
        assert!(
            rms > 0.02 && rms < 0.75,
            "unbalanced RMS at pitch_shift={shift}: {rms}"
        );
    }
}

#[test]
fn pure_synthetic_voice_keeps_crisp_f2_f3_clarity_at_low_metallic_resonance() {
    let mut model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    model.speaker.metallic_source_mix = 0.92;
    model.speaker.harmonic_tilt = 0.05;
    model.speaker.harmonic_rolloff_hz = 7_800.0;
    model.speaker.metallic_comb_gain = 0.0;
    model.speaker.chassis_mix = 0.0;
    let arc = Arc::new(model);

    let render_e = |metallic: f32, clarity: f32| -> f32 {
        let mut params = ProsodyParams::from_speaker(&arc.speaker);
        params.metallic_resonance = metallic;
        params.clarity = clarity;
        params.breathiness = 0.0;
        params.pitch_quantize = 0.0;
        params.jitter = 0.0;
        params.shimmer = 0.0;

        let events = vec![PhoneEvent::steady(
            PhoneId::from_symbol("e").unwrap(),
            220.0,
            278.0,
            1.0,
        )];
        let mut stream = UtteranceStream::new(Arc::clone(&arc), events, params).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }
        let steady = &pcm[1920..4560];
        let p_lo = band_power(steady, 24_000.0, 200.0, 1000.0);
        let p_f23 = band_power(steady, 24_000.0, 1200.0, 4200.0);
        10.0 * (p_f23 / p_lo.max(1e-12)).log10()
    };

    let low_metal_dry = render_e(0.18, 0.0);
    let low_metal_clear = render_e(0.18, 0.75);
    let hi_metal_clear = render_e(0.85, 0.75);

    // 1. Clarity boosts F2/F3 vocal presence decisively (+4.5 dB or more) without needing comb ringing.
    assert!(
        low_metal_clear - low_metal_dry > 4.5,
        "expected clarity=0.75 to lift 1.2..4.2 kHz vocal presence by > 4.5 dB: dry={low_metal_dry:.2}, clear={low_metal_clear:.2}"
    );
    // 2. Lowering metallic_resonance on a pure synthetic voice causes zero hidden muffling (< 0.5 dB diff).
    assert!(
        (hi_metal_clear - low_metal_clear).abs() < 0.5,
        "lowering metallic_resonance must not muffle VoicedSource: low={low_metal_clear:.2}, hi={hi_metal_clear:.2}"
    );
}

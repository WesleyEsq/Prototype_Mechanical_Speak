//! Offline synthetic round-trip verification for the full 5-stage `ms_fitter` pipeline
//! (`REQ-04`, `REQ-05`, `NFR-02`, `NFR-04`, `NFR-06`).
//!
//! Runs 100% offline with `artifacts/` absent:
//! 1. Builds a ground-truth `VoiceModel` with known `tract_warp = -0.14` and `f0_mean_hz = 277.0`.
//! 2. Synthesizes mono WAV clips + a native `corpus.json` into a temp project directory via `ms_engine`.
//! 3. Executes Stages 1 -> 5 of `ms_fitter`.
//! 4. Verifies `tract_warp`, `f0_mean_hz`, vowel spectral LSD, `gain_db`, unobserved cross-lingual
//!    projection, zero double-warping (`speaker.tract_warp == 0.0`), model size `<= 512 KB`,
//!    zero embedded file paths/PCM, and clean `en`/`ja`/`es` playback through `ms_engine`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ms_engine::dsp::{lsp_to_lpc, lsp_to_lpc_and_parcor, warp_lsp_formants};
use ms_engine::{
    synthesize_text, Language, PhoneEvent, PhoneId, ProsodyOverrides, ProsodyParams,
    UtteranceStream, VoiceModel, MAX_LSP_ORDER,
};
use ms_fitter::corpus::{write_pcm16_wav, CorpusClip, CorpusManifest, CorpusSegment};
use ms_fitter::{run_all_stages, FitConfig};

const STARTER_MODEL_JSON: &str = include_str!("../../../voices/mech_starter.msv.json");

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ms_fitter_rt_{tag}_{nanos}"));
    fs::create_dir_all(dir.join("wav")).expect("create temp dir");
    dir
}

fn eval_lpc_db(a: &[f32], freq_hz: f32, sr: u32) -> f32 {
    let w = 2.0 * std::f32::consts::PI * freq_hz / (sr as f32);
    let mut re = 1.0_f32;
    let mut im = 0.0_f32;
    for (k, &ak) in a.iter().enumerate() {
        let ang = w * (k + 1) as f32;
        re += ak * ang.cos();
        im -= ak * ang.sin();
    }
    -10.0 * (re * re + im * im).max(1e-12).log10()
}

fn lsd_db_between_lsps(gt_lsp: &[f32], est_lsp: &[f32], sr: u32) -> f32 {
    let order = gt_lsp.len();
    let mut gt_a = vec![0.0_f32; order];
    let mut gt_k_unused = vec![0.0_f32; order];
    let mut est_a = vec![0.0_f32; order];
    // Compare against the exact bandwidth-expanded filter that `ms_engine` rendered into PCM.
    lsp_to_lpc_and_parcor(gt_lsp, &mut gt_a, &mut gt_k_unused);
    lsp_to_lpc(est_lsp, &mut est_a);

    // Standard perceptual LSD over 200..4500 Hz with -45 dB dynamic range floor below peak
    // (avoids comparing inaudible -80 dB numerical noise floors).
    let freqs: Vec<f32> = (200..=4500).step_by(50).map(|f| f as f32).collect();
    let mut gt_vals: Vec<f32> = freqs.iter().map(|&f| eval_lpc_db(&gt_a, f, sr)).collect();
    let mut est_vals: Vec<f32> = freqs.iter().map(|&f| eval_lpc_db(&est_a, f, sr)).collect();
    let gt_peak = gt_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let est_peak = est_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in &mut gt_vals {
        *v = (*v).max(gt_peak - 45.0);
    }
    for v in &mut est_vals {
        *v = (*v).max(est_peak - 45.0);
    }
    let gt_mean = gt_vals.iter().sum::<f32>() / freqs.len() as f32;
    let est_mean = est_vals.iter().sum::<f32>() / freqs.len() as f32;

    let mse = gt_vals
        .iter()
        .zip(&est_vals)
        .map(|(&g, &e)| {
            let d = (e - est_mean) - (g - gt_mean);
            d * d
        })
        .sum::<f32>()
        / freqs.len() as f32;
    mse.sqrt()
}

fn render_events(model: Arc<VoiceModel>, events: Vec<PhoneEvent>, params: ProsodyParams) -> Vec<f32> {
    let mut stream = UtteranceStream::new(model, events, params).expect("stream");
    let mut pcm = Vec::new();
    let mut frame = vec![0.0_f32; stream.frame_samples()];
    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        if n == 0 {
            break;
        }
        pcm.extend_from_slice(&frame[..n]);
    }
    pcm
}

#[test]
fn synthetic_round_trip_recovers_timbre_warp_vowels_and_exports_valid_multilingual_model() {
    let dir = temp_dir("full_pipeline");

    // 1. Construct ground-truth VoiceModel with known tract_warp = -0.14 and f0 = 277 Hz.
    let gt_warp = -0.14_f32;
    let gt_f0 = 277.0_f32;
    let gt_deemph = 0.75_f32;
    let mut gt_model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    gt_model.phones.clear(); // Use pure canonical priors warped by gt_warp.
    gt_model.deemph_coeff = gt_deemph;
    gt_model.speaker.f0_mean_hz = gt_f0;
    gt_model.speaker.tract_warp = gt_warp;
    // Flat excitation (no comb/chassis coloration) so ground-truth audio reflects 1/A_gt(z) directly.
    gt_model.speaker.metallic_source_mix = 1.0;
    gt_model.speaker.metallic_comb_gain = 0.0;
    gt_model.speaker.chassis_mix = 0.0;
    let gt_arc = Arc::new(gt_model.clone());

    // Render clean vocal-tract audio (flat glottal pulse, no postfilter coloration).
    let render_params = ProsodyParams::resolve(
        &gt_model,
        Some("neutral"),
        &ProsodyOverrides {
            pitch_quantize: Some(0.0),
            speed: Some(1.0),
            volume: Some(1.2),
            vibrato_depth: Some(0.0),
            jitter: Some(0.0),
            shimmer: Some(0.0),
            breathiness: Some(0.0),
            tract_warp: Some(0.0),
            clarity: Some(0.0),
            metallic_resonance: Some(1.0),
            ..ProsodyOverrides::default()
        },
    )
    .expect("render params");

    // 2. Synthesize 8 short corpus clips covering vowels (a, i, u, e, o), fricatives (s, S), and plosives (p, t, k).
    let clip_specs: [(&str, &[(&str, f32)]); 8] = [
        ("v_a", &[("SIL", 40.0), ("a", 240.0), ("SIL", 40.0)]),
        ("v_i", &[("SIL", 40.0), ("i", 240.0), ("SIL", 40.0)]),
        ("v_u", &[("SIL", 40.0), ("u", 240.0), ("SIL", 40.0)]),
        ("v_e", &[("SIL", 40.0), ("e", 240.0), ("SIL", 40.0)]),
        ("v_o", &[("SIL", 40.0), ("o", 240.0), ("SIL", 40.0)]),
        ("cv_sa", &[("SIL", 30.0), ("s", 110.0), ("a", 200.0), ("SIL", 30.0)]),
        ("cv_Si", &[("SIL", 30.0), ("S", 110.0), ("i", 200.0), ("SIL", 30.0)]),
        ("cv_ta_ka_pa", &[
            ("SIL", 30.0),
            ("t", 80.0),
            ("a", 160.0),
            ("k", 80.0),
            ("o", 160.0),
            ("p", 80.0),
            ("e", 160.0),
            ("SIL", 30.0),
        ]),
    ];

    let mut clips = Vec::new();
    for (id, seq) in clip_specs {
        let mut events = Vec::new();
        let mut segs = Vec::new();
        let mut cursor_ms = 0.0_f32;
        for &(sym, dur_ms) in seq {
            let pid = PhoneId::from_symbol(sym).expect("phone");
            events.push(PhoneEvent::steady(pid, dur_ms, gt_f0, 1.0));
            if sym != "SIL" {
                segs.push(CorpusSegment {
                    phone: sym.to_owned(),
                    start_ms: cursor_ms,
                    end_ms: cursor_ms + dur_ms,
                    steady_start_ms: None,
                    steady_end_ms: None,
                    user_locked: false,
                });
            }
            cursor_ms += dur_ms;
        }
        let pcm = render_events(Arc::clone(&gt_arc), events, render_params.clone());
        let rel_wav = format!("wav/{id}.wav");
        write_pcm16_wav(&dir.join(&rel_wav), gt_model.sample_rate, &pcm).expect("write wav");
        clips.push(CorpusClip {
            id: id.to_owned(),
            wav: rel_wav,
            segments: segs,
        });
    }

    let corpus = CorpusManifest {
        format: "ms_corpus".to_owned(),
        version: 1,
        base_lang: Language::Ja,
        sample_rate: gt_model.sample_rate,
        clips,
    };
    fs::write(
        dir.join("corpus.json"),
        serde_json::to_string_pretty(&corpus).unwrap(),
    )
    .unwrap();

    // 3. Run full 5-stage pipeline.
    let cfg = FitConfig {
        voice_id: "synth_rt_v1".to_owned(),
        display_name: "Synthetic Round-Trip v1".to_owned(),
        preemph: gt_deemph,
        lsp_order: None,
    };
    let report = run_all_stages(&dir, &cfg, None).expect("run_all_stages");

    // 4. Verify parameter recovery, double-warp hygiene, size cap, and multilingual export.
    assert!(
        (report.fitted_prior_tract_warp - gt_warp).abs() <= 0.06,
        "expected fitted prior_tract_warp within +/-0.06 of {gt_warp}, got {:.4}",
        report.fitted_prior_tract_warp
    );
    assert!(
        report.audit.bytes_written <= 512 * 1024,
        "exported model exceeds 512 KB: {} bytes",
        report.audit.bytes_written
    );
    assert!(report.audit.observed_phones >= 10);

    let exported_json = fs::read_to_string(&report.audit.output_path).expect("read exported model");
    assert!(
        !exported_json.contains(".wav") && !exported_json.contains("artifacts"),
        "exported model must contain zero WAV paths or local artifact references"
    );

    let fitted = VoiceModel::from_json_str(&exported_json).expect("valid exported VoiceModel");
    assert_eq!(fitted.voice_id, "synth_rt_v1");
    assert!(
        (fitted.speaker.f0_mean_hz - gt_f0).abs() <= 5.0,
        "expected f0_mean_hz ~{gt_f0}, got {:.2}",
        fitted.speaker.f0_mean_hz
    );
    // Critical double-warp check: runtime speaker.tract_warp must be 0.0 because all 56 phones
    // (observed + warped unobserved priors) are already in the speaker's tract coordinates!
    assert!(
        fitted.speaker.tract_warp.abs() < 1e-6,
        "runtime speaker.tract_warp must be 0.0 to prevent double-warping, got {}",
        fitted.speaker.tract_warp
    );

    // Pure synthetic voices must export restrained metallic/quantize defaults, pitch-adaptive
    // register tuning, and the full 8-mode charismatic preset bank.
    assert!(
        fitted.speaker.default_pitch_quantize <= 0.15,
        "expected smooth charismatic default_pitch_quantize <= 0.15, got {}",
        fitted.speaker.default_pitch_quantize
    );
    assert!(
        fitted.speaker.default_metallic_resonance <= 0.30,
        "expected restrained default_metallic_resonance <= 0.30, got {}",
        fitted.speaker.default_metallic_resonance
    );
    assert!(
        fitted.speaker.chassis_mix <= 0.16 && fitted.speaker.metallic_comb_damp >= 0.20,
        "expected non-tin-can chassis/comb defaults, got chassis_mix={}, damp={}",
        fitted.speaker.chassis_mix,
        fitted.speaker.metallic_comb_damp
    );
    assert!(
        (fitted.speaker.register.ref_f0_hz - gt_f0).abs() <= 5.0
            && fitted.speaker.register.high_tract_warp < 0.0
            && fitted.speaker.register.low_tract_warp < 0.0,
        "expected pitch-adaptive register tuning anchored at f0_mean_hz, got {:?}",
        fitted.speaker.register
    );
    for preset in [
        "neutral",
        "expressive",
        "cheerful_high",
        "cool_low",
        "deadpan",
        "soft",
        "singing",
        "robotic",
    ] {
        assert!(
            fitted.emotion_presets.contains_key(preset),
            "missing required charismatic preset '{preset}'"
        );
    }

    // Check vowel spectral envelope recovery (LSD) against ground truth.
    // At F0 = 277 Hz (harmonic spacing 277 Hz) through 16-bit WAV + 5-band excitation,
    // expect every vowel < 5.0 dB and 5-vowel mean < 4.0 dB.
    let mut baseline = gt_model.clone();
    baseline.speaker.tract_warp = 0.0;
    let mut lsd_sum = 0.0_f32;
    for sym in ["a", "i", "u", "e", "o"] {
        let pid = PhoneId::from_symbol(sym).unwrap();
        let canonical = baseline.resolve_phone(pid);
        let mut gt_warped = [0.0_f32; MAX_LSP_ORDER];
        warp_lsp_formants(
            &canonical.lsp_steady[..fitted.lsp_order],
            gt_warp,
            &mut gt_warped[..fitted.lsp_order],
        );
        let fitted_phone = fitted.phones.get(sym).expect("observed vowel in model");
        assert!(fitted_phone.observed, "vowel /{sym}/ must be marked observed");
        assert!(
            fitted_phone.aperiodicity[2] <= 0.18 && fitted_phone.aperiodicity[3] <= 0.22,
            "pure synthetic vowel /{sym}/ poisoned with upper-band noise: {:?}",
            fitted_phone.aperiodicity
        );
        let lsd = lsd_db_between_lsps(
            &gt_warped[..fitted.lsp_order],
            &fitted_phone.lsp_steady,
            fitted.sample_rate,
        );
        assert!(
            lsd < 5.0,
            "vowel /{sym}/ spectral LSD too high: {lsd:.2} dB"
        );
        lsd_sum += lsd;
    }
    let mean_lsd = lsd_sum / 5.0;
    assert!(
        mean_lsd < 4.0,
        "mean 5-vowel spectral LSD too high: {mean_lsd:.2} dB"
    );

    // Check observed consonant intelligibility guardrails (crisp audible sibilants & tight bursts).
    for sib in ["s", "S"] {
        let p = fitted.phones.get(sib).expect("sibilant");
        assert!(
            (-7.0..=-3.0).contains(&p.gain_db),
            "sibilant /{sib}/ gain_db out of crisp intelligible window (-7..-3 dB): {:.2}",
            p.gain_db
        );
    }
    for stop in ["p", "t", "k"] {
        let p = fitted.phones.get(stop).expect("plosive");
        assert!(
            (-5.5..=-1.0).contains(&p.gain_db) && p.burst_duration_ms <= 16.5,
            "plosive /{stop}/ should be crisp and audible: gain={:.2} dB, burst={:.1} ms",
            p.gain_db,
            p.burst_duration_ms
        );
    }

    // Check unobserved cross-lingual phones (e.g. English /T/ and Spanish /rr/) are projected.
    for unobserved in ["T", "D", "rr", "x"] {
        let p = fitted
            .phones
            .get(unobserved)
            .expect("unobserved cross-lingual phone must be projected");
        assert!(!p.observed);
    }

    // Check exported model synthesizes cleanly in EN, JA, and ES through ms_engine.
    let fitted_arc = Arc::new(fitted);
    let params = ProsodyParams::resolve(&fitted_arc, Some("neutral"), &ProsodyOverrides::default())
        .expect("neutral");
    for (lang, text) in [
        (Language::En, "System online and ready."),
        (Language::Ja, "システム きどう かんりょう。"),
        (Language::Es, "Hola mundo, sistema listo."),
    ] {
        let mut stream =
            synthesize_text(Arc::clone(&fitted_arc), text, lang, params.clone()).expect("synth");
        let mut frame = vec![0.0_f32; stream.frame_samples()];
        let mut sum_sq = 0.0_f64;
        let mut count = 0usize;
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            for &s in &frame[..n] {
                assert!(s.is_finite());
                sum_sq += f64::from(s) * f64::from(s);
            }
            count += n;
        }
        let rms = (sum_sq / count.max(1) as f64).sqrt();
        assert!(rms > 0.02, "exported model silent in {lang:?}: rms={rms}");
    }

    // Also verify atomic cancellation flag aborts cleanly.
    let cancel = AtomicBool::new(true);
    let err = run_all_stages(&dir, &cfg, Some(&cancel));
    assert!(err.is_err(), "pre-set cancel flag must abort pipeline");

    let _ = fs::remove_dir_all(&dir);
}

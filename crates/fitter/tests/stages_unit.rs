//! Milestone 3.1 unit tests for Stage 1 (native corpus validation, WAV reading,
//! windowed-sinc resampling, conditioning) and Stage 2 (boundary/burst refinement & user locks).

use std::f32::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use ms_fitter::align::{refine_clip_segments, run_stage2};
use ms_fitter::analyze::{
    estimate_5band_aperiodicity, estimate_f0_yin, extract_frame_lsp, load_stage3_features,
    run_stage3,
};
use ms_fitter::corpus::{
    condition_audio, read_mono_wav, resample_windowed_sinc, run_stage1, write_pcm16_wav,
    CorpusClip, CorpusManifest, CorpusSegment,
};
use ms_engine::dsp::{lsp_to_lpc, poles_to_lsp};
use ms_engine::Language;

fn temp_project_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ms_fitter_{tag}_{nanos}"));
    fs::create_dir_all(dir.join("wav")).expect("create temp project dir");
    dir
}

fn write_wav_24bit_mono(path: &std::path::Path, sr: u32, samples: &[f32]) {
    let data_bytes = (samples.len() * 3) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 3).to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
        out.push((q & 0xFF) as u8);
        out.push(((q >> 8) & 0xFF) as u8);
        out.push(((q >> 16) & 0xFF) as u8);
    }
    fs::write(path, out).expect("write 24-bit wav");
}

fn write_wav_f32_mono_with_junk_chunk(path: &std::path::Path, sr: u32, samples: &[f32]) {
    let data_bytes = (samples.len() * 4) as u32;
    let junk_payload = b"metadata";
    let riff_size = 4 + (8 + 16) + (8 + junk_payload.len() as u32) + (8 + data_bytes);
    let mut out = Vec::with_capacity(8 + riff_size as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sr.to_le_bytes());
    out.extend_from_slice(&(sr * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"JUNK");
    out.extend_from_slice(&(junk_payload.len() as u32).to_le_bytes());
    out.extend_from_slice(junk_payload);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, out).expect("write f32 wav");
}

#[test]
fn wav_reader_supports_16bit_24bit_and_32bit_float_mono() {
    let dir = temp_project_dir("wav_formats");
    let sr = 24_000u32;
    let src: Vec<f32> = (0..1200)
        .map(|i| 0.45 * (2.0 * PI * 440.0 * i as f32 / sr as f32).sin())
        .collect();

    let p16 = dir.join("wav/s16.wav");
    write_pcm16_wav(&p16, sr, &src).expect("write 16-bit");
    let (r16_sr, r16) = read_mono_wav(&p16).expect("read 16-bit");
    assert_eq!(r16_sr, sr);
    assert_eq!(r16.len(), src.len());
    let max_err16 = src
        .iter()
        .zip(&r16)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err16 < 1e-4, "16-bit error={max_err16}");

    let p24 = dir.join("wav/s24.wav");
    write_wav_24bit_mono(&p24, sr, &src);
    let (r24_sr, r24) = read_mono_wav(&p24).expect("read 24-bit");
    assert_eq!(r24_sr, sr);
    let max_err24 = src
        .iter()
        .zip(&r24)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err24 < 1e-5, "24-bit error={max_err24}");

    let pf32 = dir.join("wav/f32.wav");
    write_wav_f32_mono_with_junk_chunk(&pf32, 44_100, &src);
    let (rf_sr, rf) = read_mono_wav(&pf32).expect("read 32f with JUNK");
    assert_eq!(rf_sr, 44_100);
    assert_eq!(rf.len(), src.len());
    let max_errf = src
        .iter()
        .zip(&rf)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_errf < 1e-6, "32f error={max_errf}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn windowed_sinc_resampler_preserves_tone_and_rejects_aliasing_from_44100_to_24000() {
    let src_sr = 44_100u32;
    let dst_sr = 24_000u32;
    let n_src = (src_sr / 2) as usize; // 500 ms
    // Mix an in-band tone (1000 Hz) and an above-target-Nyquist tone (15000 Hz).
    let src: Vec<f32> = (0..n_src)
        .map(|i| {
            let t = i as f32 / src_sr as f32;
            0.5 * (2.0 * PI * 1000.0 * t).sin() + 0.5 * (2.0 * PI * 15_000.0 * t).sin()
        })
        .collect();

    let dst = resample_windowed_sinc(&src, src_sr, dst_sr);
    let expected_len = ((n_src as f64) * (dst_sr as f64) / (src_sr as f64)).round() as usize;
    assert!((dst.len() as isize - expected_len as isize).abs() <= 2);

    // Measure DFT power at 1000 Hz (in-band) vs 9000 Hz (where 15 kHz would alias at 24 kHz!).
    let steady = &dst[2400..9600];
    let tone_mag = |freq_hz: f32| -> f32 {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (i, &x) in steady.iter().enumerate() {
            let ang = 2.0 * std::f64::consts::PI * (freq_hz as f64) * (i as f64) / (dst_sr as f64);
            re += (x as f64) * ang.cos();
            im -= (x as f64) * ang.sin();
        }
        ((re * re + im * im).sqrt() * 2.0 / steady.len() as f64) as f32
    };

    let mag_1k = tone_mag(1000.0);
    let mag_alias_9k = tone_mag(9000.0);
    assert!(
        (mag_1k - 0.5).abs() < 0.03,
        "in-band 1 kHz tone distorted: mag={mag_1k}"
    );
    assert!(
        mag_alias_9k < 0.01,
        "anti-aliasing failed: 15 kHz aliased to 9 kHz with mag={mag_alias_9k}"
    );
}

#[test]
fn condition_audio_removes_dc_normalizes_to_minus_1dbfs_and_flags_clipping() {
    let sr = 24_000u32;
    let mut pcm: Vec<f32> = (0..4800)
        .map(|i| 0.12 + 0.25 * (2.0 * PI * 277.36 * i as f32 / sr as f32).sin())
        .collect();
    let stats = condition_audio(&mut pcm, sr);
    let dc_after = pcm.iter().sum::<f32>() / pcm.len() as f32;
    let peak_after = pcm.iter().fold(0.0_f32, |a, &x| a.max(x.abs()));
    assert!(dc_after.abs() < 1e-4, "DC not removed: {dc_after}");
    let target_peak = 10.0_f32.powf(-1.0 / 20.0);
    assert!(
        (peak_after - target_peak).abs() < 0.01,
        "expected peak ~{target_peak:.4}, got {peak_after:.4}"
    );
    assert!(stats.norm_gain_db > 10.0, "expected positive norm_gain_db, got {}", stats.norm_gain_db);
    assert!(stats.clipped_ratio < 1e-4);

    // Clipped signal must flag clipped_ratio > 0.005.
    let mut clipped: Vec<f32> = (0..2400)
        .map(|i| (2.5 * (2.0 * PI * 300.0 * i as f32 / sr as f32).sin()).clamp(-1.0, 1.0))
        .collect();
    let clip_stats = condition_audio(&mut clipped, sr);
    assert!(
        clip_stats.clipped_ratio > 0.05,
        "expected clipping detection, got {}",
        clip_stats.clipped_ratio
    );
}

#[test]
fn stage1_validates_corpus_and_rejects_invalid_manifests_cleanly() {
    let dir = temp_project_dir("stage1_validate");
    let sr = 24_000u32;
    let pcm: Vec<f32> = (0..7200)
        .map(|i| 0.35 * (2.0 * PI * 277.36 * i as f32 / sr as f32).sin())
        .collect();
    write_pcm16_wav(&dir.join("wav/a.wav"), sr, &pcm).expect("write wav");

    // 1. Bad phone symbol -> typed error.
    let bad_phone = CorpusManifest {
        format: "ms_corpus".to_owned(),
        version: 1,
        base_lang: Language::Ja,
        sample_rate: 24_000,
        clips: vec![CorpusClip {
            id: "c1".to_owned(),
            wav: "wav/a.wav".to_owned(),
            segments: vec![CorpusSegment {
                phone: "NOT_A_PHONE".to_owned(),
                start_ms: 0.0,
                end_ms: 250.0,
                steady_start_ms: None,
                steady_end_ms: None,
                user_locked: false,
            }],
        }],
    };
    fs::write(
        dir.join("corpus.json"),
        serde_json::to_string_pretty(&bad_phone).unwrap(),
    )
    .unwrap();
    assert!(run_stage1(&dir).is_err());

    // 2. Inverted timestamp -> typed error.
    let mut bad_time = bad_phone.clone();
    bad_time.clips[0].segments[0].phone = "a".to_owned();
    bad_time.clips[0].segments[0].start_ms = 200.0;
    bad_time.clips[0].segments[0].end_ms = 100.0;
    fs::write(
        dir.join("corpus.json"),
        serde_json::to_string_pretty(&bad_time).unwrap(),
    )
    .unwrap();
    assert!(run_stage1(&dir).is_err());

    // 3. Valid corpus -> succeeds and writes stage1_manifest.json + project.json + cache.
    let mut valid = bad_time;
    valid.clips[0].segments[0].start_ms = 20.0;
    valid.clips[0].segments[0].end_ms = 260.0;
    fs::write(
        dir.join("corpus.json"),
        serde_json::to_string_pretty(&valid).unwrap(),
    )
    .unwrap();
    let manifest = run_stage1(&dir).expect("stage1 valid");
    assert_eq!(manifest.clips.len(), 1);
    assert!(dir.join("stage1_manifest.json").is_file());
    assert!(dir.join("project.json").is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stage2_locates_plosive_burst_peak_and_preserves_user_locked_boundaries() {
    let dir = temp_project_dir("stage2_align");
    let sr = 24_000usize;
    // Build a 300 ms clip:
    //   0..90 ms: silence (plosive closure)
    //  90..108 ms: sharp high-freq plosive /t/ burst
    // 108..260 ms: steady /a/ vowel (277 Hz)
    // 260..300 ms: trailing silence
    let mut pcm = vec![0.0_f32; (sr * 300) / 1000];
    let mut rng = 0x1234_5678u32;
    for i in (sr * 90 / 1000)..(sr * 108 / 1000) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let noise = ((rng as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        pcm[i] = 0.45 * noise;
    }
    for i in (sr * 108 / 1000)..(sr * 260 / 1000) {
        let t = i as f32 / sr as f32;
        pcm[i] = 0.55 * (2.0 * PI * 277.36 * t).sin();
    }

    write_pcm16_wav(&dir.join("wav/ta.wav"), sr as u32, &pcm).expect("write ta.wav");

    let corpus = CorpusManifest {
        format: "ms_corpus".to_owned(),
        version: 1,
        base_lang: Language::Ja,
        sample_rate: 24_000,
        clips: vec![CorpusClip {
            id: "ta".to_owned(),
            wav: "wav/ta.wav".to_owned(),
            segments: vec![
                CorpusSegment {
                    phone: "t".to_owned(),
                    start_ms: 20.0,
                    end_ms: 112.0,
                    steady_start_ms: None,
                    steady_end_ms: None,
                    user_locked: false,
                },
                CorpusSegment {
                    phone: "a".to_owned(),
                    start_ms: 112.0,
                    end_ms: 280.0,
                    steady_start_ms: Some(150.0),
                    steady_end_ms: Some(230.0),
                    user_locked: true,
                },
            ],
        }],
    };
    fs::write(
        dir.join("corpus.json"),
        serde_json::to_string_pretty(&corpus).unwrap(),
    )
    .unwrap();

    run_stage1(&dir).expect("stage1");
    let stage2 = run_stage2(&dir).expect("stage2");
    assert_eq!(stage2.clips.len(), 1);
    let segs = &stage2.clips[0].segments;
    assert_eq!(segs.len(), 2);

    // Plosive /t/: burst peak must be detected around 90..108 ms (NOT the silent closure midpoint ~65 ms).
    let t_seg = &segs[0];
    let burst_ms = t_seg.burst_peak_ms.expect("plosive must report burst_peak_ms");
    assert!(
        (85.0..=112.0).contains(&burst_ms),
        "expected /t/ burst peak in 85..112 ms, got {burst_ms:.1} ms"
    );
    assert!(
        t_seg.steady_start_ms >= 80.0 && t_seg.steady_end_ms <= 115.0,
        "plosive steady analysis window must focus on burst, got {:.1}..{:.1} ms",
        t_seg.steady_start_ms,
        t_seg.steady_end_ms
    );

    // Locked /a/: exact user bounds must be preserved verbatim.
    let a_seg = &segs[1];
    assert!(a_seg.user_locked);
    assert!((a_seg.onset_ms - 112.0).abs() < 1e-3);
    assert!((a_seg.release_ms - 280.0).abs() < 1e-3);
    assert!((a_seg.steady_start_ms - 150.0).abs() < 1e-3);
    assert!((a_seg.steady_end_ms - 230.0).abs() < 1e-3);

    // Direct helper check on refine_clip_segments.
    let direct = refine_clip_segments(&pcm, sr as u32, &corpus.clips[0].segments);
    assert_eq!(direct.len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn yin_f0_recovers_low_rei_and_high_pitch_and_rejects_noise() {
    let sr = 24_000u32;
    let win = 1024usize;
    for &target_f0 in &[120.0_f32, 277.36_f32, 480.0_f32] {
        // Multi-harmonic voiced signal (like Adachi Rei additive synthesis).
        let frame: Vec<f32> = (0..win)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let mut v = 0.0_f32;
                for h in 1..=6 {
                    v += (2.0 * PI * target_f0 * h as f32 * t).sin() / (h as f32);
                }
                v * 0.4
            })
            .collect();
        let (f0, periodicity, voiced) = estimate_f0_yin(&frame, sr);
        assert!(voiced, "expected voiced at {target_f0} Hz (periodicity={periodicity})");
        assert!(
            (f0 - target_f0).abs() < 1.5,
            "YIN F0 mismatch for {target_f0} Hz: got {f0:.2} Hz (periodicity={periodicity:.3})"
        );
    }

    // White noise must be classified as unvoiced.
    let mut rng = 0x9E37_79B9u32;
    let noise: Vec<f32> = (0..win)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            ((rng as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        })
        .collect();
    let (_, _, voiced_noise) = estimate_f0_yin(&noise, sr);
    assert!(!voiced_noise, "white noise must be unvoiced");
}

#[test]
fn true_envelope_lpc_lsp_recovers_rei_style_deep_canyon_vowel_at_277hz() {
    let sr = 24_000u32;
    let order = 24usize;
    // Adachi Rei-style /i/: low F1 (310 Hz), deep canyon in 1..2.5 kHz, bright F2/F3 (2900/3700 Hz).
    let poles = [
        (310.0_f32, 65.0_f32),
        (2900.0, 110.0),
        (3700.0, 140.0),
        (4600.0, 180.0),
    ];
    let mut gt_lsp = [0.0_f32; 24];
    poles_to_lsp(&poles, sr, order, &mut gt_lsp);
    let mut gt_a = [0.0_f32; 24];
    lsp_to_lpc(&gt_lsp, &mut gt_a);

    // Excite 1 / A_gt(z) with a pure harmonic pulse train at F0 = 277.36 Hz (no noise).
    let n = 2048usize;
    let f0 = 277.36_f32;
    let mut y = vec![0.0_f32; n];
    for i in 0..n {
        let t = i as f32 / sr as f32;
        let mut exc = 0.0_f32;
        let max_h = ((sr as f32 * 0.45) / f0) as usize;
        for h in 1..=max_h {
            exc += (2.0 * PI * f0 * h as f32 * t).cos();
        }
        exc /= (max_h as f32).sqrt();
        let mut val = exc;
        for k in 0..order {
            if i > k {
                val -= gt_a[k] * y[i - 1 - k];
            }
        }
        y[i] = val;
    }

    let frame = &y[n - 960..n];
    let est_lsp = extract_frame_lsp(frame, sr, order, Some(f0), 0.0);
    assert_eq!(est_lsp.len(), order);
    assert!(est_lsp.windows(2).all(|w| w[0] < w[1] && w[0] > 0.0 && w[1] < PI));

    // Compare ground-truth vs recovered LPC log-magnitude spectral envelopes across 200..6000 Hz.
    let mut est_a = [0.0_f32; 24];
    lsp_to_lpc(&est_lsp, &mut est_a);

    let eval_db = |a: &[f32], freq_hz: f32| -> f32 {
        let w = 2.0 * PI * freq_hz / sr as f32;
        let mut re = 1.0_f32;
        let mut im = 0.0_f32;
        for (k, &ak) in a.iter().enumerate() {
            let ang = w * (k + 1) as f32;
            re += ak * ang.cos();
            im -= ak * ang.sin();
        }
        -10.0 * (re * re + im * im).max(1e-12).log10()
    };

    // Mean-normalize both curves (overall gain is stored separately in gain_db) and compute LSD.
    let freqs: Vec<f32> = (200..=6000).step_by(50).map(|f| f as f32).collect();
    let gt_vals: Vec<f32> = freqs.iter().map(|&f| eval_db(&gt_a, f)).collect();
    let est_vals: Vec<f32> = freqs.iter().map(|&f| eval_db(&est_a, f)).collect();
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
    let lsd_db = mse.sqrt();
    assert!(
        lsd_db < 3.0,
        "True Envelope LPC->LSP LSD too high on 277 Hz Rei-style /i/: {lsd_db:.2} dB"
    );
}

#[test]
fn five_band_aperiodicity_separates_pure_harmonics_noise_and_mixed_excitation() {
    let sr = 24_000u32;
    let win = 960usize;
    let f0 = 277.36_f32;

    // 1. Pure additive harmonics (Adachi Rei vowel) -> near-zero aperiodicity in all voiced bands.
    let pure_harm: Vec<f32> = (0..win)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let mut v = 0.0_f32;
            let max_h = ((sr as f32 * 0.45) / f0) as usize;
            for h in 1..=max_h {
                v += (2.0 * PI * f0 * h as f32 * t).sin();
            }
            v / (max_h as f32).sqrt()
        })
        .collect();
    let ap_harm = estimate_5band_aperiodicity(&pure_harm, sr, Some(f0));
    for (b, &ap) in ap_harm.iter().enumerate() {
        assert!(
            ap < 0.08,
            "pure harmonic band {b} must have low aperiodicity (< 0.08), got {ap:.3}"
        );
    }

    // 2. Unvoiced broadband noise -> high aperiodicity across all 5 bands.
    let mut rng = 0xCAFE_1234u32;
    let noise: Vec<f32> = (0..win)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            ((rng as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        })
        .collect();
    let ap_noise = estimate_5band_aperiodicity(&noise, sr, None);
    for (b, &ap) in ap_noise.iter().enumerate() {
        assert!(ap > 0.90, "unvoiced band {b} expected > 0.90, got {ap:.3}");
    }

    // 3. Voiced fricative (harmonics below 2 kHz + high-passed noise above 3.5 kHz).
    let mut mixed = vec![0.0_f32; win];
    let mut prev_n = 0.0_f32;
    for i in 0..win {
        let t = i as f32 / sr as f32;
        let mut h_sum = 0.0_f32;
        for h in 1..=6 {
            h_sum += (2.0 * PI * f0 * h as f32 * t).sin();
        }
        // Simple high-pass difference of white noise for upper bands.
        let hp = noise[i] - prev_n;
        prev_n = noise[i];
        mixed[i] = 0.35 * h_sum + 0.45 * hp;
    }
    let ap_mixed = estimate_5band_aperiodicity(&mixed, sr, Some(f0));
    assert!(
        ap_mixed[0] < 0.20,
        "voiced fricative Band 0 should be periodic (< 0.20), got {:.3}",
        ap_mixed[0]
    );
    assert!(
        ap_mixed[3] > 0.65 && ap_mixed[4] > 0.65,
        "voiced fricative upper bands should be aperiodic (> 0.65), got {:?}",
        ap_mixed
    );
}

#[test]
fn stage3_writes_and_reads_stage3_features_bin_checkpoint() {
    let dir = temp_project_dir("stage3_checkpoint");
    let sr = 24_000u32;
    let pcm: Vec<f32> = (0..7200)
        .map(|i| {
            let t = i as f32 / sr as f32;
            0.35 * (2.0 * PI * 277.36 * t).sin() + 0.20 * (2.0 * PI * 554.72 * t).sin()
        })
        .collect();
    write_pcm16_wav(&dir.join("wav/a.wav"), sr, &pcm).expect("write wav");

    let corpus = CorpusManifest {
        format: "ms_corpus".to_owned(),
        version: 1,
        base_lang: Language::Ja,
        sample_rate: sr,
        clips: vec![CorpusClip {
            id: "a_clip".to_owned(),
            wav: "wav/a.wav".to_owned(),
            segments: vec![CorpusSegment {
                phone: "a".to_owned(),
                start_ms: 10.0,
                end_ms: 280.0,
                steady_start_ms: None,
                steady_end_ms: None,
                user_locked: false,
            }],
        }],
    };
    fs::write(
        dir.join("corpus.json"),
        serde_json::to_string_pretty(&corpus).unwrap(),
    )
    .unwrap();

    run_stage1(&dir).expect("stage1");
    run_stage2(&dir).expect("stage2");
    let summary = run_stage3(&dir).expect("stage3");
    assert_eq!(summary.clips.len(), 1);
    assert!(summary.clips[0].frames.len() >= 45);
    assert!(dir.join("stage3_features.bin").is_file());

    let loaded = load_stage3_features(&dir).expect("reload stage3_features.bin");
    assert_eq!(loaded.sample_rate, sr);
    assert_eq!(loaded.lsp_order, 24);
    assert_eq!(loaded.clips.len(), 1);
    assert_eq!(loaded.clips[0].frames.len(), summary.clips[0].frames.len());
    // Median voiced F0 should match 277.36 Hz closely.
    let mut voiced_f0: Vec<f32> = loaded.clips[0]
        .frames
        .iter()
        .filter(|f| f.voiced && f.f0_hz > 0.0)
        .map(|f| f.f0_hz)
        .collect();
    assert!(!voiced_f0.is_empty());
    voiced_f0.sort_by(|a, b| a.total_cmp(b));
    let med = voiced_f0[voiced_f0.len() / 2];
    assert!((med - 277.36).abs() < 2.0, "expected ~277.36 Hz, got {med:.2}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn aperiodicity_stays_pure_in_high_bands_even_with_f0_drift() {
    let sr = 24_000u32;
    let f0 = 277.36_f32;
    let frame: Vec<f32> = (0..960)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let mut s = 0.0_f32;
            for h in 1..=35 {
                let fh = h as f32 * f0;
                if fh < 10_500.0 {
                    s += (2.0 * PI * fh * t).sin() / (h as f32).sqrt();
                }
            }
            s * 0.15
        })
        .collect();

    // Pass a deliberately drifted F0 (+1.8%) that breaks fixed-grid phase trough detectors at h >= 18.
    let ap = estimate_5band_aperiodicity(&frame, sr, Some(f0 * 1.018));
    for (b, &v) in ap.iter().enumerate() {
        assert!(
            v < 0.08,
            "pure harmonic stack with +1.8% F0 drift misclassified as noisy in band {b}: ap={ap:?}"
        );
    }
}

#[test]
fn source_character_distinguishes_odd_heavy_and_bright_signals() {
    use ms_fitter::analyze::{analyze_clip_pcm, estimate_source_character};

    let sr = 24_000u32;
    let f0 = 277.36_f32;
    let make_clip = |odd_only: bool| -> Vec<f32> {
        (0..7200)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let mut s = 0.0_f32;
                for h in 1..=32 {
                    if odd_only && h % 2 == 0 {
                        continue;
                    }
                    let fh = h as f32 * f0;
                    if fh < 10_500.0 {
                        s += (2.0 * PI * fh * t).sin();
                    }
                }
                s * 0.08
            })
            .collect()
    };

    let saw_feat = analyze_clip_pcm("saw", &make_clip(false), sr, 24, 0.80);
    let odd_feat = analyze_clip_pcm("odd", &make_clip(true), sr, 24, 0.80);

    let saw_raw = make_clip(false);
    let odd_raw = make_clip(true);
    let saw_sc = estimate_source_character(&[("saw", saw_raw.as_slice(), &saw_feat)], sr);
    let odd_sc = estimate_source_character(&[("odd", odd_raw.as_slice(), &odd_feat)], sr);
    let odd_voiced = odd_feat.frames.iter().filter(|f| f.voiced).count();
    let odd_f0 = odd_feat.frames.iter().find(|f| f.voiced).map(|f| f.f0_hz);

    assert!(
        odd_sc.odd_even_balance > saw_sc.odd_even_balance + 0.30,
        "expected odd-harmonic clip to yield higher odd_even_balance (odd={odd_sc:?} voiced={odd_voiced} f0={odd_f0:?} vs saw={saw_sc:?})"
    );
    assert!(
        saw_sc.harmonic_tilt > 0.0,
        "expected flat bright harmonic stack to yield positive harmonic_tilt, got {:.3}",
        saw_sc.harmonic_tilt
    );
}

//! RFC 7845 progressive Ogg Opus muxer unit & round-trip decode tests (`REQ-08`, `NFR-06`).

use std::sync::Arc;

use mousiki::{Channels, Decoder};
use ms_engine::{synthesize_text, Language, ProsodyOverrides, ProsodyParams, VoiceModel};
use ms_server::opus::{ogg_crc32, parse_ogg_pages, ProgressiveOggOpusEncoder};

const STARTER_MODEL_JSON: &str = include_str!("../../../voices/mech_starter.msv.json");

#[test]
fn ogg_crc32_matches_known_rfc3533_polynomial() {
    // Ogg CRC32 (poly 0x04C11DB7, MSB-first, init=0, no final xor).
    assert_eq!(ogg_crc32(&[]), 0);
    // Single byte 0x01 -> polynomial 0x04C11DB7.
    assert_eq!(ogg_crc32(&[0x01]), 0x04C1_1DB7);
}

#[test]
fn progressive_ogg_opus_produces_valid_rfc7845_headers_pages_and_decodes_cleanly() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::resolve(&model, Some("robotic"), &ProsodyOverrides::default())
        .expect("robotic");
    let mut stream = synthesize_text(
        Arc::clone(&model),
        "System online. Ready for progressive streaming.",
        Language::En,
        params,
    )
    .expect("synth");

    let mut enc = ProgressiveOggOpusEncoder::new(stream.sample_rate(), 0x1234_5678)
        .expect("opus encoder init");

    let mut wire = Vec::new();
    // Headers flush immediately before any audio frames.
    let headers = enc.take_header_pages();
    assert!(!headers.is_empty());
    wire.extend_from_slice(&headers);

    let mut frame = vec![0.0_f32; stream.frame_samples()];
    let mut input_pcm = Vec::new();
    let mut page_count_during_first_10 = 0usize;
    let mut frame_idx = 0usize;
    let mut total_pcm_samples = 0usize;

    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        if n == 0 {
            break;
        }
        input_pcm.extend_from_slice(&frame[..n]);
        total_pcm_samples += n;
        if let Some(page) = enc.push_frame(&frame[..n]).expect("encode frame") {
            if frame_idx < 10 {
                page_count_during_first_10 += 1;
            }
            wire.extend_from_slice(&page);
        }
        frame_idx += 1;
    }

    // First 200 ms (10 x 20 ms frames) must flush 1 packet per page for low TTFC.
    assert_eq!(page_count_during_first_10, 10);

    let final_pages = enc.finish().expect("finish eos");
    assert!(!final_pages.is_empty());
    wire.extend_from_slice(&final_pages);

    // Parse every Ogg page and verify CRC32, BOS/EOS flags, sequence numbers, and granules.
    let pages = parse_ogg_pages(&wire).expect("valid Ogg stream with valid CRC32s");
    assert!(pages.len() >= 14, "expected >= 14 Ogg pages, got {}", pages.len());

    // Page 0: BOS OpusHead (19 bytes).
    assert_eq!(pages[0].header_type, 0x02);
    assert_eq!(pages[0].granule_position, 0);
    assert_eq!(pages[0].sequence, 0);
    assert_eq!(pages[0].packets.len(), 1);
    let head = &pages[0].packets[0];
    assert_eq!(head.len(), 19);
    assert_eq!(&head[0..8], b"OpusHead");
    assert_eq!(head[8], 1); // version
    assert_eq!(head[9], 1); // mono
    let pre_skip = u16::from_le_bytes([head[10], head[11]]) as u64;
    assert!(pre_skip > 0 && pre_skip < 1000, "unexpected pre_skip={pre_skip}");
    let sr = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
    assert_eq!(sr, 24_000);

    // Page 1: OpusTags.
    assert_eq!(pages[1].header_type, 0x00);
    assert_eq!(pages[1].granule_position, 0);
    assert_eq!(pages[1].sequence, 1);
    assert!(pages[1].packets[0].starts_with(b"OpusTags"));

    // Startup audio pages (pages 2..12): 1 packet per page.
    for p in &pages[2..12] {
        assert_eq!(p.packets.len(), 1, "startup pages must carry 1 packet/page");
    }
    // Steady audio page: 2 packets per page.
    assert_eq!(pages[12].packets.len(), 2, "steady pages must pack 2 packets/page");

    // Monotonic granules + exact trimmed EOS granule.
    let mut prev_g = 0u64;
    for (idx, p) in pages.iter().enumerate() {
        assert_eq!(p.sequence, idx as u32);
        if idx >= 2 {
            assert!(p.granule_position > prev_g, "non-monotonic granule at page {idx}");
            prev_g = p.granule_position;
        }
    }
    let last = pages.last().expect("last page");
    assert_eq!(last.header_type & 0x04, 0x04, "last page must carry EOS flag");
    let expected_eos_granule = pre_skip + (total_pcm_samples as u64) * 2; // 24 kHz -> 48 kHz granule
    assert_eq!(last.granule_position, expected_eos_granule);

    // Decode every audio Opus packet back to f32 PCM using mousiki::Decoder.
    let mut dec = Decoder::new(24_000, Channels::Mono).expect("decoder init");
    let mut decoded = Vec::new();
    let mut dec_buf = vec![0.0_f32; 960];
    for p in &pages[2..] {
        for pkt in &p.packets {
            let n = dec
                .decode_float(pkt, &mut dec_buf, false)
                .expect("Opus packet must decode cleanly");
            assert_eq!(n, 480);
            decoded.extend_from_slice(&dec_buf[..n]);
        }
    }

    assert!(decoded.iter().all(|s| s.is_finite()));
    let in_rms =
        (input_pcm.iter().map(|&s| s * s).sum::<f32>() / input_pcm.len() as f32).sqrt();
    let skip_24k = (pre_skip / 2) as usize;
    let trimmed_dec = &decoded[skip_24k..(skip_24k + input_pcm.len()).min(decoded.len())];
    let dec_rms =
        (trimmed_dec.iter().map(|&s| s * s).sum::<f32>() / trimmed_dec.len() as f32).sqrt();
    let dec_peak = trimmed_dec.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
    let rms_diff_db = 20.0 * (dec_rms / in_rms.max(1e-6)).log10();
    assert!(dec_rms > 0.03, "expected audible decoded PCM, got rms={dec_rms}");
    assert!(
        rms_diff_db.abs() < 1.0,
        "decoded Opus RMS drifted by {rms_diff_db:.2} dB (in={in_rms:.4}, out={dec_rms:.4})"
    );
    assert!(dec_peak < 0.98, "decoded Opus clipped unexpectedly: peak={dec_peak:.4}");
}

#[test]
fn partial_trailing_frames_and_48k_preserve_exact_eos_granules() {
    for &(sr, total_samples) in &[
        (24_000u32, 480 * 11 + 100),
        (24_000u32, 480 * 11 + 420),
        (24_000u32, 480 * 12 + 420),
        (48_000u32, 960 * 11 + 700),
    ] {
        let mut enc = ProgressiveOggOpusEncoder::new(sr, 0xCAFE_BABE).expect("encoder");
        let pre_skip = enc.pre_skip() as u64;
        let mut wire = enc.take_header_pages();
        let frame_len = (sr / 50) as usize;
        let mut produced = 0usize;
        while produced < total_samples {
            let chunk = (total_samples - produced).min(frame_len);
            let pcm: Vec<f32> = (0..chunk)
                .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 330.0 * (produced + i) as f32 / sr as f32).sin())
                .collect();
            if let Some(p) = enc.push_frame(&pcm).expect("push") {
                wire.extend_from_slice(&p);
            }
            produced += chunk;
        }
        wire.extend_from_slice(&enc.finish().expect("finish"));

        let pages = parse_ogg_pages(&wire).expect("valid Ogg stream");
        let last = pages.last().expect("eos page");
        assert_eq!(last.header_type & 0x04, 0x04);
        let scale = (48_000 / sr) as u64;
        assert_eq!(last.granule_position, pre_skip + (total_samples as u64) * scale);
        // Verify previous page granule is strictly smaller than EOS granule.
        let prev = &pages[pages.len() - 2];
        assert!(last.granule_position > prev.granule_position);
    }
}

#[test]
fn parse_ogg_pages_rejects_corrupted_crc_and_encoder_rejects_bad_sample_rate() {
    assert!(ProgressiveOggOpusEncoder::new(16_000, 1).is_err());

    let mut enc = ProgressiveOggOpusEncoder::new(24_000, 42).expect("enc");
    let mut wire = enc.take_header_pages();
    wire.extend_from_slice(&enc.finish().expect("finish"));
    // Flip a byte inside the OpusHead payload.
    wire[30] ^= 0xFF;
    let err = parse_ogg_pages(&wire).expect_err("corrupted CRC must be rejected");
    assert!(err.contains("CRC32 mismatch"), "unexpected error: {err}");
}

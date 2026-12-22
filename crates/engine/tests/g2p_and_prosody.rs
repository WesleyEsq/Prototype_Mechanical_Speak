//! Multilingual G2P, prosody planning, and end-to-end text-to-PCM tests (`REQ-01`, `REQ-03`, `NFR-05`, `NFR-06`).

use std::sync::Arc;

use ms_engine::g2p::{text_to_tokens, Boundary, Stress};
use ms_engine::prosody::plan_prosody;
use ms_engine::{
    synthesize_text, EngineError, Language, PhoneId, ProsodyOverrides, ProsodyParams, VoiceModel,
};

const STARTER_MODEL_JSON: &str = include_str!("../../../voices/mech_starter.msv.json");

#[test]
fn english_g2p_handles_lexicon_numbers_punctuation_and_oov() {
    let tokens = text_to_tokens("System online. Ready 24?", Language::En).expect("en g2p");
    assert!(!tokens.is_empty());

    let syms: Vec<&str> = tokens.iter().map(|t| t.phone.as_symbol()).collect();
    // "system" -> s I s t @ m, "online" -> A n l aI n
    assert!(syms.contains(&"s") && syms.contains(&"aI"), "unexpected syms: {syms:?}");
    // Number "24" expanded to words (twenty four -> contains t, w, f, O).
    assert!(syms.contains(&"f"), "expected number expansion in {syms:?}");
    // Statement and question boundaries preserved.
    assert!(tokens.iter().any(|t| t.boundary_after == Boundary::Statement));
    assert_eq!(
        tokens.last().expect("non-empty").boundary_after,
        Boundary::Question
    );
    // Primary stress assigned.
    assert!(tokens.iter().any(|t| t.stress == Stress::Primary));

    // OOV word falls back deterministically via LTS without panicking.
    let oov = text_to_tokens("blorptastic", Language::En).expect("oov g2p");
    assert!(oov.len() >= 6);
    assert!(oov.iter().any(|t| t.phone == PhoneId::from_symbol("b").expect("b")));

    // Empty / whitespace / punctuation-only text returns typed InvalidParam (zero panics).
    assert!(matches!(
        text_to_tokens("   !!!  ", Language::En),
        Err(EngineError::InvalidParam(_))
    ));
}

#[test]
fn japanese_g2p_handles_kana_romaji_allophones_and_hl_accent() {
    // Hiragana: こんにちは -> k o N\ n i tS i w a (or h a -> w a particle / h a)
    let kana = text_to_tokens("こんにちは。ふじさん、がっこう！", Language::Ja).expect("ja kana");
    let syms: Vec<&str> = kana.iter().map(|t| t.phone.as_symbol()).collect();
    assert!(syms.contains(&"N\\"), "missing moraic N\\ in {syms:?}");
    assert!(syms.contains(&"tS"), "missing tS in {syms:?}");
    assert!(syms.contains(&"p\\"), "missing fu -> p\\ in {syms:?}");
    assert!(syms.contains(&"M"), "missing ja u -> M in {syms:?}");
    assert!(syms.contains(&"Q"), "missing sokuon Q in {syms:?}");

    // Katakana + long vowel + palatal: メカ・ヒーロー
    let kata = text_to_tokens("メカ、ヒーロー", Language::Ja).expect("ja kata");
    let k_syms: Vec<&str> = kata.iter().map(|t| t.phone.as_symbol()).collect();
    assert!(k_syms.contains(&"C"), "missing hi -> C in {k_syms:?}");
    assert!(k_syms.contains(&"4"), "missing r -> 4 in {k_syms:?}");
    assert!(
        kata.iter().any(|t| t.dur_scale_x100 >= 160),
        "expected chōonpu long-vowel stretch in {kata:?}"
    );

    // Romaji fallback works too.
    let romaji = text_to_tokens("konnichiwa, arigato!", Language::Ja).expect("ja romaji");
    let r_syms: Vec<&str> = romaji.iter().map(|t| t.phone.as_symbol()).collect();
    assert!(r_syms.contains(&"tS") && r_syms.contains(&"4"), "romaji syms: {r_syms:?}");

    // H/L pitch accent tags assigned on Japanese tokens.
    assert!(kana.iter().any(|t| t.pitch_high == Some(false)));
    assert!(kana.iter().any(|t| t.pitch_high == Some(true)));
}

#[test]
fn spanish_g2p_handles_orthography_and_accent_stress() {
    let tokens = text_to_tokens("Hola, perro. ¿Cómo estás niño? Chico, queso.", Language::Es)
        .expect("es g2p");
    let syms: Vec<&str> = tokens.iter().map(|t| t.phone.as_symbol()).collect();

    // Silent 'h' in Hola -> starts with 'o', not 'h'.
    assert_eq!(syms[0], "o", "expected silent h in Hola: {syms:?}");
    // Double 'rr' -> trill 'rr', 'ñ' -> 'J', 'ch' -> 'tS', 'qu' -> 'k'.
    assert!(syms.contains(&"rr"), "missing trill rr in {syms:?}");
    assert!(syms.contains(&"J"), "missing ñ -> J in {syms:?}");
    assert!(syms.contains(&"tS"), "missing ch -> tS in {syms:?}");
    assert!(syms.contains(&"k"), "missing qu -> k in {syms:?}");
    assert!(tokens.iter().any(|t| t.boundary_after == Boundary::Question));

    // Single intervocalic 'r' -> tap '4', initial 'r' -> trill 'rr'.
    let r_test = text_to_tokens("rosa pero", Language::Es).expect("es r");
    let r_syms: Vec<&str> = r_test.iter().map(|t| t.phone.as_symbol()).collect();
    assert_eq!(r_syms[0], "rr", "initial r must be trill: {r_syms:?}");
    assert!(r_syms.contains(&"4"), "intervocalic r must be tap 4: {r_syms:?}");
}

#[test]
fn prosody_shapes_question_rise_stress_and_japanese_hl() {
    let model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model");
    let params = ProsodyParams::from_speaker(&model.speaker);

    let stmt_toks = text_to_tokens("System online.", Language::En).expect("stmt");
    let ques_toks = text_to_tokens("System online?", Language::En).expect("ques");
    let stmt_ev = plan_prosody(&stmt_toks, &model, &params);
    let ques_ev = plan_prosody(&ques_toks, &model, &params);

    let last_voiced_f0 = |evs: &[ms_engine::PhoneEvent]| -> f32 {
        evs.iter()
            .rev()
            .find(|e| e.phone != PhoneId::SIL)
            .expect("voiced phone")
            .f0_hz
    };
    assert!(
        last_voiced_f0(&ques_ev) > last_voiced_f0(&stmt_ev) + 25.0,
        "expected question F0 rise over statement: stmt={}, ques={}",
        last_voiced_f0(&stmt_ev),
        last_voiced_f0(&ques_ev)
    );

    // Japanese L-H pitch accent: second mora vowel should be noticeably higher than first mora.
    let ja_toks = text_to_tokens("こんにちは", Language::Ja).expect("ja");
    let ja_ev = plan_prosody(&ja_toks, &model, &params);
    let first_v = ja_ev
        .iter()
        .find(|e| e.phone == PhoneId::from_symbol("o").expect("o"))
        .expect("first vowel o");
    let later_v = ja_ev
        .iter()
        .find(|e| e.phone == PhoneId::from_symbol("i").expect("i"))
        .expect("high mora vowel i");
    assert!(
        later_v.f0_hz > first_v.f0_hz + 15.0,
        "expected Japanese L->H pitch lift: first_o={}, high_i={}",
        first_v.f0_hz,
        later_v.f0_hz
    );
}

#[test]
fn end_to_end_synthesize_text_renders_en_ja_es_cleanly() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::resolve(&model, Some("robotic"), &ProsodyOverrides::default())
        .expect("robotic");

    let cases = [
        (Language::En, "System online. Ready for synthesis!"),
        (Language::Ja, "こんにちは、メカニカルスピークです。"),
        (Language::Es, "Hola mundo. ¿Sistema en línea?"),
    ];

    for (lang, text) in cases {
        let mut stream =
            synthesize_text(Arc::clone(&model), text, lang, params.clone()).expect("synth");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            assert!(n > 0);
            pcm.extend_from_slice(&frame[..n]);
        }

        assert!(pcm.len() > 12_000, "expected >= 0.5s audio for '{text}'");
        assert!(
            pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0),
            "non-finite or clipped sample on '{text}'"
        );
        let rms = (pcm.iter().map(|&s| s * s).sum::<f32>() / (pcm.len() as f32)).sqrt();
        assert!(rms > 0.03, "expected audible speech for '{text}', got rms={rms}");
    }
}

#[test]
fn prosody_f0_contour_is_smooth_without_erratic_jumps() {
    let model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model");
    let params = ProsodyParams::resolve(&model, Some("robotic"), &ProsodyOverrides::default())
        .expect("robotic");

    for (lang, text) in [
        (Language::Es, "Hola mundo. ¿El sistema está listo para hablar?"),
        (Language::En, "Hello world! System online, ready for speech synthesis?"),
    ] {
        let tokens = text_to_tokens(text, lang).expect("g2p");
        let events = plan_prosody(&tokens, &model, &params);
        for pair in events.windows(2) {
            if pair[0].phone == PhoneId::SIL || pair[1].phone == PhoneId::SIL {
                continue;
            }
            let delta_semi = (12.0 * (pair[1].f0_hz / pair[0].f0_hz).log2()).abs();
            assert!(
                delta_semi <= 1.85,
                "abrupt F0 jump ({delta_semi:.2} st) between {:?} ({:.1} Hz) and {:?} ({:.1} Hz) in '{text}'",
                pair[0].phone.as_symbol(),
                pair[0].f0_hz,
                pair[1].phone.as_symbol(),
                pair[1].f0_hz
            );
        }
    }
}

#[test]
fn sibilant_s_stays_crisp_and_balanced_below_vowel_rms() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::resolve(&model, Some("robotic"), &ProsodyOverrides::default())
        .expect("robotic");

    let render_single = |sym: &str| -> f32 {
        let phone = PhoneId::from_symbol(sym).expect("phone");
        let events = vec![ms_engine::PhoneEvent::steady(phone, 160.0, 245.0, 1.0)];
        let mut stream =
            ms_engine::UtteranceStream::new(Arc::clone(&model), events, params.clone()).expect("s");
        let mut pcm = Vec::new();
        let mut frame = [0.0_f32; 480];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            pcm.extend_from_slice(&frame[..n]);
        }
        let steady = &pcm[960..3360];
        (steady.iter().map(|&s| s * s).sum::<f32>() / steady.len() as f32).sqrt()
    };

    let rms_a = render_single("a");
    let rms_s = render_single("s");
    // Natural /s/ should be audible yet clearly below vowel RMS (roughly 0.15x..0.55x of /a/).
    assert!(
        rms_s > 0.10 * rms_a && rms_s < 0.55 * rms_a,
        "unbalanced /s/ vs /a/ RMS: rms_s={rms_s:.4}, rms_a={rms_a:.4} (ratio={:.2})",
        rms_s / rms_a.max(1e-6)
    );

    // Base duration of /s/ should be brisker than full vowels (< 90 ms).
    let s_dur = model.base_duration_ms(PhoneId::from_symbol("s").expect("s"));
    assert!(s_dur <= 85.0, "expected brisk /s/ duration <= 85 ms, got {s_dur}");
}

#[test]
fn english_cmudict_handles_irregular_words_and_stress() {
    let syms_of = |word: &str| -> Vec<&'static str> {
        text_to_tokens(word, Language::En)
            .expect("en g2p")
            .into_iter()
            .map(|t| t.phone.as_symbol())
            .collect()
    };

    // Famous irregular English spellings that rule-based LTS cannot guess:
    assert_eq!(syms_of("colonel"), vec!["k", "3", "n", "@", "l"]);
    assert_eq!(syms_of("choir"), vec!["k", "w", "aI", "3"]);
    assert_eq!(syms_of("island"), vec!["aI", "l", "@", "n", "d"]);
    assert_eq!(syms_of("knight"), vec!["n", "aI", "t"]);
    assert_eq!(syms_of("queue"), vec!["k", "j", "u"]);
    assert_eq!(
        syms_of("psychology"),
        vec!["s", "aI", "k", "A", "l", "@", "dZ", "i"]
    );
    assert_eq!(
        syms_of("wednesday"),
        vec!["w", "E", "n", "z", "d", "i"]
    );
    // Ensure primary stress lands on the right syllable of "psychology" (2nd syllable A).
    let psych = text_to_tokens("psychology", Language::En).expect("psych");
    assert!(
        psych
            .iter()
            .any(|t| t.phone.as_symbol() == "A" && t.stress == Stress::Primary),
        "expected primary stress on /A/ in psychology: {psych:?}"
    );
}

#[test]
fn function_words_are_destressed_in_spanish_and_english() {
    let es = text_to_tokens("el sistema de claridad", Language::Es).expect("es");
    // "el" and "de" are unstressed clitics; "sistema" and "claridad" carry primary stress.
    let el_e = es.iter().find(|t| t.phone.as_symbol() == "e").expect("el");
    assert_eq!(el_e.stress, Stress::Unstressed, "'el' must be unstressed: {es:?}");
    let primary_count = es.iter().filter(|t| t.stress == Stress::Primary).count();
    assert_eq!(primary_count, 2, "expected 2 primary stresses ('sistema', 'claridad'), got {primary_count}: {es:?}");

    let en = text_to_tokens("the system of speech", Language::En).expect("en");
    let primary_en = en.iter().filter(|t| t.stress == Stress::Primary).count();
    assert_eq!(primary_en, 2, "expected 2 primary stresses ('system', 'speech'), got {primary_en}: {en:?}");
}

#[test]
fn spanish_tap_r_has_audible_articulation_dip() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::resolve(&model, Some("neutral"), &ProsodyOverrides::default())
        .expect("neutral");
    let events = vec![
        ms_engine::PhoneEvent::steady(PhoneId::from_symbol("a").unwrap(), 110.0, 252.0, 1.0),
        ms_engine::PhoneEvent::steady(PhoneId::from_symbol("4").unwrap(), 40.0, 252.0, 1.0),
        ms_engine::PhoneEvent::steady(PhoneId::from_symbol("a").unwrap(), 110.0, 252.0, 1.0),
    ];
    let mut stream = ms_engine::UtteranceStream::new(model, events, params).expect("stream");
    let mut pcm = Vec::new();
    let mut frame = [0.0_f32; 480];
    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        pcm.extend_from_slice(&frame[..n]);
    }

    let rms = |slice: &[f32]| -> f32 {
        (slice.iter().map(|&s| s * s).sum::<f32>() / slice.len().max(1) as f32).sqrt()
    };
    let vowel_rms = rms(&pcm[800..2200]);
    // Find minimum 10 ms window RMS around the tap region (100..160 ms -> 2400..3840).
    let tap_min = (2400..3600)
        .step_by(60)
        .map(|start| rms(&pcm[start..start + 240]))
        .fold(f32::INFINITY, f32::min);
    assert!(
        tap_min < 0.60 * vowel_rms,
        "expected distinct alveolar tap dip (< 0.60x vowel), got tap_min={tap_min:.4}, vowel_rms={vowel_rms:.4} (ratio={:.2})",
        tap_min / vowel_rms.max(1e-6)
    );
}

#[test]
fn formant_f2_presence_is_clear_and_unmuffled_on_neutral_voice() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::resolve(&model, Some("neutral"), &ProsodyOverrides::default())
        .expect("neutral");
    let mut stream = synthesize_text(
        model,
        "Buenos días, el sistema de voz está listo para leer con claridad.",
        Language::Es,
        params,
    )
    .expect("synth");
    let mut pcm = Vec::new();
    let mut frame = [0.0_f32; 480];
    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        pcm.extend_from_slice(&frame[..n]);
    }

    // Measure spectral energy in low (0..1 kHz) vs intelligibility presence (1..3.5 kHz) via DFT bins.
    let fs = 24_000.0_f32;
    let mut e_low = 0.0_f64;
    let mut e_mid = 0.0_f64;
    let win = 512usize;
    let mut pos = 0usize;
    while pos + win <= pcm.len() {
        let seg = &pcm[pos..pos + win];
        // Sample representative frequency bins across 0..1 kHz and 1..3.5 kHz.
        for bin in 4..=21 {
            let w = 2.0 * std::f32::consts::PI * (bin as f32) / (win as f32);
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (n, &x) in seg.iter().enumerate() {
                let ang = w * (n as f32);
                re += (x as f64) * (ang.cos() as f64);
                im -= (x as f64) * (ang.sin() as f64);
            }
            e_low += re * re + im * im;
        }
        for bin in 22..=75 {
            let w = 2.0 * std::f32::consts::PI * (bin as f32) / (win as f32);
            let (mut re, mut im) = (0.0_f64, 0.0_f64);
            for (n, &x) in seg.iter().enumerate() {
                let ang = w * (n as f32);
                re += (x as f64) * (ang.cos() as f64);
                im -= (x as f64) * (ang.sin() as f64);
            }
            e_mid += re * re + im * im;
        }
        let _ = fs;
        pos += 1024;
    }

    let presence_db = 10.0 * (e_mid / e_low.max(1e-12)).log10();
    assert!(
        presence_db > -9.5,
        "F2/F3 intelligibility band (1..3.5 kHz) is too muffled relative to 0..1 kHz: {presence_db:.2} dB"
    );
}

#[test]
fn speaker_prosody_style_widens_expressive_pitch_range() {
    let mut flat_model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    flat_model.speaker.prosody.pitch_range_scale = 0.4;
    flat_model.speaker.prosody.smooth_passes = 3;

    let mut lively_model = flat_model.clone();
    lively_model.speaker.prosody.pitch_range_scale = 1.8;
    lively_model.speaker.prosody.stress_boost_st = 2.4;
    lively_model.speaker.prosody.smooth_passes = 1;

    let tokens = text_to_tokens("Really? Mechanical speech sounds alive today!", Language::En)
        .expect("tokens");
    let p_flat = ProsodyParams::from_speaker(&flat_model.speaker);
    let p_live = ProsodyParams::from_speaker(&lively_model.speaker);

    let ev_flat = plan_prosody(&tokens, &flat_model, &p_flat);
    let ev_live = plan_prosody(&tokens, &lively_model, &p_live);

    let span_st = |evs: &[ms_engine::PhoneEvent]| -> f32 {
        let mut lo = f32::INFINITY;
        let mut hi = 0.0_f32;
        for e in evs {
            if e.phone != PhoneId::SIL {
                lo = lo.min(e.f0_hz);
                hi = hi.max(e.f0_hz);
            }
        }
        12.0 * (hi / lo.max(1.0)).log2()
    };

    assert!(
        span_st(&ev_live) > span_st(&ev_flat) * 2.5,
        "expected lively speaker prosody to widen F0 span > 2.5x (live={:.2} st vs flat={:.2} st)",
        span_st(&ev_live),
        span_st(&ev_flat)
    );
}

#[test]
fn exclamation_boundary_is_distinct_and_energizes_pitch_and_gain() {
    for (lang, text) in [
        (Language::En, "Hello world!"),
        (Language::Ja, "こんにちは！"),
        (Language::Es, "¡Hola mundo!"),
    ] {
        let toks = text_to_tokens(text, lang).expect("g2p");
        assert_eq!(
            toks.last().expect("non-empty").boundary_after,
            Boundary::Exclamation,
            "expected Boundary::Exclamation for {lang:?} '{text}'"
        );
    }

    let model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    let mut params = ProsodyParams::from_speaker(&model.speaker);
    params.expressiveness = 1.2;

    let stmt_ev = plan_prosody(&text_to_tokens("System online.", Language::En).unwrap(), &model, &params);
    let excl_ev = plan_prosody(&text_to_tokens("System online!", Language::En).unwrap(), &model, &params);

    let peak_f0 = |evs: &[ms_engine::PhoneEvent]| -> f32 {
        evs.iter()
            .filter(|e| e.phone != PhoneId::SIL)
            .map(|e| e.f0_hz.max(e.f0_end_hz))
            .fold(0.0_f32, f32::max)
    };
    let last_gain = |evs: &[ms_engine::PhoneEvent]| -> f32 {
        evs.iter()
            .rev()
            .find(|e| e.phone != PhoneId::SIL)
            .unwrap()
            .gain_scale
    };

    assert!(
        peak_f0(&excl_ev) > peak_f0(&stmt_ev) + 12.0,
        "expected exclamation peak F0 above statement: excl={:.1}, stmt={:.1}",
        peak_f0(&excl_ev),
        peak_f0(&stmt_ev)
    );
    assert!(
        last_gain(&excl_ev) > last_gain(&stmt_ev),
        "expected exclamation ending energy above statement"
    );
}

#[test]
fn charismatic_prosody_creates_intra_phone_curves_and_scales_with_expressiveness() {
    let model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    let tokens = text_to_tokens("Hello! How are you doing today?", Language::En).expect("g2p");

    let mut p_flat = ProsodyParams::from_speaker(&model.speaker);
    p_flat.expressiveness = 0.15;
    let mut p_expr = ProsodyParams::from_speaker(&model.speaker);
    p_expr.expressiveness = 1.45;

    let ev_flat = plan_prosody(&tokens, &model, &p_flat);
    let ev_expr = plan_prosody(&tokens, &model, &p_expr);

    // Expressive vowels carry genuine intra-phone pitch curves and dynamic loudness arcs.
    let has_pitch_curve = ev_expr.iter().any(|e| {
        e.phone != PhoneId::SIL
            && ((e.f0_start_hz - e.f0_hz).abs() > 3.0 || (e.f0_end_hz - e.f0_hz).abs() > 3.0)
    });
    assert!(has_pitch_curve, "expected intra-phone F0 curvature in expressive prosody");

    let has_loudness_arc = ev_expr.iter().any(|e| {
        e.phone != PhoneId::SIL
            && ((e.gain_scale - e.gain_start).abs() > 0.05 || (e.gain_scale - e.gain_end).abs() > 0.05)
    });
    assert!(has_loudness_arc, "expected syllable dynamic loudness arcs in expressive prosody");

    // Expressiveness measurably widens pitch span.
    let span_st = |evs: &[ms_engine::PhoneEvent]| -> f32 {
        let mut lo = f32::INFINITY;
        let mut hi = 0.0_f32;
        for e in evs {
            if e.phone != PhoneId::SIL {
                lo = lo.min(e.f0_start_hz.min(e.f0_hz).min(e.f0_end_hz));
                hi = hi.max(e.f0_start_hz.max(e.f0_hz).max(e.f0_end_hz));
            }
        }
        12.0 * (hi / lo.max(1.0)).log2()
    };
    assert!(
        span_st(&ev_expr) > span_st(&ev_flat) * 1.8,
        "expected expressiveness=1.45 to widen pitch span > 1.8x (expr={:.2} st vs flat={:.2} st)",
        span_st(&ev_expr),
        span_st(&ev_flat)
    );
}

#[test]
fn expressive_prosody_stays_within_intelligible_melodic_bounds() {
    let mut model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter");
    model.speaker.prosody.pitch_range_scale = 1.35;
    model.speaker.prosody.stress_boost_st = 2.4;
    model.speaker.prosody.exclamation_boost_st = 3.2;

    let mut params = ProsodyParams::from_speaker(&model.speaker);
    params.expressiveness = 1.5;

    let tokens = text_to_tokens(
        "Hello! I am Adachi Rei, a real robot! How are you doing today?",
        Language::En,
    )
    .expect("tokens");
    let events = plan_prosody(&tokens, &model, &params);

    let mut lo = f32::INFINITY;
    let mut hi = 0.0_f32;
    for e in &events {
        if e.phone != PhoneId::SIL {
            lo = lo.min(e.f0_start_hz.min(e.f0_hz).min(e.f0_end_hz));
            hi = hi.max(e.f0_start_hz.max(e.f0_hz).max(e.f0_end_hz));
        }
    }
    let total_span_st = 12.0 * (hi / lo.max(1.0)).log2();
    assert!(
        (4.5..=12.0).contains(&total_span_st),
        "expected expressive yet intelligible pitch span in 4.5..=12.0 st (no wild multi-octave warbles), got {total_span_st:.2} st (lo={lo:.1} Hz, hi={hi:.1} Hz)"
    );
}

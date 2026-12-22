use std::f32::consts::PI;
use std::sync::Arc;

use ms_engine::dsp::{enforce_lsp_stability, MIN_LSP_GAP_RAD};
use ms_engine::{
    EngineError, Language, PhoneEvent, PhoneId, ProsodyParams, UtteranceStream, VoiceModel,
    MAX_MODEL_BYTES, PHONE_SYMBOLS,
};

const STARTER_MODEL_JSON: &str = include_str!("../../../voices/mech_starter.msv.json");

#[test]
fn phone_inventory_round_trips_all_56_symbols() {
    assert_eq!(PHONE_SYMBOLS.len(), 56);
    for (idx, &sym) in PHONE_SYMBOLS.iter().enumerate() {
        let id = PhoneId::from_symbol(sym).expect("symbol must exist");
        assert_eq!(id.index(), idx);
        assert_eq!(id.as_symbol(), sym);
        assert_eq!(PhoneId::from_raw(id.as_raw()), Some(id));
    }
    assert_eq!(PhoneId::from_symbol("UNKNOWN"), None);
    assert_eq!(PhoneId::from_raw(56), None);
}

#[test]
fn language_parsing() {
    assert_eq!(Language::parse("en"), Ok(Language::En));
    assert_eq!(Language::parse("ja"), Ok(Language::Ja));
    assert_eq!(Language::parse("es"), Ok(Language::Es));
    assert!(matches!(
        Language::parse("fr"),
        Err(EngineError::UnsupportedLang(_))
    ));
}

#[test]
fn starter_model_validates_and_round_trips() {
    let model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter preset must load");
    assert_eq!(model.voice_id, "mech_starter_v1");
    assert_eq!(model.sample_rate, 24_000);
    assert_eq!(model.lsp_order, 24);
    assert!(model.phones.contains_key("SIL"));
    assert!(model.phones.contains_key("a"));

    let encoded = model.to_json_pretty().expect("serialize must succeed");
    let decoded = VoiceModel::from_json_str(&encoded).expect("round-trip must validate");
    assert_eq!(model, decoded);
}

#[test]
fn invalid_models_return_typed_errors() {
    let oversized = " ".repeat(MAX_MODEL_BYTES + 1);
    assert!(matches!(
        VoiceModel::from_json_str(&oversized),
        Err(EngineError::InvalidModel(_))
    ));

    let bad_version = STARTER_MODEL_JSON.replace("\"version\": 1", "\"version\": 2");
    assert!(matches!(
        VoiceModel::from_json_str(&bad_version),
        Err(EngineError::InvalidModel(_))
    ));

    let odd_order = STARTER_MODEL_JSON.replace("\"lsp_order\": 24", "\"lsp_order\": 23");
    assert!(matches!(
        VoiceModel::from_json_str(&odd_order),
        Err(EngineError::InvalidModel(_))
    ));

    let unsorted_lsp = STARTER_MODEL_JSON.replace("0.1257, 0.2513", "0.2513, 0.1257");
    assert!(matches!(
        VoiceModel::from_json_str(&unsorted_lsp),
        Err(EngineError::InvalidModel(_))
    ));
}

#[test]
fn enforce_lsp_stability_handles_nan_and_collisions() {
    let mut angles = [f32::NAN, 0.5, 0.5, -1.0, PI + 1.0, 0.5001, 0.0, PI];
    enforce_lsp_stability(&mut angles);

    assert!(angles[0] >= MIN_LSP_GAP_RAD);
    assert!(angles[angles.len() - 1] <= PI - MIN_LSP_GAP_RAD);
    for pair in angles.windows(2) {
        assert!(pair[0].is_finite() && pair[1].is_finite());
        assert!(pair[1] - pair[0] >= MIN_LSP_GAP_RAD - 1e-6);
    }
}

#[test]
fn utterance_stream_respects_frame_size_and_total_samples() {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter preset"));
    let params = ProsodyParams::from_speaker(&model.speaker);
    let events = vec![PhoneEvent::steady(
        PhoneId::from_symbol("a").expect("phone 'a'"),
        100.0,
        245.0,
        1.0,
    )];

    let mut stream = UtteranceStream::new(model, events, params).expect("stream init");
    assert_eq!(stream.frame_samples(), 480);

    let mut buf = [1.0_f32; 480];
    let mut total = 0usize;
    while !stream.is_finished() {
        let n = stream.render_frame(&mut buf);
        assert!(n > 0 && n <= 480);
        assert!(buf[..n].iter().all(|&s| s.is_finite() && s.abs() <= 1.0));
        total += n;
    }
    assert_eq!(total, 2_400); // 100 ms @ 24 kHz
    assert_eq!(stream.render_frame(&mut buf), 0);
}

#[test]
fn register_params_and_expressiveness_round_trip_and_resolve_precedence() {
    use ms_engine::{ProsodyOverrides, RegisterParams};

    let mut model = VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter preset");
    model.speaker.harmonic_rolloff_hz = 6200.0;
    model.speaker.default_expressiveness = 1.15;
    model.speaker.register = RegisterParams {
        ref_f0_hz: 278.0,
        high_tract_warp: -0.04,
        low_tract_warp: -0.05,
        high_tilt: -0.18,
        low_tilt: 0.12,
    };
    model.speaker.prosody.exclamation_boost_st = 3.1;
    model.speaker.prosody.dynamic_range = 0.45;
    model.emotion_presets.insert(
        "cheerful_high".to_owned(),
        ProsodyOverrides {
            pitch_shift_semitones: Some(5.0),
            expressiveness: Some(1.55),
            ..ProsodyOverrides::default()
        },
    );

    let json = model.to_json_pretty().expect("serialize");
    let decoded = VoiceModel::from_json_str(&json).expect("round-trip");
    assert_eq!(model, decoded);

    // 1. Speaker default
    let from_spk = ProsodyParams::from_speaker(&decoded.speaker);
    assert!((from_spk.expressiveness - 1.15).abs() < 1e-6);

    // 2. Preset overrides speaker
    let from_preset =
        ProsodyParams::resolve(&decoded, Some("cheerful_high"), &ProsodyOverrides::default())
            .expect("preset resolve");
    assert!((from_preset.expressiveness - 1.55).abs() < 1e-6);
    assert!((from_preset.pitch_shift_semitones - 5.0).abs() < 1e-6);

    // 3. Request overrides preset & clamps to [0.0, 2.0]
    let from_req = ProsodyParams::resolve(
        &decoded,
        Some("cheerful_high"),
        &ProsodyOverrides {
            expressiveness: Some(9.0),
            ..ProsodyOverrides::default()
        },
    )
    .expect("req resolve");
    assert!((from_req.expressiveness - 2.0).abs() < 1e-6);

    // 4. Non-finite register field rejected cleanly by validation
    let mut bad = decoded.clone();
    bad.speaker.register.high_tract_warp = f32::NAN;
    assert!(matches!(bad.validate(), Err(EngineError::InvalidModel(_))));
}

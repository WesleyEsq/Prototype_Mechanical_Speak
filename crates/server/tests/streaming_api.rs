//! Integration tests for `ms_server` Axum streaming API, ticket ring, LRU cache,
//! progressive arrival, RFC 7845 wire decoding, and disconnect cancellation (`REQ-08`, `NFR-05`, `NFR-06`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use mousiki::{Channels, Decoder};
use ms_engine::VoiceModel;
use ms_server::opus::parse_ogg_pages;
use ms_server::routes::{build_router, AppState, SynthesisHooks};
use serde_json::{json, Value};
use tower::ServiceExt;

const STARTER_MODEL_JSON: &str = include_str!("../../../voices/mech_starter.msv.json");

fn test_state(hooks: Option<SynthesisHooks>) -> AppState {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let mut state = AppState::from_models(vec![model]);
    if let Some(h) = hooks {
        state = state.with_hooks(h);
    }
    state
}

#[tokio::test]
async fn health_and_voices_endpoints_return_loaded_voice_metadata() {
    let app = build_router(test_state(None), None);

    let health_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health_bytes = health_resp.into_body().collect().await.unwrap().to_bytes();
    let health_json: Value = serde_json::from_slice(&health_bytes).unwrap();
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["voices_loaded"], 1);

    let voices_resp = app
        .oneshot(
            Request::builder()
                .uri("/api/voices")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(voices_resp.status(), StatusCode::OK);
    let voices_bytes = voices_resp.into_body().collect().await.unwrap().to_bytes();
    let voices_json: Value = serde_json::from_slice(&voices_bytes).unwrap();
    let voices = voices_json["voices"].as_array().expect("voices array");
    assert_eq!(voices.len(), 1);
    let v = &voices[0];
    assert_eq!(v["voice_id"], "mech_starter_v1");
    assert_eq!(v["sample_rate"], 24000);
    assert_eq!(v["ja_kanji_enabled"], false);
    assert_eq!(v["supported_langs"], json!(["en", "ja", "es"]));
    let presets: Vec<&str> = v["emotion_presets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    assert!(presets.contains(&"neutral"));
    assert!(presets.contains(&"expressive"));
    assert!(presets.contains(&"cheerful_high"));
    assert!(presets.contains(&"cool_low"));
    assert!(presets.contains(&"robotic"));
    assert!(presets.contains(&"soft"));

    // Verify per-voice resolved preset defaults are exposed so chat-web never stomps model defaults.
    let preset_defaults = v["preset_defaults"]
        .as_object()
        .expect("preset_defaults map");
    let ch = &preset_defaults["cheerful_high"];
    assert_eq!(ch["pitch_shift_semitones"], json!(5.0));
    assert_eq!(ch["expressiveness"], json!(1.5));
    let neutral = &preset_defaults["neutral"];
    assert!(neutral["pitch_quantize"].as_f64().unwrap() <= 0.15);
}

#[tokio::test]
async fn error_contracts_validate_before_streaming_headers() {
    let app = build_router(test_state(None), None);

    let bad_cases = [
        (
            json!({"text": "   ", "lang": "en", "voice_id": "mech_starter_v1"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"text": "a".repeat(4097), "lang": "en", "voice_id": "mech_starter_v1"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"text": "hello", "lang": "fr", "voice_id": "mech_starter_v1"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({
                "text": "hello",
                "lang": "en",
                "voice_id": "mech_starter_v1",
                "params": {"emotion_preset": "nonexistent_preset"}
            }),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"text": "hello", "lang": "en", "voice_id": "unknown_voice"}),
            StatusCode::NOT_FOUND,
        ),
    ];

    for (payload, expected_status) in bad_cases {
        let req = Request::builder()
            .method(Method::POST)
            .uri("/api/speak")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), expected_status, "payload={payload}");
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let err_json: Value = serde_json::from_slice(&body).unwrap();
        assert!(err_json["error"].is_string());
        assert!(err_json["message"].is_string());
    }

    let missing_ticket = app
        .oneshot(
            Request::builder()
                .uri("/api/speak/stream/nonexistent_ticket_id")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_ticket.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn post_speak_streams_valid_rfc7845_ogg_opus_and_decodes_cleanly() {
    let app = build_router(test_state(None), None);

    let payload = json!({
        "text": "System online. Ready for streaming synthesis.",
        "lang": "en",
        "voice_id": "mech_starter_v1",
        "params": {
            "emotion_preset": "robotic",
            "speed": 1.0
        }
    });

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/ogg; codecs=opus"
    );
    assert_eq!(resp.headers().get(header::ACCEPT_RANGES).unwrap(), "none");
    assert_eq!(
        resp.headers().get(header::CACHE_CONTROL).unwrap(),
        "no-store"
    );
    assert_eq!(
        resp.headers().get(header::X_CONTENT_TYPE_OPTIONS).unwrap(),
        "nosniff"
    );

    let wire = resp.into_body().collect().await.unwrap().to_bytes();
    let pages = parse_ogg_pages(&wire).expect("valid Ogg Opus pages");
    assert!(pages.len() >= 12);
    assert_eq!(pages[0].header_type, 0x02);
    assert!(pages[0].packets[0].starts_with(b"OpusHead"));
    assert!(pages[1].packets[0].starts_with(b"OpusTags"));
    assert_eq!(pages.last().unwrap().header_type & 0x04, 0x04);

    let mut dec = Decoder::new(24_000, Channels::Mono).unwrap();
    let mut pcm = Vec::new();
    let mut buf = vec![0.0_f32; 960];
    for p in &pages[2..] {
        for pkt in &p.packets {
            let n = dec.decode_float(pkt, &mut buf, false).unwrap();
            pcm.extend_from_slice(&buf[..n]);
        }
    }
    assert!(pcm.iter().all(|s| s.is_finite()));
    let rms = (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
    assert!(rms > 0.03, "expected audible PCM, got rms={rms}");
}

#[tokio::test]
async fn progressive_arrival_flushes_headers_and_first_audio_page_before_synthesis_finishes() {
    let frames_rendered = Arc::new(AtomicUsize::new(0));
    let worker_finished = Arc::new(AtomicBool::new(false));

    let hooks = SynthesisHooks {
        on_frame: Some({
            let frames = Arc::clone(&frames_rendered);
            Arc::new(move |_| {
                frames.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(5));
            })
        }),
        on_finish: Some({
            let finished = Arc::clone(&worker_finished);
            Arc::new(move || {
                finished.store(true, Ordering::Release);
            })
        }),
    };

    let app = build_router(test_state(Some(hooks)), None);
    let long_text = "System online. Mechanical speech streaming verifies progressive Ogg Opus page arrival before synthesis finishes. Every packet flushes immediately during startup.";
    let payload = json!({
        "text": long_text,
        "lang": "en",
        "voice_id": "mech_starter_v1",
        "params": { "emotion_preset": "robotic" }
    });

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let mut body = resp.into_body();
    let mut received = Vec::new();
    let mut saw_first_audio_before_finish = false;

    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.unwrap();
        if let Some(data) = frame.data_ref() {
            received.extend_from_slice(data);
            if let Ok(pages) = parse_ogg_pages(&received) {
                if pages.len() >= 3 {
                    assert!(pages[0].packets[0].starts_with(b"OpusHead"));
                    assert!(pages[1].packets[0].starts_with(b"OpusTags"));
                    assert!(pages[2].granule_position > 0);
                    assert!(
                        !worker_finished.load(Ordering::Acquire),
                        "expected first audio page before synthesis worker finished"
                    );
                    assert!(
                        frames_rendered.load(Ordering::Relaxed) < 40,
                        "expected early arrival, got {} frames already rendered",
                        frames_rendered.load(Ordering::Relaxed)
                    );
                    saw_first_audio_before_finish = true;
                    break;
                }
            }
        }
    }

    assert!(saw_first_audio_before_finish);
}

#[tokio::test]
async fn ticket_flow_is_idempotent_caches_completed_stream_and_supports_byte_ranges() {
    let app = build_router(test_state(None), None);
    let payload = json!({
        "text": "Hola mundo, probando el sistema.",
        "lang": "es",
        "voice_id": "mech_starter_v1",
        "params": { "emotion_preset": "robotic" }
    });

    let ticket_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/speak/ticket")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ticket_resp.status(), StatusCode::OK);
    let ticket_json: Value =
        serde_json::from_slice(&ticket_resp.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    let stream_url = ticket_json["stream_url"].as_str().expect("stream_url");
    assert!(stream_url.starts_with("/api/speak/stream/"));

    // 1st GET: live progressive stream.
    let live_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(stream_url)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(live_resp.status(), StatusCode::OK);
    assert_eq!(
        live_resp.headers().get(header::ACCEPT_RANGES).unwrap(),
        "none"
    );
    let first_bytes = live_resp.into_body().collect().await.unwrap().to_bytes();
    assert!(parse_ogg_pages(&first_bytes).is_ok());

    // Give the spawn_blocking worker a tiny moment to store the completed buffer in LRU.
    tokio::time::sleep(Duration::from_millis(25)).await;

    // 2nd GET: served from completed LRU cache with Accept-Ranges: bytes & Content-Length.
    let cached_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(stream_url)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cached_resp.status(), StatusCode::OK);
    assert_eq!(
        cached_resp.headers().get(header::ACCEPT_RANGES).unwrap(),
        "bytes"
    );
    assert_eq!(
        cached_resp
            .headers()
            .get(header::CONTENT_LENGTH)
            .unwrap()
            .to_str()
            .unwrap()
            .parse::<usize>()
            .unwrap(),
        first_bytes.len()
    );
    let second_bytes = cached_resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(first_bytes, second_bytes);

    // 3rd GET with HTTP Range header -> 206 Partial Content for <audio> scrubbing.
    let range_resp = app
        .oneshot(
            Request::builder()
                .uri(stream_url)
                .header(header::RANGE, "bytes=0-63")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(range_resp.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        range_resp.headers().get(header::CONTENT_RANGE).unwrap(),
        &format!("bytes 0-63/{}", first_bytes.len())
    );
    let slice = range_resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(slice.as_ref(), &first_bytes[..64]);
}

#[tokio::test]
async fn dropping_response_stream_cancels_synthesis_worker_early() {
    let frames_rendered = Arc::new(AtomicUsize::new(0));
    let worker_exited = Arc::new(AtomicBool::new(false));

    let hooks = SynthesisHooks {
        on_frame: Some({
            let frames = Arc::clone(&frames_rendered);
            Arc::new(move |_| {
                frames.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(6));
            })
        }),
        on_finish: Some({
            let exited = Arc::clone(&worker_exited);
            Arc::new(move || {
                exited.store(true, Ordering::Release);
            })
        }),
    };

    let app = build_router(test_state(Some(hooks)), None);
    let long_text = "This is a deliberately long utterance spanning several sentences so that dropping the HTTP response stream after the second audio page terminates the synthesis worker long before the utterance completes. One two three four five six seven eight nine ten.";
    let payload = json!({
        "text": long_text,
        "lang": "en",
        "voice_id": "mech_starter_v1",
        "params": { "emotion_preset": "robotic" }
    });

    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/api/speak")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let mut body = resp.into_body();
    let mut received = Vec::new();
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.unwrap();
        if let Some(data) = frame.data_ref() {
            received.extend_from_slice(data);
            if let Ok(pages) = parse_ogg_pages(&received) {
                if pages.len() >= 4 {
                    // Headers (2) + first 2 audio pages received -> drop stream!
                    break;
                }
            }
        }
    }
    drop(body);

    // Wait up to 600 ms for the worker to observe closed channel and exit.
    let deadline = tokio::time::Instant::now() + Duration::from_millis(600);
    while !worker_exited.load(Ordering::Acquire) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        worker_exited.load(Ordering::Acquire),
        "synthesis worker did not exit after client disconnect"
    );
    let rendered = frames_rendered.load(Ordering::Relaxed);
    assert!(
        rendered < 40,
        "expected early cancellation (< 40 frames), but worker rendered {rendered} frames"
    );
}

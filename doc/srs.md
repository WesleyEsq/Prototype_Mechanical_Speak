# SRS — Mechanical_Speak

- **Version:** 2.0
- **Status:** active
- **Author:** West36
- **Date:** 2026-12-21

## 1. Summary
Low-resource, CPU-only Rust Text-to-Speech (TTS) engine for Single-Board Computers (SBCs) using **modern non-neural LSP/LPC source-filter synthesis** with **multi-band mixed excitation**, **adaptive postfiltering**, and **pleasant metallic coloration** (inspired by Adachi Rei). Avoids legacy Klatt formant-tracking fragility and third-party corpus format baggage by using a single native corpus manifest and a clean, audio-free JSON-first voice model (`.msv.json`, with optional compact binary packing later). Ships in phased order: core engine + CLI audition first, then progressive **Ogg Opus** HTTP server + web chat client, then offline voice fitter, and finally a Linux **Tauri** Voice Authoring IDE.

## 2. Scope
- **In:**
  - **Phase 1 — Core Engine (`ms_engine`):** Pure-Rust text frontend, prosody/emotion planner, LSP/LPC source-filter DSP with multi-band aperiodicity and adaptive postfilter, streaming PCM output, and a tiny CLI audition helper to render WAVs immediately.
  - **Multilingual G2P:** **English (`en`) primary** (compact CMUdict-derived lexicon + LTS fallback), plus **Japanese (`ja`)** and **Spanish (`es`)**.
  - **Phase 2 — Streaming Server & Web Client (`ms_server`, `apps/chat-web`):** Reference Axum HTTP server streaming progressive **Ogg Opus** audio + chat-style web client with audio/expression controls.
  - **Phase 3 — Offline Voice Fitter (`ms_fitter`):** Stepwise voice-fitting pipeline using **one native corpus format** (`corpus.json` + mono WAVs), pitch-adaptive smoothed spectral envelopes (no fragile formant root-finding), LSP + 5-band aperiodicity extraction, and `.msv.json` export.
  - **Phase 4 — Desktop IDE (`ms_ide`):** Local Linux **Tauri v2** Voice Authoring IDE for guided fitting, spectral/LSP curve editing, metallic timbre tuning, and live A/B audition.
- **Out (Non-Goals):**
  - Neural TTS/vocoder runtimes, ML framework dependencies, or GPU requirements.
  - Photorealistic human voice cloning (clean, expressive mechanical/metallic character is intentional).
  - Native `oto.ini` or Praat `TextGrid` parsing inside core crates (optional standalone converter scripts may live outside core later).
  - Runtime sample concatenation or bundling raw source voicebank audio inside exported models or git.
  - Cloud/network dependencies for synthesis or voice fitting (100% offline capable).
  - Mobile targets (iOS/Android) in v1.

## 3. Requirements

### Core Engine
| ID | Requirement | Done when | Spec |
| :--- | :--- | :--- | :--- |
| `REQ-01` | Normalize UTF-8 text and convert `en` (primary, CMUdict-derived lexicon + LTS fallback), `ja`, and `es` into timed ~56-phone sequences. | Fixture suite produces valid token streams for all 3 languages with zero panics. | [synthesis-dsp.md](synthesis-dsp.md) |
| `REQ-02` | Synthesize pleasant, intelligible speech via **LSP/LPC all-pole vocal-tract filtering**, **5-band mixed excitation**, **adaptive postfiltering**, and **consonant-safe metallic coloration**. | Fixture phoneme streams render deterministic, click-free, stable mono PCM with clear vowels and crisp consonants. | [synthesis-dsp.md](synthesis-dsp.md) |
| `REQ-03` | Expose runtime controls and presets for pitch (incl. quantized), speed, loudness, vibrato, jitter/shimmer, breathiness, vocal-tract warp, postfilter crispness, and metallic resonance. | Sweeping each control yields measurable acoustic change without clipping or instability. | [synthesis-dsp.md](synthesis-dsp.md) |
| `REQ-07` | Ship core synthesis as a pure-Rust library with a zero-alloc-per-frame pull PCM API. | `cargo tree` excludes GUI/HTTP/Opus/fitter deps; harness renders into a reused buffer. | [architecture.md](architecture.md) |

### Voice Model & Fitting
| ID | Requirement | Done when | Spec |
| :--- | :--- | :--- | :--- |
| `REQ-04` | Fit models offline from the **native corpus format** (`corpus.json` + mono WAVs) in 5 resumable stages (validate → align → analyze → optimize → export). | Runs on `artifacts/` and synthetic fixtures with decreasing spectral-envelope error and zero formant-root failures. | [voice-fitting.md](voice-fitting.md) |
| `REQ-05` | Export versioned, audio-free `.msv.json` models (with future compact binary `.msv` packing) separating speaker timbre/envelope scaling from shared phones, warping unobserved phones via vocal-tract frequency warp. | Model loads with `artifacts/` absent and speaks `en`, `ja`, and `es` in the fitted timbre. | [model-format.md](model-format.md) |

### Apps & Streaming
| ID | Requirement | Done when | Spec |
| :--- | :--- | :--- | :--- |
| `REQ-06` | Provide a Linux Tauri desktop IDE (Phase 4) to run `REQ-04` stages, edit alignments/LSP envelopes, tune timbre, and A/B audition live. | User imports a native corpus, steps through fitting, edits curves/boundaries, auditions, and exports a model. | [ide-studio.md](ide-studio.md) |
| `REQ-08` | Serve progressive **Ogg Opus** audio over HTTP (Phase 2), flushing small pages as frames synthesize. | First audio page arrives before synthesis finishes and decodes cleanly in browsers/players. | [streaming-api.md](streaming-api.md) |
| `REQ-09` | Provide a chat web UI (Phase 2) for streamed playback with play/pause, volume, speed, pitch, emotion, and voice controls. | Browser plays streamed replies with low latency and applies parameter changes on new turns. | [streaming-api.md](streaming-api.md) |

## 4. Non-Functional Constraints
| ID | Area | Constraint |
| :--- | :--- | :--- |
| `NFR-01` | SBC Performance | `RTF < 0.20` (≥ 5× real-time) on one Cortex-A53 core · `< 32 MB` RAM/voice · `< 150 ms` local time-to-first-chunk. |
| `NFR-02` | Model Size | `<= 512 KB` per exported `.msv.json` voice model (hard cap `<= 2 MB`). |
| `NFR-03` | Platform & Stack | Stable CPU-only Rust (Linux `x86_64`, `aarch64`, `armv7`); Tauri v2 + Svelte 5/TS/Vite + Canvas 2D; MIT/BSD-compatible deps. |
| `NFR-04` | Data Hygiene | Raw voicebanks and intermediate audio stay in git-ignored `artifacts/` only. |
| `NFR-05` | Safety & Errors | Zero panics on bad UTF-8, invalid params, or corrupt models; typed `Result` errors; strictly ordered LSP angles guaranteed stable. |
| `NFR-06` | Testing & TDD | Offline, deterministic unit + DSP-invariant suite (`cargo test --workspace`) passing with `artifacts/` absent. |

## 5. Interfaces & Contracts
- **Fitting Input (Native Only):** `corpus.json` manifest + mono WAV files (`16–48 kHz`) located in `artifacts/` (zero legacy `oto.ini`/`TextGrid` parsers in core crates).
- **Voice Model:** Audio-free `.msv.json` (`format: "msv"`, `version: 1`); binary `.msv` packing deferred until DSP parameters freeze.
- **Synthesis Input:** `{ text: String, lang: "en" | "ja" | "es", voice_id: String, params: ProsodyParams }`.
- **Engine Output:** Caller-buffered pull API (`render_frame(&mut [f32]) -> usize`) yielding `20 ms` mono `f32` PCM frames at `24 kHz` or `48 kHz` (Opus-native sample rates), zero heap allocations per frame.
- **HTTP API:**
  - `POST /api/speak` (JSON synthesis request) -> `200 OK` (`Content-Type: audio/ogg; codecs=opus`, chunked progressive stream; paired with `POST /api/speak/ticket` + `GET /api/speak/stream/:ticket` for native `<audio>` streaming).
  - `GET /api/voices` -> `200 OK` (JSON list of loaded voice models, supported languages, and emotion presets).

## 6. Architecture Decisions Log
- **2026-12-21 — LSP/LPC Source-Filter over Klatt Formants:** Switched from Klatt `F1–F4` resonators + root-finding formant trackers to **LSP (Line Spectral Pairs)** + **5-band mixed excitation** + **adaptive postfiltering** for guaranteed filter stability, smooth interpolation, pleasant audio quality, and reliable fitting on high-pitched synthetic voicebanks (e.g., Adachi Rei style).
- **2026-12-21 — Single Native Formats (JSON-First):** Dropped `oto.ini` and `TextGrid` from core crates in favor of one clean `corpus.json` input manifest and a JSON-first `.msv.json` model format (binary `.msv` deferred until schema stabilizes).
- **2026-12-21 — Fast-Feedback Build Order:** Phase 1 (`ms_engine` + hand-authored `.msv.json` + WAV CLI) → Phase 2 (`ms_server` + `apps/chat-web`) → Phase 3 (`ms_fitter`) → Phase 4 (`apps/ide`).
- **2026-12-21 — DSP Hardening & Review Fixes:** Locked down constant-per-sub-block `a_k`, step-down PARCOR gain normalization + adaptive postfilter tilt (`k_1`), postfilter RMS AGC, flat/differentiated excitation paired with `deemph_coeff`, perceptually anchored LR4 all-pass 5-band crossover, damped/normalized comb feedback, log-frequency `pitch_quantize` hysteresis, plosive/affricate/diphthong state machine, idempotent ticket TTL + `OPUS_GET_LOOKAHEAD`, and `default_metallic_resonance` / `emotion_presets` override semantics.
- **2026-12-21 — Open Questions:** None blocking Phase 1 implementation.

## 7. Related Docs
- `doc/architecture.md` — Cargo workspace crate graph, build phases, threading, and streaming data flow.
- `doc/synthesis-dsp.md` — Modern LSP/LPC source-filter topology, 5-band mixed excitation, postfilter, and prosody math.
- `doc/voice-fitting.md` — Native `corpus.json` format, pitch-adaptive smoothed envelope extraction, and LSP/aperiodicity fitting.
- `doc/model-format.md` — `.msv.json` voice model schema, LSP representation, 56-phone inventory, and future binary path.
- `doc/ide-studio.md` — Phase 4 Tauri Linux GUI screens, curve editor, and IPC command surface.
- `doc/streaming-api.md` — Phase 2 HTTP progressive Ogg Opus protocol and chat client specification.

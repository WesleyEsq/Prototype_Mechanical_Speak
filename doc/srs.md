# SRS — Mechanical_Speak

- **Version:** 1.0
- **Status:** draft
- **Author:** West36
- **Date:** 2026-12-21

## 1. Summary
Low-resource, CPU-only Rust Text-to-Speech (TTS) engine for Single-Board Computers (SBCs) using **augmented formant synthesis**. Fits compact parametric voice models offline from concatenative voicebank samples—embracing an expressive, metallic timbre (inspired by Adachi Rei) rather than natural human realism. Ships as an embeddable Rust engine crate, a local Linux **Tauri** Voice Authoring IDE, and a reference HTTP progressive **Ogg Opus** streaming server with a chat web client.

## 2. Scope
- **In:**
  - Embeddable Rust synthesis engine crate: text frontend, prosody/emotion planner, augmented source-filter formant DSP, streaming PCM output.
  - Multilingual G2P frontend: **English (`en`) primary**, plus **Japanese (`ja`)** and **Spanish (`es`)**.
  - Offline stepwise voice-fitting pipeline (corpus import -> phoneme alignment -> LPC/formant extraction -> analysis-by-synthesis tuning -> parametric model export).
  - Local Linux desktop Voice Authoring IDE built with **Tauri** for guided fitting, formant/timbre editing, and live audition.
  - Reference HTTP server streaming progressive **Ogg Opus** audio + chat-style web client with audio/expression controls.
- **Out (Non-Goals):**
  - Neural TTS/vocoder runtimes, ML framework dependencies, or GPU requirements.
  - Photorealistic human voice cloning (mechanical/metallic character is intentional).
  - Runtime sample concatenation or bundling raw source voicebank audio inside exported models or git.
  - Cloud/network dependencies for synthesis or voice fitting (100% offline capable).
  - Mobile targets (iOS/Android) in v1.

## 3. Requirements
<!-- ID | Requirement (must/never) | Done When (observable check) -->
- **REQ-01 (Multilingual G2P):** Normalize UTF-8 text and map to timed phoneme sequences for `en` (primary), `ja`, and `es`. — *Done:* Fixture test suite converts `en`, `ja`, and `es` prompts into valid phoneme/prosody token streams with zero panics.
- **REQ-02 (Augmented Formant DSP):** Synthesize audio via a source-filter formant resonator bank (`F0–F4`, bandwidths, voiced/unvoiced excitation) augmented with metallic coloration stages. — *Done:* Engine renders deterministic, click-free mono PCM blocks from fixture phoneme streams.
- **REQ-03 (Prosody & Emotion Layer):** Support runtime controls and presets for pitch (`F0` shift/contour, stepped/quantized pitch mode), speed, loudness, vibrato, jitter/shimmer, breathiness, and metallic resonance. — *Done:* Sweeping each parameter across bounds yields measurable acoustic deltas without clipping or filter instability.
- **REQ-04 (Stepwise Voice Fitting):** Fit parametric voice models from labeled sample corpora in discrete, resumable stages: (1) corpus validation, (2) phoneme segmentation/alignment, (3) LPC/formant & envelope tracking, (4) analysis-by-synthesis optimization separating speaker timbre from language phoneme targets, (5) model export. — *Done:* End-to-end run on a corpus in `artifacts/` (and on synthetic round-trip fixtures) produces a valid model with decreasing spectral/formant error across fitting iterations.
- **REQ-05 (Audio-Free Cross-Lingual Model):** Export and load versioned parametric voice models containing zero raw audio samples, decoupling speaker timbre parameters from language articulatory tables so a single-language corpus (e.g., `ja`) can synthesize `en`, `ja`, and `es`. — *Done:* Engine loads an exported model with `artifacts/` absent and synthesizes intelligible `en`, `ja`, and `es` prompts in the fitted timbre.
- **REQ-06 (Tauri Voice IDE):** Provide a Linux Tauri desktop GUI driving all `REQ-04` stages, visual alignment/formant track inspection, timbre/emotion parameter tuning, and live sample playback. — *Done:* User imports a corpus, steps through fitting, auditions synthesized phrases, and exports a working model entirely via the GUI.
- **REQ-07 (Embeddable Engine Crate):** Expose core synthesis as a standalone pure-Rust library crate (zero GUI, HTTP, Opus, or offline-fitter dependencies) with a zero-allocation-per-frame pull PCM API. — *Done:* `cargo tree` confirms no GUI/HTTP/fitter/Opus crates in core engine; minimal harness renders frames into a reused buffer.
- **REQ-08 (Progressive Opus Server):** Wrap the engine crate in an HTTP server accepting text + voice parameters and progressively streaming **Ogg Opus** chunks (flushing small `20–60 ms` pages immediately after headers) as frames synthesize. — *Done:* First Ogg Opus audio page arrives before full-utterance synthesis completes and decodes cleanly in standard players/browsers.
- **REQ-09 (Chat Demo Client):** Provide a chat web UI that sends text prompts, plays streamed Opus replies progressively, and exposes controls for play/pause, volume, speed, pitch, emotion preset, and voice selection. — *Done:* Browser session plays streamed replies with low latency and reflects parameter changes on synthesized turns.

## 4. Non-Functional Constraints
- **NFR-01 (SBC Perf):** Real-time factor `RTF < 0.25` (>= 4x faster than real-time) on a single ARM Cortex-A53 class SBC core; `< 32 MB` resident RAM per loaded voice; `< 150 ms` local time-to-first-chunk.
- **NFR-02 (Model Size):** Exported parametric voice model `<= 2 MB` uncompressed per voice.
- **NFR-03 (Env & Stack):** Stable Rust workspace (CPU-only, Linux `x86_64` + `aarch64`/`armv7`); Tauri v2 desktop IDE on Linux (`x86_64`); MIT-compatible dependencies.
- **NFR-04 (Data Hygiene):** Raw voicebank corpora and intermediate audio stay strictly in git-ignored `artifacts/`; repo tracks only code, synthetic test fixtures, and fitted numeric parameters.
- **NFR-05 (Safety & Errors):** Core library never panics on bad UTF-8, invalid parameters, or corrupt models; returns typed `Result` errors and clamps filter coefficients against `NaN`/instability.
- **NFR-06 (Verification & TDD):** Backend crates (`engine`, `fitter`, `server`) maintain an offline, deterministic unit and DSP-invariant test suite (`cargo test --workspace`) covering G2P, model codec, filter stability, chunk-boundary continuity, and synthetic fitting round-trips with `artifacts/` absent.

## 5. Interfaces & Contracts
- **Fitting Input:** Mono WAV corpus (`16–48 kHz`) + phonetic timing labels (`oto.ini`, `TextGrid`, or JSON manifest) located in `artifacts/`.
- **Synthesis Input:** `{ text: String, lang: "en" | "ja" | "es", voice_id: String, params: ProsodyParams }`.
- **Engine Output:** Caller-buffered pull API (`render_frame(&mut [f32]) -> usize`) yielding `20 ms` mono `f32` PCM frames at `24 kHz` or `48 kHz` (Opus-native sample rates), zero heap allocations per frame.
- **HTTP API:**
  - `POST /api/speak` (JSON synthesis request) -> `200 OK` (`Content-Type: audio/ogg; codecs=opus`, chunked progressive stream; optionally paired with a `GET` stream-ticket endpoint for native `<audio>` streaming).
  - `GET /api/voices` -> `200 OK` (JSON list of loaded voice models, supported languages, and emotion presets).

## 6. Open Questions
- **Q-01:** Unified cross-lingual phoneme inventory design (shared IPA subset vs. per-language `en`/`ja`/`es` phoneme tables mapped to common formant targets) (blocks `REQ-01`, `REQ-04`).
- **Q-02:** Japanese Kanji handling on low-RAM SBCs (require kana/romaji input by default with an optional Cargo feature flag for an embedded dictionary) (blocks `REQ-01`, `NFR-01`).
- **Q-03:** Tauri IDE frontend UI framework + canvas waveform/spectrogram renderer choice (blocks `REQ-06`).

## 7. Related Docs
- `doc/architecture.md` *(planned)* — Cargo workspace crate graph, threading, and streaming data flow.
- `doc/synthesis-dsp.md` *(planned)* — Source-filter formant topology, metallic augmentation stages, and prosody math.
- `doc/voice-fitting.md` *(planned)* — Stepwise corpus alignment, LPC/formant extraction, and analysis-by-synthesis fitting.
- `doc/model-format.md` *(planned)* — Serialized parametric voice model schema, phoneme table, and versioning.
- `doc/ide-studio.md` *(planned)* — Tauri Linux GUI screens, step workflow, and IPC command surface.
- `doc/streaming-api.md` *(planned)* — HTTP progressive Ogg Opus protocol and chat client specification.

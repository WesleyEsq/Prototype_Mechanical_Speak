# Architecture — Mechanical_Speak

- **Covers:** `REQ-06`, `REQ-07`, `REQ-08`, `REQ-09`, `NFR-01`, `NFR-03`, `NFR-04`, `NFR-05`, `NFR-06`
- **Parent:** `doc/srs.md`

## 1. Workspace Layout
Single Cargo workspace + pnpm/Vite frontend packages (built incrementally in Phases 1–4):

```text
Mechanical_Speak/
├── crates/
│   ├── engine/        # [Phase 1] ms_engine: pure-Rust G2P, prosody, LSP/LPC DSP, .msv.json loader
│   ├── cli/           # [Phase 1] ms_cli: tiny WAV audition runner (keeps file I/O out of ms_engine)
│   ├── server/        # [Phase 2] ms_server: Axum HTTP API, Ogg Opus encoder/muxer, static web host
│   ├── fitter/        # [Phase 3] ms_fitter: native corpus.json loader, pitch-adaptive envelope, LSP fitting
│   └── ide-core/      # [Phase 4] ms_ide_core: headless IDE state, Canvas 2D spectrogram tiles, 8 IPC handlers
├── apps/
│   ├── chat-web/      # [Phase 2] Svelte 5 + TS progressive Opus chat client
│   └── ide/           # [Phase 4] Svelte 5 + TS + Canvas 2D frontend + src-tauri/ (ms_ide)
├── voices/            # Hand-authored starter .msv.json voice presets (audio-free, git-tracked)
├── tools/
│   └── audio-lab/     # Zero-venv Python audio diagnostics, spectrogram PNGs, A/B compare & sweep CLI
├── .agents/skills/    # Workspace agent skills (e.g., audio-lab)
├── artifacts/         # Git-ignored raw voicebanks, WAVs, spectrogram PNGs, native corpora, checkpoints
└── doc/               # SRS + companion specifications
```

*(Note: Reconcile the existing empty top-level `engine/` directory into `crates/engine/` when initializing the Cargo workspace.)*

## 2. Fast-Feedback Build Order
1. **Phase 1 — Hear It Fast:** `ms_engine` + `ms_cli` + one hand-authored `.msv.json` preset speaking `en`/`ja`/`es` to WAV so DSP pleasantness and metallic character can be tuned by ear immediately.
2. **Phase 2 — Stream It:** `ms_server` (Axum progressive Ogg Opus) + minimal `apps/chat-web` player.
3. **Phase 3 — Fit Real Voices:** `ms_fitter` consuming only the native `corpus.json` manifest format + synthetic round-trip test suite.
4. **Phase 4 — Author Visually:** Tauri v2 Linux IDE (`apps/ide`) wrapping `ms_engine` and `ms_fitter` once fitting workflows are proven.

## 3. Crate Dependency & Boundary Rules
Hard dependency DAG (`->` means "depends on"):

- `ms_engine` -> *(pure Rust std + minimal JSON codec `serde`/`serde_json`; optional `ja-kanji` dict feature)*
- `ms_cli` -> `ms_engine` *(tiny dev tool for WAV export & parameter sweeps)*
- `ms_server` -> `ms_engine`, Opus/Ogg codec, Axum/Tokio *(never depends on `ms_fitter` or Tauri)*
- `ms_fitter` -> `ms_engine` *(reuses phoneme IDs, `.msv.json` schema, and forward DSP for verification/AbS)*
- `ms_ide_core` -> `ms_engine`, `ms_fitter` *(pure Rust, headless, offline-testable)*
- `ms_ide` (`apps/ide/src-tauri`) -> `ms_ide_core`, `ms_engine`, `ms_fitter`, Tauri v2 *(separate `[workspace]` so offline CI needs no WebKitGTK)*

**Invariants (`REQ-07`, `NFR-03`):**
1. `ms_engine` never links GUI, HTTP, async runtimes, C `libopus`, FFT/LPC solvers, or WAV/corpus parsers.
2. SBC deployments compile only `ms_engine` (embedded library) or `ms_server` (HTTP appliance).
3. Legacy formats (`oto.ini`, `TextGrid`) never enter `crates/*`; optional developer/agent utilities (such as `tools/audio-lab/`) and any future converter scripts stay outside the Cargo workspace.

## 4. Runtime Data & Streaming Flow
Pull-driven pipeline keeping memory flat (`< 32 MB` per voice, `NFR-01`):

```text
UTF-8 Text + Lang + ProsodyParams
  -> [Text Normalizer & G2P (en/ja/es)]     (allocates small utterance token Vec once)
  -> [Prosody & Emotion Planner]            (emits timed PhoneEvent + F0 keyframes)
  -> [UtteranceStream::render_frame(buf)]   (zero heap allocs; writes 20 ms f32 mono PCM)
       ├── Direct caller / ms_cli WAV writer / SBC audio sink
       ├── ms_server -> 20 ms Opus packet -> flushed Ogg page -> chunked HTTP stream
       └── Tauri IDE Web Audio preview buffer (Phase 4)
```

## 5. Concurrency & Memory Model
- **`VoiceModel` (`Arc<VoiceModel>`):** Immutable after `.msv.json` load (`<= 512 KB` typical, hard cap `<= 2 MB`, `NFR-02`); shared lock-free across synthesis streams/threads.
- **`UtteranceStream`:** Owns pre-allocated LSP/LPC delay lines (max order `32`), 5-band noise shaping filters, comb buffer, postfilter state, oscillator phases, PRNG state, and token cursor (`< 24 KB` state per active stream). `Send`, single-writer, zero `alloc` inside `render_frame(&mut [f32])`.
- **`ms_server`:** Async Tokio tasks handle HTTP sockets; each stream pulls `20 ms` frames (`480` samples @ `24 kHz`) synchronously or via `spawn_blocking` bounded channel (capacity `4` frames) so slow network clients apply backpressure without buffering full utterances in RAM.
- **`ms_ide`:** Runs `ms_fitter` stages on background worker threads, streaming progress snapshots over Tauri IPC channels so the UI stays responsive at 60 fps.

## 6. Error & Safety Policy (`NFR-05`)
- No `unwrap()`/`expect()` on runtime inputs across `crates/*`.
- Typed crate errors: `EngineError` (`InvalidModel`, `UnsupportedLang`, `InvalidParam`), `FitterError`, `ServerError`.
- Out-of-range `ProsodyParams` are clamped at API boundaries; LSP vectors are strictly sorted with minimum spacing (`Δω >= 0.004 rad`), guaranteeing every synthesized all-pole filter has all poles strictly inside the unit circle (no `NaN`/`Inf` blowups).

## 7. Verification Hooks (`NFR-06`)
- **Dependency gate:** `cargo tree -p ms_engine` asserts absence of `tauri`, `tokio`, `axum`, `opus`, and `ms_fitter`.
- **Allocation gate:** Custom counting-allocator test asserts `0` heap allocations across repeated `render_frame` calls after `UtteranceStream` construction.

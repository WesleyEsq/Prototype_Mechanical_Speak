# AGENTS.md — Mechanical_Speak

Operational rules for AI agents and contributors working in this repository.

## 1. Source of Truth
- Read `doc/srs.md` before planning or implementing any feature; reference stable `REQ-xx` / `NFR-xx` IDs in plans and tests.
- Load linked docs in `doc/` on demand once created. Do not silently resolve items in `doc/srs.md` §6 (Open Questions)—ask or document an explicit decision first.
- Keep `doc/srs.md` slim; put detailed schemas, DSP math, and API specs in their dedicated `doc/*.md` files and remove `*(planned)*` in §7 when created.

## 2. Architecture Boundaries
- **Core `engine` crate:** Pure Rust only. No GUI (Tauri), HTTP, Opus encoder, or offline voice-fitting dependencies.
- **Hot synthesis loop:** Zero heap allocations inside per-frame rendering (`render_frame(&mut [f32])`); clamp DSP coefficients to prevent `NaN`/`Inf` blowups.
- **Separate `fitter` crate:** All native corpus parsing (`corpus.json`, WAV), pitch-adaptive envelope/LSP extraction, and optimization live outside `engine` so SBC runtime binaries stay minimal. No legacy `oto.ini` or `TextGrid` parsers inside core crates.
- **Opus isolation:** Keep Opus encoding in the HTTP `server` crate (or a dedicated audio-codec wrapper), never inside `engine`.
- **Data hygiene (`artifacts/` 3-bucket layout):** Never commit raw voicebank recordings or external corpora. Keep local assets strictly inside git-ignored `artifacts/` with **zero loose files at the root**:
  - `artifacts/datasets/<name>/` — Read-only external sources (voicebanks, raw lexicons). Never auto-delete.
  - `artifacts/projects/<voice_slug>/` — Resumable Phase 3/4 voice-fitting workspaces (`corpus.json`, stage checkpoints, exports).
  - `artifacts/scratch/` — Ephemeral agent renders, spectrograms, and sweeps. Reuse fixed filenames (`check.wav`, `before.wav`, `after.wav`, `sweep.wav`) while iterating and prune scratch files once a task finishes.

## 3. Backend TDD Workflow (Mandatory)
All Rust backend crates (`engine`, `fitter`, `server`) follow **Red -> Green -> Refactor**:
1. **Red:** Write failing unit or invariant tests specifying the contract *before* writing implementation code.
2. **Green:** Write the minimal implementation to make the new tests pass without breaking existing tests.
3. **Refactor:** Clean up while keeping the suite green.

### What to Test
- **Deterministic logic (classic unit tests):** text normalization, `en`/`ja`/`es` G2P mappings, prosody scheduling, model binary serialization/versioning, label parsers, Ogg Opus page framing, and HTTP routes.
- **DSP & synthesis (invariant tests, NOT raw float snapshots):**
  - *Filter stability:* fuzz extreme LSP vectors (including near-colliding angles), `tract_warp`, `clarity`, and abrupt transitions -> zero `NaN`/`Inf`, bounded peak amplitude, clean decay to silence.
  - *Chunk continuity:* rendering `N` consecutive `20 ms` frames equals rendering one contiguous buffer (no clicks or phase resets).
  - *Acoustic targets:* synthesized canonical vowels reproduce target LSP spectral envelopes and `F0` within tolerance, and `LPC -> LSP -> LPC` round-trips cleanly.
- **Voice fitting (synthetic round-trip tests):** synthesize audio from known ground-truth parameters -> run fitter -> assert parameter recovery within tolerance. CI and `cargo test` must pass **100% offline with `artifacts/` absent**.

## 4. Verification Before Finishing
- Run `cargo test --workspace` and ensure all tests pass before marking backend work complete.
- Never bypass failing tests, lower tolerances without documenting why, or add `unwrap()`/`expect()` on untrusted runtime inputs in library crates.

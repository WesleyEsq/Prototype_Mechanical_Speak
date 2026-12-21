# Tauri Voice Authoring IDE — Mechanical_Speak

- **Covers:** `REQ-04`, `REQ-05`, `REQ-06`, `NFR-03`, `NFR-04`
- **Parent:** `doc/srs.md`

## 1. Stack & Phase Note (`NFR-03`)
- **Build Phase:** **Phase 4** (built after `ms_engine`, `ms_server`, and `ms_fitter` are verified and sounding great).
- **Shell:** Tauri v2 (`apps/ide/src-tauri`, crate `ms_ide`) linking `ms_engine` and `ms_fitter` directly in-process on Linux (`x86_64` WebKitGTK).
- **Frontend:** Svelte 5 (runes `$state` / `$derived`), TypeScript, Vite (`apps/ide`).
- **Graphics:** Pure **HTML5 Canvas 2D** (no WebGL dependency, avoiding Wayland/WebKitGTK GPU driver glitches).
- **Audio Preview:** Browser Web Audio API (`AudioContext`) playing `24 kHz` mono `Float32Array` buffers returned over Tauri binary IPC—zero temp WAV files on disk.

## 2. Workspace Layout & 5-Step Workflow (`REQ-06`)
Persistent 3-zone shell:
1. **Left Rail — Pipeline Stepper:** Stages 1–5 (`doc/voice-fitting.md`) with status badges (`locked` | `stale` | `running` | `done`).
2. **Center Workbench — Stage View + Canvas 2D Inspector:**
   - **Step 1 (Native Corpus):** Folder picker (defaults inside `artifacts/`) loading `corpus.json`, plus clip validation table with SNR/clipping warnings.
   - **Step 2 (Alignment):** Clip selector + Canvas 2D waveform/spectrogram with draggable phoneme boundaries (`onset`, `steady_start`, `steady_end`, `release`) and lock toggle (`user_locked`).
   - **Step 3 (Envelope & Aperiodicity):** Visualizes `F0`, the smoothed **LSP spectral envelope**, and 5-band aperiodicity overlaid on the spectrogram; allows smoothing outlier frames or editing band aperiodicity weights.
   - **Step 4 (Timbre & Cross-Lingual Fit):** Live LSD convergence chart, `speaker` sliders (`tract_warp`, `clarity`, `metallic_source_mix`, `metallic_comb_gain`, `chassis_freqs_hz`, `chassis_mix`, `pitch_quantize`), and a 56-phone grid distinguishing corpus-fitted phones (`observed: true`) from warped cross-lingual priors (`observed: false`).
   - **Step 5 (Presets & Export):** Author named `emotion_presets`, run `en`/`ja`/`es` audit checks, and export standalone `<voice_id>.msv.json`.
3. **Right Dock — Live Audition & A/B Compare:**
   - Prompt box, language selector (`en` | `ja` | `es`), emotion preset picker, and live `ProsodyParams` knobs (`doc/synthesis-dsp.md`).
   - **A/B Toggle:** Instant switch between original reference clip PCM (when inspecting a corpus segment) and `ms_engine` synthesized PCM.

## 3. Canvas 2D Layered Renderer
Splits static bitmaps from 60 fps interactive overlays so zooming/scrubbing never re-runs STFT on the UI thread:
- **Layer 0 (Static `OffscreenCanvas` / `ImageBitmap`):** Grayscale/inferno log-magnitude STFT spectrogram (`0–12 kHz`) + min/max waveform envelope; re-rendered only on clip change or zoom viewport change.
- **Layer 1 (Interactive Overlay `<canvas>`):** Phoneme boundary hairlines, LSP envelope contour / `F0` curve, and `requestAnimationFrame` audio playhead cursor.

## 4. Tauri v2 IPC Command Surface
All commands return `Result<T, IdeErrorDto>` (`{ code: string, message: string }`):

| Command | Arguments | Returns / Events |
| :--- | :--- | :--- |
| `open_or_create_project` | `{ slug, corpus_path?, base_lang }` | `ProjectStateDto` |
| `run_fitting_stage` | `{ stage: 1..=5, on_progress: Channel<StageProgress> }` | `StageSummaryDto` (streams `%`, current clip, LSD) |
| `cancel_fitting_stage` | `{}` | `()` (sets atomic cancel flag in `ms_fitter`) |
| `get_clip_inspector_data` | `{ clip_id }` | Binary spectrogram tiles + `SegmentsAndFeaturesDto` |
| `save_segment_override` | `{ clip_id, segments }` | Marks `user_locked = true`; marks Stages `>= 3` stale |
| `update_model_params` | `{ speaker?, phone?, preset? }` | Updated in-memory `VoiceModel` summary |
| `audition_synthesize` | `{ text, lang, params: ProsodyParams }` | `tauri::ipc::Response` (raw `f32le` `24 kHz` mono bytes) |
| `export_voice_model` | `{ output_path }` | `{ bytes_written, observed_phones }` |

## 5. Verification (`REQ-06`, `NFR-06`)
- Rust IPC handler integration tests exercise `open_or_create_project -> run_fitting_stage(1..=5) -> audition_synthesize -> export_voice_model` headlessly against synthetic native `corpus.json` fixtures without spinning up a WebKitGTK window.

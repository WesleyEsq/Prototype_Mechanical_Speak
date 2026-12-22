# Progressive Ogg Opus HTTP API & Chat Client — Mechanical_Speak

- **Covers:** `REQ-08`, `REQ-09`, `NFR-01`, `NFR-03`, `NFR-05`, `NFR-06`
- **Parent:** `doc/srs.md`

## 1. Overview
`ms_server` wraps `ms_engine` in an Axum HTTP server (`REQ-08`) and serves the compiled `apps/chat-web` SPA (`REQ-09`). Synthesis frames (`20 ms` `f32` mono @ `24 kHz` or `48 kHz`) are encoded straight into Opus packets and flushed as low-latency RFC 7845 Ogg pages so playback starts before full-utterance synthesis completes (`< 150 ms` local time-to-first-chunk, `NFR-01`).

## 2. HTTP Endpoints

### 2.1 `GET /api/voices`
Returns loaded `.msv.json` models and runtime language capabilities:
```json
{
  "voices": [
    {
      "voice_id": "rei_mech_v1",
      "display_name": "Rei Mechanical v1",
      "base_lang": "ja",
      "supported_langs": ["en", "ja", "es"],
      "ja_kanji_enabled": true,
      "sample_rate": 24000,
      "emotion_presets": ["neutral", "happy", "sad", "angry", "robotic"]
    }
  ]
}
```

### 2.2 `POST /api/speak` (Direct Chunked Ogg Opus Stream)
- **Request (`application/json`):**
  ```json
  {
    "text": "System online. Ready for synthesis.",
    "lang": "en",
    "voice_id": "rei_mech_v1",
    "params": {
      "emotion_preset": "expressive",
      "pitch_shift_semitones": 0.0,
      "pitch_quantize": 0.05,
      "expressiveness": 1.25,
      "speed": 1.0,
      "volume": 1.0,
      "vibrato_depth": 0.12,
      "vibrato_rate_hz": 5.5,
      "jitter": 0.02,
      "shimmer": 0.02,
      "breathiness": 0.02,
      "tract_warp": 0.0,
      "clarity": 0.68,
      "metallic_resonance": 0.22
    }
  }
  ```
  *(`params` and all nested fields are optional; omitted fields fall back to `.msv.json` defaults.)*
- **Response (`200 OK`):**
  - `Content-Type: audio/ogg; codecs=opus`
  - `Transfer-Encoding: chunked`
  - `Cache-Control: no-store`
  - `X-Content-Type-Options: nosniff`

### 2.3 `POST /api/speak/ticket` -> `GET /api/speak/stream/:ticket`
Because HTML `<audio src="...">` elements issue `GET` requests only (and may send probe/range requests before playback), `POST /api/speak/ticket` validates the JSON payload above, stores it in a bounded in-memory ring (`max 256` tickets, **`30 s` idempotent TTL**), and returns `200 OK`:
```json
{ "stream_url": "/api/speak/stream/9f3c2a1e..." }
```
`GET /api/speak/stream/:ticket` emits the exact chunked `audio/ogg; codecs=opus` response as `POST /api/speak` while the ticket is valid. For message **replay** or **download `.opus`**, the client either re-calls `POST /api/speak` or reads from a tiny bounded server-side LRU cache of recently completed streams.

### 2.4 `GET /api/health` & Error Contract (`NFR-05`)
- `GET /api/health` -> `200 OK` `{ "status": "ok", "voices_loaded": 1 }`.
- Input limits: `text` non-empty and `<= 4096` UTF-8 bytes; unknown `voice_id` -> `404`; empty/oversized `text` or unsupported `lang` -> `400` JSON `{ "error": "invalid_request", "message": "..." }` before streaming headers are sent.

## 3. Progressive Ogg Opus Framing (`REQ-08`, `NFR-01`)
Compliant with RFC 7845 (`libopus` / `audiopus` restricted exclusively to `ms_server`, `32 kbps` VBR mono, `20 ms` frames):
1. **Page 0 (`BOS` flag):** `OpusHead` (`19 B`, version `1`, `1` channel, pre-skip queried dynamically via **`OPUS_GET_LOOKAHEAD`** at `48 kHz` granule base—never hardcoded—input sample rate matching the model, `0 dB` output gain, mapping family `0`). Flushed immediately.
2. **Page 1:** `OpusTags` (`vendor = "Mechanical_Speak"`). Flushed immediately with Page 0.
3. **Startup Audio Pages (first `200 ms`):** Flush **1 Opus packet (`20 ms`) per Ogg page** so browsers/players cross their decode threshold immediately (`< 150 ms` TTFC).
4. **Steady Audio Pages:** Flush every **2 Opus packets (`40 ms`, `1920` granule increment @ `48 kHz`)** to keep Ogg header overhead `< 4%`.
5. **Final Page (`EOS` flag):** Sets exact trimmed `48 kHz` granule position for sample-accurate end-of-utterance cutoff. If a client disconnects mid-stream, `UtteranceStream` drops cleanly and stops CPU synthesis immediately.

## 4. Chat Demo Web Client (`REQ-09`)
Built in `apps/chat-web` (Svelte 5 + TypeScript + Vite):
- **Chat Thread:** Scrollable prompt/reply timeline. Submitting text calls `POST /api/speak/ticket`, appends a reply bubble bound to `<audio src={stream_url} autoplay>`, and visualizes real-time output level via Web Audio `AnalyserNode` (`createMediaElementSource`).
- **Per-Message Controls:** Play/pause, scrub bar (once stream completes), replay, and download `.opus` (via re-`POST /api/speak` or bounded server LRU cache, since `<audio>` does not expose raw stream bytes to JS).
- **Synthesis Control Drawer:** Voice selector, language toggle (`en` | `ja` | `es`), personality/register preset pills (`neutral`, `expressive`, `cheerful_high`, `cool_low`, `deadpan`, `soft`, `singing`, `robotic`), and real-time sliders for `volume` (applied immediately via Web Audio `GainNode` + sent on next turn), `expressiveness`, `speed`, `pitch_shift_semitones`, `pitch_quantize`, `tract_warp`, `clarity`, `metallic_resonance`, `vibrato_depth`, and `breathiness`.

## 5. Verification Hooks (`NFR-06`)
- **Progressive arrival test:** Async HTTP test asserts `OpusHead`, `OpusTags`, and the first audio Ogg page arrive on the wire while a slow multi-sentence utterance is still synthesizing.
- **RFC 7845 decode test:** Streamed response bytes validate Ogg CRC32 page checksums, monotonic `BOS -> audio -> EOS` granule positions, and decode back to non-silent `f32` PCM without decoder errors.
- **Backpressure/cancel test:** Dropping the HTTP response stream after page 2 terminates `UtteranceStream` synthesis before remaining frames render.

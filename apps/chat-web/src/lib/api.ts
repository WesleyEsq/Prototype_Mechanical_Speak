export type LanguageCode = 'en' | 'ja' | 'es';

export interface VoiceSummary {
  voice_id: string;
  display_name: string;
  base_lang: LanguageCode;
  supported_langs: LanguageCode[];
  ja_kanji_enabled: boolean;
  sample_rate: number;
  emotion_presets: string[];
}

export interface VoicesResponse {
  voices: VoiceSummary[];
}

export interface HealthResponse {
  status: string;
  voices_loaded: number;
}

export interface ControlParams {
  emotion_preset: string;
  volume: number;
  speed: number;
  pitch_shift_semitones: number;
  pitch_quantize: number;
  tract_warp: number;
  clarity: number;
  metallic_resonance: number;
  vibrato_depth: number;
  breathiness: number;
}

export interface SpeakRequest {
  text: string;
  lang: LanguageCode;
  voice_id: string;
  params: Partial<ControlParams>;
}

export interface TicketResponse {
  stream_url: string;
}

export interface ApiErrorBody {
  error: string;
  message: string;
}

export const MAX_TEXT_BYTES = 4096;

export const PRESET_DEFAULTS: Record<string, Partial<ControlParams>> = {
  neutral: {
    volume: 1.0,
    speed: 0.96,
    pitch_shift_semitones: 0.0,
    pitch_quantize: 0.35,
    tract_warp: 0.05,
    clarity: 0.55,
    metallic_resonance: 0.3,
    vibrato_depth: 0.18,
    breathiness: 0.2,
  },
  soft: {
    volume: 1.0,
    speed: 0.94,
    pitch_shift_semitones: 0.4,
    pitch_quantize: 0.22,
    tract_warp: 0.05,
    clarity: 0.42,
    metallic_resonance: 0.14,
    vibrato_depth: 0.24,
    breathiness: 0.32,
  },
  robotic: {
    volume: 1.0,
    speed: 1.0,
    pitch_shift_semitones: 0.0,
    pitch_quantize: 0.95,
    tract_warp: 0.06,
    clarity: 0.9,
    metallic_resonance: 0.95,
    vibrato_depth: 0.0,
    breathiness: 0.0,
  },
};

export function defaultsForPreset(preset: string): ControlParams {
  const base = PRESET_DEFAULTS[preset] ?? PRESET_DEFAULTS.neutral;
  return {
    emotion_preset: preset,
    volume: base.volume ?? 1.0,
    speed: base.speed ?? 0.96,
    pitch_shift_semitones: base.pitch_shift_semitones ?? 0.0,
    pitch_quantize: base.pitch_quantize ?? 0.35,
    tract_warp: base.tract_warp ?? 0.05,
    clarity: base.clarity ?? 0.5,
    metallic_resonance: base.metallic_resonance ?? 0.3,
    vibrato_depth: base.vibrato_depth ?? 0.18,
    breathiness: base.breathiness ?? 0.24,
  };
}

async function parseError(resp: Response): Promise<string> {
  try {
    const body = (await resp.json()) as Partial<ApiErrorBody>;
    if (body.message) return body.message;
  } catch {
    // ignore non-JSON body
  }
  return `HTTP ${resp.status} ${resp.statusText}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch('/api/health');
  if (!resp.ok) throw new Error(await parseError(resp));
  return (await resp.json()) as HealthResponse;
}

export async function fetchVoices(): Promise<VoiceSummary[]> {
  const resp = await fetch('/api/voices');
  if (!resp.ok) throw new Error(await parseError(resp));
  const data = (await resp.json()) as VoicesResponse;
  return data.voices;
}

export async function createSpeakTicket(req: SpeakRequest): Promise<TicketResponse> {
  const resp = await fetch('/api/speak/ticket', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return (await resp.json()) as TicketResponse;
}

export async function fetchOpusBlob(streamUrl: string, fallbackReq: SpeakRequest): Promise<Blob> {
  // First try the ticket stream URL (served instantly from server LRU cache if completed).
  const cachedResp = await fetch(streamUrl);
  if (cachedResp.ok) {
    return await cachedResp.blob();
  }
  // If ticket expired or evicted from LRU, re-synthesize via POST /api/speak.
  const directResp = await fetch('/api/speak', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(fallbackReq),
  });
  if (!directResp.ok) throw new Error(await parseError(directResp));
  return await directResp.blob();
}

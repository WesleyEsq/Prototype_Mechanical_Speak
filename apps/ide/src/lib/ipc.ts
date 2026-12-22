export type LanguageCode = 'en' | 'ja' | 'es';
export type StageStatus = 'locked' | 'ready' | 'stale' | 'running' | 'done';

export const PHONE_SYMBOLS_56: readonly string[] = [
  'SIL', 'BR',
  'i', 'I', 'e', 'E', '{', 'a', 'A', 'O', 'o', 'U', 'u', 'M', '@', 'V', '3',
  'eI', 'aI', 'OI', 'aU', 'oU',
  'p', 'b', 't', 'd', 'k', 'g',
  'tS', 'dZ', 'ts', 'dz',
  'f', 'v', 'T', 'D', 's', 'z', 'S', 'Z', 'C', 'p\\', 'x', 'h',
  'm', 'n', 'J', 'N', 'N\\',
  'l', 'r\\', '4', 'rr',
  'j', 'w', 'Q',
];

export interface StageStateDto {
  stage: number;
  label: string;
  status: StageStatus;
  hash: string | null;
}

export interface StageProgress {
  stage: number;
  percent: number;
  message: string;
  current_clip: string | null;
  lsd_db: number | null;
}

export interface AudioStats {
  raw_peak: number;
  raw_rms: number;
  norm_gain_db: number;
  dc_offset: number;
  clipped_ratio: number;
  snr_db: number;
}

export interface ConditionedClip {
  id: string;
  source_wav: string;
  cache_path: string;
  src_sample_rate: number;
  sample_rate: number;
  num_samples: number;
  duration_ms: number;
  stats: AudioStats;
  warnings: string[];
}

export interface SpeakerParams {
  f0_mean_hz: number;
  f0_min_hz: number;
  f0_max_hz: number;
  tract_warp: number;
  glottal_open_quotient: number;
  spectral_tilt: number;
  metallic_source_mix: number;
  metallic_comb_gain: number;
  metallic_comb_detune: number;
  metallic_comb_harmonic: number;
  metallic_comb_damp: number;
  harmonic_tilt: number;
  odd_even_balance: number;
  voiced_ap_floor: number;
  harmonic_rolloff_hz: number;
  chassis_freqs_hz: [number, number];
  chassis_bw_hz: [number, number];
  chassis_mix: number;
  default_pitch_quantize: number;
  default_expressiveness: number;
  default_jitter: number;
  default_shimmer: number;
  default_breathiness: number;
  default_clarity: number;
  default_metallic_resonance: number;
}

export interface ModelSummaryDto {
  voice_id: string;
  display_name: string;
  base_lang: LanguageCode;
  sample_rate: number;
  lsp_order: number;
  observed_phones: number;
  total_phones: number;
  diphone_count: number;
  speaker: SpeakerParams;
  emotion_presets: string[];
  observed_symbols: string[];
}

export interface ProjectStateDto {
  project_dir: string;
  voice_id: string;
  display_name: string;
  base_lang: LanguageCode;
  sample_rate: number;
  lsp_order: number;
  has_corpus: boolean;
  clips: ConditionedClip[];
  clip_ids: string[];
  stages: StageStateDto[];
  model: ModelSummaryDto | null;
}

export interface OpenProjectRequest {
  project_dir: string;
  corpus_path?: string | null;
  base_lang: LanguageCode;
  voice_id?: string | null;
  display_name?: string | null;
}

export interface StageSummaryDto {
  stage: number;
  message: string;
  lsd_db: number | null;
  observed_phones: number | null;
  bytes_written: number | null;
  project_state: ProjectStateDto;
}

export interface AlignedSegment {
  phone: string;
  onset_ms: number;
  steady_start_ms: number;
  steady_end_ms: number;
  release_ms: number;
  burst_peak_ms: number | null;
  burst_duration_ms: number;
  user_locked: boolean;
}

export interface FrameOverlayDto {
  center_ms: number;
  f0_hz: number;
  voiced: boolean;
  rms_db: number;
  aperiodicity: [number, number, number, number, number];
  env_db: number[];
}

export interface ClipInspectorDto {
  clip_id: string;
  sample_rate: number;
  duration_ms: number;
  spec_frames: number;
  spec_bins: number;
  max_freq_hz: number;
  spec_u8: number[];
  waveform_peaks: number[];
  segments: AlignedSegment[];
  frames: FrameOverlayDto[];
  reference_pcm_f32le: number[];
}

export interface AuditionParams {
  emotion_preset: string;
  pitch_shift_semitones: number;
  pitch_quantize: number;
  expressiveness: number;
  speed: number;
  volume: number;
  vibrato_depth: number;
  breathiness: number;
  tract_warp: number;
  clarity: number;
  metallic_resonance: number;
}

export interface ModelParamPatch {
  metallic_resonance?: number;
  clarity?: number;
  pitch_quantize?: number;
  expressiveness?: number;
  tract_warp?: number;
  preset_name?: string;
  preset_overrides?: Partial<AuditionParams>;
}

export interface ExportResultDto {
  output_path: string;
  bytes_written: number;
  observed_phones: number;
  total_phones: number;
  en_rms: number;
  ja_rms: number;
  es_rms: number;
  peak: number;
}

interface TauriInternals {
  invoke: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
  transformCallback: (cb: (msg: unknown) => void, once?: boolean) => number;
}

function getTauri(): TauriInternals | null {
  if (typeof window === 'undefined') return null;
  const internals = (window as unknown as { __TAURI_INTERNALS__?: TauriInternals }).__TAURI_INTERNALS__;
  return internals ?? null;
}

export function isTauriRuntime(): boolean {
  return getTauri() !== null;
}

async function invokeCmd<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const tauri = getTauri();
  if (!tauri) {
    throw new Error(
      'Tauri desktop runtime not detected. Launch inside Mechanical_Speak Studio (apps/ide/src-tauri) after installing webkit2gtk-4.1.'
    );
  }
  return await tauri.invoke<T>(cmd, args);
}

export async function openOrCreateProject(req: OpenProjectRequest): Promise<ProjectStateDto> {
  return invokeCmd<ProjectStateDto>('open_or_create_project', { req });
}

export async function runFittingStage(
  stage: number,
  onProgress: (p: StageProgress) => void
): Promise<StageSummaryDto> {
  const tauri = getTauri();
  if (!tauri) {
    throw new Error('Tauri desktop runtime not detected.');
  }
  const cbId = tauri.transformCallback((payload) => {
    const evt = payload as { message?: StageProgress } | StageProgress;
    if (evt && 'stage' in evt && 'percent' in evt) {
      onProgress(evt);
    } else if (evt && 'message' in evt && evt.message) {
      onProgress(evt.message);
    }
  });
  return tauri.invoke<StageSummaryDto>('run_fitting_stage', {
    stage,
    onProgress: `__CHANNEL__:${cbId}`,
  });
}

export async function cancelFittingStage(): Promise<void> {
  return invokeCmd<void>('cancel_fitting_stage');
}

export async function getClipInspectorData(clipId: string): Promise<ClipInspectorDto> {
  return invokeCmd<ClipInspectorDto>('get_clip_inspector_data', { clipId });
}

export async function saveSegmentOverride(
  clipId: string,
  segments: AlignedSegment[]
): Promise<ProjectStateDto> {
  return invokeCmd<ProjectStateDto>('save_segment_override', { clipId, segments });
}

export async function updateModelParams(patch: ModelParamPatch): Promise<ModelSummaryDto> {
  return invokeCmd<ModelSummaryDto>('update_model_params', { patch });
}

export async function auditionSynthesize(
  text: string,
  lang: LanguageCode,
  params: AuditionParams
): Promise<Float32Array> {
  const raw = await invokeCmd<ArrayBuffer | Uint8Array | number[]>('audition_synthesize', {
    text,
    lang,
    params,
  });
  return decodeF32Le(raw);
}

export async function exportVoiceModel(outputPath: string): Promise<ExportResultDto> {
  return invokeCmd<ExportResultDto>('export_voice_model', { outputPath });
}

export function decodeF32Le(raw: ArrayBuffer | Uint8Array | number[]): Float32Array {
  let bytes: Uint8Array;
  if (raw instanceof ArrayBuffer) {
    bytes = new Uint8Array(raw);
  } else if (raw instanceof Uint8Array) {
    bytes = raw;
  } else {
    bytes = new Uint8Array(raw);
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Float32Array(copy.buffer);
}

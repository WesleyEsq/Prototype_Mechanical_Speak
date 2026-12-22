<script lang="ts">
  import type { ControlParams, LanguageCode, VoiceSummary } from './api';
  import { defaultsForPreset } from './api';

  interface Props {
    voices: VoiceSummary[];
    voiceId: string;
    lang: LanguageCode;
    params: ControlParams;
    onSelectVoice: (id: string) => void;
    onSelectLang: (lang: LanguageCode) => void;
    onUpdateParams: (next: ControlParams) => void;
  }

  let {
    voices,
    voiceId,
    lang,
    params,
    onSelectVoice,
    onSelectLang,
    onUpdateParams,
  }: Props = $props();

  let activeVoice = $derived(voices.find((v) => v.voice_id === voiceId) ?? voices[0]);
  let presets = $derived(
    activeVoice?.emotion_presets?.length ? activeVoice.emotion_presets : ['neutral', 'robotic', 'soft']
  );

  interface SliderSpec {
    key: Exclude<keyof ControlParams, 'emotion_preset'>;
    label: string;
    min: number;
    max: number;
    step: number;
    unit?: string;
    hint?: string;
  }

  const SLIDERS: SliderSpec[] = [
    { key: 'volume', label: 'Volume', min: 0.0, max: 1.5, step: 0.05, unit: '×', hint: 'Live gain + next turn' },
    { key: 'expressiveness', label: 'Expressiveness', min: 0.0, max: 2.0, step: 0.05, hint: 'Pitch & dynamic life' },
    { key: 'pitch_shift_semitones', label: 'Pitch Shift', min: -12.0, max: 12.0, step: 0.5, unit: ' st', hint: 'Auto high/low register' },
    { key: 'speed', label: 'Speed', min: 0.5, max: 2.0, step: 0.05, unit: '×' },
    { key: 'pitch_quantize', label: 'Pitch Quantize', min: 0.0, max: 1.0, step: 0.05 },
    { key: 'tract_warp', label: 'Tract Warp', min: -0.35, max: 0.35, step: 0.01 },
    { key: 'clarity', label: 'Clarity', min: 0.0, max: 1.0, step: 0.05 },
    { key: 'metallic_resonance', label: 'Metallic Sheen', min: 0.0, max: 1.0, step: 0.05 },
    { key: 'vibrato_depth', label: 'Vibrato Depth', min: 0.0, max: 1.0, step: 0.05 },
    { key: 'breathiness', label: 'Breathiness', min: 0.0, max: 1.0, step: 0.02 },
  ];

  const LANGS: { code: LanguageCode; label: string }[] = [
    { code: 'en', label: 'EN' },
    { code: 'ja', label: 'JA' },
    { code: 'es', label: 'ES' },
  ];

  function selectPreset(preset: string) {
    onUpdateParams(defaultsForPreset(preset, activeVoice));
  }

  function formatPresetLabel(preset: string): string {
    return preset.replace(/_/g, ' ');
  }

  function updateNumber(key: Exclude<keyof ControlParams, 'emotion_preset'>, value: number) {
    onUpdateParams({ ...params, [key]: value });
  }

  function formatVal(val: number, unit?: string): string {
    const fixed = Math.abs(val) < 0.005 ? '0.00' : val.toFixed(2);
    return unit ? `${fixed}${unit}` : fixed;
  }
</script>

<aside class="controls-panel" aria-label="Synthesis controls">
  <div class="panel-header">
    <h2>Synth Rack</h2>
    <button
      type="button"
      class="reset-btn"
      onclick={() => selectPreset(params.emotion_preset)}
      title="Reset sliders to active preset defaults"
    >
      Reset
    </button>
  </div>

  <div class="field">
    <label for="voice-select">Voice Model</label>
    <select
      id="voice-select"
      value={voiceId}
      onchange={(e) => onSelectVoice((e.currentTarget as HTMLSelectElement).value)}
    >
      {#each voices as voice (voice.voice_id)}
        <option value={voice.voice_id}>
          {voice.display_name} ({Math.round(voice.sample_rate / 1000)} kHz)
        </option>
      {/each}
    </select>
  </div>

  <div class="field">
    <span class="field-label">Language</span>
    <div class="pill-row">
      {#each LANGS as item (item.code)}
        <button
          type="button"
          class={['pill', lang === item.code && 'active']}
          onclick={() => onSelectLang(item.code)}
        >
          {item.label}
        </button>
      {/each}
    </div>
  </div>

  <div class="field">
    <span class="field-label">Personality / Register Mode</span>
    <div class="pill-row">
      {#each presets as preset (preset)}
        <button
          type="button"
          class={['pill', params.emotion_preset === preset && 'active']}
          onclick={() => selectPreset(preset)}
        >
          {formatPresetLabel(preset)}
        </button>
      {/each}
    </div>
  </div>

  <div class="sliders">
    {#each SLIDERS as spec (spec.key)}
      <div class="slider-row">
        <div class="slider-top">
          <label for={`slider-${spec.key}`}>
            {spec.label}
            {#if spec.hint}
              <span class="hint">{spec.hint}</span>
            {/if}
          </label>
          <span class="mono-val">{formatVal(params[spec.key], spec.unit)}</span>
        </div>
        <input
          id={`slider-${spec.key}`}
          type="range"
          min={spec.min}
          max={spec.max}
          step={spec.step}
          value={params[spec.key]}
          oninput={(e) =>
            updateNumber(spec.key, parseFloat((e.currentTarget as HTMLInputElement).value))}
        />
      </div>
    {/each}
  </div>
</aside>

<style>
  .controls-panel {
    display: flex;
    flex-direction: column;
    gap: 14px;
    padding: 16px;
    background: var(--panel);
    border-left: 1px solid var(--border);
    overflow-y: auto;
    height: 100%;
  }

  .panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .panel-header h2 {
    margin: 0;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }

  .reset-btn {
    padding: 3px 10px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
    color: var(--muted);
    font-size: 12px;
  }

  .reset-btn:hover {
    color: var(--text);
    border-color: var(--accent);
  }

  .field {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  label,
  .field-label {
    font-size: 12px;
    color: var(--muted);
    font-weight: 500;
  }

  select {
    width: 100%;
    padding: 7px 10px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
    color: var(--text);
  }

  .pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }

  .pill {
    flex: 1;
    min-width: 64px;
    padding: 6px 10px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    text-transform: capitalize;
    transition: border-color 0.12s, background 0.12s, color 0.12s;
  }

  .pill:hover {
    color: var(--text);
  }

  .pill.active {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }

  .sliders {
    display: flex;
    flex-direction: column;
    gap: 11px;
    padding-top: 4px;
    border-top: 1px solid var(--border);
  }

  .slider-row {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .slider-top {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }

  .hint {
    margin-left: 6px;
    font-size: 10px;
    color: var(--cyan);
    font-weight: 400;
  }

  .mono-val {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text);
  }

  input[type='range'] {
    width: 100%;
    margin: 0;
  }
</style>

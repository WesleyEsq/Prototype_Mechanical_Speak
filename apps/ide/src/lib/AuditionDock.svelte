<script lang="ts">
  import type { AuditionParams, ClipInspectorDto, LanguageCode, ModelSummaryDto } from './ipc';
  import { auditionSynthesize, decodeF32Le } from './ipc';

  interface Props {
    model: ModelSummaryDto | null;
    activeClip: ClipInspectorDto | null;
    params: AuditionParams;
    onChangeParams: (next: AuditionParams) => void;
    onPlayhead?: (ms: number) => void;
  }

  let { model, activeClip, params, onChangeParams, onPlayhead }: Props = $props();

  let prompt = $state('Hello! I am Adachi Rei, a real robot! How are you doing today?');
  let lang = $state<LanguageCode>('en');
  let abMode = $state<'synth' | 'ref'>('synth');
  let status = $state<string>('Idle');
  let busy = $state(false);
  let lastSynthPcm: Float32Array | null = null;
  let audioCtx: AudioContext | null = null;
  let rafId = 0;

  function ensureAudioCtx(): AudioContext {
    if (!audioCtx) {
      audioCtx = new AudioContext();
    }
    if (audioCtx.state === 'suspended') {
      void audioCtx.resume();
    }
    return audioCtx;
  }

  function playBuffer(samples: Float32Array, sampleRate: number) {
    const ctx = ensureAudioCtx();
    const buf = ctx.createBuffer(1, samples.length, sampleRate);
    buf.getChannelData(0).set(samples);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    const startAt = ctx.currentTime;
    const durMs = (samples.length * 1000) / sampleRate;
    cancelAnimationFrame(rafId);
    const tick = () => {
      const elapsedMs = (ctx.currentTime - startAt) * 1000;
      if (elapsedMs >= durMs) {
        onPlayhead?.(0);
        return;
      }
      onPlayhead?.(elapsedMs);
      rafId = requestAnimationFrame(tick);
    };
    src.start(startAt);
    rafId = requestAnimationFrame(tick);
  }

  async function handleAudition() {
    if (!model) {
      status = 'Run Stage 4 first to load a model';
      return;
    }
    busy = true;
    status = 'Synthesizing...';
    try {
      const pcm = await auditionSynthesize(prompt, lang, params);
      lastSynthPcm = pcm;
      abMode = 'synth';
      playBuffer(pcm, model.sample_rate);
      status = `Played ${(pcm.length / model.sample_rate).toFixed(2)}s @ ${model.sample_rate} Hz`;
    } catch (err) {
      status = err instanceof Error ? err.message : 'Audition failed';
    } finally {
      busy = false;
    }
  }

  function playReference() {
    if (!activeClip || activeClip.reference_pcm_f32le.length === 0) {
      status = 'No reference clip selected';
      return;
    }
    abMode = 'ref';
    const refPcm = decodeF32Le(activeClip.reference_pcm_f32le);
    playBuffer(refPcm, activeClip.sample_rate);
    status = `A/B Reference: ${activeClip.clip_id} (${(activeClip.duration_ms / 1000).toFixed(2)}s)`;
  }

  function replaySynth() {
    if (!lastSynthPcm || !model) {
      void handleAudition();
      return;
    }
    abMode = 'synth';
    playBuffer(lastSynthPcm, model.sample_rate);
    status = `A/B Synthesized (${(lastSynthPcm.length / model.sample_rate).toFixed(2)}s)`;
  }

  function setNum(key: Exclude<keyof AuditionParams, 'emotion_preset'>, val: number) {
    onChangeParams({ ...params, [key]: val });
  }

  const PRESETS = ['neutral', 'expressive', 'cheerful_high', 'cool_low', 'deadpan', 'soft', 'singing', 'robotic'];
  const SLIDERS: { key: Exclude<keyof AuditionParams, 'emotion_preset'>; label: string; min: number; max: number; step: number }[] = [
    { key: 'expressiveness', label: 'Expressiveness', min: 0.0, max: 2.0, step: 0.05 },
    { key: 'pitch_shift_semitones', label: 'Pitch Shift (st)', min: -12.0, max: 12.0, step: 0.5 },
    { key: 'pitch_quantize', label: 'Pitch Quantize', min: 0.0, max: 1.0, step: 0.05 },
    { key: 'clarity', label: 'Clarity', min: 0.0, max: 1.0, step: 0.05 },
    { key: 'metallic_resonance', label: 'Metallic Sheen', min: 0.0, max: 1.0, step: 0.05 },
    { key: 'tract_warp', label: 'Tract Warp', min: -0.35, max: 0.35, step: 0.01 },
    { key: 'speed', label: 'Speed', min: 0.5, max: 2.0, step: 0.05 },
    { key: 'vibrato_depth', label: 'Vibrato', min: 0.0, max: 1.0, step: 0.05 },
    { key: 'breathiness', label: 'Breathiness', min: 0.0, max: 1.0, step: 0.02 },
    { key: 'volume', label: 'Volume', min: 0.0, max: 1.5, step: 0.05 },
  ];
</script>

<aside class="dock">
  <h2>Live Audition &amp; A/B</h2>

  <div class="ab-row">
    <button type="button" class={['ab-btn', abMode === 'ref' && 'active']} onclick={playReference} disabled={!activeClip}>
      A: Reference
    </button>
    <button type="button" class={['ab-btn', abMode === 'synth' && 'active']} onclick={replaySynth} disabled={!model}>
      B: Synthesized
    </button>
  </div>

  <div class="lang-row">
    {#each ['en', 'ja', 'es'] as code}
      <button
        type="button"
        class={['pill', lang === code && 'active']}
        onclick={() => (lang = code as LanguageCode)}
      >
        {code.toUpperCase()}
      </button>
    {/each}
  </div>

  <textarea rows="3" bind:value={prompt} placeholder="Enter audition text..."></textarea>

  <button type="button" class="primary" onclick={handleAudition} disabled={busy || !model}>
    {busy ? 'Rendering...' : 'Synthesize & Play'}
  </button>

  <div class="status">{status}</div>

  <label class="field">
    <span>Preset</span>
    <select
      value={params.emotion_preset}
      onchange={(e) => onChangeParams({ ...params, emotion_preset: (e.currentTarget as HTMLSelectElement).value })}
    >
      {#each model?.emotion_presets?.length ? model.emotion_presets : PRESETS as p}
        <option value={p}>{p.replace(/_/g, ' ')}</option>
      {/each}
    </select>
  </label>

  <div class="sliders">
    {#each SLIDERS as s (s.key)}
      <div class="slider-row">
        <div class="slider-head">
          <span>{s.label}</span>
          <span class="mono">{params[s.key].toFixed(2)}</span>
        </div>
        <input
          type="range"
          min={s.min}
          max={s.max}
          step={s.step}
          value={params[s.key]}
          oninput={(e) => setNum(s.key, parseFloat((e.currentTarget as HTMLInputElement).value))}
        />
      </div>
    {/each}
  </div>
</aside>

<style>
  .dock {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 14px;
    background: var(--panel);
    border-left: 1px solid var(--border);
    overflow-y: auto;
  }

  h2 {
    margin: 0;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }

  .ab-row,
  .lang-row {
    display: flex;
    gap: 6px;
  }

  .ab-btn,
  .pill {
    flex: 1;
    padding: 6px 8px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
    color: var(--muted);
    font-weight: 600;
    font-size: 11px;
  }

  .ab-btn.active,
  .pill.active {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }

  textarea,
  select {
    width: 100%;
    padding: 7px 9px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
    resize: vertical;
  }

  .primary {
    padding: 8px 12px;
    border-radius: 7px;
    border: 1px solid var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 700;
  }

  .status {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--muted);
  }

  .field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 12px;
    color: var(--muted);
  }

  .sliders {
    display: flex;
    flex-direction: column;
    gap: 8px;
    border-top: 1px solid var(--border);
    padding-top: 8px;
  }

  .slider-row {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .slider-head {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--muted);
  }

  .mono {
    font-family: var(--font-mono);
    color: var(--text);
  }
</style>

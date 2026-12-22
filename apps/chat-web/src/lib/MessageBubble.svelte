<script lang="ts">
  import { onDestroy } from 'svelte';
  import type { LanguageCode, SpeakRequest } from './api';
  import { fetchOpusBlob } from './api';

  export interface ChatMessage {
    id: number;
    text: string;
    lang: LanguageCode;
    preset: string;
    streamUrl: string;
    request: SpeakRequest;
    sentVolume: number;
    createdAtMs: number;
  }

  interface Props {
    message: ChatMessage;
    liveVolume: number;
    audioContext: AudioContext | null;
  }

  let { message, liveVolume, audioContext }: Props = $props();

  let audioEl: HTMLAudioElement | undefined = $state();
  let isPlaying = $state(false);
  let isCompleted = $state(false);
  let isDownloading = $state(false);
  let errorText = $state<string | null>(null);
  let currentTime = $state(0);
  let duration = $state(0);
  let ttfcMs = $state<number | null>(null);
  let bars = $state<number[]>(Array.from({ length: 16 }, () => 4));

  let gainNode: GainNode | null = null;
  let analyserNode: AnalyserNode | null = null;
  let graphConnected = false;
  let rafId: number | null = null;

  function ensureWebAudioGraph() {
    if (graphConnected || !audioEl || !audioContext) return;
    try {
      const source = audioContext.createMediaElementSource(audioEl);
      gainNode = audioContext.createGain();
      analyserNode = audioContext.createAnalyser();
      analyserNode.fftSize = 64;
      analyserNode.smoothingTimeConstant = 0.72;

      source.connect(gainNode);
      gainNode.connect(analyserNode);
      analyserNode.connect(audioContext.destination);
      graphConnected = true;
      applyLiveGain();
    } catch {
      // Fallback: let native <audio> output directly if MediaElementSource cannot attach.
    }
  }

  function applyLiveGain() {
    if (!gainNode || !audioContext) return;
    const relative =
      message.sentVolume > 0.001 ? Math.min(4.0, Math.max(0.0, liveVolume / message.sentVolume)) : 0;
    gainNode.gain.setTargetAtTime(relative, audioContext.currentTime, 0.015);
  }

  $effect(() => {
    // Re-apply GainNode whenever liveVolume changes.
    void liveVolume;
    applyLiveGain();
  });

  function startMeter() {
    if (rafId !== null || !analyserNode) return;
    const bins = new Uint8Array(analyserNode.frequencyBinCount);
    const tick = () => {
      if (!analyserNode || !isPlaying) {
        rafId = null;
        return;
      }
      analyserNode.getByteFrequencyData(bins);
      const next: number[] = [];
      for (let i = 0; i < 16; i++) {
        const raw = bins[i] ?? 0;
        next.push(Math.max(4, Math.round((raw / 255) * 100)));
      }
      bars = next;
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
  }

  function stopMeter() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    bars = Array.from({ length: 16 }, () => 4);
  }

  function handleCanPlay() {
    if (ttfcMs === null) {
      ttfcMs = Math.max(1, Math.round(performance.now() - message.createdAtMs));
    }
    ensureWebAudioGraph();
  }

  function handlePlay() {
    errorText = null;
    ensureWebAudioGraph();
    if (audioContext?.state === 'suspended') {
      void audioContext.resume();
    }
    isPlaying = true;
    startMeter();
  }

  function handlePause() {
    isPlaying = false;
    stopMeter();
  }

  function handleEnded() {
    isPlaying = false;
    isCompleted = true;
    if (audioEl && Number.isFinite(audioEl.duration) && audioEl.duration > 0) {
      duration = audioEl.duration;
      currentTime = audioEl.duration;
    }
    stopMeter();
  }

  function handleTimeUpdate() {
    if (!audioEl) return;
    currentTime = audioEl.currentTime;
    if (Number.isFinite(audioEl.duration) && audioEl.duration > 0) {
      duration = audioEl.duration;
    }
  }

  function handleError() {
    isPlaying = false;
    stopMeter();
    errorText = 'Audio playback failed or browser does not support Ogg Opus.';
  }

  async function togglePlayPause() {
    if (!audioEl) return;
    errorText = null;
    ensureWebAudioGraph();
    if (audioContext?.state === 'suspended') {
      await audioContext.resume();
    }
    if (audioEl.paused) {
      if (audioEl.ended) {
        audioEl.currentTime = 0;
      }
      try {
        await audioEl.play();
      } catch (err) {
        errorText = err instanceof Error ? err.message : 'Unable to start playback';
      }
    } else {
      audioEl.pause();
    }
  }

  async function replay() {
    if (!audioEl) return;
    errorText = null;
    ensureWebAudioGraph();
    if (audioContext?.state === 'suspended') {
      await audioContext.resume();
    }
    audioEl.currentTime = 0;
    try {
      await audioEl.play();
    } catch (err) {
      errorText = err instanceof Error ? err.message : 'Unable to replay';
    }
  }

  function handleScrub(e: Event) {
    if (!audioEl || !isCompleted) return;
    const target = parseFloat((e.currentTarget as HTMLInputElement).value);
    if (Number.isFinite(target)) {
      audioEl.currentTime = target;
      currentTime = target;
    }
  }

  async function downloadOpus() {
    isDownloading = true;
    errorText = null;
    try {
      const blob = await fetchOpusBlob(message.streamUrl, message.request);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `mechanical_speak_${message.lang}_${message.id}.opus`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5_000);
    } catch (err) {
      errorText = err instanceof Error ? err.message : 'Download failed';
    } finally {
      isDownloading = false;
    }
  }

  function formatSec(sec: number): string {
    if (!Number.isFinite(sec) || sec < 0) return '0:00';
    const whole = Math.floor(sec);
    const m = Math.floor(whole / 60);
    const s = whole % 60;
    return `${m}:${s.toString().padStart(2, '0')}`;
  }

  onDestroy(() => {
    stopMeter();
  });
</script>

<article class="bubble">
  <header class="bubble-meta">
    <div class="badges">
      <span class="badge lang">{message.lang.toUpperCase()}</span>
      <span class="badge preset">{message.preset}</span>
      {#if ttfcMs !== null}
        <span class="badge latency" title="Time to first playable audio">{ttfcMs} ms</span>
      {/if}
    </div>
    <span class={['status', isPlaying && 'playing', !!errorText && 'error']}>
      {#if errorText}
        Error
      {:else if isPlaying}
        Playing
      {:else if isCompleted}
        Ready
      {:else}
        Streaming
      {/if}
    </span>
  </header>

  <p class="bubble-text">{message.text}</p>

  <!-- svelte-ignore a11y_autoplay -->
  <audio
    bind:this={audioEl}
    src={message.streamUrl}
    autoplay
    preload="auto"
    oncanplay={handleCanPlay}
    onplay={handlePlay}
    onpause={handlePause}
    onended={handleEnded}
    ontimeupdate={handleTimeUpdate}
    ondurationchange={handleTimeUpdate}
    onerror={handleError}
  ></audio>

  <div class="meter" aria-hidden="true">
    {#each bars as height, i (i)}
      <span class={['bar', isPlaying && height > 12 && 'lit']} style:height={`${height}%`}></span>
    {/each}
  </div>

  <div class="transport">
    <button type="button" class="ctrl-btn primary" onclick={togglePlayPause}>
      {isPlaying ? 'Pause' : 'Play'}
    </button>
    <button type="button" class="ctrl-btn" onclick={replay} title="Replay from start">
      Replay
    </button>

    <div class="scrub-wrap">
      <input
        type="range"
        min="0"
        max={duration > 0 ? duration : 1}
        step="0.02"
        value={Math.min(currentTime, duration > 0 ? duration : 1)}
        disabled={!isCompleted || duration <= 0}
        oninput={handleScrub}
        aria-label="Playback position"
      />
      <span class="time-readout">
        {formatSec(currentTime)} / {duration > 0 ? formatSec(duration) : '--:--'}
      </span>
    </div>

    <button
      type="button"
      class="ctrl-btn"
      onclick={downloadOpus}
      disabled={isDownloading}
      title="Download Ogg Opus audio"
    >
      {isDownloading ? '...' : '.opus'}
    </button>
  </div>

  {#if errorText}
    <p class="error-msg">{errorText}</p>
  {/if}
</article>

<style>
  .bubble {
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding: 14px 16px;
    border-radius: var(--radius);
    background: var(--panel);
    border: 1px solid var(--border);
  }

  .bubble-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }

  .badges {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }

  .badge {
    padding: 2px 7px;
    border-radius: 5px;
    font-family: var(--font-mono);
    font-size: 11px;
    background: var(--panel-alt);
    border: 1px solid var(--border-strong);
    color: var(--muted);
  }

  .badge.lang {
    color: var(--cyan);
    border-color: rgba(56, 217, 192, 0.35);
    background: var(--cyan-soft);
  }

  .badge.preset {
    color: var(--accent);
    border-color: rgba(255, 122, 47, 0.35);
    background: var(--accent-soft);
  }

  .status {
    font-size: 11px;
    font-family: var(--font-mono);
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }

  .status.playing {
    color: var(--cyan);
  }

  .status.error {
    color: var(--danger);
  }

  .bubble-text {
    margin: 0;
    font-size: 15px;
    color: var(--text);
    white-space: pre-wrap;
    word-break: break-word;
  }

  .meter {
    display: grid;
    grid-template-columns: repeat(16, 1fr);
    align-items: end;
    gap: 4px;
    height: 28px;
    padding: 4px 6px;
    border-radius: 6px;
    background: #0c0e12;
    border: 1px solid var(--border);
  }

  .bar {
    width: 100%;
    border-radius: 2px;
    background: #273042;
    transition: height 45ms linear, background 80ms ease;
  }

  .bar.lit {
    background: linear-gradient(180deg, var(--accent) 0%, var(--cyan) 100%);
  }

  .transport {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .ctrl-btn {
    padding: 5px 11px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
    color: var(--text);
    font-size: 12px;
    font-weight: 600;
  }

  .ctrl-btn:hover:not(:disabled) {
    border-color: var(--accent);
  }

  .ctrl-btn.primary {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }

  .scrub-wrap {
    flex: 1;
    min-width: 140px;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .scrub-wrap input[type='range'] {
    flex: 1;
  }

  .time-readout {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--muted);
    white-space: nowrap;
  }

  .error-msg {
    margin: 0;
    font-size: 12px;
    color: var(--danger);
  }
</style>

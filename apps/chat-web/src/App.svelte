<script lang="ts">
  import { onMount, tick } from 'svelte';
  import Controls from './lib/Controls.svelte';
  import MessageBubble, { type ChatMessage } from './lib/MessageBubble.svelte';
  import {
    MAX_TEXT_BYTES,
    createSpeakTicket,
    defaultsForPreset,
    fetchHealth,
    fetchVoices,
    type ControlParams,
    type LanguageCode,
    type SpeakRequest,
    type VoiceSummary,
  } from './lib/api';

  const SAMPLES: Record<LanguageCode, string> = {
    en: 'Hello! I am Adachi Rei, a real robot! How are you doing today?',
    ja: 'こんにちは、あだちれいです！からあげがたべたいです！げんきですか？',
    es: '¡Hola mundo! Soy un robot con mucha personalidad. ¿Cómo estás hoy?',
  };

  let voices = $state<VoiceSummary[]>([]);
  let voiceId = $state('');
  let lang = $state<LanguageCode>('en');
  let params = $state<ControlParams>(defaultsForPreset('neutral'));

  let inputText = $state('');
  let messages = $state<ChatMessage[]>([]);
  let isSending = $state(false);
  let serverStatus = $state<'connecting' | 'online' | 'offline'>('connecting');
  let bannerError = $state<string | null>(null);
  let drawerOpen = $state(true);

  let audioContext = $state<AudioContext | null>(null);
  let threadEl: HTMLDivElement | undefined = $state();
  let nextMsgId = 1;

  const utf8Encoder = new TextEncoder();
  let textBytes = $derived(utf8Encoder.encode(inputText).length);
  let canSubmit = $derived(
    !isSending &&
      serverStatus === 'online' &&
      voiceId.length > 0 &&
      inputText.trim().length > 0 &&
      textBytes <= MAX_TEXT_BYTES
  );

  function ensureAudioContext(): AudioContext | null {
    if (!audioContext && typeof window !== 'undefined') {
      const Ctor =
        window.AudioContext ??
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (Ctor) {
        audioContext = new Ctor();
      }
    }
    if (audioContext && audioContext.state === 'suspended') {
      void audioContext.resume();
    }
    return audioContext;
  }

  onMount(async () => {
    try {
      const [health, loadedVoices] = await Promise.all([fetchHealth(), fetchVoices()]);
      voices = loadedVoices;
      if (loadedVoices.length > 0) {
        const initial =
          loadedVoices.find((v) => v.voice_id === 'adachi_rei_v1') ?? loadedVoices[0];
        voiceId = initial.voice_id;
        const defaultPreset = initial.emotion_presets.includes('expressive')
          ? 'expressive'
          : initial.emotion_presets.includes('neutral')
            ? 'neutral'
            : (initial.emotion_presets[0] ?? 'neutral');
        params = defaultsForPreset(defaultPreset, initial);
      }
      serverStatus = health.status === 'ok' ? 'online' : 'offline';
    } catch (err) {
      serverStatus = 'offline';
      bannerError = err instanceof Error ? err.message : 'Unable to reach ms_server';
    }
  });

  async function speakText(rawText: string) {
    const trimmed = rawText.trim();
    if (!trimmed || !voiceId || isSending) return;

    ensureAudioContext();
    bannerError = null;
    isSending = true;

    const req: SpeakRequest = {
      text: trimmed,
      lang,
      voice_id: voiceId,
      params: { ...params },
    };

    const startedAt = performance.now();
    try {
      const { stream_url } = await createSpeakTicket(req);
      messages = [
        ...messages,
        {
          id: nextMsgId++,
          text: trimmed,
          lang,
          preset: params.emotion_preset,
          streamUrl: stream_url,
          request: req,
          sentVolume: params.volume,
          createdAtMs: startedAt,
        },
      ];
      inputText = '';
      await tick();
      if (threadEl) {
        threadEl.scrollTop = threadEl.scrollHeight;
      }
    } catch (err) {
      bannerError = err instanceof Error ? err.message : 'Synthesis request failed';
    } finally {
      isSending = false;
    }
  }

  function handleSubmit(e: Event) {
    e.preventDefault();
    if (canSubmit) {
      void speakText(inputText);
    }
  }

  function handleKeyDown(e: KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (canSubmit) {
        void speakText(inputText);
      }
    }
  }

  function handleSelectVoice(id: string) {
    voiceId = id;
    const nextVoice = voices.find((v) => v.voice_id === id);
    if (nextVoice) {
      const nextPreset = nextVoice.emotion_presets.includes(params.emotion_preset)
        ? params.emotion_preset
        : nextVoice.emotion_presets.includes('expressive')
          ? 'expressive'
          : (nextVoice.emotion_presets[0] ?? 'neutral');
      params = defaultsForPreset(nextPreset, nextVoice);
    }
  }

  function useSample(code: LanguageCode) {
    lang = code;
    inputText = SAMPLES[code];
  }
</script>

<div class="shell">
  <header class="topbar">
    <div class="brand">
      <span class={['led', serverStatus === 'online' && 'online', serverStatus === 'offline' && 'offline']}></span>
      <h1>Mechanical_Speak</h1>
      <span class="subtitle">Progressive Ogg Opus Voice Console</span>
    </div>

    <div class="topbar-actions">
      <div class="samples">
        <button type="button" class="sample-btn" onclick={() => useSample('en')}>Sample EN</button>
        <button type="button" class="sample-btn" onclick={() => useSample('ja')}>Sample JA</button>
        <button type="button" class="sample-btn" onclick={() => useSample('es')}>Sample ES</button>
      </div>
      <button
        type="button"
        class="drawer-toggle"
        onclick={() => (drawerOpen = !drawerOpen)}
        aria-expanded={drawerOpen}
      >
        {drawerOpen ? 'Hide Rack' : 'Synth Rack'}
      </button>
    </div>
  </header>

  <main class={['workspace', !drawerOpen && 'drawer-closed']}>
    <section class="chat-pane">
      {#if bannerError}
        <div class="banner-error" role="alert">
          <span>{bannerError}</span>
          <button type="button" onclick={() => (bannerError = null)}>Dismiss</button>
        </div>
      {/if}

      <div class="thread" bind:this={threadEl}>
        {#if messages.length === 0}
          <div class="empty-state">
            <p class="empty-title">Ready to synthesize.</p>
            <p class="empty-sub">
              Type a line below or click a sample button (EN / JA / ES). Audio streams progressively
              as RFC 7845 Ogg Opus pages before full synthesis completes.
            </p>
          </div>
        {:else}
          {#each messages as msg (msg.id)}
            <MessageBubble message={msg} liveVolume={params.volume} {audioContext} />
          {/each}
        {/if}
      </div>

      <form class="composer" onsubmit={handleSubmit}>
        <textarea
          rows="2"
          placeholder={`Speak in ${lang.toUpperCase()}... (Enter to send, Shift+Enter for newline)`}
          bind:value={inputText}
          onkeydown={handleKeyDown}
        ></textarea>
        <div class="composer-footer">
          <span class={['byte-count', textBytes > MAX_TEXT_BYTES && 'over']}>
            {textBytes} / {MAX_TEXT_BYTES} B
          </span>
          <button type="submit" class="send-btn" disabled={!canSubmit}>
            {isSending ? 'Streaming...' : 'Speak'}
          </button>
        </div>
      </form>
    </section>

    {#if drawerOpen}
      <Controls
        {voices}
        {voiceId}
        {lang}
        {params}
        onSelectVoice={handleSelectVoice}
        onSelectLang={(next) => (lang = next)}
        onUpdateParams={(next) => (params = next)}
      />
    {/if}
  </main>
</div>

<style>
  .shell {
    display: flex;
    flex-direction: column;
    height: 100%;
  }

  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .led {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #64748b;
  }

  .led.online {
    background: var(--cyan);
    box-shadow: 0 0 8px rgba(56, 217, 192, 0.7);
  }

  .led.offline {
    background: var(--danger);
  }

  .brand h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.02em;
  }

  .subtitle {
    font-size: 12px;
    color: var(--muted);
  }

  .topbar-actions {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }

  .samples {
    display: flex;
    gap: 6px;
  }

  .sample-btn,
  .drawer-toggle {
    padding: 5px 10px;
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
  }

  .sample-btn:hover,
  .drawer-toggle:hover {
    color: var(--text);
    border-color: var(--accent);
  }

  .workspace {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: 1fr 320px;
  }

  .workspace.drawer-closed {
    grid-template-columns: 1fr;
  }

  .chat-pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    background: var(--bg);
  }

  .banner-error {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 9px 16px;
    background: rgba(255, 92, 108, 0.14);
    border-bottom: 1px solid rgba(255, 92, 108, 0.4);
    color: #ff9ca6;
    font-size: 13px;
  }

  .banner-error button {
    background: transparent;
    border: 1px solid rgba(255, 92, 108, 0.5);
    border-radius: 5px;
    padding: 2px 8px;
    font-size: 11px;
  }

  .thread {
    flex: 1;
    overflow-y: auto;
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }

  .empty-state {
    margin: auto;
    max-width: 460px;
    text-align: center;
    padding: 28px 20px;
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius);
    background: rgba(22, 26, 33, 0.5);
  }

  .empty-title {
    margin: 0 0 6px;
    font-size: 16px;
    font-weight: 600;
    color: var(--text);
  }

  .empty-sub {
    margin: 0;
    color: var(--muted);
    font-size: 13px;
  }

  .composer {
    padding: 14px 18px;
    border-top: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .composer textarea {
    width: 100%;
    resize: vertical;
    min-height: 52px;
    max-height: 160px;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
    color: var(--text);
  }

  .composer textarea:focus {
    outline: none;
    border-color: var(--accent);
  }

  .composer-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .byte-count {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--muted);
  }

  .byte-count.over {
    color: var(--danger);
  }

  .send-btn {
    padding: 8px 20px;
    border-radius: 8px;
    border: 1px solid var(--accent);
    background: var(--accent);
    color: #101216;
    font-weight: 700;
    font-size: 13px;
  }

  .send-btn:hover:not(:disabled) {
    filter: brightness(1.08);
  }

  @media (max-width: 820px) {
    .workspace {
      grid-template-columns: 1fr;
    }
  }
</style>

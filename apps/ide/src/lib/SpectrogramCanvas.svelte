<script lang="ts">
  import { onMount } from 'svelte';
  import type { AlignedSegment, ClipInspectorDto } from './ipc';

  interface Props {
    inspector: ClipInspectorDto | null;
    mode: 'alignment' | 'envelope';
    playheadMs?: number;
    onUpdateSegments?: (next: AlignedSegment[]) => void;
    onSelectFrame?: (frameIdx: number) => void;
  }

  let {
    inspector,
    mode,
    playheadMs = 0,
    onUpdateSegments,
    onSelectFrame,
  }: Props = $props();

  const WIDTH = 820;
  const SPEC_HEIGHT = 240;
  const WAVE_HEIGHT = 76;
  const HEIGHT = SPEC_HEIGHT + WAVE_HEIGHT + 8;

  let baseCanvas: HTMLCanvasElement | undefined = $state();
  let overlayCanvas: HTMLCanvasElement | undefined = $state();
  let dragTarget: { segIdx: number; field: 'onset_ms' | 'steady_start_ms' | 'steady_end_ms' | 'release_ms' } | null = null;
  let hoveredFrameIdx = $state<number | null>(null);

  function inferno(v: number): [number, number, number] {
    const t = Math.max(0, Math.min(1, v / 255));
    const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 * t - 0.12)));
    const g = Math.round(255 * Math.min(1, Math.max(0, 1.6 * Math.pow(t, 1.65) - 0.08)));
    const b = Math.round(255 * Math.min(1, Math.max(0, 0.72 * Math.sin(Math.PI * Math.min(1, t * 1.15)) + 0.18 * t)));
    return [r, g, b];
  }

  function renderBaseLayer() {
    if (!baseCanvas) return;
    const ctx = baseCanvas.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#070a10';
    ctx.fillRect(0, 0, WIDTH, HEIGHT);

    if (!inspector || inspector.spec_frames === 0 || inspector.spec_bins === 0) {
      ctx.fillStyle = '#5c6f91';
      ctx.font = '13px system-ui, sans-serif';
      ctx.fillText('Run Stage 1 & select a clip to render spectrogram.', 24, SPEC_HEIGHT / 2);
      return;
    }

    // Layer 0: static STFT spectrogram bitmap (cached until clip changes).
    const img = ctx.createImageData(WIDTH, SPEC_HEIGHT);
    const { spec_frames: frames, spec_bins: bins, spec_u8 } = inspector;
    for (let x = 0; x < WIDTH; x++) {
      const fi = Math.min(frames - 1, Math.floor((x / WIDTH) * frames));
      for (let y = 0; y < SPEC_HEIGHT; y++) {
        const bi = Math.min(bins - 1, Math.floor(((SPEC_HEIGHT - 1 - y) / SPEC_HEIGHT) * bins));
        const val = spec_u8[fi * bins + bi] ?? 0;
        const [r, g, b] = inferno(val);
        const off = (y * WIDTH + x) * 4;
        img.data[off] = r;
        img.data[off + 1] = g;
        img.data[off + 2] = b;
        img.data[off + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Subtle kHz horizontal reference guides.
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.setLineDash([3, 4]);
    ctx.fillStyle = 'rgba(230,237,247,0.65)';
    ctx.font = '10px ui-monospace, monospace';
    for (const hz of [1000, 2500, 4500, 7500]) {
      if (hz >= inspector.max_freq_hz) continue;
      const y = SPEC_HEIGHT - (hz / inspector.max_freq_hz) * SPEC_HEIGHT;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(WIDTH, y);
      ctx.stroke();
      ctx.fillText(`${hz / 1000}k`, 6, y - 3);
    }
    ctx.setLineDash([]);

    // Waveform min/max envelope panel.
    const wyTop = SPEC_HEIGHT + 8;
    const wyMid = wyTop + WAVE_HEIGHT / 2;
    ctx.fillStyle = '#0d1320';
    ctx.fillRect(0, wyTop, WIDTH, WAVE_HEIGHT);
    ctx.strokeStyle = 'rgba(56,189,248,0.8)';
    ctx.lineWidth = 1;
    const peaks = inspector.waveform_peaks;
    const buckets = Math.floor(peaks.length / 2);
    for (let x = 0; x < WIDTH; x++) {
      if (buckets === 0) break;
      const bi = Math.min(buckets - 1, Math.floor((x / WIDTH) * buckets));
      const lo = peaks[bi * 2] ?? 0;
      const hi = peaks[bi * 2 + 1] ?? 0;
      ctx.beginPath();
      ctx.moveTo(x + 0.5, wyMid - hi * (WAVE_HEIGHT * 0.45));
      ctx.lineTo(x + 0.5, wyMid - lo * (WAVE_HEIGHT * 0.45));
      ctx.stroke();
    }
  }

  function renderOverlayLayer() {
    if (!overlayCanvas) return;
    const ctx = overlayCanvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, WIDTH, HEIGHT);
    if (!inspector || inspector.duration_ms <= 0) return;

    const toX = (ms: number) => (ms / inspector.duration_ms) * WIDTH;

    // Phoneme boundaries & steady region shading.
    for (const seg of inspector.segments) {
      const xOn = toX(seg.onset_ms);
      const xSs = toX(seg.steady_start_ms);
      const xSe = toX(seg.steady_end_ms);
      const xRel = toX(seg.release_ms);

      ctx.fillStyle = seg.user_locked ? 'rgba(251,191,36,0.12)' : 'rgba(56,189,248,0.10)';
      ctx.fillRect(xSs, 0, Math.max(1, xSe - xSs), SPEC_HEIGHT);

      const drawLine = (x: number, color: string, dash: number[] = []) => {
        ctx.strokeStyle = color;
        ctx.setLineDash(dash);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, HEIGHT);
        ctx.stroke();
        ctx.setLineDash([]);
      };

      drawLine(xOn, seg.user_locked ? '#fbbf24' : '#38bdf8');
      drawLine(xSs, 'rgba(52,211,153,0.85)', [4, 3]);
      drawLine(xSe, 'rgba(52,211,153,0.85)', [4, 3]);
      drawLine(xRel, seg.user_locked ? '#f59e0b' : '#60a5fa');

      ctx.fillStyle = seg.user_locked ? '#fbbf24' : '#e6edf7';
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.fillText(seg.user_locked ? `${seg.phone} *` : seg.phone, xOn + 4, 14);
    }

    // F0 curve & LSP envelope overlay in Envelope mode.
    if (mode === 'envelope' && inspector.frames.length > 0) {
      ctx.strokeStyle = '#34d399';
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (const f of inspector.frames) {
        if (!f.voiced || f.f0_hz <= 0) {
          started = false;
          continue;
        }
        const x = toX(f.center_ms);
        const y = SPEC_HEIGHT - (Math.min(750, f.f0_hz) / 750) * SPEC_HEIGHT * 0.85 - 12;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      // Highlight hovered frame's smoothed LPC spectral envelope along the right strip.
      const fIdx = hoveredFrameIdx ?? Math.floor(inspector.frames.length / 2);
      const frame = inspector.frames[fIdx];
      if (frame && frame.env_db.length > 1) {
        const fx = toX(frame.center_ms);
        ctx.strokeStyle = 'rgba(167,139,250,0.85)';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(fx, 0);
        ctx.lineTo(fx, SPEC_HEIGHT);
        ctx.stroke();

        // Draw mini vertical LSP magnitude slice on right edge (120 px wide).
        const panelX = WIDTH - 140;
        ctx.fillStyle = 'rgba(11,14,20,0.80)';
        ctx.fillRect(panelX, 4, 134, SPEC_HEIGHT - 8);
        ctx.strokeStyle = '#a78bfa';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 0; i < frame.env_db.length; i++) {
          const norm = Math.max(0, Math.min(1, (frame.env_db[i] + 65) / 65));
          const px = panelX + 6 + norm * 120;
          const py = SPEC_HEIGHT - 6 - (i / (frame.env_db.length - 1)) * (SPEC_HEIGHT - 12);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
    }

    // Playhead cursor.
    if (playheadMs > 0) {
      const px = toX(playheadMs);
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, HEIGHT);
      ctx.stroke();
    }
  }

  function pointerToMs(e: PointerEvent): number {
    if (!overlayCanvas || !inspector) return 0;
    const rect = overlayCanvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    return (x / rect.width) * inspector.duration_ms;
  }

  function handlePointerDown(e: PointerEvent) {
    if (!inspector || mode !== 'alignment' || !onUpdateSegments) return;
    const ms = pointerToMs(e);
    const tol = (8 / WIDTH) * inspector.duration_ms;
    const fields: ('onset_ms' | 'steady_start_ms' | 'steady_end_ms' | 'release_ms')[] = [
      'onset_ms',
      'steady_start_ms',
      'steady_end_ms',
      'release_ms',
    ];
    let best: { segIdx: number; field: (typeof fields)[number]; dist: number } | null = null;
    inspector.segments.forEach((seg, segIdx) => {
      for (const field of fields) {
        const dist = Math.abs(seg[field] - ms);
        if (dist <= tol && (!best || dist < best.dist)) {
          best = { segIdx, field, dist };
        }
      }
    });
    if (best) {
      dragTarget = { segIdx: (best as { segIdx: number }).segIdx, field: (best as { field: (typeof fields)[number] }).field };
      overlayCanvas?.setPointerCapture(e.pointerId);
    }
  }

  function handlePointerMove(e: PointerEvent) {
    if (!inspector) return;
    const ms = pointerToMs(e);
    if (mode === 'envelope' && inspector.frames.length > 0) {
      const idx = Math.max(
        0,
        Math.min(inspector.frames.length - 1, Math.floor((ms / inspector.duration_ms) * inspector.frames.length))
      );
      hoveredFrameIdx = idx;
      onSelectFrame?.(idx);
      renderOverlayLayer();
      return;
    }
    if (!dragTarget || !onUpdateSegments) return;
    const next = inspector.segments.map((s) => ({ ...s }));
    const seg = next[dragTarget.segIdx];
    if (!seg) return;
    if (dragTarget.field === 'onset_ms') {
      seg.onset_ms = Math.max(0, Math.min(seg.steady_start_ms - 1, ms));
    } else if (dragTarget.field === 'steady_start_ms') {
      seg.steady_start_ms = Math.max(seg.onset_ms, Math.min(seg.steady_end_ms - 1, ms));
    } else if (dragTarget.field === 'steady_end_ms') {
      seg.steady_end_ms = Math.max(seg.steady_start_ms + 1, Math.min(seg.release_ms, ms));
    } else {
      seg.release_ms = Math.max(seg.steady_end_ms, Math.min(inspector.duration_ms, ms));
    }
    seg.user_locked = true;
    onUpdateSegments(next);
  }

  function handlePointerUp(e: PointerEvent) {
    if (dragTarget) {
      overlayCanvas?.releasePointerCapture(e.pointerId);
      dragTarget = null;
    }
  }

  onMount(() => {
    renderBaseLayer();
    renderOverlayLayer();
  });

  $effect(() => {
    void inspector?.clip_id;
    void inspector?.spec_u8;
    renderBaseLayer();
  });

  $effect(() => {
    void inspector?.segments;
    void inspector?.frames;
    void mode;
    void playheadMs;
    void hoveredFrameIdx;
    renderOverlayLayer();
  });
</script>

<div class="canvas-stack" style={`aspect-ratio: ${WIDTH} / ${HEIGHT};`}>
  <canvas bind:this={baseCanvas} width={WIDTH} height={HEIGHT} class="layer base"></canvas>
  <canvas
    bind:this={overlayCanvas}
    width={WIDTH}
    height={HEIGHT}
    class={['layer overlay', mode === 'alignment' && 'draggable']}
    onpointerdown={handlePointerDown}
    onpointermove={handlePointerMove}
    onpointerup={handlePointerUp}
  ></canvas>
</div>

<style>
  .canvas-stack {
    position: relative;
    width: 100%;
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: #070a10;
  }

  .layer {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
  }

  .overlay.draggable {
    cursor: ew-resize;
  }
</style>

<script lang="ts">
  import AuditionDock from './lib/AuditionDock.svelte';
  import SpectrogramCanvas from './lib/SpectrogramCanvas.svelte';
  import {
    PHONE_SYMBOLS_56,
    cancelFittingStage,
    exportVoiceModel,
    getClipInspectorData,
    isTauriRuntime,
    openOrCreateProject,
    runFittingStage,
    saveSegmentOverride,
    updateModelParams,
    type AlignedSegment,
    type AuditionParams,
    type ClipInspectorDto,
    type ExportResultDto,
    type LanguageCode,
    type ProjectStateDto,
    type StageProgress,
  } from './lib/ipc';

  let tauriAvailable = isTauriRuntime();
  let projectDir = $state('artifacts/projects/adachi_rei_en');
  let corpusPath = $state('');
  let baseLang = $state<LanguageCode>('en');
  let voiceId = $state('adachi_rei_v1');
  let displayName = $state('Adachi Rei v1');
  let exportPath = $state('voices/adachi_rei_v1.msv.json');

  let project = $state<ProjectStateDto | null>(null);
  let activeStage = $state<number>(1);
  let activeClipId = $state<string>('');
  let inspector = $state<ClipInspectorDto | null>(null);
  let selectedFrameIdx = $state<number>(0);
  let playheadMs = $state<number>(0);

  let progress = $state<StageProgress | null>(null);
  let errorMsg = $state<string | null>(null);
  let infoMsg = $state<string | null>(null);
  let running = $state<boolean>(false);
  let lastLsds = $state<number[]>([]);
  let lastExport = $state<ExportResultDto | null>(null);
  let newPresetName = $state('custom_mode');

  let auditionParams = $state<AuditionParams>({
    emotion_preset: 'expressive',
    pitch_shift_semitones: 0.0,
    pitch_quantize: 0.08,
    expressiveness: 1.15,
    speed: 1.0,
    volume: 1.0,
    vibrato_depth: 0.08,
    breathiness: 0.02,
    tract_warp: 0.0,
    clarity: 0.72,
    metallic_resonance: 0.24,
  });

  let observedSet = $derived(new Set(project?.model?.observed_symbols ?? []));
  let hoveredFrame = $derived(inspector?.frames?.[selectedFrameIdx] ?? null);

  async function handleOpenProject() {
    errorMsg = null;
    infoMsg = null;
    try {
      const state = await openOrCreateProject({
        project_dir: projectDir,
        corpus_path: corpusPath.trim() ? corpusPath.trim() : null,
        base_lang: baseLang,
        voice_id: voiceId.trim() || null,
        display_name: displayName.trim() || null,
      });
      project = state;
      if (state.clip_ids.length > 0) {
        activeClipId = state.clip_ids[0];
        if (state.stages[0]?.status === 'done') {
          await loadClip(activeClipId);
        }
      }
      infoMsg = `Opened ${state.project_dir}`;
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    }
  }

  async function handleRunStage(stage: number) {
    errorMsg = null;
    infoMsg = null;
    running = true;
    progress = { stage, percent: 0, message: `Starting stage ${stage}...`, current_clip: null, lsd_db: null };
    try {
      const summary = await runFittingStage(stage, (p) => {
        progress = p;
      });
      project = summary.project_state;
      activeStage = stage;
      if (summary.lsd_db !== null) {
        lastLsds = [...lastLsds.slice(-11), summary.lsd_db];
      }
      infoMsg = summary.message;
      if (stage >= 1 && activeClipId) {
        await loadClip(activeClipId);
      }
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    } finally {
      running = false;
    }
  }

  async function loadClip(clipId: string) {
    activeClipId = clipId;
    try {
      inspector = await getClipInspectorData(clipId);
      selectedFrameIdx = 0;
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    }
  }

  async function handleSaveSegments(segments: AlignedSegment[]) {
    if (!activeClipId) return;
    if (inspector) {
      inspector = { ...inspector, segments };
    }
    try {
      project = await saveSegmentOverride(activeClipId, segments);
      infoMsg = `Locked segment edits on ${activeClipId}; Stages 3-5 marked stale.`;
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    }
  }

  async function handleSpeakerCommit() {
    try {
      const summary = await updateModelParams({
        metallic_resonance: auditionParams.metallic_resonance,
        clarity: auditionParams.clarity,
        pitch_quantize: auditionParams.pitch_quantize,
        expressiveness: auditionParams.expressiveness,
        tract_warp: auditionParams.tract_warp,
      });
      if (project) {
        project = { ...project, model: summary };
      }
      infoMsg = 'Saved speaker defaults to stage4_model.msv.json';
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    }
  }

  async function handleSavePreset() {
    const name = newPresetName.trim();
    if (!name) return;
    try {
      const summary = await updateModelParams({
        preset_name: name,
        preset_overrides: {
          pitch_shift_semitones: auditionParams.pitch_shift_semitones,
          pitch_quantize: auditionParams.pitch_quantize,
          expressiveness: auditionParams.expressiveness,
          speed: auditionParams.speed,
          vibrato_depth: auditionParams.vibrato_depth,
          breathiness: auditionParams.breathiness,
          clarity: auditionParams.clarity,
          metallic_resonance: auditionParams.metallic_resonance,
        },
      });
      if (project) {
        project = { ...project, model: summary };
      }
      infoMsg = `Saved preset '${name}'`;
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    }
  }

  async function handleExport() {
    errorMsg = null;
    try {
      lastExport = await exportVoiceModel(exportPath);
      infoMsg = `Exported ${lastExport.bytes_written} bytes to ${lastExport.output_path}`;
    } catch (err) {
      errorMsg = err instanceof Error ? err.message : String(err);
    }
  }

  const DEFAULT_LABELS = [
    '1. Native Corpus',
    '2. Alignment',
    '3. Envelope & AP',
    '4. Timbre Fit',
    '5. Presets & Export',
  ];
</script>

<div class="ide-shell">
  <header class="topbar">
    <div class="brand">
      <strong>Mechanical_Speak Studio</strong>
      <span class="sub">Phase 4 Voice Authoring IDE</span>
    </div>
    <div class="meta">
      {#if project}
        <span>{project.voice_id} · {project.sample_rate} Hz · LSP-{project.lsp_order}</span>
      {:else}
        <span>No project open</span>
      {/if}
    </div>
  </header>

  {#if !tauriAvailable}
    <div class="notice">
      Running outside the Tauri v2 desktop window. Install <code>webkit2gtk4.1-devel gtk3-devel libsoup3-devel</code> and launch <code>apps/ide/src-tauri</code> to connect native IPC.
    </div>
  {/if}

  {#if errorMsg}
    <div class="banner err">{errorMsg}</div>
  {/if}
  {#if infoMsg}
    <div class="banner ok">{infoMsg}</div>
  {/if}

  <div class="zones">
    <!-- Left Rail: Pipeline Stepper -->
    <nav class="rail">
      <h2>Pipeline</h2>
      {#each project?.stages ?? DEFAULT_LABELS.map((label, i) => ({ stage: i + 1, label, status: i === 0 ? 'ready' : 'locked', hash: null })) as st (st.stage)}
        <button
          type="button"
          class={['stage-btn', activeStage === st.stage && 'active']}
          onclick={() => (activeStage = st.stage)}
        >
          <span class="stage-name">{st.label}</span>
          <span class={['badge', running && activeStage === st.stage ? 'running' : st.status]}>
            {running && activeStage === st.stage ? 'running' : st.status}
          </span>
        </button>
      {/each}

      {#if running}
        <button type="button" class="cancel-btn" onclick={() => void cancelFittingStage()}>
          Cancel Stage
        </button>
      {/if}

      {#if progress}
        <div class="prog-box">
          <div class="prog-bar"><div class="prog-fill" style={`width: ${progress.percent}%`}></div></div>
          <div class="prog-text">{progress.message}</div>
        </div>
      {/if}
    </nav>

    <!-- Center Workbench -->
    <main class="workbench">
      {#if activeStage === 1}
        <section class="panel">
          <h3>Step 1 — Native Corpus Import &amp; Validation</h3>
          <div class="form-grid">
            <label>Project Dir <input bind:value={projectDir} /></label>
            <label>Optional External corpus.json <input bind:value={corpusPath} placeholder="Leave blank to reuse project corpus.json" /></label>
            <label>Voice ID <input bind:value={voiceId} /></label>
            <label>Display Name <input bind:value={displayName} /></label>
            <label>
              Base Lang
              <select bind:value={baseLang}>
                <option value="en">en</option>
                <option value="ja">ja</option>
                <option value="es">es</option>
              </select>
            </label>
          </div>
          <div class="actions">
            <button type="button" class="primary" onclick={handleOpenProject}>Open / Create Project</button>
            <button type="button" class="primary" onclick={() => void handleRunStage(1)} disabled={!project || running}>Run Stage 1</button>
          </div>

          {#if project && project.clips.length > 0}
            <table class="clip-table">
              <thead><tr><th>Clip ID</th><th>Rate</th><th>Duration</th><th>SNR</th><th>Warnings</th></tr></thead>
              <tbody>
                {#each project.clips as c (c.id)}
                  <tr>
                    <td class="mono">{c.id}</td>
                    <td class="mono">{c.src_sample_rate} → {c.sample_rate}</td>
                    <td class="mono">{c.duration_ms.toFixed(0)} ms</td>
                    <td class="mono">{c.stats.snr_db.toFixed(1)} dB</td>
                    <td class="warn-cell">{c.warnings.length ? c.warnings.join('; ') : 'OK'}</td>
                  </tr>
                {/each}
              </tbody>
            </table>
          {/if}
        </section>
      {:else if activeStage === 2 || activeStage === 3}
        <section class="panel">
          <div class="row-between">
            <h3>{activeStage === 2 ? 'Step 2 — Alignment & Boundaries' : 'Step 3 — F0, LSP Envelope & 5-Band Aperiodicity'}</h3>
            <div class="actions">
              <select value={activeClipId} onchange={(e) => void loadClip((e.currentTarget as HTMLSelectElement).value)}>
                {#each project?.clip_ids ?? [] as cid (cid)}
                  <option value={cid}>{cid}</option>
                {/each}
              </select>
              <button type="button" class="primary" onclick={() => void handleRunStage(activeStage)} disabled={!project || running}>
                Run Stage {activeStage}
              </button>
            </div>
          </div>

          <SpectrogramCanvas
            {inspector}
            mode={activeStage === 2 ? 'alignment' : 'envelope'}
            {playheadMs}
            onUpdateSegments={(segs) => void handleSaveSegments(segs)}
            onSelectFrame={(idx) => (selectedFrameIdx = idx)}
          />

          {#if activeStage === 2 && inspector}
            <div class="seg-hint">Drag solid/dashed boundary lines to adjust onset, steady core, and release. Edited segments auto-lock (`user_locked = true`) and mark Stages 3–5 stale.</div>
          {:else if activeStage === 3 && hoveredFrame}
            <div class="ap-readout">
              <span class="mono">t={hoveredFrame.center_ms.toFixed(1)} ms</span>
              <span class="mono">F0={hoveredFrame.voiced ? `${hoveredFrame.f0_hz.toFixed(1)} Hz` : 'unvoiced'}</span>
              <span class="mono">AP=[{hoveredFrame.aperiodicity.map((x) => x.toFixed(2)).join(', ')}]</span>
            </div>
          {/if}
        </section>
      {:else if activeStage === 4}
        <section class="panel">
          <div class="row-between">
            <h3>Step 4 — Timbre Fit &amp; 56-Phone Coverage</h3>
            <div class="actions">
              <button type="button" class="primary" onclick={() => void handleRunStage(4)} disabled={!project || running}>Run Stage 4</button>
              <button type="button" onclick={handleSpeakerCommit} disabled={!project?.model}>Save Speaker Defaults</button>
            </div>
          </div>

          {#if lastLsds.length > 0}
            <div class="lsd-strip">
              {#each lastLsds as lsd, idx}
                <div class="lsd-bar" style={`height: ${Math.min(100, lsd * 6)}%`} title={`Run ${idx + 1}: ${lsd.toFixed(2)} dB`}></div>
              {/each}
              <span class="mono">Latest LSD: {lastLsds[lastLsds.length - 1].toFixed(2)} dB</span>
            </div>
          {/if}

          <div class="phone-grid">
            {#each PHONE_SYMBOLS_56 as sym (sym)}
              <span class={['phone-chip', observedSet.has(sym) ? 'obs' : 'prior']} title={observedSet.has(sym) ? 'Observed in corpus' : 'Warped canonical prior'}>
                {sym}
              </span>
            {/each}
          </div>
          <div class="legend">
            <span><i class="dot obs"></i> Observed ({project?.model?.observed_phones ?? 0})</span>
            <span><i class="dot prior"></i> Warped Prior ({56 - (project?.model?.observed_phones ?? 0)})</span>
          </div>
        </section>
      {:else}
        <section class="panel">
          <div class="row-between">
            <h3>Step 5 — Presets, Multilingual Audit &amp; Export</h3>
            <button type="button" class="primary" onclick={() => void handleRunStage(5)} disabled={!project || running}>Run Stage 5</button>
          </div>
          <div class="form-grid">
            <label>Preset Name to Save (from Right Dock sliders) <input bind:value={newPresetName} /></label>
            <button type="button" onclick={handleSavePreset} disabled={!project?.model}>Save Preset</button>
          </div>
          <div class="form-grid">
            <label>Standalone Export Path <input bind:value={exportPath} /></label>
            <button type="button" class="primary" onclick={handleExport} disabled={!project?.model}>Export .msv.json</button>
          </div>
          {#if lastExport}
            <div class="export-card mono">
              Exported: {lastExport.output_path} ({lastExport.bytes_written} B) · {lastExport.observed_phones}/{lastExport.total_phones} observed · RMS en={lastExport.en_rms.toFixed(3)} ja={lastExport.ja_rms.toFixed(3)} es={lastExport.es_rms.toFixed(3)} peak={lastExport.peak.toFixed(3)}
            </div>
          {/if}
        </section>
      {/if}
    </main>

    <!-- Right Dock: Live Audition & A/B Compare -->
    <AuditionDock
      model={project?.model ?? null}
      activeClip={inspector}
      params={auditionParams}
      onChangeParams={(next) => (auditionParams = next)}
      onPlayhead={(ms) => (playheadMs = ms)}
    />
  </div>
</div>

<style>
  .ide-shell {
    display: flex;
    flex-direction: column;
    height: 100%;
  }

  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }

  .brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
  }

  .sub,
  .meta {
    color: var(--muted);
    font-size: 12px;
    font-family: var(--font-mono);
  }

  .notice,
  .banner {
    padding: 7px 14px;
    font-size: 12px;
    border-bottom: 1px solid var(--border);
  }

  .notice {
    background: rgba(251, 191, 36, 0.12);
    color: var(--warn);
  }

  .banner.err {
    background: rgba(251, 113, 133, 0.14);
    color: var(--err);
  }

  .banner.ok {
    background: rgba(52, 211, 153, 0.12);
    color: var(--ok);
  }

  .zones {
    display: grid;
    grid-template-columns: 220px 1fr 290px;
    flex: 1;
    min-height: 0;
  }

  .rail {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 14px;
    background: var(--panel);
    border-right: 1px solid var(--border);
  }

  .rail h2 {
    margin: 0 0 4px;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }

  .stage-btn {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 10px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    text-align: left;
  }

  .stage-btn.active {
    border-color: var(--accent);
    background: var(--accent-soft);
  }

  .badge {
    font-family: var(--font-mono);
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 99px;
    text-transform: uppercase;
  }

  .badge.done { background: rgba(52, 211, 153, 0.18); color: var(--ok); }
  .badge.ready { background: rgba(56, 189, 248, 0.18); color: var(--accent); }
  .badge.stale { background: rgba(251, 191, 36, 0.2); color: var(--warn); }
  .badge.running { background: rgba(167, 139, 250, 0.2); color: var(--violet); }
  .badge.locked { background: rgba(142, 160, 191, 0.14); color: var(--muted); }

  .cancel-btn {
    margin-top: 6px;
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid var(--err);
    background: rgba(251, 113, 133, 0.14);
    color: var(--err);
  }

  .prog-box {
    margin-top: auto;
    padding: 8px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--panel-alt);
  }

  .prog-bar {
    height: 6px;
    background: #0b0e14;
    border-radius: 4px;
    overflow: hidden;
  }

  .prog-fill {
    height: 100%;
    background: var(--accent);
  }

  .prog-text {
    margin-top: 5px;
    font-size: 11px;
    color: var(--muted);
  }

  .workbench {
    padding: 16px;
    overflow-y: auto;
  }

  .panel {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 16px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--panel);
  }

  .panel h3 {
    margin: 0;
    font-size: 15px;
  }

  .row-between {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }

  .actions {
    display: flex;
    gap: 8px;
    align-items: center;
  }

  .form-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 10px;
    align-items: end;
  }

  .form-grid label {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 12px;
    color: var(--muted);
  }

  input,
  select {
    padding: 7px 9px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--panel-alt);
  }

  .primary {
    padding: 7px 14px;
    border-radius: 7px;
    border: 1px solid var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
    font-weight: 600;
  }

  .clip-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }

  .clip-table th,
  .clip-table td {
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
    text-align: left;
  }

  .mono { font-family: var(--font-mono); }
  .warn-cell { color: var(--muted); }
  .seg-hint { font-size: 12px; color: var(--muted); }
  .ap-readout {
    display: flex;
    gap: 16px;
    padding: 8px 10px;
    border-radius: 6px;
    background: var(--panel-alt);
    font-size: 12px;
  }

  .lsd-strip {
    display: flex;
    align-items: flex-end;
    gap: 6px;
    height: 48px;
    padding: 6px 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--panel-alt);
  }

  .lsd-bar {
    width: 18px;
    background: var(--accent);
    border-radius: 3px 3px 0 0;
  }

  .phone-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(46px, 1fr));
    gap: 6px;
  }

  .phone-chip {
    text-align: center;
    padding: 5px 4px;
    border-radius: 5px;
    font-family: var(--font-mono);
    font-size: 11px;
    border: 1px solid var(--border);
  }

  .phone-chip.obs {
    background: rgba(52, 211, 153, 0.16);
    border-color: var(--ok);
    color: var(--ok);
  }

  .phone-chip.prior {
    background: var(--panel-alt);
    color: var(--muted);
  }

  .legend {
    display: flex;
    gap: 14px;
    font-size: 12px;
    color: var(--muted);
  }

  .dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 4px;
  }
  .dot.obs { background: var(--ok); }
  .dot.prior { background: var(--muted); }

  .export-card {
    padding: 10px;
    border-radius: 6px;
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid var(--ok);
    color: var(--ok);
    font-size: 11px;
  }
</style>

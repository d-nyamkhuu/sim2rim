import { courtCalibrationState } from './court_overlay.js';

const SAMPLE_LIMIT = 60;
const UPDATE_INTERVAL_MS = 250;
const dash = '—';
const ms = (value) => Number.isFinite(value) ? `${value.toFixed(1)} ms` : dash;
const fps = (value) => Number.isFinite(value) ? `${value.toFixed(1)} FPS` : dash;
const dimensions = (width, height) => width && height ? `${width} × ${height}` : dash;

export function createDiagnostics(panel) {
  const summaryRate = panel.querySelector('summary span');
  const list = panel.querySelector('dl');
  const entries = new Map();
  const durations = [];
  const completions = [];
  let lastReprojectionError;
  const stageTimes = {
    courtPreMs: undefined,
    courtOnnxMs: undefined,
    calibMs: undefined,
    segOnnxMs: undefined,
    segPostMs: undefined,
  };
  let lastUpdate = -Infinity;

  function record(frame, duration, streaming) {
    durations.push(duration);
    if (durations.length > SAMPLE_LIMIT) durations.shift();
    if (streaming) {
      completions.push(performance.now());
      if (completions.length > SAMPLE_LIMIT) completions.shift();
    }
    if (!frame.ok || frame.sceneCut) lastReprojectionError = undefined;
    if (Number.isFinite(frame.reprojectionErrorPx)) lastReprojectionError = frame.reprojectionErrorPx;
    for (const key of Object.keys(stageTimes)) {
      const time = frame.timing?.[key];
      // A zero denotes a stage that was bypassed for this tracking step.
      if (Number.isFinite(time) && time > 0) stageTimes[key] = time;
    }
  }

  function reset() {
    durations.length = 0;
    completions.length = 0;
    lastReprojectionError = undefined;
    for (const key of Object.keys(stageTimes)) stageTimes[key] = undefined;
  }

  function resetRate() {
    completions.length = 0;
  }

  function row(label, value) {
    let cell = entries.get(label);
    if (!cell) {
      const entry = document.createElement('div');
      const term = document.createElement('dt');
      term.textContent = label;
      cell = document.createElement('dd');
      entry.append(term, cell);
      list.append(entry);
      entries.set(label, cell);
    }
    if (cell.textContent !== value) cell.textContent = value;
  }

  function update(state, force = false) {
    if (panel.hidden) return;
    const now = performance.now();
    if (!force && now - lastUpdate < UPDATE_INTERVAL_MS) return;
    lastUpdate = now;

    const { mode, frame, streaming, sourceFrameSeconds, width, height, backend, model, failed } = state;
    const elapsed = completions.at(-1) - completions[0];
    const analysisRate = streaming && elapsed > 0 ? (completions.length - 1) * 1000 / elapsed : NaN;
    const status = failed ? 'Analysis unavailable' : state.loading ? 'Loading models' :
      (mode === 'image' ? (frame ? 'Still image' : 'Analyzing image') : (streaming ? fps(analysisRate) : 'Paused'));
    if (summaryRate.textContent !== status) summaryRate.textContent = status;
    if (!panel.open) return;

    const sorted = [...durations].sort((a, b) => a - b);
    const average = sorted.length ? sorted.reduce((sum, time) => sum + time, 0) / sorted.length : NaN;
    const p95 = sorted[Math.ceil(sorted.length * .95) - 1];
    const courtLock = courtCalibrationState(frame);
    const ballState = frame?.ball ? (frame.ball.occluded ? 'Estimated' : 'Seen') : 'Unavailable';
    const usesOmni = frame?.timing?.isOmni ?? backend.isOmniMode;
    const counts = frame?.players?.reduce((total, player) => {
      total[player.role === 'referee' ? 'refs' : 'players']++;
      return total;
    }, { players: 0, refs: 0 });
    const currentStage = frame?.timing?.isBallStep ? 'Fast tracking' : 'Court analysis';

    row('Analysis rate', fps(analysisRate));
    row('Source cadence', fps(1 / sourceFrameSeconds));
    row('Frame time avg / p95', sorted.length ? `${ms(average)} / ${ms(p95)}` : dash);
    row('Throughput capacity', Number.isFinite(average) && average > 0 ? fps(1000 / average) : dash);
    row('Preprocessing', ms(stageTimes.courtPreMs));
    row('Court network', ms(stageTimes.courtOnnxMs));
    row('Camera calibration', ms(stageTimes.calibMs));
    row('Ball / player network', ms(stageTimes.segOnnxMs));
    row('Postprocessing', ms(stageTimes.segPostMs));
    row('Last frame', frame ? currentStage : dash);
    row('Source resolution', dimensions(width, height));
    row('Court model input', model ? dimensions(backend.courtW, backend.courtH) : dash);
    row('Execution provider', model ? 'WebGPU' : dash);
    row('Preprocessing backend', model ? (backend.gpuPreprocActive ? 'WebGPU enabled' : 'Canvas') : dash);
    row('Graphics adapter', model ? backend.gpuName || dash : dash);
    row('Court model', model || dash);
    row('Ball tracker', model ? (backend.extBallLabel || (usesOmni ? 'Omni' : 'Player detector')) : dash);
    row('Court lock', courtLock);
    row('Landmarks found', frame?.n_conf != null ? `${frame.n_conf} / 57` : dash);
    row('Inliers / hoop inliers', frame?.n_inliers != null ? `${frame.n_inliers} / ${frame.n_hoop_inliers ?? 0}` : dash);
    row('Median reprojection error', Number.isFinite(lastReprojectionError) ? `${lastReprojectionError.toFixed(1)} px` : dash);
    row('Players / referees', counts ? `${counts.players} / ${counts.refs}` : dash);
    row('Ball', Number.isFinite(frame?.ball?.conf) ? `${ballState} · ${(100 * frame.ball.conf).toFixed(0)}%` : ballState);
  }

  return { record, reset, resetRate, update };
}

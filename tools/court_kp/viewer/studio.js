import { drawCourt, trackColor } from './court_view.js';
import { courtCalibrationState, drawProjectedCourtLines, sourceToCourtMapping } from './court_overlay.js';
import { LEAGUE_SPECS } from './court_specs.js';
import { WebGPUBackend } from './webgpu_backend.js';
import { createDiagnostics } from './diagnostics.js';

const $ = (id) => document.getElementById(id);
const video = $('video');
const image = $('image');
const court = $('court');
const preview = $('preview-frame');
const scrub = $('scrub');
const cropLayer = $('crop-layer');
const cropSelection = $('crop-selection');
const workspace = $('workspace');
const divider = $('pane-divider');
const diagnosticsPanel = $('diagnostics');
const diagnostics = createDiagnostics(diagnosticsPanel);
const backend = new WebGPUBackend();
const FULL_CROP = { x: 0, y: 0, w: 1, h: 1 };
const MIN_CROP = .08;
const COVERAGE_SECONDS = .25;
const DEFAULT_FRAME_SECONDS = 1 / 30;
const LOADING_MODELS = 'Loading WebGPU models…';

let source = null;
let crop = null;
let draftCrop = null;
let cropDrag = null;
let livePaused = false;
let revision = 0;
let resetTracking = true;
let modelReady = false;
let modelLabel = '';
let processing = false;
let queued = false;
let reviewRequested = false;
let analysisFailed = false;
let frameCallback = null;
let result = null;
let lastTime = NaN;
let selectedKey = '';
let pinnedTrack = null;
let trackOptions = '';
let hitTargets = [];
let tracks = [];
const paths = new Map();
const coverage = new Set();
let workFrame = document.createElement('canvas');
let displayFrame = document.createElement('canvas');
let splitPreference = null;
let splitPointer = null;

const clamp = (value, low = 0, high = 1) => Math.max(low, Math.min(high, value));

function layoutSplit() {
  if (!divider.offsetWidth) return;
  const width = workspace.clientWidth;
  const minimum = Math.ceil(Math.max(30, 28000 / width));
  const maximum = Math.floor(Math.min(82, 100 - 28500 / width));
  const value = Math.round(clamp(splitPreference ?? (draftCrop ? 60 : 70), minimum, maximum));
  workspace.style.setProperty('--court-share', `${value}%`);
  divider.setAttribute('aria-valuemin', minimum);
  divider.setAttribute('aria-valuemax', maximum);
  divider.setAttribute('aria-valuenow', value);
  divider.setAttribute('aria-valuetext', `Court ${value}%, source ${100 - value}%`);
}

function isStreaming() {
  return Boolean(source && source.kind !== 'image' && !video.paused && !video.ended &&
    !video.seeking && !draftCrop && !livePaused && !analysisFailed);
}

function refreshDiagnostics(force = false) {
  diagnostics.update({
    mode: source?.kind,
    frame: result,
    model: modelReady ? modelLabel : '',
    backend,
    width: source?.kind === 'image' ? image.naturalWidth : video.videoWidth,
    height: source?.kind === 'image' ? image.naturalHeight : video.videoHeight,
    sourceFrameSeconds: source?.sourceFrameSeconds,
    streaming: isStreaming(),
    failed: analysisFailed,
    loading: processing && !modelReady && !analysisFailed,
  }, force);
}

function showNotice(message = '', error = false) {
  $('notice').textContent = message;
  $('notice').hidden = !message;
  $('notice').classList.toggle('error', error);
}

function timeText(seconds, precise = false) {
  const units = Math.floor(Math.max(0, Number.isFinite(seconds) ? seconds : 0) * 10 + 1e-6);
  const whole = Math.floor(units / 10);
  const minutes = String(Math.floor(whole / 60)).padStart(2, '0');
  const rest = String(whole % 60).padStart(2, '0');
  return `${minutes}:${rest}${precise ? '.' + units % 10 : ''}`;
}

function showState(id, state) {
  const field = $(id);
  if (field.dataset.state === state) return;
  field.dataset.state = state;
  field.lastElementChild.textContent = state;
}

function media() {
  return source?.kind === 'image' ? image : video;
}

function hasVideoTime() {
  return source?.kind === 'video' && Number.isFinite(video.duration) && video.duration > 0;
}

function isReady() {
  if (!source) return false;
  if (source.kind === 'image') return image.complete && image.naturalWidth > 0;
  return video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !video.seeking && video.videoWidth > 0;
}

function updateTransport() {
  const ready = hasVideoTime();
  const duration = ready ? video.duration : 0;
  const time = ready ? (result && !video.seeking ? lastTime : video.currentTime) : 0;
  const text = `${timeText(time, true)} / ${timeText(duration, true)}`;
  $('video-time').textContent = text;
  $('preview-time').textContent = text;
  $('duration').textContent = timeText(duration);
  scrub.max = duration;
  scrub.value = clamp(time, 0, duration);
  scrub.setAttribute('aria-valuetext', timeText(time, true));
  for (const id of ['scrub', 'previous', 'next', 'play', 'preview-play', 'bookmark']) $(id).disabled = !ready;
  for (const button of document.querySelectorAll('.playback-toggle')) {
    button.setAttribute('aria-label', video.paused || video.ended ? 'Play video' : 'Pause video');
  }
  const bookmarked = ready && bookmarkIndex(time) >= 0;
  $('bookmark').setAttribute('aria-pressed', String(bookmarked));
}

function updateSourceUI() {
  const kind = source?.kind;
  const cropping = draftCrop !== null;
  const capturing = kind === 'tab';
  $('open-video').setAttribute('aria-pressed', String(kind === 'video'));
  $('open-image').setAttribute('aria-pressed', String(kind === 'image'));
  $('capture-tab').setAttribute('aria-pressed', String(capturing));
  $('source-name').hidden = !kind || capturing;
  $('source-name').textContent = source?.name || '';
  $('sharing').hidden = !capturing;
  $('stop-sharing').hidden = !capturing;
  $('crop-capture').hidden = !capturing || cropping;
  $('crop-capture').disabled = !isReady();
  workspace.classList.toggle('cropping', cropping);
  layoutSplit();
  $('preview-title').textContent = cropping ? 'Crop capture' : 'Source preview';
  $('player-overlay-control').hidden = !kind || cropping;
  $('court-overlay-control').hidden = !kind || cropping;
  diagnosticsPanel.hidden = !kind;
  $('source-empty').hidden = Boolean(kind);
  $('media-stage').hidden = !kind;
  $('preview-transport').hidden = kind !== 'video';
  $('live-transport').hidden = !capturing || cropping;
  $('live-toggle').disabled = !isReady();
  $('live-toggle').setAttribute('aria-label', livePaused ? 'Resume analysis' : 'Pause analysis');
  $('live-state').textContent = livePaused ? 'Analysis paused' : 'Live analysis';
  $('transport').hidden = kind !== 'video';
  $('image-meta').hidden = kind !== 'image';
  $('trails-control').hidden = !kind || kind === 'image';
  $('inspector').hidden = !kind || cropping;
  $('crop-controls').hidden = !cropping;
  cropLayer.hidden = !cropping;
  updateTransport();
  draw();
  refreshDiagnostics(true);
}

function drawPlayerBox(ctx, player, sx, sy, scale, selected) {
  if (!player.bbox || !player.bbox.every(Number.isFinite)) return;
  const [left, top, right, bottom] = player.bbox;
  if (right <= left || bottom <= top) return;
  const x = left * sx;
  const y = top * sy;
  ctx.save();
  ctx.strokeStyle = trackColor(player);
  ctx.globalAlpha = player.estimated && !selected ? .7 : 1;
  ctx.lineWidth = (selected ? 2 : 1.25) * scale;
  ctx.setLineDash(player.estimated ? [4 * scale, 3 * scale] : []);
  ctx.strokeRect(x, y, (right - left) * sx, (bottom - top) * sy);
  if (selected && player.foot_uv && !player.estimated) {
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.arc(player.foot_uv[0] * sx, player.foot_uv[1] * sy, 2.7 * scale, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

function redrawPreview(selected) {
  const showingFrame = Boolean(result) && !draftCrop;
  const showPlayerBoxes = $('player-overlay').checked;
  preview.hidden = !showingFrame;
  preview.classList.toggle('player-boxes', showPlayerBoxes && tracks.some((track) => track.bbox));
  image.hidden = source?.kind !== 'image' || showingFrame;
  video.hidden = !source || source.kind === 'image' || showingFrame;
  if (!showingFrame || !preview.clientWidth || !preview.clientHeight) return;

  const scale = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.round(preview.clientWidth * scale);
  const height = Math.round(preview.clientHeight * scale);
  if (preview.width !== width || preview.height !== height) {
    preview.width = width;
    preview.height = height;
  }
  const ctx = preview.getContext('2d');
  ctx.drawImage(displayFrame, 0, 0, width, height);
  const sx = width / displayFrame.width;
  const sy = height / displayFrame.height;
  if ($('court-overlay').checked && result.ok && result.H) {
    drawProjectedCourtLines(ctx, result, $('league').value, sx, sy, displayFrame.width, displayFrame.height);
  }
  if (showPlayerBoxes) {
    for (const player of tracks) {
      if (player !== selected) drawPlayerBox(ctx, player, sx, sy, scale, false);
    }
    if (selected) drawPlayerBox(ctx, selected, sx, sy, scale, true);
  }
  const ball = $('ball').checked ? result.ball : null;
  if (ball?.uv) {
    ctx.lineWidth = 2 * scale;
    ctx.strokeStyle = '#ffb52c';
    ctx.setLineDash(ball.occluded ? [3 * scale, 2 * scale] : []);
    ctx.beginPath();
    ctx.arc(ball.uv[0] * sx, ball.uv[1] * sy, 5 * scale, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function draw() {
  const players = $('players').checked ? tracks : [];
  const showTracks = $('players').checked || $('player-overlay').checked;
  const inspectable = showTracks ? tracks : [];
  const ball = $('ball').checked ? result?.ball : null;
  const selected = inspectable.find(({ key }) => key === selectedKey);
  const trackInfo = selected || (showTracks ? pinnedTrack : null);
  const trail = $('trails').checked && source?.kind !== 'image' ? paths.get(selectedKey) : null;
  const league = $('league').value;
  const spec = LEAGUE_SPECS[league];
  court.style.setProperty('--court-ratio', spec.length / spec.width);
  hitTargets = drawCourt(court, league, players, ball, selected, trail, result?.H);
  redrawPreview(selected);

  const picker = $('track');
  const choices = trackInfo && !selected ? [...inspectable, trackInfo] : inspectable;
  const signature = choices.map(({ key, label }) => `${key}:${label}`).join(',');
  if (trackOptions !== signature || !picker.options.length) {
    picker.replaceChildren(...(choices.length
      ? choices.map(({ key, label }) => new Option(label, key))
      : [new Option('No tracks', '')]));
    trackOptions = signature;
  }
  picker.disabled = !choices.length;
  picker.value = trackInfo?.key || '';
  showState('track-state', selected ? (selected.estimated ? 'Estimated' : 'Seen') : 'Unavailable');
  showState('ball-state', ball ? (ball.occluded ? 'Estimated' : 'Seen') : 'Unavailable');
  showState('court-state', courtCalibrationState(result));
}

function clearAnalysis() {
  revision++;
  resetTracking = true;
  queued = false;
  reviewRequested = false;
  result = null;
  lastTime = NaN;
  selectedKey = '';
  pinnedTrack = null;
  tracks = [];
  paths.clear();
  diagnostics.reset();
  draw();
  refreshDiagnostics(true);
}

function releaseSource() {
  if (frameCallback !== null) {
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameCallback);
    else cancelAnimationFrame(frameCallback);
    frameCallback = null;
  }
  if (source?.stream) source.stream.getTracks().forEach((track) => track.stop());
  if (source?.url) URL.revokeObjectURL(source.url);
  video.pause();
  video.srcObject = null;
  video.removeAttribute('src');
  video.load();
  image.removeAttribute('src');
}

function useSource(next) {
  releaseSource();
  source = next;
  crop = null;
  draftCrop = null;
  cropDrag = null;
  livePaused = false;
  coverage.clear();
  analysisFailed = false;
  $('retry').hidden = true;
  showNotice();
  clearAnalysis();
  if (source?.kind === 'image') {
    $('image-size').textContent = '';
    image.src = source.url;
  } else if (source?.kind === 'video') {
    video.src = source.url;
  } else if (source?.kind === 'tab') {
    video.srcObject = source.stream;
  }
  updateSourceUI();
  drawCoverage();
  paintBookmarks();
}

function openFile(file, kind) {
  if (!file) return;
  if (file.type && !file.type.startsWith(`${kind}/`)) {
    showNotice(kind === 'video' ? 'Choose a local video file.' : 'Choose a local image file.', true);
    return;
  }
  const key = `baseline.bookmarks:${file.name}:${file.size}:${file.lastModified}`;
  let bookmarks = [];
  if (kind === 'video') {
    try {
      const saved = JSON.parse(localStorage.getItem(key) || '[]');
      if (Array.isArray(saved)) bookmarks = saved.filter((time) => Number.isFinite(time) && time >= 0);
    } catch {
      // A browser with storage disabled can still use session bookmarks.
    }
  }
  useSource({
    kind, url: URL.createObjectURL(file), name: file.name, key, bookmarks,
    frameSeconds: DEFAULT_FRAME_SECONDS,
  });
}

async function captureTab() {
  if (!navigator.mediaDevices?.getDisplayMedia) {
    showNotice('Tab capture requires a supported browser on localhost or HTTPS.', true);
    return;
  }
  const button = $('capture-tab');
  const previous = source;
  let stream;
  button.disabled = true;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { displaySurface: 'browser', frameRate: { ideal: 60 } },
      audio: false,
      monitorTypeSurfaces: 'exclude',
      selfBrowserSurface: 'exclude',
      surfaceSwitching: 'exclude',
    });
    const track = stream.getVideoTracks()[0];
    if (source !== previous || track?.getSettings().displaySurface !== 'browser') {
      stream.getTracks().forEach((item) => item.stop());
      if (source === previous) showNotice('Select a browser tab to start analysis.', true);
      return;
    }
    useSource({ kind: 'tab', stream, frameSeconds: DEFAULT_FRAME_SECONDS });
    track.addEventListener('ended', () => {
      if (source?.stream === stream) useSource(null);
    }, { once: true });
    await video.play();
    if (source?.stream === stream) queueFrame();
  } catch (error) {
    if (stream && source?.stream === stream) useSource(null);
    if (error.name !== 'NotAllowedError') showNotice(`Tab capture could not start. ${error.message}`, true);
  } finally {
    button.disabled = false;
  }
}

async function loadModels() {
  if (modelReady) return;
  if (!window.ort) throw new Error('The WebGPU runtime could not load.');
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU is unavailable. Open Baseline in a browser with WebGPU enabled.');
  const response = await fetch(new URL('./api/models', import.meta.url));
  if (!response.ok) throw new Error('The WebGPU model catalog is unavailable.');
  const catalog = await response.json();
  const compatible = ({ url }) => adapter.features.has('shader-f16') || !url.includes('fp16');
  const courtModel = catalog.court_models.find(compatible);
  if (!courtModel) throw new Error('No compatible WebGPU court model is installed.');
  const ballModel = courtModel.is_omni ? catalog.ball_models.find((model) => model.url && compatible(model)) : null;
  const playerModel = courtModel.is_omni ? null : catalog.yolo_models.find(compatible);
  await backend.init(courtModel.url, playerModel?.url, () => {}, {
    adapter,
    court_w: courtModel.w,
    court_h: courtModel.h,
    is_omni: courtModel.is_omni,
    ball_step_url: courtModel.ball_step_url,
    court_det_url: ballModel && adapter.features.has('shader-f16') ? courtModel.court_det_url : null,
    ext_ball_url: ballModel?.url,
    ext_ball_w: ballModel?.w,
    ext_ball_h: ballModel?.h,
    ext_ball_label: ballModel?.label,
    ext_ball_roi_url: ballModel?.roi_url,
    ext_ball_roi_w: ballModel?.roi_w,
    ext_ball_roi_h: ballModel?.roi_h,
    yolo_w: playerModel?.w,
    yolo_h: playerModel?.h,
  });
  modelLabel = courtModel.label || 'Court model';
  modelReady = true;
}

function queueFrame() {
  if (!isReady() || draftCrop || (livePaused && !reviewRequested) || analysisFailed) return;
  queued = true;
  if (!processing) void processFrames();
}

function reviewPausedFrame() {
  if (!isReady() || draftCrop || analysisFailed) return;
  if (result && courtCalibrationState(result) !== 'Estimated' && result.timing?.ranYolo !== false) return;
  revision++;
  reviewRequested = true;
  queueFrame();
}

async function processFrames() {
  processing = true;
  while (queued) {
    queued = false;
    const review = reviewRequested;
    reviewRequested = false;
    const token = revision;
    if (!isReady() || draftCrop || (livePaused && !review) || analysisFailed) continue;
    try {
      if (!modelReady) {
        showNotice(LOADING_MODELS);
        refreshDiagnostics(true);
        await loadModels();
      }
      if (token !== revision || !isReady() || draftCrop) continue;
      const still = source.kind === 'image';
      const useFrozenFrame = review && Boolean(result);
      const sourceTime = still ? 0 : (source.mediaTime ?? video.currentTime);
      const time = useFrozenFrame ? lastTime : sourceTime;
      if (!review && !resetTracking && time === lastTime) continue;
      if (resetTracking) {
        backend.setCropRoi(crop);
        resetTracking = false;
      }
      const started = performance.now();
      if (!useFrozenFrame) {
        const width = still ? image.naturalWidth : video.videoWidth;
        const height = still ? image.naturalHeight : video.videoHeight;
        if (workFrame.width !== width || workFrame.height !== height) {
          workFrame.width = width;
          workFrame.height = height;
        }
        // Both views must use the pixels that were submitted to WebGPU.
        const context = workFrame.getContext('2d');
        context.clearRect(0, 0, width, height);
        context.drawImage(media(), 0, 0);
      }
      const fullFrame = review || still || video.paused;
      const cadence = fullFrame ? 1 : (backend.extBallGpuIO?.hasRoi ? 4 : 3);
      const frame = await backend.processFrame(useFrozenFrame ? displayFrame : workFrame, $('league').value, true, cadence, true, time);
      if (token !== revision || draftCrop || !frame) continue;
      if (!useFrozenFrame) [displayFrame, workFrame] = [workFrame, displayFrame];
      result = frame;
      lastTime = time;
      updateTracks(frame, time);
      recordCoverage(frame, time);
      if ($('notice').textContent === LOADING_MODELS) showNotice();
      updateTransport();
      draw();
      diagnostics.record(frame, performance.now() - started, isStreaming());
      refreshDiagnostics();
    } catch (error) {
      if (token !== revision) continue;
      clearAnalysis();
      analysisFailed = true;
      modelReady = false;
      $('retry').hidden = false;
      showNotice(error.message || 'WebGPU analysis could not run.', true);
      refreshDiagnostics(true);
    }
  }
  processing = false;
}

function updateTracks(frame, time) {
  if (!frame.ok || frame.sceneCut) paths.clear();
  const projected = courtCalibrationState(frame) !== 'Locked' || frame.timing?.ranYolo === false;
  const toCourt = projected ? null : sourceToCourtMapping(frame);
  tracks = (frame.ok ? frame.players || [] : []).map((player, index) => {
    const key = player.trackId == null ? `detection-${index + 1}` : `track-${player.trackId}`;
    const teamName = player.role === 'referee' ? 'Referee' : (['Team A', 'Team B'][player.team] || 'Team unconfirmed');
    const label = player.isBallHolder ? `${teamName} · Ball handler` : teamName;
    const estimated = Boolean(player.coasted || projected);
    const [x, y] = !estimated && toCourt && player.foot_uv
      ? toCourt(player.foot_uv) : [player.x, player.y];
    return {
      ...player, key, label, estimated, x, y,
    };
  });
  if (!pinnedTrack && !tracks.some(({ key }) => key === selectedKey)) {
    selectedKey = (tracks.find((player) => player.isBallHolder) || tracks[0])?.key || '';
  }
  if (source.kind === 'image') return;
  // Trails are chronological observations within this uninterrupted tracking segment.
  const currentKeys = new Set(tracks.map(({ key }) => key));
  for (const key of paths.keys()) if (!currentKeys.has(key)) paths.delete(key);
  for (const player of tracks) {
    if (player.trackId == null) continue;
    const path = paths.get(player.key) || [];
    const point = { x: player.x, y: player.y, time, estimated: player.estimated };
    if (path.at(-1)?.time === time) path[path.length - 1] = point;
    else path.push(point);
    while (path.length > 45 || path[0].time < time - 1.5) path.shift();
    paths.set(player.key, path);
  }
}

function drawCoverage(bin) {
  const canvas = $('coverage');
  const width = Math.round(canvas.clientWidth * (window.devicePixelRatio || 1));
  if (!width || !hasVideoTime()) return;
  const context = canvas.getContext('2d');
  const binPixels = COVERAGE_SECONDS / video.duration * width;
  const repaint = bin === undefined || canvas.width !== width;
  if (repaint) {
    canvas.width = width;
    canvas.height = 4;
    context.clearRect(0, 0, width, 4);
  }
  context.fillStyle = '#e79b29';
  if (repaint) {
    for (const uncertainBin of coverage) {
      context.fillRect(uncertainBin * binPixels, 0, Math.max(1, binPixels), 4);
    }
  } else {
    context.fillRect(bin * binPixels, 0, Math.max(1, binPixels), 4);
  }
}

function recordCoverage(frame, time) {
  if (source.kind !== 'video' || (frame.ok && !frame.held && frame.ball && !frame.ball.occluded)) return;
  const bin = Math.floor(time / COVERAGE_SECONDS);
  if (coverage.has(bin)) return;
  coverage.add(bin);
  drawCoverage(bin);
}

function scheduleVideoFrame() {
  if (frameCallback !== null || video.paused || video.ended || !source || source.kind === 'image') return;
  const onFrame = (_now, metadata) => {
    frameCallback = null;
    if (!source || source.kind === 'image') return;
    if (metadata && source.mediaTime != null && source.presentedFrames != null) {
      const seconds = metadata.mediaTime - source.mediaTime;
      const frames = metadata.presentedFrames - source.presentedFrames;
      const step = seconds / frames;
      if (Number.isFinite(step) && step >= .008 && step <= .125) {
        const samples = source.cadenceSamples ??= [];
        samples.push({ seconds, frames });
        if (samples.length > 24) samples.shift();
        source.sourceFrameSeconds = samples.reduce((sum, sample) => sum + sample.seconds, 0) /
          samples.reduce((sum, sample) => sum + sample.frames, 0);
        source.frameSeconds = source.sourceFrameSeconds;
      }
    }
    source.mediaTime = metadata?.mediaTime ?? video.currentTime;
    source.presentedFrames = metadata?.presentedFrames;
    queueFrame();
    scheduleVideoFrame();
  };
  frameCallback = video.requestVideoFrameCallback
    ? video.requestVideoFrameCallback(onFrame) : requestAnimationFrame(onFrame);
}

async function togglePlayback() {
  if (!hasVideoTime()) return;
  if (!video.paused) {
    video.pause();
  } else {
    const active = source;
    try {
      if (video.ended) video.currentTime = 0;
      await video.play();
    } catch (error) {
      if (source === active && error.name !== 'AbortError') {
        showNotice(`Video playback could not start. ${error.message}`, true);
      }
    }
  }
}

function seek(time) {
  if (!hasVideoTime()) return;
  video.pause();
  const target = clamp(time, 0, video.duration);
  if (Math.abs(video.currentTime - target) >= .001) video.currentTime = target;
}

function stepFrame(direction) {
  if (hasVideoTime()) seek(video.currentTime + direction * source.frameSeconds);
}

function bookmarkIndex(time) {
  return source.bookmarks.findIndex((saved) => Math.abs(saved - time) < .08);
}

function toggleBookmark() {
  if (!hasVideoTime()) return;
  const time = result ? lastTime : video.currentTime;
  const index = bookmarkIndex(time);
  if (index >= 0) source.bookmarks.splice(index, 1);
  else source.bookmarks.push(time);
  try {
    localStorage.setItem(source.key, JSON.stringify(source.bookmarks));
  } catch {
    // Keep the current session's markers when persistent storage is unavailable.
  }
  paintBookmarks();
  updateTransport();
}

function paintBookmarks() {
  const list = $('bookmarks');
  list.replaceChildren();
  if (!hasVideoTime()) return;
  for (const time of source.bookmarks.filter((saved) => saved <= video.duration).sort((a, b) => a - b)) {
    const marker = document.createElement('button');
    marker.type = 'button';
    marker.style.left = `${time / video.duration * 100}%`;
    marker.title = marker.ariaLabel = `Jump to bookmark at ${timeText(time, true)}`;
    marker.addEventListener('click', () => seek(time));
    list.append(marker);
  }
}

function selectTrack(key) {
  const track = tracks.find((item) => item.key === key);
  if (!track) return;
  selectedKey = key;
  pinnedTrack = track.trackId == null ? null : track;
  draw();
}

function toggleLiveAnalysis() {
  if (source?.kind !== 'tab' || draftCrop) return;
  livePaused = !livePaused;
  diagnostics.resetRate();
  revision++;
  queued = false;
  reviewRequested = false;
  if (livePaused) {
    reviewPausedFrame();
  } else {
    resetTracking = true;
    paths.clear();
  }
  updateSourceUI();
  queueFrame();
}

function writeCrop() {
  for (const [property, value] of Object.entries({
    left: draftCrop.x, top: draftCrop.y, width: draftCrop.w, height: draftCrop.h,
  })) cropSelection.style[property] = `${value * 100}%`;
  $('apply-crop').disabled = draftCrop.w < MIN_CROP || draftCrop.h < MIN_CROP;
}

function beginCrop() {
  if (source?.kind !== 'tab' || !isReady()) return;
  // Let any in-flight frame finish without changing the frozen court view.
  revision++;
  queued = false;
  reviewRequested = false;
  diagnostics.resetRate();
  draftCrop = { ...(crop || FULL_CROP) };
  updateSourceUI();
  writeCrop();
  cropSelection.querySelector('button').focus();
}

function finishCrop(apply) {
  if (!draftCrop) return;
  if (apply && (draftCrop.w < MIN_CROP || draftCrop.h < MIN_CROP)) return;
  if (apply) {
    crop = draftCrop.w === 1 && draftCrop.h === 1 ? null : draftCrop;
    clearAnalysis();
  } else {
    resetTracking = true;
    paths.clear();
  }
  draftCrop = null;
  cropDrag = null;
  updateSourceUI();
  $('crop-capture').focus();
  if (livePaused) reviewPausedFrame();
  queueFrame();
}

function cropPoint(event) {
  const box = cropLayer.getBoundingClientRect();
  return [clamp((event.clientX - box.left) / box.width), clamp((event.clientY - box.top) / box.height)];
}

function resizeCrop(corner, x, y) {
  const left = corner.endsWith('l'), top = corner.startsWith('t');
  const oppositeX = left ? draftCrop.x + draftCrop.w : draftCrop.x;
  const oppositeY = top ? draftCrop.y + draftCrop.h : draftCrop.y;
  x = left ? clamp(x, 0, oppositeX - MIN_CROP) : clamp(x, oppositeX + MIN_CROP, 1);
  y = top ? clamp(y, 0, oppositeY - MIN_CROP) : clamp(y, oppositeY + MIN_CROP, 1);
  draftCrop = { x: Math.min(x, oppositeX), y: Math.min(y, oppositeY), w: Math.abs(x - oppositeX), h: Math.abs(y - oppositeY) };
  writeCrop();
}

$('open-video').addEventListener('click', () => $('local-video').click());
$('open-image').addEventListener('click', () => $('local-image').click());
for (const kind of ['image', 'video']) {
  $(`local-${kind}`).addEventListener('change', (event) => {
    openFile(event.target.files[0], kind);
    event.target.value = '';
  });
}
$('capture-tab').addEventListener('click', captureTab);
$('stop-sharing').addEventListener('click', () => useSource(null));
$('live-toggle').addEventListener('click', toggleLiveAnalysis);
$('crop-capture').addEventListener('click', beginCrop);
$('cancel-crop').addEventListener('click', () => finishCrop(false));
$('apply-crop').addEventListener('click', () => finishCrop(true));
$('retry').addEventListener('click', () => {
  analysisFailed = false;
  $('retry').hidden = true;
  queueFrame();
});
for (const id of ['players', 'ball', 'trails', 'player-overlay']) $(id).addEventListener('change', draw);
$('court-overlay').addEventListener('change', () => {
  if ($('court-overlay').checked && !isStreaming()) reviewPausedFrame();
  draw();
});
diagnosticsPanel.addEventListener('toggle', () => refreshDiagnostics(true));
$('league').addEventListener('change', () => {
  clearAnalysis();
  coverage.clear();
  drawCoverage();
  queueFrame();
});
$('track').addEventListener('change', (event) => selectTrack(event.target.value));

divider.addEventListener('pointerdown', (event) => {
  if (event.button !== 0 || splitPointer !== null) return;
  splitPointer = { id: event.pointerId, start: event.clientX, value: Number(divider.getAttribute('aria-valuenow')) };
  divider.setPointerCapture(event.pointerId);
  workspace.classList.add('resizing');
});
divider.addEventListener('pointermove', (event) => {
  if (event.pointerId !== splitPointer?.id) return;
  const delta = (event.clientX - splitPointer.start) * 100 / workspace.clientWidth;
  if (!delta && splitPreference === null) return;
  splitPreference = clamp(splitPointer.value + delta,
    Number(divider.getAttribute('aria-valuemin')), Number(divider.getAttribute('aria-valuemax')));
  layoutSplit();
});
divider.addEventListener('lostpointercapture', () => {
  splitPointer = null;
  workspace.classList.remove('resizing');
});
divider.addEventListener('dblclick', () => {
  splitPreference = null;
  layoutSplit();
});
divider.addEventListener('keydown', (event) => {
  const min = Number(divider.getAttribute('aria-valuemin'));
  const max = Number(divider.getAttribute('aria-valuemax'));
  const current = Number(divider.getAttribute('aria-valuenow'));
  const step = event.shiftKey ? 10 : 2;
  const next = { ArrowLeft: current - step, ArrowRight: current + step, Home: min, End: max }[event.key];
  if (next === undefined) return;
  event.preventDefault();
  splitPreference = clamp(next, min, max);
  layoutSplit();
});
window.addEventListener('resize', layoutSplit);

court.addEventListener('click', (event) => {
  const box = court.getBoundingClientRect();
  const x = event.clientX - box.left, y = event.clientY - box.top;
  const match = hitTargets.map((hit) => ({ ...hit, distance: Math.hypot(hit.x - x, hit.y - y) }))
    .filter((hit) => hit.distance <= hit.radius + 4).sort((a, b) => a.distance - b.distance)[0];
  if (match) selectTrack(match.key);
});

preview.addEventListener('click', (event) => {
  if (!$('player-overlay').checked) return;
  const box = preview.getBoundingClientRect();
  const x = (event.clientX - box.left) / box.width * displayFrame.width;
  const y = (event.clientY - box.top) / box.height * displayFrame.height;
  const match = tracks.filter(({ bbox }) => bbox && x >= bbox[0] && x <= bbox[2] && y >= bbox[1] && y <= bbox[3])
    .sort((a, b) => (b.conf || 0) - (a.conf || 0))[0];
  if (match) selectTrack(match.key);
});

cropLayer.addEventListener('pointerdown', (event) => {
  if (event.button !== 0) return;
  cropDrag = { id: event.pointerId, corner: event.target.dataset.corner, start: cropPoint(event), initial: draftCrop };
  cropLayer.setPointerCapture(event.pointerId);
});
cropLayer.addEventListener('pointermove', (event) => {
  if (cropDrag?.id !== event.pointerId) return;
  const [x, y] = cropPoint(event);
  if (cropDrag.corner) {
    resizeCrop(cropDrag.corner, x, y);
  } else {
    const [startX, startY] = cropDrag.start;
    draftCrop = { x: Math.min(x, startX), y: Math.min(y, startY), w: Math.abs(x - startX), h: Math.abs(y - startY) };
    writeCrop();
  }
});
cropLayer.addEventListener('pointerup', (event) => {
  if (cropDrag?.id !== event.pointerId) return;
  if (draftCrop.w < MIN_CROP || draftCrop.h < MIN_CROP) {
    draftCrop = cropDrag.initial;
    writeCrop();
  }
  cropDrag = null;
});
cropLayer.addEventListener('pointercancel', () => {
  if (!cropDrag) return;
  draftCrop = cropDrag.initial;
  cropDrag = null;
  writeCrop();
});
cropSelection.addEventListener('keydown', (event) => {
  const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  const corner = event.target.dataset.corner;
  if (!corner || !direction) return;
  event.preventDefault();
  const step = event.shiftKey ? .05 : .01;
  const x = draftCrop.x + (corner.endsWith('r') ? draftCrop.w : 0);
  const y = draftCrop.y + (corner.startsWith('b') ? draftCrop.h : 0);
  resizeCrop(corner, x + step * direction[0], y + step * direction[1]);
});

for (const id of ['play', 'preview-play']) $(id).addEventListener('click', togglePlayback);
$('previous').addEventListener('click', () => stepFrame(-1));
$('next').addEventListener('click', () => stepFrame(1));
scrub.addEventListener('input', () => seek(scrub.valueAsNumber));
$('bookmark').addEventListener('click', toggleBookmark);

function updateVideoGeometry() {
  if (!source || source.kind === 'image' || !video.videoWidth) return;
  if (result && (displayFrame.width !== video.videoWidth || displayFrame.height !== video.videoHeight)) {
    clearAnalysis();
  }
  $('media-stage').style.setProperty('--media-ratio', video.videoWidth / video.videoHeight);
  updateSourceUI();
  paintBookmarks();
}
video.addEventListener('loadedmetadata', updateVideoGeometry);
video.addEventListener('resize', updateVideoGeometry);
video.addEventListener('loadeddata', () => {
  if (!source || source.kind === 'image') return;
  if (!video.videoWidth) {
    useSource(null);
    showNotice('Choose a file that contains a video track.', true);
    return;
  }
  updateSourceUI();
  queueFrame();
});
video.addEventListener('seeking', () => {
  if (source?.kind !== 'video') return;
  source.mediaTime = undefined;
  source.presentedFrames = undefined;
  clearAnalysis();
  updateTransport();
});
video.addEventListener('seeked', () => {
  if (source?.kind !== 'video') return;
  source.mediaTime = video.currentTime;
  queueFrame();
  updateTransport();
});
video.addEventListener('play', () => {
  diagnostics.resetRate();
  refreshDiagnostics(true);
  updateTransport();
  scheduleVideoFrame();
});
for (const event of ['pause', 'ended', 'timeupdate']) video.addEventListener(event, updateTransport);
for (const event of ['pause', 'ended']) {
  video.addEventListener(event, () => {
    diagnostics.resetRate();
    if (source?.kind === 'video') reviewPausedFrame();
    refreshDiagnostics(true);
  });
}
video.addEventListener('error', () => {
  if (!source || source.kind === 'image' || !video.error) return;
  useSource(null);
  showNotice('This video could not be opened. Try a format your browser supports.', true);
});
image.addEventListener('load', () => {
  if (source?.kind !== 'image') return;
  $('media-stage').style.setProperty('--media-ratio', image.naturalWidth / image.naturalHeight);
  $('image-size').textContent = `${image.naturalWidth} × ${image.naturalHeight}`;
  queueFrame();
});
image.addEventListener('error', () => {
  if (source?.kind !== 'image') return;
  useSource(null);
  showNotice('This image could not be opened. Try a format your browser supports.', true);
});

window.addEventListener('keydown', (event) => {
  if (event.defaultPrevented) return;
  if (draftCrop && event.key === 'Escape') {
    finishCrop(false);
    return;
  }
  if (!hasVideoTime() || /^(BUTTON|INPUT|SELECT|TEXTAREA)$/.test(event.target.tagName)) return;
  if (event.code === 'Space') {
    event.preventDefault();
    void togglePlayback();
  } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    event.preventDefault();
    stepFrame(event.key === 'ArrowLeft' ? -1 : 1);
  }
});
window.addEventListener('pagehide', () => {
  if (source?.kind === 'tab') useSource(null);
});

const layout = new ResizeObserver(() => {
  draw();
  drawCoverage();
});
for (const element of [court, $('media-stage'), $('coverage')]) layout.observe(element);
updateSourceUI();

if (new URLSearchParams(window.location.search).get('autoprofile') === '1') {
  import('./autoprofile.js').then(({ runAutoProfile }) => runAutoProfile()).catch(console.error);
}

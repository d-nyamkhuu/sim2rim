// Autonomous RTX 3050 WebGPU profiler for Baseline Court Replay (?autoprofile=1).
// Never loaded during normal usage or GitHub Pages visits.
import { drawCourt } from './court_view.js';
import { drawProjectedCourtLines, courtCalibrationState } from './court_overlay.js';
import { WebGPUBackend } from './webgpu_backend.js';

export async function runAutoProfile() {
  let ver0 = '';
  try {
    ver0 = (await (await fetch('/api/version')).json()).version;
  } catch (_) {}

  // Unthrottled Blob Web Worker version watcher so hidden tabs reload within 2.5s!
  const checkVer = async () => {
    try {
      const v = (await (await fetch('/api/version')).json()).version;
      if (ver0 && v !== ver0) window.location.reload();
    } catch (_) {}
  };
  try {
    const wBlob = new Blob(['setInterval(() => postMessage(1), 2500);'], { type: 'application/javascript' });
    const wPoll = new Worker(URL.createObjectURL(wBlob));
    wPoll.onmessage = checkVer;
  } catch (_) {
    setInterval(checkVer, 3000);
  }

  let sleepWorker = null;
  try {
    const sb = new Blob(['onmessage = (e) => setTimeout(() => postMessage(e.data), e.data);'], { type: 'application/javascript' });
    sleepWorker = new Worker(URL.createObjectURL(sb));
  } catch (_) {}
  const fastSleep = (ms) => new Promise((resolve) => {
    if (sleepWorker) {
      sleepWorker.onmessage = () => resolve();
      sleepWorker.postMessage(ms);
    } else {
      setTimeout(resolve, ms);
    }
  });

  const postProfile = async (obj) => {
    try {
      await fetch('/api/profile', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(obj, null, 2),
      });
    } catch (_) {}
  };

  const notice = document.getElementById('notice');
  const setStatus = (msg) => {
    if (notice) { notice.textContent = msg; notice.hidden = false; notice.classList.remove('error'); }
  };

  const results = [];
  try {
    setStatus('Autoprofile: initializing WebGPU...');
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU adapter unavailable');
    const localCat = await (await fetch('/api/models')).json();
    const pagesCat = await (await fetch('/pages-models.json')).json();

    const vid = document.getElementById('video');
    const courtCanvas = document.getElementById('court');
    const previewCanvas = document.getElementById('preview-frame');
    document.getElementById('source-empty').hidden = true;
    document.getElementById('media-stage').hidden = false;
    vid.muted = true;
    vid.loop = true;

    const loadClip = async (url, startSec) => {
      if (!vid.src.endsWith(url)) {
        vid.src = url;
        await new Promise((res) => {
          vid.addEventListener('loadeddata', res, { once: true });
          setTimeout(res, 4000);
          vid.load();
        });
      }
      await new Promise((res) => {
        vid.addEventListener('seeked', res, { once: true });
        setTimeout(res, 1200);
        vid.currentTime = startSec;
      });
      await vid.play().catch(() => {});
      await fastSleep(80);
    };

    const pct = (arr, q = 0.5) => {
      if (!arr.length) return 0;
      const s = [...arr].sort((a, b) => a - b);
      return Number(s[Math.min(s.length - 1, Math.floor(s.length * q))].toFixed(2));
    };

    const workFrame = document.createElement('canvas');
    const displayFrame = document.createElement('canvas');

    const benchScenario = async (cfg) => {
      setStatus(`Autoprofile: ${cfg.tag}...`);
      const backend = new WebGPUBackend();
      const courtModel = cfg.catalog.court_models[0];
      const ballModel = cfg.useExtBall
        ? (cfg.catalog.ball_models || []).find((m) => m.url && (!cfg.ballFilter || m.url.includes(cfg.ballFilter)))
        : null;
      await backend.init(courtModel.url, null, () => {}, {
        adapter,
        court_w: courtModel.w,
        court_h: courtModel.h,
        is_omni: true,
        ball_step_url: courtModel.ball_step_url,
        court_det_url: (ballModel && courtModel.court_det_url) ? courtModel.court_det_url : null,
        ext_ball_url: ballModel?.url || null,
        ext_ball_w: ballModel?.w || 512,
        ext_ball_h: ballModel?.h || 288,
        ext_ball_label: ballModel?.label || '',
        ext_ball_roi_url: ballModel?.roi_url || null,
        ext_ball_roi_w: ballModel?.roi_w || 224,
        ext_ball_roi_h: ballModel?.roi_h || 144,
        ball3d_json_url: cfg.useBall3d ? (cfg.catalog.ball3d_json_url || null) : null,
        ball3d_bin_url: cfg.useBall3d ? (cfg.catalog.ball3d_bin_url || null) : null,
      });

      await loadClip(cfg.clipUrl, cfg.startSec);
      backend.resetTracking();

      const tot = [], blitMs = [], procMs = [], drawMs = [], courtOnnx = [], ballOnnx = [], preMs = [], calibMs = [], postMs = [];
      let nFull = 0, nBall = 0, roiFrames = 0, ballHits = 0, trackedBall = 0, locked = 0;
      const nFrames = cfg.nFrames || 48;
      let i = 0, guards = 0;
      let lastMediaT = -1;
      const wall0 = performance.now();

      while (i < nFrames && guards < nFrames * 12) {
        guards++;
        const curT = vid.currentTime;
        if (lastMediaT >= 0 && Math.abs(curT - lastMediaT) < 0.029) {
          await fastSleep(6);
          continue;
        }
        lastMediaT = curT;
        const t0 = performance.now();
        let srcEl = vid;
        let tBlit = 0;
        if (cfg.useWorkCanvas) {
          const w = vid.videoWidth, h = vid.videoHeight;
          if (workFrame.width !== w || workFrame.height !== h) {
            workFrame.width = w; workFrame.height = h;
          }
          const ctx = workFrame.getContext('2d');
          ctx.drawImage(vid, 0, 0);
          srcEl = workFrame;
          tBlit = performance.now() - t0;
        }
        const tP0 = performance.now();
        const frame = await backend.processFrame(srcEl, 'nba', true, cfg.stride, true, curT);
        const tP1 = performance.now();
        if (!frame) continue;
        if (frame.timing?.skippedDuplicate) {
          await fastSleep(6);
          continue;
        }

        const tD0 = performance.now();
        drawCourt(courtCanvas, 'nba', frame.ok ? (frame.players || []) : [], frame.ok ? frame.ball : null, null, null, frame.H);
        if (previewCanvas && previewCanvas.clientWidth > 0 && previewCanvas.clientHeight > 0) {
          const scale = Math.min(window.devicePixelRatio || 1, 2);
          const pw = Math.round(previewCanvas.clientWidth * scale);
          const ph = Math.round(previewCanvas.clientHeight * scale);
          if (previewCanvas.width !== pw || previewCanvas.height !== ph) {
            previewCanvas.width = pw; previewCanvas.height = ph;
          }
          const pctx = previewCanvas.getContext('2d');
          pctx.drawImage(srcEl, 0, 0, pw, ph);
          if (cfg.courtOverlay && courtCalibrationState(frame) === 'Locked') {
            const sw = srcEl.videoWidth || srcEl.width, sh = srcEl.videoHeight || srcEl.height;
            drawProjectedCourtLines(pctx, frame, 'nba', pw / sw, ph / sh, sw, sh);
          }
        }
        const tD1 = performance.now();

        blitMs.push(tBlit);
        procMs.push(tP1 - tP0);
        drawMs.push(tD1 - tD0);
        tot.push(tD1 - t0);
        if (frame.ok) locked++;
        if (frame.ok && frame.ball) trackedBall++;
        if (frame.timing?.isBallStep) {
          nBall++;
          ballOnnx.push(frame.timing.segOnnxMs || 0);
          if (backend.lastExtBallDiag?.roi) roiFrames++;
          if (backend.lastExtBallDiag?.topP >= 0.35 || (!backend.extBallSession && frame.ball && !frame.ball.occluded)) ballHits++;
        } else {
          nFull++;
          courtOnnx.push(frame.timing?.courtOnnxMs || 0);
          preMs.push(frame.timing?.courtPreMs || 0);
          calibMs.push(frame.timing?.calibMs || 0);
          postMs.push(frame.timing?.segPostMs || 0);
        }
        i++;
      }
      const wallMs = performance.now() - wall0;
      const workSum = tot.reduce((a, b) => a + b, 0);
      const rep = {
        tag: cfg.tag,
        gpuName: backend.gpuName,
        courtModel: courtModel.label,
        courtDetOnly: Boolean(backend.omniCourtDetOnly),
        ballTracker: backend.extBallLabel || 'Omni-BallStep',
        hasRoi: Boolean(backend.extBallGpuIO?.hasRoi),
        useWorkCanvas: Boolean(cfg.useWorkCanvas),
        courtOverlay: Boolean(cfg.courtOverlay),
        stride: cfg.stride,
        srcSize: [vid.videoWidth, vid.videoHeight],
        nFrames: tot.length,
        gpuFps: Number(((tot.length * 1000) / Math.max(1, workSum)).toFixed(1)),
        wallFps: Number(((tot.length * 1000) / Math.max(1, wallMs)).toFixed(1)),
        avgMs: Number((workSum / Math.max(1, tot.length)).toFixed(2)),
        medMs: pct(tot, 0.5),
        p95Ms: pct(tot, 0.95),
        blitAvgMs: Number((blitMs.reduce((a, b) => a + b, 0) / Math.max(1, blitMs.length)).toFixed(2)),
        procAvgMs: Number((procMs.reduce((a, b) => a + b, 0) / Math.max(1, procMs.length)).toFixed(2)),
        drawAvgMs: Number((drawMs.reduce((a, b) => a + b, 0) / Math.max(1, drawMs.length)).toFixed(2)),
        courtPreMedMs: pct(preMs, 0.5),
        courtOnnxMedMs: pct(courtOnnx, 0.5),
        calibMedMs: pct(calibMs, 0.5),
        postMedMs: pct(postMs, 0.5),
        ballOnnxMedMs: pct(ballOnnx, 0.5),
        nFull, nBall, roiFrames, ballHits, trackedBall, locked,
      };
      results.push(rep);
      await postProfile({ version: ver0, timestamp: new Date().toISOString(), status: 'running', results });
      // Release GPU sessions before next scenario
      try { if (backend.omniGpuIO) backend.omniGpuIO.dispose(); } catch (_) {}
      try { if (backend.extBallGpuIO) backend.extBallGpuIO.dispose(); } catch (_) {}
      try { if (backend.courtSession) await backend.courtSession.release(); } catch (_) {}
      try { if (backend.omniBallStepSession) await backend.omniBallStepSession.release(); } catch (_) {}
      try { if (backend.extBallSession) await backend.extBallSession.release(); } catch (_) {}
      try { if (backend.extBallRoiSession) await backend.extBallRoiSession.release(); } catch (_) {}
    };

    // Benchmark the exact updated pages-models.json stack across 720p Doncic + true 1080p (1706x1080) with Court Overlay ON!
    await benchScenario({
      tag: 'Pages_Upgraded_720p_Doncic_OverlayON_Stride4',
      catalog: pagesCat, useExtBall: true, useWorkCanvas: true, courtOverlay: true,
      stride: 4, clipUrl: '/clips/02_doncic_wcf_gamewinner_720p.mp4', startSec: 6.9, nFrames: 48,
    });
    await benchScenario({
      tag: 'Pages_Upgraded_720p_Doncic_OverlayON_Stride3',
      catalog: pagesCat, useExtBall: true, useWorkCanvas: true, courtOverlay: true,
      stride: 3, clipUrl: '/clips/02_doncic_wcf_gamewinner_720p.mp4', startSec: 6.9, nFrames: 48,
    });
    await benchScenario({
      tag: 'Pages_Upgraded_1080p_WorkCanvas_OverlayON_Stride4',
      catalog: pagesCat, useExtBall: true, useWorkCanvas: true, courtOverlay: true,
      stride: 4, clipUrl: '/clips/_tmp_1080p.mp4', startSec: 3.0, nFrames: 48,
    });
    await benchScenario({
      tag: 'Pages_Upgraded_1080p_DirectVideo_OverlayON_Stride4',
      catalog: pagesCat, useExtBall: true, useWorkCanvas: false, courtOverlay: true,
      stride: 4, clipUrl: '/clips/_tmp_1080p.mp4', startSec: 3.0, nFrames: 48,
    });

    vid.pause();
    await postProfile({ version: ver0, timestamp: new Date().toISOString(), status: 'done', results });
    setStatus(`Autoprofile DONE (${results.length} runs). Idle & watching for updates...`);
  } catch (err) {
    console.error('Autoprofile error:', err);
    await postProfile({ version: ver0, timestamp: new Date().toISOString(), status: 'error', error: String(err), stack: err?.stack || '' });
    setStatus(`Autoprofile error: ${err?.message || err}`);
  }
}

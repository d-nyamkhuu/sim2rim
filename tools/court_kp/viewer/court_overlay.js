import { LEAGUE_SPECS } from './court_specs.js';
import { invert3x3, projectH, undistortPixelJS } from './webgpu_backend.js';

export function courtCalibrationState(frame) {
  if (!frame?.ok || !frame.H) return 'Unavailable';
  return frame.held || frame.timing?.isBallStep || frame.timing?.ranCourt === false ? 'Estimated' : 'Locked';
}

export function sourceToCourtMapping(frame) {
  if (!frame?.H) return null;
  const inverse = invert3x3(frame.H);
  if (!inverse) return null;
  const { sx, sy, sw, sh } = frame.roi || { sx: 0, sy: 0, sw: frame.videoW, sh: frame.videoH };
  if (!sw || !sh) return null;
  return ([u, v]) => projectH(inverse, ...undistortPixelJS(
    u - sx, v - sy, sw / 2, sh / 2, 2 / sw, frame.kappa || 0,
  ));
}

export function drawProjectedCourtLines(ctx, cal, league, sx, sy, videoW, videoH) {
  if (!cal || (!cal.H && !(cal.K && cal.R && cal.t))) return;
  const spec = LEAGUE_SPECS[league] || LEAGUE_SPECS.nba;
  const L = spec.length / 2;
  const W = spec.width / 2;
  const K = cal.K, R = cal.R, t = cal.t, H = cal.H;
  const kappa = cal.kappa || 0.0;
  const roi = cal.roi || { sx: 0, sy: 0, sw: videoW, sh: videoH };
  const cx = roi.sw * 0.5, cy = roi.sh * 0.5;
  const invHalfW = 2.0 / Math.max(1, roi.sw);
  const padX = ctx.canvas.width * 1.4, padY = ctx.canvas.height * 1.4;

  const distortLocal = (u, v) => {
    if (Math.abs(kappa) < 1e-6) return [u, v];
    const du = u - cx, dv = v - cy;
    const rn2 = (du * du + dv * dv) * invHalfW * invHalfW;
    const sc = 1.0 + kappa * rn2;
    if (sc < 0.3 || sc > 2.2) return null;
    return [cx + du * sc, cy + dv * sc];
  };

  // Use the same floor homography for the base of the elevated markings.
  // and z>0 (backboards/rims) rises smoothly straight up from the exact floor footprint under the hoop.
  let h3 = null;
  if (H && K && R) {
    const f = K[0][0], kcx = K[0][2], kcy = K[1][2];
    if (Math.abs(f) > 1e-4) {
      const m00 = (H[0][0] - kcx * H[2][0]) / f, m10 = (H[1][0] - kcy * H[2][0]) / f, m20 = H[2][0];
      const m01 = (H[0][1] - kcx * H[2][1]) / f, m11 = (H[1][1] - kcy * H[2][1]) / f, m21 = H[2][1];
      const scale = 0.5 * (Math.hypot(m00, m10, m20) + Math.hypot(m01, m11, m21));
      if (scale > 1e-8) {
        const sgn = (H[2][2] / scale) < 0 ? -1.0 : 1.0;
        const kr0 = K[0][0] * R[0][2] + K[0][1] * R[1][2] + K[0][2] * R[2][2];
        const kr1 = K[1][0] * R[0][2] + K[1][1] * R[1][2] + K[1][2] * R[2][2];
        const kr2 = R[2][2];
        h3 = [sgn * scale * kr0, sgn * scale * kr1, sgn * scale * kr2];
      }
    }
  }

  const proj3D = (x, y, z = 0) => {
    let u, v;
    if (H && (Math.abs(z) < 1e-4 || h3)) {
      const hx = H[0][0] * x + H[0][1] * y + H[0][2] + (h3 ? z * h3[0] : 0);
      const hy = H[1][0] * x + H[1][1] * y + H[1][2] + (h3 ? z * h3[1] : 0);
      const hw = H[2][0] * x + H[2][1] * y + H[2][2] + (h3 ? z * h3[2] : 0);
      if (hw < 1e-4) return null;
      u = hx / hw;
      v = hy / hw;
    } else if (K && R && t) {
      const xc = R[0][0] * x + R[0][1] * y + R[0][2] * z + t[0];
      const yc = R[1][0] * x + R[1][1] * y + R[1][2] * z + t[1];
      const zc = R[2][0] * x + R[2][1] * y + R[2][2] * z + t[2];
      if (zc < 0.6) return null;
      u = K[0][0] * (xc / zc) + K[0][2];
      v = K[1][1] * (yc / zc) + K[1][2];
    } else {
      return null;
    }
    const d = distortLocal(u, v);
    if (!d) return null;
    const px = (roi.sx + d[0]) * sx;
    const py = (roi.sy + d[1]) * sy;
    if (!Number.isFinite(px) || !Number.isFinite(py)) return null;
    if (px < -padX || px > ctx.canvas.width + padX || py < -padY || py > ctx.canvas.height + padY) return null;
    return [px, py];
  };

  const addPolyToPath = (pts3d) => {
    let started = false;
    let prev = null;
    for (const [x, y, z] of pts3d) {
      const p = proj3D(x, y, z || 0);
      if (!p) { started = false; prev = null; continue; }
      if (prev && Math.hypot(p[0] - prev[0], p[1] - prev[1]) > ctx.canvas.width * 0.65) {
        started = false;
      }
      if (!started) { ctx.moveTo(p[0], p[1]); started = true; }
      else ctx.lineTo(p[0], p[1]);
      prev = p;
    }
  };
  const sampleSeg = (x0, y0, x1, y1, n = 14, z = 0) => {
    const out = [];
    for (let i = 0; i <= n; i++) {
      const a = i / n;
      out.push([x0 + (x1 - x0) * a, y0 + (y1 - y0) * a, z]);
    }
    return out;
  };
  const sampleArc = (cxW, cyW, rad, a0, a1, n = 32, z = 0) => {
    const out = [];
    for (let i = 0; i <= n; i++) {
      const a = a0 + (a1 - a0) * (i / n);
      out.push([cxW + Math.cos(a) * rad, cyW + Math.sin(a) * rad, z]);
    }
    return out;
  };

  const halfLane = spec.laneWidth * 0.5;
  ctx.save();
  ctx.beginPath();
  ctx.rect(roi.sx * sx, roi.sy * sy, roi.sw * sx, roi.sh * sy);
  ctx.clip();
  // Batch 1: Main court lines (outer perimeter, half-court, paint boxes, 3-point arcs & corners)
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.88)';
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  addPolyToPath(sampleSeg(-L, -W, L, -W, 20));
  addPolyToPath(sampleSeg(-L, W, L, W, 20));
  addPolyToPath(sampleSeg(-L, -W, -L, W, 14));
  addPolyToPath(sampleSeg(L, -W, L, W, 14));
  addPolyToPath(sampleSeg(0, -W, 0, W, 14));
  for (const side of [-1, 1]) {
    const baseX = side * L;
    const ftX = side * (L - spec.ftDist);
    const hoopX = side * (L - spec.basketDist);
    addPolyToPath(sampleSeg(baseX, -halfLane, ftX, -halfLane, 8));
    addPolyToPath(sampleSeg(baseX, halfLane, ftX, halfLane, 8));
    addPolyToPath(sampleSeg(ftX, -halfLane, ftX, halfLane, 8));
    const maxY = Math.min(spec.threeCorner, spec.threeRadius - 0.01);
    const alpha = Math.asin(maxY / spec.threeRadius);
    const cornerX = hoopX + (-side) * Math.sqrt(Math.max(0, spec.threeRadius * spec.threeRadius - maxY * maxY));
    addPolyToPath(sampleSeg(baseX, -maxY, cornerX, -maxY, 6));
    addPolyToPath(sampleSeg(baseX, maxY, cornerX, maxY, 6));
    const tA0 = side === -1 ? -alpha : (Math.PI - alpha);
    const tA1 = side === -1 ? alpha : (Math.PI + alpha);
    addPolyToPath(sampleArc(hoopX, 0, spec.threeRadius, tA0, tA1, 32));
  }
  ctx.stroke();

  // Batch 2: Secondary circles (center circle, free-throw circles, restricted arcs)
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  addPolyToPath(sampleArc(0, 0, spec.centerRadius, 0, Math.PI * 2, 36));
  for (const side of [-1, 1]) {
    const hoopX = side * (L - spec.basketDist);
    const rA0 = side === -1 ? -Math.PI / 2 : Math.PI / 2;
    const rA1 = side === -1 ? Math.PI / 2 : 1.5 * Math.PI;
    addPolyToPath(sampleArc(side * (L - spec.ftDist), 0, spec.ftRadius, rA0, rA1, 20));
    addPolyToPath(sampleArc(hoopX, 0, spec.restrictedRadius, rA0, rA1, 16));
  }
  ctx.stroke();

  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  for (const side of [-1, 1]) {
    const ftX = side * (L - spec.ftDist);
    const start = side === -1 ? Math.PI / 2 : -Math.PI / 2;
    addPolyToPath(sampleArc(ftX, 0, spec.ftRadius, start, start + Math.PI, 20));
  }
  ctx.stroke();
  ctx.setLineDash([]);

  // Batch 3: 3D Backboards & orange rims
  if (K && R && t && cal.n_hoop_inliers > 0) {
    const visibleHoops = [-1, 1].filter((side) => {
      const detection = cal.kp57?.[side === -1 ? 29 : 52];
      const center = proj3D(side * (L - spec.basketDist), 0, spec.rimHeight);
      if (!center || !detection || detection[2] < .35) return false;
      const dx = center[0] / sx - detection[0];
      const dy = center[1] / sy - detection[1];
      return Math.hypot(dx, dy) <= Math.max(10, roi.sw * .015);
    });
    ctx.strokeStyle = 'rgba(251, 146, 60, 0.92)';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (const side of visibleHoops) {
      const bbX = side * (L - spec.backboardDist);
      const bhw = spec.bbWidth * 0.5;
      const zb0 = spec.bbBottom, zb1 = spec.bbBottom + spec.bbHeight;
      addPolyToPath([
        [bbX, -bhw, zb0], [bbX, bhw, zb0], [bbX, bhw, zb1], [bbX, -bhw, zb1], [bbX, -bhw, zb0],
      ]);
    }
    ctx.stroke();
    ctx.strokeStyle = '#ff5500';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    for (const side of visibleHoops) {
      const hoopX = side * (L - spec.basketDist);
      addPolyToPath(sampleArc(hoopX, 0, 0.2286, 0, Math.PI * 2, 16, spec.rimHeight));
    }
    ctx.stroke();
  }
  ctx.restore();
}

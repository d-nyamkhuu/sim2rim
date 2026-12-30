// Browser-Native ONNX WebGPU Backend for 57-kp DINOv3 Court + YOLO11n-seg.
// Optimized for real-time 60 FPS UI smoothness:
//  - Zero CPU floor-unwarp loop (court floor is projected directly on GPU via Three.js ShaderMaterial)
//  - 60x faster player mask compositing (computes masks in tiny native prototype space + GPU destination-in)
//  - Auto-letterbox for non-16:9 videos / cropped screen captures
//  - IRLS homography + reprojection error gate + scene-cut-aware EMA temporal smoothing

import { LEAGUE_SPECS } from './court_specs.js';
import { Ball3DCausalEngine } from './ball3d_lifter.js';

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];
const UNIFORM_SAMPLE = { left: 0.22, top: 0.39, right: 0.78, bottom: 0.65 };
const HOOP_SET = new Set([29, 30, 31, 32, 33, 52, 53, 54, 55, 56]);
// Center-circle rim (7..10) is covered by giant 3-4m team logos on NBA courts; hashes (27,28,50,51) vary across broadcasts.
// Keep midcourt line landmarks (4=midcourt_near, 5=midcourt_far, 6=center) at full weight!
const UNRELIABLE_FLOOR = new Set([7, 8, 9, 10, 27, 28, 50, 51]);

export function buildCourtWorldXYZ(league = 'nba') {
  const s = LEAGUE_SPECS[league] || LEAGUE_SPECS.nba;
  const L = s.length / 2, W = s.width / 2;
  const r = s.centerRadius, lw = s.laneWidth / 2;
  const r3 = s.threeRadius, c3 = s.threeCorner;
  const hashDist = league === 'fiba' ? 8.325 : 28 * 0.3048;

  const pts = [
    [-L, -W, 0], [-L, W, 0], [L, -W, 0], [L, W, 0],
    [0, -W, 0], [0, W, 0], [0, 0, 0],
    [0, -r, 0], [0, r, 0], [-r, 0, 0], [r, 0, 0],
  ];
  for (const side of [-1, 1]) {
    const base = side * L;
    const bx = side * (L - s.basketDist);
    const bbx = side * (L - s.backboardDist);
    const ftx = side * (L - s.ftDist);
    const inward = -side;
    const xc = bx + inward * Math.sqrt(Math.max(0, r3 * r3 - c3 * c3));
    const wx = bx + inward * r3 * Math.cos(Math.PI / 4);
    const wy = r3 * Math.sin(Math.PI / 4);
    const hw = s.bbWidth / 2;
    const bot = s.bbBottom, top = bot + s.bbHeight;
    pts.push(
      [base, 0, 0], [base, -lw, 0], [base, lw, 0],
      [ftx, -lw, 0], [ftx, lw, 0], [ftx, 0, 0],
      [ftx + inward * s.ftRadius, 0, 0],
      [base, -c3, 0], [base, c3, 0], [xc, -c3, 0], [xc, c3, 0],
      [bx + inward * r3, 0, 0], [wx, -wy, 0], [wx, wy, 0],
      [bx + inward * s.restrictedRadius, 0, 0], [bx, 0, 0],
      [side * (L - hashDist), -W, 0], [side * (L - hashDist), W, 0],
      [bx, 0, s.rimHeight],
      [bbx, -hw, top], [bbx, hw, top], [bbx, -hw, bot], [bbx, hw, bot],
    );
  }
  return pts;
}

// ---------- Pure-JS Linear Algebra & Robust 3D Calibration ----------

function solveLinearSystem(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-12) return null;
    if (piv !== col) [M[col], M[piv]] = [M[piv], M[col]];
    const diag = M[col][col];
    for (let c = col; c <= n; c++) M[col][c] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row) => row[n]);
}

function matMul3(A, B) {
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
  return C;
}

export function invert3x3(m) {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const D = -(b * i - c * h), E = a * i - c * g, F = -(a * h - b * g);
  const G = b * f - c * e, H = -(a * f - c * d), I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  return [[A / det, D / det, G / det], [B / det, E / det, H / det], [C / det, F / det, I / det]];
}

export function projectH(H, x, y) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  if (Math.abs(w) < 1e-9) return [1e9, 1e9];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w];
}

function fitHomographyDLT(srcPts, dstPts, weights = null) {
  const n = srcPts.length;
  if (n < 4) return null;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    sx += srcPts[i][0]; sy += srcPts[i][1];
    dx += dstPts[i][0]; dy += dstPts[i][1];
  }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let sd = 0, dd = 0;
  for (let i = 0; i < n; i++) {
    sd += Math.hypot(srcPts[i][0] - sx, srcPts[i][1] - sy);
    dd += Math.hypot(dstPts[i][0] - dx, dstPts[i][1] - dy);
  }
  const ss = sd > 1e-9 ? (Math.SQRT2 * n) / sd : 1;
  const ds = dd > 1e-9 ? (Math.SQRT2 * n) / dd : 1;

  const AtA = Array.from({ length: 8 }, () => new Array(8).fill(0));
  const Atb = new Array(8).fill(0);
  for (let i = 0; i < n; i++) {
    const x = (srcPts[i][0] - sx) * ss;
    const y = (srcPts[i][1] - sy) * ss;
    const u = (dstPts[i][0] - dx) * ds;
    const v = (dstPts[i][1] - dy) * ds;
    const w = weights ? weights[i] : 1.0;
    const r1 = [x, y, 1, 0, 0, 0, -u * x, -u * y];
    const r2 = [0, 0, 0, x, y, 1, -v * x, -v * y];
    for (let a = 0; a < 8; a++) {
      Atb[a] += w * (r1[a] * u + r2[a] * v);
      for (let b = 0; b < 8; b++) {
        AtA[a][b] += w * (r1[a] * r1[b] + r2[a] * r2[b]);
      }
    }
  }
  const h = solveLinearSystem(AtA, Atb);
  if (!h) return null;
  const Hn = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]];
  const Ts = [[ss, 0, -ss * sx], [0, ss, -ss * sy], [0, 0, 1]];
  const TdInv = [[1 / ds, 0, dx], [0, 1 / ds, dy], [0, 0, 1]];
  const H = matMul3(matMul3(TdInv, Hn), Ts);
  const s3 = Math.abs(H[2][2]) > 1e-8 ? H[2][2] : 1;
  return H.map((r) => r.map((v) => v / s3));
}

function projectDistortedH(H, x, y, cx, cy, invHalfW, kappa) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  if (Math.abs(w) < 1e-9) return [1e9, 1e9];
  const u0 = (H[0][0] * x + H[0][1] * y + H[0][2]) / w;
  const v0 = (H[1][0] * x + H[1][1] * y + H[1][2]) / w;
  if (!kappa) return [u0, v0];
  const du = u0 - cx, dv = v0 - cy;
  const rn2 = (du * du + dv * dv) * invHalfW * invHalfW;
  const sc = 1.0 + kappa * rn2;
  return [cx + du * sc, cy + dv * sc];
}

export function undistortPixelJS(u, v, cx, cy, invHalfW, kappa) {
  if (!kappa || Math.abs(kappa) < 1e-6) return [u, v];
  const du = u - cx, dv = v - cy;
  let ux = du, uy = dv;
  // 3 fixed-point / Newton iterations inverting u_d = u * (1 + kappa * (|u|/halfW)^2)
  for (let it = 0; it < 3; it++) {
    const rn2 = (ux * ux + uy * uy) * invHalfW * invHalfW;
    const sc = 1.0 + kappa * rn2;
    if (sc < 0.5) break;
    ux = du / sc;
    uy = dv / sc;
  }
  return [cx + ux, cy + uy];
}

function refineHomographyLM(Hinit, worldPts, imgPts, weights, imgW = 1280, imgH = 720, iters = 7, fitKappa = false, initKappa = 0.0) {
  // True geometric Levenberg-Marquardt minimizing Huber-weighted pixel reprojection error
  // jointly over 8-DOF H (+ optional 9th DOF image-normalized radial distortion kappa!).
  const n = worldPts.length;
  if (n < 4 || !Hinit) return { H: Hinit, kappa: initKappa || 0.0 };
  // Fit radial distortion kappa whenever keypoints span a typical NBA broadcast court (fans cover near sideline,
  // so visible court height is typically 20-35% of frame height; requiring >30% disabled kappa on 90% of frames!).
  let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (let i = 0; i < n; i++) {
    const u = imgPts[i][0], v = imgPts[i][1];
    if (u < minU) minU = u; if (u > maxU) maxU = u;
    if (v < minV) minV = v; if (v > maxV) maxV = v;
  }
  const wideSpan = (maxU - minU) >= imgW * 0.42 && (maxV - minV) >= imgH * 0.16;
  const useK = Boolean(fitKappa && n >= 10 && wideSpan);
  const dim = useK ? 9 : 8;
  const cx = imgW * 0.5, cy = imgH * 0.5, invHalfW = 2.0 / Math.max(1, imgW);
  const invHalfW2 = invHalfW * invHalfW;
  const kReg = 14.0; // balanced physical L2 prior for broadcast lenses
  const k0 = Math.max(-0.08, Math.min(0.015, initKappa || 0.0));

  const s3 = Math.abs(Hinit[2][2]) > 1e-8 ? Hinit[2][2] : 1;
  let p = [
    Hinit[0][0] / s3, Hinit[0][1] / s3, Hinit[0][2] / s3,
    Hinit[1][0] / s3, Hinit[1][1] / s3, Hinit[1][2] / s3,
    Hinit[2][0] / s3, Hinit[2][1] / s3,
  ];
  if (useK) p.push(k0);

  const evalCost = (pv) => {
    let cost = 0;
    const kap = useK ? pv[8] : k0;
    if (kap < -0.085 || kap > 0.02) return Infinity;
    for (let i = 0; i < n; i++) {
      const x = worldPts[i][0], y = worldPts[i][1];
      const D = pv[6] * x + pv[7] * y + 1.0;
      if (Math.abs(D) < 1e-6) return Infinity;
      const u0 = (pv[0] * x + pv[1] * y + pv[2]) / D;
      const v0 = (pv[3] * x + pv[4] * y + pv[5]) / D;
      const du0 = u0 - cx, dv0 = v0 - cy;
      const rn2 = (du0 * du0 + dv0 * dv0) * invHalfW2;
      const sc = 1.0 + kap * rn2;
      const du = (cx + du0 * sc) - imgPts[i][0];
      const dv = (cy + dv0 * sc) - imgPts[i][1];
      const e = Math.hypot(du, dv);
      const w = weights ? weights[i] : 1.0;
      cost += w * w * (2.5 * 2.5 * (Math.sqrt(1 + (e / 2.5) ** 2) - 1));
    }
    if (useK) cost += kReg * kap * kap * 25.0;
    return cost;
  };

  let curCost = evalCost(p);
  let lambda = 1e-3;
  for (let it = 0; it < iters; it++) {
    const AtA = Array.from({ length: dim }, () => new Array(dim).fill(0));
    const Atb = new Array(dim).fill(0);
    const kap = useK ? p[8] : k0;
    for (let i = 0; i < n; i++) {
      const x = worldPts[i][0], y = worldPts[i][1];
      const D = p[6] * x + p[7] * y + 1.0;
      if (Math.abs(D) < 1e-6) continue;
      const invD = 1.0 / D;
      const u0 = (p[0] * x + p[1] * y + p[2]) * invD;
      const v0 = (p[3] * x + p[4] * y + p[5]) * invD;
      const du0 = u0 - cx, dv0 = v0 - cy;
      const rn2 = (du0 * du0 + dv0 * dv0) * invHalfW2;
      const sc = 1.0 + kap * rn2;
      const up = cx + du0 * sc;
      const vp = cy + dv0 * sc;
      const ru = up - imgPts[i][0];
      const rv = vp - imgPts[i][1];
      const e = Math.hypot(ru, rv);
      const w0 = weights ? weights[i] : 1.0;
      const wHub = w0 * w0 / Math.sqrt(1.0 + (e / 2.5) ** 2);

      // Chain rule through radial distortion: d(up, vp)/d(u0, v0)
      const k2 = 2.0 * kap * invHalfW2;
      const dUp_du0 = sc + k2 * du0 * du0;
      const dUp_dv0 = k2 * du0 * dv0;
      const dVp_du0 = k2 * du0 * dv0;
      const dVp_dv0 = sc + k2 * dv0 * dv0;

      const ju0 = [x * invD, y * invD, invD, 0, 0, 0, -u0 * x * invD, -u0 * y * invD];
      const jv0 = [0, 0, 0, x * invD, y * invD, invD, -v0 * x * invD, -v0 * y * invD];
      const ju = new Array(dim);
      const jv = new Array(dim);
      for (let a = 0; a < 8; a++) {
        ju[a] = dUp_du0 * ju0[a] + dUp_dv0 * jv0[a];
        jv[a] = dVp_du0 * ju0[a] + dVp_dv0 * jv0[a];
      }
      if (useK) {
        ju[8] = du0 * rn2;
        jv[8] = dv0 * rn2;
      }
      for (let a = 0; a < dim; a++) {
        Atb[a] -= wHub * (ju[a] * ru + jv[a] * rv);
        for (let b = a; b < dim; b++) {
          AtA[a][b] += wHub * (ju[a] * ju[b] + jv[a] * jv[b]);
        }
      }
    }
    if (useK) {
      AtA[8][8] += kReg * 50.0;
      Atb[8] -= kReg * 50.0 * kap;
    }
    for (let a = 0; a < dim; a++) {
      for (let b = 0; b < a; b++) AtA[a][b] = AtA[b][a];
      AtA[a][a] += lambda * Math.max(1.0, AtA[a][a]);
    }
    const dp = solveLinearSystem(AtA, Atb);
    if (!dp) { lambda *= 10; continue; }
    const pCand = p.map((v, k) => v + dp[k]);
    if (useK) pCand[8] = Math.max(-0.08, Math.min(0.015, pCand[8]));
    const cCand = evalCost(pCand);
    if (cCand < curCost) {
      p = pCand;
      curCost = cCand;
      lambda = Math.max(1e-6, lambda * 0.3);
    } else {
      lambda *= 5.0;
    }
  }
  return {
    H: [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]],
    kappa: useK ? p[8] : k0,
  };
}

function isValidHomographyJS(H, league, imgW, imgH) {
  if (!H) return false;
  const spec = LEAGUE_SPECS[league] || LEAGUE_SPECS.nba;
  const L = spec.length / 2, W = spec.width / 2;
  let vis = 0, minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
  for (let ix = -3; ix <= 3; ix++) {
    for (let iy = -2; iy <= 2; iy++) {
      const x = (ix / 3) * L * 0.85, y = (iy / 2) * W * 0.85;
      const w = H[2][0] * x + H[2][1] * y + H[2][2];
      if (w <= 1e-4) continue;
      const u = (H[0][0] * x + H[0][1] * y + H[0][2]) / w;
      const v = (H[1][0] * x + H[1][1] * y + H[1][2]) / w;
      if (u >= -0.2 * imgW && u <= 1.2 * imgW && v >= -0.2 * imgH && v <= 1.2 * imgH) {
        vis++;
        if (u < minU) minU = u; if (u > maxU) maxU = u;
        if (v < minV) minV = v; if (v > maxV) maxV = v;
      }
    }
  }
  if (vis < 3) return false;
  return (maxU - minU) >= 0.08 * imgW && (maxV - minV) >= 0.05 * imgH;
}

function solveHomographyRANSAC(worldPts, imgPts, confs, thresh = 9.0, imgW = 1280, imgH = 720, prevH = null, prevKappa = 0.0) {
  const n = worldPts.length;
  if (n < 4) return null;
  let bestInl = [];
  let bestScore = -Infinity;
  let bestH = null;
  const cx = imgW * 0.5, cy = imgH * 0.5, invHalfW = 2.0 / Math.max(1, imgW);
  const kPrior = Math.max(-0.08, Math.min(0.015, prevKappa || 0.0));
  let usedWarmStart = false;

  // Compute full horizontal world span of all candidate keypoints so warm-start never drops midcourt!
  let allMinX = Infinity, allMaxX = -Infinity;
  for (let i = 0; i < n; i++) {
    if (worldPts[i][0] < allMinX) allMinX = worldPts[i][0];
    if (worldPts[i][0] > allMaxX) allMaxX = worldPts[i][0];
  }
  const allSpanX = Math.max(1e-3, allMaxX - allMinX);

  // Fast warm-start: if previous frame's (H, kappa) explains >=85% of keypoints AND covers >=85% of court span
  // (using a pan-tolerant radius 2.2*thresh so fast pans never drop far midcourt keypoints!), skip random DLT!
  if (prevH) {
    const warmThresh = thresh * 2.2;
    const warmInl = [];
    let wMinX = Infinity, wMaxX = -Infinity;
    for (let i = 0; i < n; i++) {
      const [pu, pv] = projectDistortedH(prevH, worldPts[i][0], worldPts[i][1], cx, cy, invHalfW, kPrior);
      if (Math.hypot(pu - imgPts[i][0], pv - imgPts[i][1]) < warmThresh) {
        warmInl.push(i);
        if (worldPts[i][0] < wMinX) wMinX = worldPts[i][0];
        if (worldPts[i][0] > wMaxX) wMaxX = worldPts[i][0];
      }
    }
    const warmSpanOk = warmInl.length >= 4 && ((wMaxX - wMinX) >= allSpanX * 0.85);
    if (warmSpanOk && warmInl.length >= Math.ceil(n * 0.85)) {
      bestH = prevH;
      bestInl = warmInl;
      usedWarmStart = true;
    }
  }

  if (!usedWarmStart) {
    let seed = 1337;
    const randInt = (m) => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed % m; };
    const nIter = Math.min(130, n <= 6 ? 25 : 100);

    for (let it = 0; it < nIter; it++) {
      const idx = [];
      while (idx.length < 4) {
        const k = randInt(n);
        if (!idx.includes(k)) idx.push(k);
      }
      const H = fitHomographyDLT(idx.map((k) => worldPts[k]), idx.map((k) => imgPts[k]));
      if (!H) continue;
      const inl = [];
      let errSum = 0, minX = Infinity, maxX = -Infinity;
      for (let i = 0; i < n; i++) {
        const [pu, pv] = projectH(H, worldPts[i][0], worldPts[i][1]);
        const e = Math.hypot(pu - imgPts[i][0], pv - imgPts[i][1]);
        if (e < thresh) {
          inl.push(i);
          errSum += e;
          if (worldPts[i][0] < minX) minX = worldPts[i][0];
          if (worldPts[i][0] > maxX) maxX = worldPts[i][0];
        }
      }
      if (inl.length < Math.max(4, bestInl.length - 2)) continue;
      const spanX = Math.max(0, maxX - minX);
      const meanErr = errSum / inl.length;
      // Tie-break on court span (0.04/m, never overrides >1 real inlier!) and check physical camera pose + aspect!
      let score = inl.length * 1.0 + spanX * 0.04 - meanErr * 0.08;
      const fTry = estimateFocalFromH(H, cx, cy);
      const poseTry = fTry && fTry >= 0.35 * imgW && fTry <= 4.5 * imgW
        ? decomposePoseFromH(H, fTry, cx, cy)
        : decomposePoseFromH(H, 1.5 * imgW, cx, cy);
      if (!poseTry || poseTry.camPos[2] < 0.8 || poseTry.camPos[2] > 45.0) {
        score -= 2.0;
      } else if (poseTry.scaleRatio > 1.45) {
        // Squeezed fake-logo homographies violate isometric floor scaling (||r1|| != ||r2||)
        score -= 1.5;
      }
      if (score > bestScore) {
        bestScore = score; bestInl = inl; bestH = H;
        if (it >= 24 && bestInl.length >= Math.min(n - 1, 13) && meanErr < 3.8 && (!poseTry || poseTry.scaleRatio <= 1.25)) break;
      }
    }
  }
  if (!bestH || bestInl.length < 4) return null;

  // Stage 1: Geometric LM refinement on initial consensus set
  // CRITICAL: if bestH came from fresh undistorted DLT (!usedWarmStart), start from kappa=0.0 (never stale kPrior!)
  const stage1K = usedWarmStart ? kPrior : 0.0;
  let lm1 = refineHomographyLM(
    bestH,
    bestInl.map((i) => worldPts[i]),
    bestInl.map((i) => imgPts[i]),
    bestInl.map((i) => Math.sqrt(Math.max(0.08, confs[i]))),
    imgW, imgH, usedWarmStart ? 4 : 6, false, stage1K
  );
  let Href = lm1.H;
  let kappa = lm1.kappa;

  // Stage 2: Re-collect inliers across the entire court (using distorted projection!) + joint 9-DOF LM polish
  const reInl = [];
  for (let i = 0; i < n; i++) {
    const [pu, pv] = projectDistortedH(Href, worldPts[i][0], worldPts[i][1], cx, cy, invHalfW, kappa);
    if (Math.hypot(pu - imgPts[i][0], pv - imgPts[i][1]) < thresh * 1.15) reInl.push(i);
  }
  if (reInl.length >= bestInl.length && reInl.length >= 4) {
    bestInl = reInl;
  }
  const lm2 = refineHomographyLM(
    Href,
    bestInl.map((i) => worldPts[i]),
    bestInl.map((i) => imgPts[i]),
    bestInl.map((i) => Math.sqrt(Math.max(0.08, confs[i]))),
    imgW, imgH, usedWarmStart ? 5 : 7, bestInl.length >= 10, kappa
  );
  // Accept lm2 only if it preserves consensus inliers (prevents kappa drift from ever collapsing inliers!)
  let lm2Inl = 0;
  for (let i = 0; i < bestInl.length; i++) {
    const idx = bestInl[i];
    const [pu, pv] = projectDistortedH(lm2.H, worldPts[idx][0], worldPts[idx][1], cx, cy, invHalfW, lm2.kappa);
    if (Math.hypot(pu - imgPts[idx][0], pv - imgPts[idx][1]) < thresh * 1.35) lm2Inl++;
  }
  if (lm2Inl >= bestInl.length - 1) {
    Href = lm2.H;
    kappa = lm2.kappa;
  }

  const errs = bestInl.map((i) => {
    const [pu, pv] = projectDistortedH(Href, worldPts[i][0], worldPts[i][1], cx, cy, invHalfW, kappa);
    return Math.hypot(pu - imgPts[i][0], pv - imgPts[i][1]);
  });
  errs.sort((a, b) => a - b);
  const medErr = errs[Math.floor(errs.length / 2)];
  return { H: Href, kappa, inliers: bestInl, medErr };
}

function estimateFocalFromH(H, cx, cy) {
  const T = [[1, 0, -cx], [0, 1, -cy], [0, 0, 1]];
  const Hp = matMul3(T, H);
  const h1 = [Hp[0][0], Hp[1][0], Hp[2][0]];
  const h2 = [Hp[0][1], Hp[1][1], Hp[2][1]];
  const cands = [];
  const den1 = h1[2] * h2[2];
  const num1 = -(h1[0] * h2[0] + h1[1] * h2[1]);
  if (Math.abs(den1) > 1e-9 && num1 / den1 > 0) cands.push(Math.sqrt(num1 / den1));
  const den2 = h1[2] * h1[2] - h2[2] * h2[2];
  const num2 = (h2[0] * h2[0] + h2[1] * h2[1]) - (h1[0] * h1[0] + h1[1] * h1[1]);
  if (Math.abs(den2) > 1e-9 && num2 / den2 > 0) cands.push(Math.sqrt(num2 / den2));
  if (!cands.length) return null;
  cands.sort((a, b) => a - b);
  return cands[Math.floor(cands.length / 2)];
}

function decomposePoseFromH(H, f, cx, cy) {
  const Kinv = [[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1]];
  const M = matMul3(Kinv, H);
  let r1 = [M[0][0], M[1][0], M[2][0]];
  let r2 = [M[0][1], M[1][1], M[2][1]];
  let t = [M[0][2], M[1][2], M[2][2]];
  const n1 = Math.hypot(...r1), n2 = Math.hypot(...r2);
  const scale = 0.5 * (n1 + n2);
  if (scale < 1e-8) return null;
  const scaleRatio = (n1 > 1e-8 && n2 > 1e-8) ? Math.max(n1 / n2, n2 / n1) : 99.0;
  r1 = r1.map((v) => v / scale);
  r2 = r2.map((v) => v / scale);
  t = t.map((v) => v / scale);
  if (t[2] < 0) {
    r1 = r1.map((v) => -v); r2 = r2.map((v) => -v); t = t.map((v) => -v);
  }
  const norm = (v) => { const d = Math.hypot(...v) || 1; return v.map((x) => x / d); };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  r1 = norm(r1);
  const proj = dot(r1, r2);
  r2 = norm([r2[0] - proj * r1[0], r2[1] - proj * r1[1], r2[2] - proj * r1[2]]);
  const r3 = cross(r1, r2);
  const R = [[r1[0], r2[0], r3[0]], [r1[1], r2[1], r3[1]], [r1[2], r2[2], r3[2]]];
  const camZ = -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]);
  if (camZ < -0.5) return null;
  const camPos = [
    -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]),
    -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]),
    camZ,
  ];
  return { K: [[f, 0, cx], [0, f, cy], [0, 0, 1]], R, t, camPos, scaleRatio };
}

const ORIENTED_LINES_CACHE = new Map();

function buildOrientedCourtLinesJS(league = 'nba', stepM = 0.65) {
  const key = `${league}:${stepM}`;
  if (ORIENTED_LINES_CACHE.has(key)) return ORIENTED_LINES_CACHE.get(key);
  const s = LEAGUE_SPECS[league] || LEAGUE_SPECS.nba;
  const L = s.length / 2, W = s.width / 2;
  const lw = s.laneWidth / 2;
  const pts = []; // [x, y, nx, ny]

  const seg = (x0, y0, x1, y1) => {
    const dx = x1 - x0, dy = y1 - y0;
    const d = Math.hypot(dx, dy);
    if (d < 1e-6) return;
    const nx = -dy / d, ny = dx / d;
    const n = Math.max(2, Math.round(d / stepM));
    for (let k = 1; k < n; k++) {
      const t = k / n;
      pts.push([x0 + dx * t, y0 + dy * t, nx, ny]);
    }
  };
  const arc = (cx, cy, r, a0Deg, a1Deg) => {
    const d = Math.abs((a1Deg - a0Deg) * Math.PI / 180) * r;
    const n = Math.max(6, Math.round(d / stepM));
    for (let k = 1; k < n; k++) {
      const th = ((a0Deg + (a1Deg - a0Deg) * (k / n)) * Math.PI) / 180;
      pts.push([cx + r * Math.cos(th), cy + r * Math.sin(th), Math.cos(th), Math.sin(th)]);
    }
  };

  // Sidelines & baselines + midcourt line (skip |y| < 3.6m center-logo clutter!)
  seg(-L, -W, L, -W); seg(L, -W, L, W); seg(L, W, -L, W); seg(-L, W, -L, -W);
  seg(0, -W, 0, -3.7); seg(0, 3.7, 0, W);
  for (const side of [-1, 1]) {
    const base = side * L;
    const ftx = side * (L - s.ftDist);
    const bx = side * (L - s.basketDist);
    const inward = -side;
    seg(base, -lw, ftx, -lw); seg(ftx, -lw, ftx, lw); seg(ftx, lw, base, lw);
    arc(ftx, 0, s.ftRadius, 0, 360);
    const xc = bx + inward * Math.sqrt(Math.max(0, s.threeRadius ** 2 - s.threeCorner ** 2));
    seg(base, -s.threeCorner, xc, -s.threeCorner);
    seg(base, s.threeCorner, xc, s.threeCorner);
    const beta = (Math.asin(Math.min(1, s.threeCorner / s.threeRadius)) * 180) / Math.PI;
    const ac = inward > 0 ? 0 : 180;
    arc(bx, 0, s.threeRadius, ac - beta, ac + beta);
  }
  ORIENTED_LINES_CACHE.set(key, pts);
  return pts;
}

export function filterKeypointsTemporalJS(kp57Local, prevState, smoothState, effW, effH, league = 'nba', panDx = 0, panDy = 0) {
  const nextCarry = new Int32Array(57);
  const rawCopy = kp57Local.map((p) => [p[0], p[1], p[2]]);
  if (!smoothState || !smoothState.H || (smoothState.inliers || 0) < 11) {
    return {
      kp57: rawCopy,
      state: { prevKp: rawCopy, carryCount: nextCarry },
      gated: 0,
      rescued: 0,
    };
  }

  const world = buildCourtWorldXYZ(league);
  const cx = effW * 0.5, cy = effH * 0.5, invHalfW = 2.0 / Math.max(1, effW);
  const kappa = smoothState.kappa || 0.0;
  // Build predicted homography Hpred = T(panDx, panDy) * smoothState.H
  const Hbase = smoothState.H;
  const Hpred = [
    [Hbase[0][0] + panDx * Hbase[2][0], Hbase[0][1] + panDx * Hbase[2][1], Hbase[0][2] + panDx * Hbase[2][2]],
    [Hbase[1][0] + panDy * Hbase[2][0], Hbase[1][1] + panDy * Hbase[2][1], Hbase[1][2] + panDy * Hbase[2][2]],
    [Hbase[2][0], Hbase[2][1], Hbase[2][2]],
  ];

  const gatePx = Math.max(62.0, effW * 0.052);
  const predPts = new Array(57);
  let totalRel = 0, agreeRel = 0;
  const dPredU = [], dPredV = [];
  const dPrevU = [], dPrevV = [];
  const prevKp = prevState?.prevKp || null;

  for (let k = 0; k < 57; k++) {
    if (HOOP_SET.has(k)) continue;
    const [pu, pv] = projectDistortedH(Hpred, world[k][0], world[k][1], cx, cy, invHalfW, kappa);
    predPts[k] = [pu, pv];
    const [u, v, sc] = kp57Local[k];
    if (sc >= 0.35 && Number.isFinite(u) && Number.isFinite(v)) {
      const dist = Math.hypot(u - pu, v - pv);
      if (!UNRELIABLE_FLOOR.has(k)) {
        totalRel++;
        if (dist <= gatePx) {
          agreeRel++;
          dPredU.push(u - pu);
          dPredV.push(v - pv);
          if (prevKp && prevKp[k] && prevKp[k][2] >= 0.38) {
            dPrevU.push(u - prevKp[k][0]);
            dPrevV.push(v - prevKp[k][1]);
          }
        }
      }
    }
  }

  // Camera-cut / whip-pan safety: require >= 55% global floor consensus with Hpred before filtering!
  if (totalRel < 4 || agreeRel < Math.max(4, Math.ceil(totalRel * 0.55))) {
    return {
      kp57: rawCopy,
      state: { prevKp: rawCopy, carryCount: nextCarry },
      gated: 0,
      rescued: 0,
    };
  }

  const median = (arr) => {
    if (!arr.length) return 0;
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };
  const medPredDu = median(dPredU), medPredDv = median(dPredV);
  const hasPrevPan = dPrevU.length >= 4;
  const medPanDu = hasPrevPan ? median(dPrevU) : 0;
  const medPanDv = hasPrevPan ? median(dPrevV) : 0;

  // Tight pan-corrected gate: reject impossible single-frame keypoint teleports relative to pan-aligned Hpred!
  const outKp = kp57Local.map((p) => [p[0], p[1], p[2]]);
  const nextPrevKp = kp57Local.map((p) => [p[0], p[1], p[2]]);
  let gated = 0, rescued = 0;

  for (let k = 0; k < 57; k++) {
    if (HOOP_SET.has(k) || !predPts[k]) continue;
    const [pu, pv] = predPts[k];
    const adjPu = pu + medPredDu, adjPv = pv + medPredDv;
    const [u, v, sc] = outKp[k];

    if (sc >= 0.35 && Number.isFinite(u) && Number.isFinite(v)) {
      const distAdj = Math.hypot(u - adjPu, v - adjPv);
      if (agreeRel >= 6 && distAdj > gatePx) {
        // Sudden single-frame teleport (e.g. logo false fire) -> suppress before RANSAC!
        outKp[k][2] = 0.0;
        nextPrevKp[k][2] = 0.0;
        gated++;
        continue;
      }
      // Velocity-adaptive One-Euro keypoint smoothing (pan-compensated so fast pans have ZERO lag!)
      if (hasPrevPan && prevKp && prevKp[k] && prevKp[k][2] >= 0.38 && !UNRELIABLE_FLOOR.has(k)) {
        const expU = prevKp[k][0] + medPanDu;
        const expV = prevKp[k][1] + medPanDv;
        const res = Math.hypot(u - expU, v - expV);
        if (res < 9.0) {
          const t = Math.min(1.0, Math.max(0.0, (res - 0.8) / 5.5));
          const alpha = 0.58 + 0.42 * t;
          outKp[k][0] = u * alpha + expU * (1.0 - alpha);
          outKp[k][1] = v * alpha + expV * (1.0 - alpha);
          nextPrevKp[k][0] = outKp[k][0];
          nextPrevKp[k][1] = outKp[k][1];
        }
      }
    } else if (
      !UNRELIABLE_FLOOR.has(k)
      && prevKp && prevKp[k] && prevKp[k][2] >= 0.52
      && (prevState.carryCount ? prevState.carryCount[k] : 0) < 2
    ) {
      // Brief 2-frame occluded structural anchor carry (e.g. ref stepping over midcourt k=5 on f=225)
      const isMidcourt = (k === 4 || k === 5 || k === 6);
      if ((isMidcourt || agreeRel < 15) && adjPu >= 32 && adjPu <= effW - 32 && adjPv >= 24 && adjPv <= effH * 0.80) {
        const carryU = hasPrevPan ? (prevKp[k][0] + medPanDu) * 0.5 + adjPu * 0.5 : adjPu;
        const carryV = hasPrevPan ? (prevKp[k][1] + medPanDv) * 0.5 + adjPv * 0.5 : adjPv;
        outKp[k] = [carryU, carryV, 0.38];
        nextPrevKp[k] = [carryU, carryV, prevKp[k][2] * 0.96];
        nextCarry[k] = (prevState.carryCount ? prevState.carryCount[k] : 0) + 1;
        rescued++;
      }
    }
  }

  return {
    kp57: outKp,
    state: { prevKp: nextPrevKp, carryCount: nextCarry },
    gated,
    rescued,
  };
}

export function solveCamera3DJS(kp57, imgW, imgH, league = 'nba', minConf = 0.35, tripodPrior = null, prevH = null, prevKappa = 0.0) {
  const world = buildCourtWorldXYZ(league);
  const allFloorW = [], allFloorI = [], allFloorC = [], allFloorIds = [];
  const relFloorW = [], relFloorI = [], relFloorC = [];
  const hoopW = [], hoopI = [];

  for (let k = 0; k < 57; k++) {
    const [u, v, s] = kp57[k];
    if (s < minConf || !Number.isFinite(u) || !Number.isFinite(v)) continue;
    if (HOOP_SET.has(k)) {
      hoopW.push(world[k]); hoopI.push([u, v]);
    } else {
      allFloorW.push([world[k][0], world[k][1]]); allFloorI.push([u, v]); allFloorC.push(s); allFloorIds.push(k);
      if (!UNRELIABLE_FLOOR.has(k)) {
        relFloorW.push([world[k][0], world[k][1]]); relFloorI.push([u, v]); relFloorC.push(s);
      }
    }
  }
  // Exclude center-circle logo rim (7..10) & sideline hashes (27,28,50,51) from RANSAC whenever >= 5 reliable
  // structural floor landmarks exist (prevents giant NBA team logos from hijacking midcourt homographies!)
  const useRel = relFloorW.length >= 5;
  let floorW = useRel ? relFloorW : allFloorW;
  let floorI = useRel ? relFloorI : allFloorI;
  let floorC = useRel ? relFloorC : allFloorC;

  // Physical horizontal-order (monotonicity) & orphan opposite-half filter:
  // On giant NBA center-court logos (e.g. Mavs horse), opposite-half 3pt/FT keypoints (x > +2m) can false-fire
  // on the logo edge to the LEFT of midcourt — OR appear as 1-3 isolated orphans even after midcourt leaves the frame!
  const midUList = [];
  for (const mk of [4, 5, 6]) {
    if (kp57[mk][2] >= 0.45 && Number.isFinite(kp57[mk][0])) midUList.push(kp57[mk][0]);
  }
  let leftHi = 0, rightHi = 0, leftAll = 0, rightAll = 0;
  for (let i = 0; i < floorW.length; i++) {
    if (floorW[i][0] < -2.0) { leftAll++; if (floorC[i] >= 0.60) leftHi++; }
    else if (floorW[i][0] > 2.0) { rightAll++; if (floorC[i] >= 0.60) rightHi++; }
  }
  if (midUList.length === 0) {
    // Without midcourt visible, a continuous camera view CANNOT jump across midcourt to 1-3 opposite-half points!
    if (leftHi >= 5 && rightAll > 0 && rightAll <= 3) {
      const fW2 = [], fI2 = [], fC2 = [];
      for (let i = 0; i < floorW.length; i++) {
        if (floorW[i][0] > 2.0) continue;
        fW2.push(floorW[i]); fI2.push(floorI[i]); fC2.push(floorC[i]);
      }
      if (fW2.length >= 5) { floorW = fW2; floorI = fI2; floorC = fC2; }
    } else if (rightHi >= 5 && leftAll > 0 && leftAll <= 3) {
      const fW2 = [], fI2 = [], fC2 = [];
      for (let i = 0; i < floorW.length; i++) {
        if (floorW[i][0] < -2.0) continue;
        fW2.push(floorW[i]); fI2.push(floorI[i]); fC2.push(floorC[i]);
      }
      if (fW2.length >= 5) { floorW = fW2; floorI = fI2; floorC = fC2; }
    }
  } else if (floorW.length >= 6) {
    const midU = midUList.reduce((a, b) => a + b, 0) / midUList.length;
    const leftUs = [], rightUs = [];
    for (let i = 0; i < floorW.length; i++) {
      if (floorW[i][0] < -3.0) leftUs.push(floorI[i][0]);
      else if (floorW[i][0] > 3.0) rightUs.push(floorI[i][0]);
    }
    let xDir = 0; // +1 means increasing world X moves right (+u); -1 means opposite-side camera
    if (leftUs.length >= 4 && leftUs.length >= rightUs.length) {
      const medL = [...leftUs].sort((a, b) => a - b)[Math.floor(leftUs.length / 2)];
      if (Math.abs(midU - medL) > imgW * 0.08) xDir = midU > medL ? 1 : -1;
    } else if (rightUs.length >= 4) {
      const medR = [...rightUs].sort((a, b) => a - b)[Math.floor(rightUs.length / 2)];
      if (Math.abs(medR - midU) > imgW * 0.08) xDir = medR > midU ? 1 : -1;
    }
    if (xDir !== 0) {
      const fW2 = [], fI2 = [], fC2 = [];
      for (let i = 0; i < floorW.length; i++) {
        const wx = floorW[i][0], u = floorI[i][0];
        if (wx > 2.0 && (u - midU) * xDir < -imgW * 0.03) continue;
        if (wx < -2.0 && (midU - u) * xDir < -imgW * 0.03) continue;
        fW2.push(floorW[i]); fI2.push(floorI[i]); fC2.push(floorC[i]);
      }
      if (fW2.length >= 5) { floorW = fW2; floorI = fI2; floorC = fC2; }
    }
  }

  const thresh = Math.max(8.0, imgW * 0.009);
  const hRes = solveHomographyRANSAC(floorW, floorI, floorC, thresh, imgW, imgH, prevH, prevKappa);
  if (!hRes || hRes.inliers.length < 5 || hRes.medErr > Math.max(12.0, imgW * 0.012)) {
    return { ok: false, n_inliers: hRes ? hRes.inliers.length : 0, n_hoop_inliers: 0, medErr: Infinity };
  }
  if (!isValidHomographyJS(hRes.H, league, imgW, imgH)) {
    return { ok: false, n_inliers: 0, n_hoop_inliers: 0, medErr: Infinity };
  }

  const cx = imgW / 2, cy = imgH / 2, invHalfW = 2.0 / Math.max(1, imgW);
  const kappa = hRes.kappa || 0.0;
  const fMin = 0.35 * imgW, fMax = 4.5 * imgW;
  const fCandidates = [0.75 * imgW, 1.15 * imgW, 1.65 * imgW, 2.3 * imgW, 3.1 * imgW];
  const fEst = estimateFocalFromH(hRes.H, cx, cy);
  if (fEst && fEst >= fMin && fEst <= fMax) fCandidates.unshift(fEst);

  // Helper to measure physical 3D pinhole reprojection error on ALL floor inliers (+ hoops if visible), with radial distortion kappa!
  const evalPoseErr = (pose, f) => {
    const H3d = matMul3(pose.K, [
      [pose.R[0][0], pose.R[0][1], pose.t[0]],
      [pose.R[1][0], pose.R[1][1], pose.t[1]],
      [pose.R[2][0], pose.R[2][1], pose.t[2]],
    ]);
    const s3 = Math.abs(H3d[2][2]) > 1e-8 ? H3d[2][2] : 1;
    const H3dn = H3d.map((r) => r.map((v) => v / s3));
    let flSum = 0;
    for (let j = 0; j < hRes.inliers.length; j++) {
      const i = hRes.inliers[j];
      const [pu, pv] = projectDistortedH(H3dn, floorW[i][0], floorW[i][1], cx, cy, invHalfW, kappa);
      flSum += Math.min(30, Math.hypot(pu - floorI[i][0], pv - floorI[i][1]));
    }
    const flMean = flSum / Math.max(1, hRes.inliers.length);
    let hErr = 0, hCnt = 0, hInl = 0;
    for (let i = 0; i < hoopW.length; i++) {
      const X = hoopW[i];
      const xc = pose.R[0][0] * X[0] + pose.R[0][1] * X[1] + pose.R[0][2] * X[2] + pose.t[0];
      const yc = pose.R[1][0] * X[0] + pose.R[1][1] * X[1] + pose.R[1][2] * X[2] + pose.t[1];
      const zc = pose.R[2][0] * X[0] + pose.R[2][1] * X[1] + pose.R[2][2] * X[2] + pose.t[2];
      if (zc > 0.3) {
        const du0 = f * (xc / zc), dv0 = f * (yc / zc);
        const sc = 1.0 + kappa * (du0 * du0 + dv0 * dv0) * invHalfW * invHalfW;
        const e = Math.hypot(cx + du0 * sc - hoopI[i][0], cy + dv0 * sc - hoopI[i][1]);
        hErr += Math.min(e, 35); hCnt++;
        if (e < 18) hInl++;
      }
    }
    let total = hCnt > 0 ? (flMean * 0.6 + (hErr / hCnt) * 0.4) : flMean;
    // Soft fixed-tripod camera position prior (stabilizes focal & depth on sparse 0-hoop midcourt frames; ignored on cuts > 4m!)
    if (tripodPrior && tripodPrior.pos && pose.camPos) {
      const dTrip = Math.hypot(
        pose.camPos[0] - tripodPrior.pos[0],
        pose.camPos[1] - tripodPrior.pos[1],
        pose.camPos[2] - tripodPrior.pos[2]
      );
      const isSparse = (hCnt === 0 || hRes.inliers.length < 12);
      const sameSide = (pose.camPos[1] * tripodPrior.pos[1] > 0) && Math.abs(pose.camPos[2] - tripodPrior.pos[2]) < 3.5;
      const maxD = (isSparse && sameSide) ? 9.0 : 4.5;
      if (dTrip < maxD) {
        const wTrip = isSparse ? 0.55 : 0.20;
        total += wTrip * dTrip;
      }
    }
    return { total, flMean, hInl, H3dn };
  };

  let best = null;
  let bestScore = Infinity;
  let bestHoopInl = 0;
  let bestH3d = null;
  for (const f0 of fCandidates) {
    const pose = decomposePoseFromH(hRes.H, f0, cx, cy);
    if (!pose || pose.camPos[2] < 0.8 || pose.camPos[2] > 45.0) continue;
    const ev = evalPoseErr(pose, f0);
    if (ev.total < bestScore) { bestScore = ev.total; best = pose; bestHoopInl = ev.hInl; bestH3d = ev.H3dn; }
  }
  if (!best) {
    if (hRes.inliers.length < 6 || hRes.medErr > 8.0) {
      return { ok: false, n_inliers: hRes.inliers.length, n_hoop_inliers: 0, medErr: hRes.medErr, kappa: 0 };
    }
    return {
      ok: true, H: hRes.H, kappa, K: null, R: null, t: null, camPos: null,
      n_inliers: hRes.inliers.length, n_hoop_inliers: 0, medErr: hRes.medErr,
    };
  }

  // 1D focal refinement minimizing physical 3D pinhole reprojection error (works on BOTH hoop AND 0-hoop midcourt frames!)
  let fBest = best.K[0][0];
  let step = fBest * 0.16;
  for (let it = 0; it < 7; it++) {
    for (const df of [-step, step]) {
      const ft = Math.max(fMin, Math.min(fMax, fBest + df));
      const pose = decomposePoseFromH(hRes.H, ft, cx, cy);
      if (!pose || pose.camPos[2] < 0.8 || pose.camPos[2] > 45.0) continue;
      const ev = evalPoseErr(pose, ft);
      if (ev.total < bestScore) {
        bestScore = ev.total; best = pose; bestHoopInl = ev.hInl; bestH3d = ev.H3dn; fBest = ft;
      }
    }
    step *= 0.55;
  }

  // Prefer zero-skew 3D pinhole homography H = K [r1 r2 t] ONLY if BOTH median AND worst-case inlier errors agree
  // (prevents a paint-clustered median from hiding a 50px skew on far midcourt keypoints k5/k6!)
  let Hfinal = hRes.H;
  if (bestH3d) {
    const errsH = hRes.inliers.map((i) => {
      const [pu, pv] = projectDistortedH(hRes.H, floorW[i][0], floorW[i][1], cx, cy, invHalfW, kappa);
      return Math.hypot(pu - floorI[i][0], pv - floorI[i][1]);
    });
    const errs3d = hRes.inliers.map((i) => {
      const [pu, pv] = projectDistortedH(bestH3d, floorW[i][0], floorW[i][1], cx, cy, invHalfW, kappa);
      return Math.hypot(pu - floorI[i][0], pv - floorI[i][1]);
    });
    const maxH = Math.max(...errsH);
    const max3d = Math.max(...errs3d);
    errs3d.sort((a, b) => a - b);
    if (errs3d[Math.floor(errs3d.length / 2)] <= hRes.medErr + 1.5 && max3d <= Math.max(10.0, maxH + 3.0)) {
      Hfinal = bestH3d;
    }
  }

  return {
    ok: true,
    H: Hfinal,
    kappa,
    K: best.K,
    R: best.R,
    t: best.t,
    camPos: best.camPos,
    n_inliers: hRes.inliers.length + bestHoopInl,
    n_hoop_inliers: bestHoopInl,
    medErr: hRes.medErr,
  };
}

// ---------- Live Browser ONNX WebGPU Backend ----------

const BALL3D_SEQ_LEN = 32;
const BALL3D_FEAT_DIM = 44;
const BALL3D_Z_SCALE = 6.0;
const BALL3D_STATES = ['held', 'pass', 'shot', 'loose'];

export function buildBall3DFrameFeaturesJS(
  camPos, rayDir, visFlag, ballConf, isConsensus, dtSec, players, spec, lastXY = null
) {
  // Exact 1-to-1 JS mirror of tools/omni/ball3d/features.py:build_frame_features
  const feat = new Float32Array(BALL3D_FEAT_DIM);
  const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
  const halfL = (spec?.length || 28.6512) * 0.5;
  const halfW = (spec?.width || 15.24) * 0.5;
  const rimX = halfL - (spec?.basketDist || 1.5748);
  const rimZ = spec?.rimHeight || 3.048;

  const cx = camPos[0], cy = camPos[1], cz = camPos[2];
  let hasRay = visFlag > 0.5 && rayDir != null;
  let dx = 0, dy = 0, dz = 0;
  if (hasRay) {
    dx = rayDir[0]; dy = rayDir[1]; dz = rayDir[2];
    const nrm = Math.hypot(dx, dy, dz);
    if (nrm > 1e-6) { dx /= nrm; dy /= nrm; dz /= nrm; }
    else { hasRay = false; dx = dy = dz = 0; }
  }

  // 1. Camera & ray geometry (14 dims)
  feat[0] = hasRay ? 1.0 : 0.0;
  feat[1] = hasRay ? clamp(ballConf || 0, 0.0, 1.0) : 0.0;
  feat[2] = (hasRay && isConsensus > 0.5) ? 1.0 : 0.0;
  feat[3] = clamp((dtSec || 0.0333333) / 0.0333333, 0.1, 4.0);
  feat[4] = clamp(cx / 20.0, -2.5, 2.5);
  feat[5] = clamp(cy / 25.0, -2.5, 2.5);
  feat[6] = clamp(cz / 15.0, 0.0, 3.0);
  feat[7] = dx;
  feat[8] = dy;
  feat[9] = dz;

  if (hasRay && dz < -1e-4) {
    const lam0 = (0.0 - cz) / dz;
    if (lam0 > 0.5 && lam0 < 120.0) {
      feat[10] = clamp((cx + lam0 * dx) / halfL, -2.0, 2.0);
      feat[11] = clamp((cy + lam0 * dy) / halfW, -2.0, 2.0);
    }
    const lam2 = (2.0 - cz) / dz;
    if (lam2 > 0.5 && lam2 < 120.0) {
      feat[12] = clamp((cx + lam2 * dx) / halfL, -2.0, 2.0);
      feat[13] = clamp((cy + lam2 * dy) / halfW, -2.0, 2.0);
    }
  }

  // 2. Both 3D rim anchors (6 dims)
  const rims = [[-rimX, 0.0, rimZ], [rimX, 0.0, rimZ]];
  const dxy2 = dx * dx + dy * dy;
  for (let ri = 0; ri < 2; ri++) {
    const base = 14 + ri * 3;
    if (!hasRay) continue;
    const [rx, ry, rz] = rims[ri];
    const lamR = (rx - cx) * dx + (ry - cy) * dy + (rz - cz) * dz;
    if (lamR > 0.5) {
      const d3r = Math.hypot(cx + lamR * dx - rx, cy + lamR * dy - ry, cz + lamR * dz - rz);
      feat[base] = Math.exp(-d3r / 2.0);
      feat[base + 1] = clamp(lamR / 40.0, 0.0, 2.5);
      if (dxy2 > 1e-6) {
        const lamH = ((rx - cx) * dx + (ry - cy) * dy) / dxy2;
        feat[base + 2] = clamp((cz + lamH * dz) / BALL3D_Z_SCALE, -0.5, 1.5);
      } else {
        feat[base + 2] = clamp((cz + lamR * dz) / BALL3D_Z_SCALE, -0.5, 1.5);
      }
    }
  }

  // 3. Top-4 nearest players to ball ray (24 dims = 4 * 6)
  const scored = [];
  for (let i = 0; i < players.length; i++) {
    const pl = players[i];
    if (pl.role === 'referee') continue;
    const px = pl.x, py = pl.y, ph = pl.height_m || 1.98, hconf = pl.holderConf || 0.0;
    if (hasRay && dxy2 > 1e-6) {
      let lamP = ((px - cx) * dx + (py - cy) * dy) / dxy2;
      if (lamP < 0.5) lamP = 0.5;
      const zAtP = cz + lamP * dz;
      const dPerp = Math.hypot(cx + lamP * dx - px, cy + lamP * dy - py);
      const zHi = ph + 0.45;
      const dZ = zAtP < 0.0 ? -zAtP : (zAtP > zHi ? zAtP - zHi : 0.0);
      const d3 = Math.hypot(dPerp, dZ);
      scored.push([
        d3 - 0.55 * hconf,
        clamp(px / halfL, -1.5, 1.5),
        clamp(py / halfW, -1.5, 1.5),
        Math.exp(-d3 / 1.5),
        clamp(zAtP / BALL3D_Z_SCALE, -0.3, 1.6),
        clamp(hconf, 0.0, 1.0),
        clamp(lamP / 40.0, 0.0, 2.5),
      ]);
    } else {
      let sortKey = -hconf, prox = 0.0;
      if (lastXY) {
        const d2 = Math.hypot(px - lastXY[0], py - lastXY[1]);
        sortKey = d2 - 2.2 * hconf;
        prox = Math.exp(-d2 / 2.0) * 0.5;
      }
      scored.push([
        sortKey,
        clamp(px / halfL, -1.5, 1.5),
        clamp(py / halfW, -1.5, 1.5),
        prox,
        0.20,
        clamp(hconf, 0.0, 1.0),
        0.0,
      ]);
    }
  }
  scored.sort((a, b) => a[0] - b[0]);
  const topN = Math.min(4, scored.length);
  for (let pi = 0; pi < topN; pi++) {
    const base = 20 + pi * 6;
    const sp = scored[pi];
    feat[base] = sp[1];
    feat[base + 1] = sp[2];
    feat[base + 2] = sp[3];
    feat[base + 3] = sp[4];
    feat[base + 4] = sp[5];
    feat[base + 5] = sp[6];
  }
  return feat;
}

// Rectangular Hungarian assignment. An extra column per track lets it stay unmatched,
// and infinite costs keep physically implausible pairs out of the assignment.
function assignPlayers(trackCount, detectionCount, cost, unmatchedCost) {
  if (!trackCount || !detectionCount) return [];
  const costs = Array.from({ length: trackCount }, (_, track) =>
    Array.from({ length: detectionCount }, (_, detection) => cost(track, detection)));
  const columnCount = detectionCount + trackCount;
  const rowPotential = new Float64Array(trackCount + 1);
  const columnPotential = new Float64Array(columnCount + 1);
  const rowForColumn = new Int32Array(columnCount + 1);
  const previousColumn = new Int32Array(columnCount + 1);

  for (let row = 1; row <= trackCount; row++) {
    rowForColumn[0] = row;
    const distance = new Float64Array(columnCount + 1).fill(Infinity);
    const visited = new Uint8Array(columnCount + 1);
    let column = 0;
    do {
      visited[column] = 1;
      const assignedRow = rowForColumn[column];
      let delta = Infinity;
      let nextColumn = 0;
      for (let candidate = 1; candidate <= columnCount; candidate++) {
        if (visited[candidate]) continue;
        const pairCost = candidate <= detectionCount ? costs[assignedRow - 1][candidate - 1] : unmatchedCost;
        const reducedCost = pairCost - rowPotential[assignedRow] - columnPotential[candidate];
        if (reducedCost < distance[candidate]) {
          distance[candidate] = reducedCost;
          previousColumn[candidate] = column;
        }
        if (distance[candidate] < delta) {
          delta = distance[candidate];
          nextColumn = candidate;
        }
      }
      for (let candidate = 0; candidate <= columnCount; candidate++) {
        if (visited[candidate]) {
          rowPotential[rowForColumn[candidate]] += delta;
          columnPotential[candidate] -= delta;
        } else {
          distance[candidate] -= delta;
        }
      }
      column = nextColumn;
    } while (rowForColumn[column] !== 0);

    while (column !== 0) {
      const previous = previousColumn[column];
      rowForColumn[column] = rowForColumn[previous];
      column = previous;
    }
  }

  const pairs = [];
  for (let column = 1; column <= detectionCount; column++) {
    if (rowForColumn[column]) pairs.push([rowForColumn[column] - 1, column - 1]);
  }
  return pairs;
}

export class WebGPUBackend {
  constructor() {
    this.ort = null;
    this.courtSession = null;
    this.yoloSession = null;
    this.provider = 'uninitialized';
    this.gpuName = '';
    this.hasShaderF16 = false;
    this.courtGraphCaptured = false;
    this.yoloGraphCaptured = false;
    this.courtCaptureErr = '';
    this.yoloCaptureErr = '';
    this.courtGpuIO = null;
    this.yoloGpuIO = null;
    this.gpuPreproc = null;
    this.gpuPreprocActive = false;
    this.gpuPreprocErr = '';
    this.gpuPreprocFailStreak = 0;
    this.gpuLineSnap = null;
    this.gpuLineSnapActive = false;
    this.lineSnapCount = 0;
    this.gpuPanTrack = null;
    this.gpuPanTrackActive = false;
    this.panTrackCount = 0;
    this.kpTemporalState = null;
    this.panAccumDx = 0;
    this.panAccumDy = 0;
    this.lastBallStepCal = null;
    this.omniPlayerTracks = [];
    this._nextOmniTrackId = 1;
    this.lastPlayerStepMs = null;
    this.omniBallArc = [];
    this.ball3dSession = null;
    this.ball3dSeq = new Float32Array(BALL3D_SEQ_LEN * BALL3D_FEAT_DIM);
    this.ball3dCount = 0;
    this.ball3dLastMs = 0;
    this.ball3dState = null;
    this.lastBallChosenInfo = null;

    // Rolling fixed-tripod broadcast camera anchor (auto-resets on camera cuts > 4m!)
    this.tripodAnchor = null; // { pos: [x,y,z], count, jumpStreak }

    // Dynamically sized from loaded ONNX input dimensions (CPU fallback canvases only)
    this.courtW = 384; this.courtH = 224;
    this.courtCanvas = document.createElement('canvas');
    this.courtCtx = this.courtCanvas.getContext('2d', { willReadFrequently: true });
    this.courtBuf = null;

    this.yoloW = 480; this.yoloH = 288;
    this.yoloCanvas = document.createElement('canvas');
    this.yoloCtx = this.yoloCanvas.getContext('2d', { willReadFrequently: true });
    this.yoloBuf = null;

    // Keep enough detail to separate the uniform from arms and floor pixels in small player boxes.
    this.colorCanvas = document.createElement('canvas');
    this.colorCanvas.width = 320; this.colorCanvas.height = 180;
    this.colorCtx = this.colorCanvas.getContext('2d', { willReadFrequently: true });
    this.colorFrameTick = 0;
    // Tunable Omni player/referee NMS & filtering parameters (visually verified across 3 NBA games!)
    this.detConfPlayer = 0.48;
    this.detConfRef = 0.55;
    this.detNmsIou = 0.54;
    this.detContainment = 0.80;
    this.detMinFootDistM = 0.28;
    this.teamLab = null;       // [[L,a,b], [L,a,b]] EMA-locked CIE Lab uniform centroids
    this.teamRgb = null;       // [[r,g,b], [r,g,b]] EMA-locked foreground RGB medians
    this.teamSpread = [18, 18]; // per-team CIE Lab delta-E spread for color outlier rejection
    this.teamFrames = 0;
    this.teamColors = ['#f8fafc', '#9333ea'];
    // GPU-accelerated 2D canvas (NO willReadFrequently, NEVER calls getImageData) for zero-stall player sprite crops
    this.spriteSrcCanvas = document.createElement('canvas');
    this.spriteSrcCanvas.width = 640; this.spriteSrcCanvas.height = 360;
    this.spriteSrcCtx = this.spriteSrcCanvas.getContext('2d');

    // Frame-synchronized GPU 2D canvas for 3D live floor projection (0.00ms temporal skew between floor pixels & uH!)
    this.floorCanvas = document.createElement('canvas');
    this.floorCanvas.width = 960; this.floorCanvas.height = 540;
    this.floorCtx = this.floorCanvas.getContext('2d');

    // Optional normalized ROI crop { x, y, w, h } in [0,1] for non-fullscreen YouTube/browser tab sharing!
    this.cropRoi = null;

    // Fast GPU-composited player sprite atlas + tiny offscreen mask canvas (zero 128px JS pixel loops!)
    this.spriteCanvas = document.createElement('canvas');
    this.spriteCanvas.width = 1024; this.spriteCanvas.height = 128;
    this.spriteCtx = this.spriteCanvas.getContext('2d');
    this.tmpCropCanvas = document.createElement('canvas');
    this.tmpCropCanvas.width = 128; this.tmpCropCanvas.height = 128;
    this.tmpCropCtx = this.tmpCropCanvas.getContext('2d');
    this.maskCanvas = document.createElement('canvas');
    this.maskCtx = this.maskCanvas.getContext('2d');

    // Precomputed 256-entry LUTs for zero-math pixel normalization
    this.lutR = new Float32Array(256);
    this.lutG = new Float32Array(256);
    this.lutB = new Float32Array(256);
    this.lut255 = new Float32Array(256);
    for (let i = 0; i < 256; i++) {
      const f = i / 255;
      this.lutR[i] = (f - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
      this.lutG[i] = (f - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
      this.lutB[i] = (f - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
      this.lut255[i] = f;
    }

    // Temporal EMA filter + damped velocity extrapolation for silky-smooth decoupled 30+ FPS pans
    this.gpuPreprocFailStreak = 0;
    if (this.gpuPreproc) this.gpuPreprocActive = true;
    this.smoothState = null; // { H, dH, K, R, t, camPos }
    this.lostCount = 0;
    this.frameCounter = 0;
    this.stepsSinceCourt = 0;
    this.lastCourtRes = null;
    this.lastPlayerRes = { players: [], ball: null, preMs: 0, onnxMs: 0, postMs: 0, spriteSize: [1024, 128] };
    // Unified Sim2Rim-Omni streaming state
    this.isOmniMode = false;
    this.omniGpuIO = null;
    this.omniBallStepSession = null;
    this.omniBallStepCaptured = false;
    this.extBallSession = null;
    this.extBallRoiSession = null;
    this.extBallRoiW = 224;
    this.extBallRoiH = 144;
    this.extBallRoiMissStreak = 0;
    this.extBallFullMissStreak = 0;
    this.extBallGpuIO = null;
    this.extBallCaptured = false;
    this.extBallForceCpuPre = false;
    this.omniCourtDetOnly = false;
    this.extBallErr = '';
    this.extBallSelfCheck = null;
    this.extBallW = 512;
    this.extBallH = 288;
    this.extBallLabel = '';
    this.extBallCanvas = document.createElement('canvas');
    this.extBallCtx = this.extBallCanvas.getContext('2d', { willReadFrequently: true });
    this.extBallFrameCpu = null;
    this.extBallRingCpu = null;
    this.extBallRingPrimed = false;
    this.lastExtBallVidTime = -1;
    this.lastExtBallVidFrameId = -1;
    this.lastProcessedVidTime = -1;
    this.lastProcessedVidFrameId = -1;
    this.lastOmniResult = null;
    this.lastVideoTimeSec = -1;
    this.lastExtBallOut = null;
    this.extBallRoiMissStreak = 0;
    this.extBallFullMissStreak = 0;
    this.lastExtBallDiag = null;
    this.omniFeat1Cpu = null;
    this.omniFeat2Cpu = null;
    this.omniP2BallCpu = null;
    this.omniRingPrimed = false;
    this.omniBallSmooth = null;
    this.omniBallTrack = null;
    this.omniLastRimBoxes = [];
    this.omniLastPlayers = [];
    this.omniLastKp57 = null;
    this.omniLastMaxPersonConf = 0;
  }

  _resizeCourtBuf(w, h) {
    this.courtW = w; this.courtH = h;
    this.courtCanvas.width = w; this.courtCanvas.height = h;
    this.courtBuf = new Float32Array(3 * w * h);
  }

  _resizeYoloBuf(w, h) {
    this.yoloW = w; this.yoloH = h;
    this.yoloCanvas.width = w; this.yoloCanvas.height = h;
    this.yoloBuf = new Float32Array(3 * w * h);
  }

  _createGpuRunner(session, inName, inDims, outSpecs) {
    // Allocate static WebGPU GPUBuffers for input + all outputs + staging readback buffers
    // so onnxruntime-web's enableGraphCapture: true can replay the entire network in 1 GPU dispatch!
    const device = this.ort.env.webgpu.device;
    if (!device) throw new Error('ort.env.webgpu.device is unavailable');
    const align16 = (n) => Math.ceil(n / 16) * 16;

    const inElems = inDims.reduce((a, b) => a * b, 1);
    const inBytes = align16(inElems * 4);
    const inBuf = device.createBuffer({
      size: inBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const inTensor = this.ort.Tensor.fromGpuBuffer(inBuf, { dataType: 'float32', dims: inDims });

    const outputs = [];
    const fetchMap = {};
    for (const { name, dims } of outSpecs) {
      const elems = dims.reduce((a, b) => a * b, 1);
      const bytes = align16(elems * 4);
      const gpuBuf = device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const readBuf = device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const tensor = this.ort.Tensor.fromGpuBuffer(gpuBuf, { dataType: 'float32', dims });
      fetchMap[name] = tensor;
      outputs.push({ name, dims, elems, bytes, gpuBuf, readBuf, tensor, cpuCopy: new Float32Array(elems) });
    }

    return {
      device, inName, inBuf, inTensor, fetchMap, outputs,
      async runFromGpu() {
        await session.run({ [inName]: inTensor }, fetchMap);
        const enc = device.createCommandEncoder();
        for (const o of outputs) enc.copyBufferToBuffer(o.gpuBuf, 0, o.readBuf, 0, o.bytes);
        device.queue.submit([enc.finish()]);
        await Promise.all(outputs.map((o) => o.readBuf.mapAsync(GPUMapMode.READ)));
        const outMap = {};
        for (const o of outputs) {
          const mapped = new Float32Array(o.readBuf.getMappedRange(), 0, o.elems);
          o.cpuCopy.set(mapped);
          o.readBuf.unmap();
          outMap[o.name] = { data: o.cpuCopy, dims: o.dims };
        }
        return outMap;
      },
      async run(cpuInputF32) {
        device.queue.writeBuffer(inBuf, 0, cpuInputF32.buffer, cpuInputF32.byteOffset, cpuInputF32.byteLength);
        return this.runFromGpu();
      },
      dispose() {
        disposed = true;
        try { inBuf.destroy(); } catch (_) {}
        for (const o of outputs) {
          try { o.gpuBuf.destroy(); } catch (_) {}
          try { o.readBuf.destroy(); } catch (_) {}
        }
      },
    };
  }

  _createOmniGpuRunner(session, inW, inH, ballStepSession = null) {
    // Static-shape WebGPU GraphCapture runner for Sim2Rim-Omni streaming ONNX:
    //   Inputs:  pixel_values [1,3,H,W], prev_feat_1 [1,32,H/4,W/4], prev_feat_2 [1,32,H/4,W/4]
    //   Outputs: court_coords, court_scores, det_boxes, det_scores, ball_xy, ball_vis_probs (2.7 KB readback!)
    //            + curr_feat [1,32,H/4,W/4] shifted into prev_feat_1/2 PURELY ON GPU (0 CPU readback!)
    //            + optional p2_ball [1,128,56,96] shared PURELY ON GPU with 1MB ballStepSession!
    const device = this.ort.env.webgpu.device;
    if (!device) throw new Error('ort.env.webgpu.device is unavailable');
    const align16 = (n) => Math.ceil(n / 16) * 16;

    const fh = Math.floor(inH / 4), fw = Math.floor(inW / 4);
    const mh = Math.floor(fh / 2), mw = Math.floor(fw / 2);
    const inElems = 3 * inH * inW;
    const inBytes = align16(inElems * 4);
    const featElems = 32 * fh * fw;
    const featBytes = align16(featElems * 4);
    const hasTemporalFeats = session.inputNames.includes('prev_feat_1') && session.outputNames.includes('curr_feat');
    const hasBallHead = session.outputNames.includes('ball_xy') && session.outputNames.includes('ball_vis_probs');
    const hasMem = hasTemporalFeats && session.inputNames.includes('prev_mem') && session.outputNames.includes('curr_mem');
    const hasPrevPixels = session.inputNames.includes('prev_pixel_1') && session.inputNames.includes('prev_pixel_2');
    const hasHolderScores = session.outputNames.includes('det_holder_scores');
    const hasTopK = hasBallHead && session.outputNames.includes('ball_topk');
    const hasHmGrid = hasBallHead && session.outputNames.includes('ball_hm_grid');
    const hasHolderMap = session.outputNames.includes('holder_map');
    const hasP2Ball = session.outputNames.includes('p2_ball');
    const p2Dims = hasMem ? [1, 128, 72, 128] : [1, 128, 56, 96];
    const p2Elems = p2Dims.reduce((a, b) => a * b, 1);
    const p2Bytes = align16(p2Elems * 4);
    const memElems = 32 * mh * mw;
    const memBytes = align16(memElems * 4);
    const hmapElems = mh * mw;
    const hmapBytes = align16(hmapElems * 4);

    const inBuf = device.createBuffer({
      size: inBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const prevIn1Buf = hasPrevPixels ? device.createBuffer({
      size: inBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    }) : null;
    const prevIn2Buf = hasPrevPixels ? device.createBuffer({
      size: inBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }) : null;
    const prev1Buf = hasTemporalFeats ? device.createBuffer({
      size: featBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    }) : null;
    const prev2Buf = hasTemporalFeats ? device.createBuffer({
      size: featBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }) : null;
    const currFeatBuf = hasTemporalFeats ? device.createBuffer({
      size: featBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    }) : null;
    const prevMemBuf = hasMem ? device.createBuffer({
      size: memBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }) : null;
    const currMemBuf = hasMem ? device.createBuffer({
      size: memBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    }) : null;
    const p2BallBuf = hasP2Ball ? device.createBuffer({
      size: p2Bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    }) : null;
    const holderMapBuf = hasHolderMap ? device.createBuffer({
      size: hmapBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    }) : null;

    const inTensor = this.ort.Tensor.fromGpuBuffer(inBuf, { dataType: 'float32', dims: [1, 3, inH, inW] });
    const prevIn1Tensor = prevIn1Buf ? this.ort.Tensor.fromGpuBuffer(prevIn1Buf, { dataType: 'float32', dims: [1, 3, inH, inW] }) : null;
    const prevIn2Tensor = prevIn2Buf ? this.ort.Tensor.fromGpuBuffer(prevIn2Buf, { dataType: 'float32', dims: [1, 3, inH, inW] }) : null;
    const prev1Tensor = prev1Buf ? this.ort.Tensor.fromGpuBuffer(prev1Buf, { dataType: 'float32', dims: [1, 32, fh, fw] }) : null;
    const prev2Tensor = prev2Buf ? this.ort.Tensor.fromGpuBuffer(prev2Buf, { dataType: 'float32', dims: [1, 32, fh, fw] }) : null;
    const currFeatTensor = currFeatBuf ? this.ort.Tensor.fromGpuBuffer(currFeatBuf, { dataType: 'float32', dims: [1, 32, fh, fw] }) : null;
    const prevMemTensor = prevMemBuf ? this.ort.Tensor.fromGpuBuffer(prevMemBuf, { dataType: 'float32', dims: [1, 32, mh, mw] }) : null;
    const currMemTensor = currMemBuf ? this.ort.Tensor.fromGpuBuffer(currMemBuf, { dataType: 'float32', dims: [1, 32, mh, mw] }) : null;
    const p2BallTensor = p2BallBuf ? this.ort.Tensor.fromGpuBuffer(p2BallBuf, { dataType: 'float32', dims: p2Dims }) : null;
    const holderMapTensor = holderMapBuf ? this.ort.Tensor.fromGpuBuffer(holderMapBuf, { dataType: 'float32', dims: [1, 1, mh, mw] }) : null;

    const smallSpecs = [
      { name: 'court_coords', dims: [1, 57, 2] },
      { name: 'court_scores', dims: [1, 57] },
      { name: 'det_boxes', dims: [1, 64, 4] },
      { name: 'det_scores', dims: [1, 64, 4] },
      ...(hasHolderScores ? [{ name: 'det_holder_scores', dims: [1, 64] }] : []),
      ...(hasBallHead ? [{ name: 'ball_xy', dims: [1, 2] }, { name: 'ball_vis_probs', dims: [1, 4] }] : []),
      ...(hasTopK ? [{ name: 'ball_topk', dims: [1, 5, 3] }] : []),
      ...(hasHmGrid ? [{ name: 'ball_hm_grid', dims: [1, 1, 48, 80] }] : []),
    ];
    const outputs = [];
    const fetchMap = {};
    if (currFeatTensor) fetchMap.curr_feat = currFeatTensor;
    if (currMemTensor) fetchMap.curr_mem = currMemTensor;
    if (p2BallTensor) fetchMap.p2_ball = p2BallTensor;
    if (holderMapTensor) fetchMap.holder_map = holderMapTensor;
    const outByName = {};
    for (const { name, dims } of smallSpecs) {
      const elems = dims.reduce((a, b) => a * b, 1);
      const bytes = align16(elems * 4);
      const gpuBuf = device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      const readBuf = device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const tensor = this.ort.Tensor.fromGpuBuffer(gpuBuf, { dataType: 'float32', dims });
      fetchMap[name] = tensor;
      const rec = { name, dims, elems, bytes, gpuBuf, readBuf, tensor, cpuCopy: new Float32Array(elems) };
      outputs.push(rec);
      outByName[name] = rec;
    }

    const zeroIn = hasPrevPixels ? new Float32Array(inElems) : null;
    const zeroFeat = hasTemporalFeats ? new Float32Array(featElems) : null;
    const zeroMem = hasMem ? new Float32Array(memElems) : null;
    let primed = false;
    let hasCachedP2 = false;
    let memStepCount = 0;
    let disposed = false;
    const resetRing = () => {
      if (disposed) return;
      if (prevIn1Buf && prevIn2Buf && zeroIn) {
        device.queue.writeBuffer(prevIn1Buf, 0, zeroIn);
        device.queue.writeBuffer(prevIn2Buf, 0, zeroIn);
      }
      if (prev1Buf && prev2Buf && zeroFeat) {
        device.queue.writeBuffer(prev1Buf, 0, zeroFeat);
        device.queue.writeBuffer(prev2Buf, 0, zeroFeat);
      }
      if (prevMemBuf && zeroMem) device.queue.writeBuffer(prevMemBuf, 0, zeroMem);
      primed = false;
      hasCachedP2 = false;
      memStepCount = 0;
    };
    resetRing();

    const feedMap = { pixel_values: inTensor };
    if (prev1Tensor && prev2Tensor) {
      feedMap.prev_feat_1 = prev1Tensor;
      feedMap.prev_feat_2 = prev2Tensor;
    }
    if (prevMemTensor) feedMap.prev_mem = prevMemTensor;
    if (prevIn1Tensor && prevIn2Tensor) {
      feedMap.prev_pixel_1 = prevIn1Tensor;
      feedMap.prev_pixel_2 = prevIn2Tensor;
    }
    const stepHasTopK = Boolean(hasTopK && ballStepSession && ballStepSession.outputNames.includes('ball_topk'));
    const stepHasHmGrid = Boolean(hasHmGrid && ballStepSession && ballStepSession.outputNames.includes('ball_hm_grid'));
    const stepOutputs = hasBallHead ? [
      outByName.ball_xy,
      outByName.ball_vis_probs,
      ...(stepHasTopK ? [outByName.ball_topk] : []),
      ...(stepHasHmGrid ? [outByName.ball_hm_grid] : []),
    ] : [];
    const stepNeedsMem = Boolean(ballStepSession && ballStepSession.inputNames.includes('prev_mem'));
    const stepNeedsHmap = Boolean(ballStepSession && ballStepSession.inputNames.includes('holder_map'));
    const stepNeedsPix = Boolean(ballStepSession && ballStepSession.inputNames.includes('prev_pixel_1'));
    const stepReady = Boolean(
      hasBallHead && hasTemporalFeats && ballStepSession && p2BallTensor
      && (!stepNeedsMem || prevMemTensor)
      && (!stepNeedsHmap || holderMapTensor)
      && (!stepNeedsPix || (prevIn1Tensor && prevIn2Tensor))
    );
    const stepFeedMap = stepReady
      ? {
          pixel_values: inTensor,
          prev_feat_1: prev1Tensor,
          prev_feat_2: prev2Tensor,
          p2_ball: p2BallTensor,
          ...(stepNeedsMem ? { prev_mem: prevMemTensor } : {}),
          ...(stepNeedsHmap ? { holder_map: holderMapTensor } : {}),
          ...(stepNeedsPix ? { prev_pixel_1: prevIn1Tensor, prev_pixel_2: prevIn2Tensor } : {}),
        }
      : null;
    const stepFetchMap = stepReady
      ? {
          ball_xy: outByName.ball_xy.tensor,
          ball_vis_probs: outByName.ball_vis_probs.tensor,
          curr_feat: currFeatTensor,
          ...(stepHasTopK ? { ball_topk: outByName.ball_topk.tensor } : {}),
          ...(stepHasHmGrid ? { ball_hm_grid: outByName.ball_hm_grid.tensor } : {}),
          ...(stepNeedsMem && currMemTensor ? { curr_mem: currMemTensor } : {}),
        }
      : null;

    const shiftRingAndRead = async (outsToRead) => {
      const enc = device.createCommandEncoder();
      if (hasTemporalFeats || hasPrevPixels) {
        if (!primed) {
          if (prevIn1Buf && prevIn2Buf) {
            enc.copyBufferToBuffer(inBuf, 0, prevIn2Buf, 0, inBytes);
            enc.copyBufferToBuffer(inBuf, 0, prevIn1Buf, 0, inBytes);
          }
          if (currFeatBuf && prev1Buf && prev2Buf) {
            enc.copyBufferToBuffer(currFeatBuf, 0, prev2Buf, 0, featBytes);
            enc.copyBufferToBuffer(currFeatBuf, 0, prev1Buf, 0, featBytes);
          }
          if (currMemBuf && prevMemBuf) enc.copyBufferToBuffer(currMemBuf, 0, prevMemBuf, 0, memBytes);
          primed = true;
        } else {
          if (prevIn1Buf && prevIn2Buf) {
            enc.copyBufferToBuffer(prevIn1Buf, 0, prevIn2Buf, 0, inBytes);
            enc.copyBufferToBuffer(inBuf, 0, prevIn1Buf, 0, inBytes);
          }
          if (currFeatBuf && prev1Buf && prev2Buf) {
            enc.copyBufferToBuffer(prev1Buf, 0, prev2Buf, 0, featBytes);
            enc.copyBufferToBuffer(currFeatBuf, 0, prev1Buf, 0, featBytes);
          }
          // Update long-horizon ConvGRU memory at 3 Hz (every 10th frame at 30fps) to match training stride-10 cadence!
          if (currMemBuf && prevMemBuf && (memStepCount % 10 === 0)) {
            enc.copyBufferToBuffer(currMemBuf, 0, prevMemBuf, 0, memBytes);
          }
        }
      }
      memStepCount++;
      for (const o of outsToRead) enc.copyBufferToBuffer(o.gpuBuf, 0, o.readBuf, 0, o.bytes);
      device.queue.submit([enc.finish()]);
      await Promise.all(outsToRead.map((o) => o.readBuf.mapAsync(GPUMapMode.READ)));
      const outMap = {};
      for (const o of outsToRead) {
        const mapped = new Float32Array(o.readBuf.getMappedRange(), 0, o.elems);
        o.cpuCopy.set(mapped);
        o.readBuf.unmap();
        outMap[o.name] = { data: o.cpuCopy, dims: o.dims };
      }
      return outMap;
    };

    return {
      device, inBuf, featElems, resetRing, hasMem, hasBallHead,
      hasBallStep: Boolean(stepFeedMap),
      canRunBallStep: () => Boolean(stepFeedMap && hasCachedP2),
      async runFromGpu() {
        await session.run(feedMap, fetchMap);
        if (p2BallTensor) hasCachedP2 = true;
        return shiftRingAndRead(outputs);
      },
      async run(cpuInputF32) {
        device.queue.writeBuffer(inBuf, 0, cpuInputF32.buffer, cpuInputF32.byteOffset, cpuInputF32.byteLength);
        return this.runFromGpu();
      },
      async runBallStepFromGpu() {
        await ballStepSession.run(stepFeedMap, stepFetchMap);
        return shiftRingAndRead(stepOutputs);
      },
      async runBallStep(cpuInputF32) {
        device.queue.writeBuffer(inBuf, 0, cpuInputF32.buffer, cpuInputF32.byteOffset, cpuInputF32.byteLength);
        return this.runBallStepFromGpu();
      },
      dispose() {
        disposed = true;
        try { inBuf.destroy(); } catch (_) {}
        if (prevIn1Buf) { try { prevIn1Buf.destroy(); } catch (_) {} }
        if (prevIn2Buf) { try { prevIn2Buf.destroy(); } catch (_) {} }
        if (prev1Buf) { try { prev1Buf.destroy(); } catch (_) {} }
        if (prev2Buf) { try { prev2Buf.destroy(); } catch (_) {} }
        if (currFeatBuf) { try { currFeatBuf.destroy(); } catch (_) {} }
        if (prevMemBuf) { try { prevMemBuf.destroy(); } catch (_) {} }
        if (currMemBuf) { try { currMemBuf.destroy(); } catch (_) {} }
        if (p2BallBuf) { try { p2BallBuf.destroy(); } catch (_) {} }
        if (holderMapBuf) { try { holderMapBuf.destroy(); } catch (_) {} }
        for (const o of outputs) {
          try { o.gpuBuf.destroy(); } catch (_) {}
          try { o.readBuf.destroy(); } catch (_) {}
        }
      },
    };
  }

  _createExtBallGpuRunner(session, inW = 512, inH = 288, roiSession = null, roiW = 256, roiH = 160) {
    // Pure GPU-IO WebGPU runner for 3-frame temporal ball trackers (MonoTrack / WASB / ResTrackNetV2):
    //   Full mode: frames_9ch [1, 9, 288, 512] -> heatmaps [1, 3, 288, 512] (~31 ms)
    //   ROI mode:  when ball is locked & roiSession is loaded, WGSL crop-pack slices the exact same
    //              [roiW x roiH] (256x160 = 640x400 in 720p!) window from all 3 full-frame ring buffers
    //              at native pixel scale (0.00px median error, 3.6x fewer FLOPs -> ~9-10 ms!).
    const device = this.ort.env.webgpu.device;
    if (!device) throw new Error('ort.env.webgpu.device is unavailable');
    const align16 = (n) => Math.ceil(n / 16) * 16;

    const frameElems = 3 * inW * inH;
    const frameBytes = align16(frameElems * 4);
    const inBytes = align16(3 * frameElems * 4);
    const outElems = 3 * inW * inH;
    const outBytes = align16(outElems * 4);

    const currFrameBuf = device.createBuffer({
      size: frameBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const prev1Buf = device.createBuffer({
      size: frameBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const prev2Buf = device.createBuffer({
      size: frameBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const inBuf = device.createBuffer({
      size: inBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const outBuf = device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    const inName = session.inputNames[0] || 'frames_9ch';
    const outName = session.outputNames[0] || 'heatmaps';
    const inTensor = this.ort.Tensor.fromGpuBuffer(inBuf, { dataType: 'float32', dims: [1, 9, inH, inW] });
    const outTensor = this.ort.Tensor.fromGpuBuffer(outBuf, { dataType: 'float32', dims: [1, 3, inH, inW] });

    const tilesX = Math.ceil(inW / 16);
    const tilesY = Math.ceil(inH / 16);
    const nTiles = tilesX * tilesY;
    const tileBytes = align16(nTiles * 16);
    const tileOutBuf = device.createBuffer({
      size: tileBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const tileReadBuf = device.createBuffer({
      size: tileBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const paramBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const paramArr = new Uint32Array([inW, inH, tilesX, 2 * inW * inH]);
    device.queue.writeBuffer(paramBuf, 0, paramArr);

    const peakWgsl = /* wgsl */ `
      struct PeakParams {
        w: u32,
        h: u32,
        tilesX: u32,
        frameOffset: u32,
      };
      @group(0) @binding(0) var<uniform> pp: PeakParams;
      @group(0) @binding(1) var<storage, read> hm: array<f32>;
      @group(0) @binding(2) var<storage, read_write> tiles: array<vec4<f32>>;

      var<workgroup> smVal: array<f32, 256>;
      var<workgroup> smIdx: array<u32, 256>;

      @compute @workgroup_size(16, 16)
      fn main(
        @builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) lidx: u32,
        @builtin(workgroup_id) wgid: vec3<u32>
      ) {
        var v: f32 = -1.0;
        var pix: u32 = 0u;
        if (gid.x < pp.w && gid.y < pp.h) {
          pix = gid.y * pp.w + gid.x;
          v = hm[pp.frameOffset + pix];
        }
        smVal[lidx] = v;
        smIdx[lidx] = pix;
        workgroupBarrier();

        for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
          if (lidx < stride && smVal[lidx + stride] > smVal[lidx]) {
            smVal[lidx] = smVal[lidx + stride];
            smIdx[lidx] = smIdx[lidx + stride];
          }
          workgroupBarrier();
        }

        if (lidx == 0u) {
          let tileId = wgid.y * pp.tilesX + wgid.x;
          let bestV = smVal[0];
          if (bestV < 0.18) {
            tiles[tileId] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return;
          }
          let bpix = smIdx[0];
          let bx = i32(bpix % pp.w);
          let by = i32(bpix / pp.w);
          var isMax = true;
          for (var dy: i32 = -2; dy <= 2; dy = dy + 1) {
            let ny = by + dy;
            if (ny < 0 || ny >= i32(pp.h)) { continue; }
            for (var dx: i32 = -2; dx <= 2; dx = dx + 1) {
              let nx = bx + dx;
              if (nx < 0 || nx >= i32(pp.w)) { continue; }
              let npix = u32(ny) * pp.w + u32(nx);
              let nv = hm[pp.frameOffset + npix];
              if (nv > bestV || (nv == bestV && npix < bpix)) {
                isMax = false;
              }
            }
          }
          if (!isMax) {
            tiles[tileId] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return;
          }
          // 9x9 heatmap-weighted centroid recovers exact center even on saturated p=1.00 MonoTrack blobs
          var wsum: f32 = 0.0;
          var xsum: f32 = 0.0;
          var ysum: f32 = 0.0;
          let thr = max(0.12, bestV * 0.35);
          for (var dy: i32 = -4; dy <= 4; dy = dy + 1) {
            let ny = by + dy;
            if (ny < 0 || ny >= i32(pp.h)) { continue; }
            for (var dx: i32 = -4; dx <= 4; dx = dx + 1) {
              let nx = bx + dx;
              if (nx < 0 || nx >= i32(pp.w)) { continue; }
              let wv = hm[pp.frameOffset + u32(ny) * pp.w + u32(nx)];
              if (wv >= thr) {
                wsum = wsum + wv;
                xsum = xsum + f32(nx) * wv;
                ysum = ysum + f32(ny) * wv;
              }
            }
          }
          let cx = select(f32(bx), xsum / wsum, wsum > 1e-6);
          let cy = select(f32(by), ysum / wsum, wsum > 1e-6);
          tiles[tileId] = vec4<f32>(bestV, cx, cy, wsum);
        }
      }
    `;
    device.pushErrorScope('validation');
    const peakMod = device.createShaderModule({ code: peakWgsl });
    const peakPipe = device.createComputePipeline({
      layout: 'auto',
      compute: { module: peakMod, entryPoint: 'main' },
    });
    const peakBg = device.createBindGroup({
      layout: peakPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramBuf } },
        { binding: 1, resource: { buffer: outBuf } },
        { binding: 2, resource: { buffer: tileOutBuf } },
      ],
    });
    let wgslPeakBroken = false;
    device.popErrorScope().then((err) => {
      if (err) {
        wgslPeakBroken = true;
        this.extBallErr = 'peakWgsl: ' + (err.message || String(err));
        console.error('ExtBall peakWgsl validation error:', err.message);
      }
    }).catch(() => {});

    // Direct GPU->CPU readback of frames [t-1, t] (slices 1 & 2 = 1.18 MB, ~0.5ms on PCIe Gen4) + exact JS Top-5 peak extractor
    // Prefers slice 2 (causal frame t); if slice 2 misses while slice 1 (frame t-1, 33ms) is confident, uses slice 1 cleanly!
    const sliceElems = inW * inH;
    const sliceBytes = align16(sliceElems * 4);
    const twoSliceBytes = align16(2 * sliceElems * 4);
    const hmSliceReadBuf = device.createBuffer({
      size: twoSliceBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const probeReadBuf = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    // Optional native-scale dynamic ROI runner (256x160 -> 3.6x faster, ~9-10ms, 0.00px medErr!)
    let roiInBuf = null, roiOutBuf = null, roiSliceReadBuf = null, roiParamBuf = null;
    let roiInTensor = null, roiOutTensor = null, roiInName = null, roiOutName = null;
    let cropPackPipe = null, cropPackBg = null;
    const roiSliceElems = roiW * roiH;
    const roiTwoSliceBytes = align16(2 * roiSliceElems * 4);
    const roiParamArr = new Uint32Array(8);
    if (roiSession) {
      const roiInBytes = align16(9 * roiW * roiH * 4);
      const roiOutBytes = align16(3 * roiW * roiH * 4);
      roiInBuf = device.createBuffer({ size: roiInBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      roiOutBuf = device.createBuffer({ size: roiOutBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      roiSliceReadBuf = device.createBuffer({ size: roiTwoSliceBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      roiParamBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      roiInName = roiSession.inputNames[0] || 'frames_9ch';
      roiOutName = roiSession.outputNames[0] || 'heatmaps';
      roiInTensor = this.ort.Tensor.fromGpuBuffer(roiInBuf, { dataType: 'float32', dims: [1, 9, roiH, roiW] });
      roiOutTensor = this.ort.Tensor.fromGpuBuffer(roiOutBuf, { dataType: 'float32', dims: [1, 3, roiH, roiW] });
      const cropPackWgsl = /* wgsl */ `
        struct CropParams {
          inW: u32, inH: u32, roiW: u32, roiH: u32,
          cropX: u32, cropY: u32, pad0: u32, pad1: u32,
        };
        @group(0) @binding(0) var<uniform> cp: CropParams;
        @group(0) @binding(1) var<storage, read> f0: array<f32>;
        @group(0) @binding(2) var<storage, read> f1: array<f32>;
        @group(0) @binding(3) var<storage, read> f2: array<f32>;
        @group(0) @binding(4) var<storage, read_write> outRoi: array<f32>;
        @compute @workgroup_size(16, 16)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
          if (gid.x >= cp.roiW || gid.y >= cp.roiH) { return; }
          let sx = cp.cropX + gid.x;
          let sy = cp.cropY + gid.y;
          let sIdx = sy * cp.inW + sx;
          let sPlane = cp.inW * cp.inH;
          let dIdx = gid.y * cp.roiW + gid.x;
          let dPlane = cp.roiW * cp.roiH;
          let dFrame = 3u * dPlane;
          outRoi[dIdx] = f0[sIdx];
          outRoi[dIdx + dPlane] = f0[sIdx + sPlane];
          outRoi[dIdx + 2u * dPlane] = f0[sIdx + 2u * sPlane];
          outRoi[dFrame + dIdx] = f1[sIdx];
          outRoi[dFrame + dIdx + dPlane] = f1[sIdx + sPlane];
          outRoi[dFrame + dIdx + 2u * dPlane] = f1[sIdx + 2u * sPlane];
          outRoi[2u * dFrame + dIdx] = f2[sIdx];
          outRoi[2u * dFrame + dIdx + dPlane] = f2[sIdx + sPlane];
          outRoi[2u * dFrame + dIdx + 2u * dPlane] = f2[sIdx + 2u * sPlane];
        }
      `;
      const cpMod = device.createShaderModule({ code: cropPackWgsl });
      cropPackPipe = device.createComputePipeline({ layout: 'auto', compute: { module: cpMod, entryPoint: 'main' } });
      cropPackBg = device.createBindGroup({
        layout: cropPackPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: roiParamBuf } },
          { binding: 1, resource: { buffer: prev2Buf } },
          { binding: 2, resource: { buffer: prev1Buf } },
          { binding: 3, resource: { buffer: currFrameBuf } },
          { binding: 4, resource: { buffer: roiInBuf } },
        ],
      });
    }

    const extractSliceTopK = (hm, w, h, offX, offY, padX, padY, contentW, contentH) => {
      // Fast 1-pass scan for pixels >= 0.18 (typically < 150 pixels on real NBA frames!)
      const nPix = w * h;
      const hot = [];
      let hmMax = 0;
      for (let i = 0; i < nPix; i++) {
        const v = hm[i];
        if (v > hmMax) hmMax = v;
        if (v >= 0.18) hot.push(i);
      }
      if (hot.length === 0) {
        return { bxy: new Float32Array(2), bvp: new Float32Array([1, 0, 0, 0]), topK: new Float32Array(0), topScore: 0, hmMax };
      }
      // Sort hot pixels descending by score and do greedy 14px NMS + 9x9 weighted centroid
      hot.sort((a, b) => hm[b] - hm[a]);
      const kept = [];
      for (let hi = 0; hi < hot.length; hi++) {
        const idx = hot[hi];
        const bx = idx % w;
        const by = (idx - bx) / w;
        let dup = false;
        for (let ki = 0; ki < kept.length; ki++) {
          if (Math.hypot(bx - kept[ki].bx, by - kept[ki].by) < 14.0) { dup = true; break; }
        }
        if (dup) continue;
        const bestV = hm[idx];
        let wsum = 0, xsum = 0, ysum = 0;
        const thr = Math.max(0.12, bestV * 0.35);
        const y0 = Math.max(0, by - 4), y1 = Math.min(h - 1, by + 4);
        const x0 = Math.max(0, bx - 4), x1 = Math.min(w - 1, bx + 4);
        for (let ny = y0; ny <= y1; ny++) {
          const row = ny * w;
          for (let nx = x0; nx <= x1; nx++) {
            const wv = hm[row + nx];
            if (wv >= thr) { wsum += wv; xsum += nx * wv; ysum += ny * wv; }
          }
        }
        const cx = (wsum > 1e-6 ? xsum / wsum : bx) + offX;
        const cy = (wsum > 1e-6 ? ysum / wsum : by) + offY;
        kept.push({ bx, by, cx, cy, p: bestV });
        if (kept.length >= 5) break;
      }
      const bxy = new Float32Array(2);
      const bvp = new Float32Array([1.0, 0.0, 0.0, 0.0]);
      const topK = new Float32Array(kept.length * 3);
      for (let i = 0; i < kept.length; i++) {
        topK[i * 3] = (kept[i].cx - padX) / Math.max(1e-3, contentW);
        topK[i * 3 + 1] = (kept[i].cy - padY) / Math.max(1e-3, contentH);
        topK[i * 3 + 2] = kept[i].p;
      }
      bxy[0] = topK[0];
      bxy[1] = topK[1];
      const p0 = Math.max(0, Math.min(1, kept[0].p));
      bvp[0] = 1.0 - p0;
      bvp[1] = p0;
      return { bxy, bvp, topK, topScore: p0, hmMax };
    };

    const runSelfProbe = async (actualOutBuf, hmMax2) => {
      try {
        // Sample center pixel (y=144, x=256) R channel in all 3 input frame slots of inBuf + max of output slices 0,1
        const centerOff = (144 * inW + 256) * 4;
        const encP = device.createCommandEncoder();
        encP.copyBufferToBuffer(inBuf, centerOff, probeReadBuf, 0, 16);
        encP.copyBufferToBuffer(inBuf, frameBytes + centerOff, probeReadBuf, 16, 16);
        encP.copyBufferToBuffer(inBuf, 2 * frameBytes + centerOff, probeReadBuf, 32, 16);
        device.queue.submit([encP.finish()]);
        await probeReadBuf.mapAsync(GPUMapMode.READ);
        const pArr = new Float32Array(probeReadBuf.getMappedRange(), 0, 12);
        const s0 = Number(pArr[0].toFixed(3)), s1 = Number(pArr[4].toFixed(3)), s2 = Number(pArr[8].toFixed(3));
        const d02 = Number((Math.abs(pArr[0] - pArr[8]) + Math.abs(pArr[1] - pArr[9]) + Math.abs(pArr[2] - pArr[10])).toFixed(4));
        probeReadBuf.unmap();
        // Also check slice 0 max + argmax of actualOutBuf
        const encS = device.createCommandEncoder();
        encS.copyBufferToBuffer(actualOutBuf, 0, hmSliceReadBuf, 0, sliceBytes);
        device.queue.submit([encS.finish()]);
        await hmSliceReadBuf.mapAsync(GPUMapMode.READ);
        const a0 = new Float32Array(hmSliceReadBuf.getMappedRange(), 0, sliceElems);
        let mx0 = 0, idx0 = 0;
        for (let i = 0; i < sliceElems; i++) if (a0[i] > mx0) { mx0 = a0[i]; idx0 = i; }
        hmSliceReadBuf.unmap();
        this.extBallSelfCheck = {
          sameOutBuf: actualOutBuf === outBuf,
          inCenterR: [s0, s1, s2],
          inDiff02: d02,
          hmMaxPerFrame: [Number(mx0.toFixed(4)), Number(hmMax2.p1.toFixed(4)), Number(hmMax2.p2.toFixed(4))],
          xy0: [idx0 % inW, Math.floor(idx0 / inW)],
          xy1: hmMax2.xy1,
          xy2: hmMax2.xy2,
          extBallErr: this.extBallErr || '',
        };
        console.log('EXT_BALL_SELFCHECK:', JSON.stringify(this.extBallSelfCheck));
      } catch (errSc) {
        this.extBallSelfCheck = { err: String(errSc?.message || errSc) };
      }
    };

    const tileCpu = new Float32Array(nTiles * 4);
    let primed = false;
    let disposed = false;
    let runCount = 0;

    const resetRing = () => {
      primed = false;
      runCount = 0;
    };

    const decodePeaks = (padX, padY, contentW, contentH) => {
      const raw = [];
      for (let i = 0; i < nTiles; i++) {
        const p = tileCpu[i * 4];
        if (p >= 0.18) {
          raw.push({ p, cx: tileCpu[i * 4 + 1], cy: tileCpu[i * 4 + 2], wsum: tileCpu[i * 4 + 3] });
        }
      }
      raw.sort((a, b) => (b.p !== a.p ? b.p - a.p : b.wsum - a.wsum));
      const kept = [];
      for (const cand of raw) {
        let dup = false;
        for (const k of kept) {
          if (Math.hypot(cand.cx - k.cx, cand.cy - k.cy) < 14.0) { dup = true; break; }
        }
        if (!dup) {
          kept.push(cand);
          if (kept.length >= 5) break;
        }
      }
      const bxy = new Float32Array(2);
      const bvp = new Float32Array([1.0, 0.0, 0.0, 0.0]);
      const topK = new Float32Array(kept.length * 3);
      for (let i = 0; i < kept.length; i++) {
        const uNorm = (kept[i].cx - padX) / Math.max(1e-3, contentW);
        const vNorm = (kept[i].cy - padY) / Math.max(1e-3, contentH);
        topK[i * 3] = uNorm;
        topK[i * 3 + 1] = vNorm;
        topK[i * 3 + 2] = kept[i].p;
      }
      if (kept.length > 0) {
        bxy[0] = topK[0];
        bxy[1] = topK[1];
        const p0 = Math.max(0, Math.min(1, kept[0].p));
        bvp[0] = 1.0 - p0;
        bvp[1] = p0;
      }
      return { bxy, bvp, topK, topScore: kept.length > 0 ? kept[0].p : 0 };
    };

    const runFromGpu = async (padX = 0, padY = 0, contentW = inW, contentH = inH, roiHint = null) => {
      if (disposed) throw new Error('ExtBall runner disposed');
      if (roiSession && cropPackPipe && primed && roiHint && Number.isFinite(roiHint.cx) && Number.isFinite(roiHint.cy)) {
        const cropX = Math.max(0, Math.min(inW - roiW, Math.round(roiHint.cx - roiW * 0.5)));
        const cropY = Math.max(0, Math.min(inH - roiH, Math.round(roiHint.cy - roiH * 0.5)));
        roiParamArr[0] = inW; roiParamArr[1] = inH; roiParamArr[2] = roiW; roiParamArr[3] = roiH;
        roiParamArr[4] = cropX; roiParamArr[5] = cropY; roiParamArr[6] = 0; roiParamArr[7] = 0;
        device.queue.writeBuffer(roiParamBuf, 0, roiParamArr);
        const enc1 = device.createCommandEncoder();
        const pass = enc1.beginComputePass();
        pass.setPipeline(cropPackPipe);
        pass.setBindGroup(0, cropPackBg);
        pass.dispatchWorkgroups(Math.ceil(roiW / 16), Math.ceil(roiH / 16));
        pass.end();
        enc1.copyBufferToBuffer(prev1Buf, 0, prev2Buf, 0, frameBytes);
        enc1.copyBufferToBuffer(currFrameBuf, 0, prev1Buf, 0, frameBytes);
        device.queue.submit([enc1.finish()]);

        const outMap = await roiSession.run({ [roiInName]: roiInTensor }, { [roiOutName]: roiOutTensor });
        const actualRoiOut = outMap?.[roiOutName]?.gpuBuffer || roiOutBuf;
        runCount++;

        const enc2 = device.createCommandEncoder();
        enc2.copyBufferToBuffer(actualRoiOut, roiSliceElems * 4, roiSliceReadBuf, 0, roiTwoSliceBytes);
        device.queue.submit([enc2.finish()]);
        await roiSliceReadBuf.mapAsync(GPUMapMode.READ);
        const mappedTwo = new Float32Array(roiSliceReadBuf.getMappedRange(), 0, 2 * roiSliceElems);
        const hm1View = mappedTwo.subarray(0, roiSliceElems);
        const hm2View = mappedTwo.subarray(roiSliceElems, 2 * roiSliceElems);
        const res2 = extractSliceTopK(hm2View, roiW, roiH, cropX, cropY, padX, padY, contentW, contentH);
        const res1 = extractSliceTopK(hm1View, roiW, roiH, cropX, cropY, padX, padY, contentW, contentH);
        roiSliceReadBuf.unmap();

        const useSlice1 = (res2.topScore < 0.28 && res1.topScore >= 0.35);
        const res = useSlice1 ? res1 : res2;
        res.p1 = res1.hmMax;
        res.p2 = res2.hmMax;
        res.usedSlice = useSlice1 ? 1 : 2;
        res.usedRoi = true;
        res.xy1 = res1.topScore >= 0.18 ? [Math.round(res1.bxy[0] * inW), Math.round(res1.bxy[1] * inH)] : null;
        res.xy2 = res2.topScore >= 0.18 ? [Math.round(res2.bxy[0] * inW), Math.round(res2.bxy[1] * inH)] : null;
        return res;
      }

      const enc1 = device.createCommandEncoder();
      if (!primed) {
        enc1.copyBufferToBuffer(currFrameBuf, 0, prev2Buf, 0, frameBytes);
        enc1.copyBufferToBuffer(currFrameBuf, 0, prev1Buf, 0, frameBytes);
        enc1.copyBufferToBuffer(currFrameBuf, 0, inBuf, 0, frameBytes);
        enc1.copyBufferToBuffer(currFrameBuf, 0, inBuf, frameBytes, frameBytes);
        enc1.copyBufferToBuffer(currFrameBuf, 0, inBuf, 2 * frameBytes, frameBytes);
        primed = true;
      } else {
        enc1.copyBufferToBuffer(prev2Buf, 0, inBuf, 0, frameBytes);
        enc1.copyBufferToBuffer(prev1Buf, 0, inBuf, frameBytes, frameBytes);
        enc1.copyBufferToBuffer(currFrameBuf, 0, inBuf, 2 * frameBytes, frameBytes);
        enc1.copyBufferToBuffer(prev1Buf, 0, prev2Buf, 0, frameBytes);
        enc1.copyBufferToBuffer(currFrameBuf, 0, prev1Buf, 0, frameBytes);
      }
      device.queue.submit([enc1.finish()]);

      const outMap = await session.run({ [inName]: inTensor }, { [outName]: outTensor });
      const actualOutBuf = outMap?.[outName]?.gpuBuffer || outBuf;
      runCount++;

      // Direct GPU->CPU copy of slices 1 (t-1) & 2 (t) (1.18 MB -> ~0.5ms) + exact JS Top-5 NMS peak extraction
      const enc2 = device.createCommandEncoder();
      enc2.copyBufferToBuffer(actualOutBuf, sliceElems * 4, hmSliceReadBuf, 0, twoSliceBytes);
      device.queue.submit([enc2.finish()]);
      await hmSliceReadBuf.mapAsync(GPUMapMode.READ);
      const mappedTwo = new Float32Array(hmSliceReadBuf.getMappedRange(), 0, 2 * sliceElems);
      const hm1View = mappedTwo.subarray(0, sliceElems);
      const hm2View = mappedTwo.subarray(sliceElems, 2 * sliceElems);
      const res2 = extractSliceTopK(hm2View, inW, inH, 0, 0, padX, padY, contentW, contentH);
      const res1 = extractSliceTopK(hm1View, inW, inH, 0, 0, padX, padY, contentW, contentH);
      hmSliceReadBuf.unmap();

      const useSlice1 = (res2.topScore < 0.28 && res1.topScore >= 0.35);
      const res = useSlice1 ? res1 : res2;
      res.p1 = res1.hmMax;
      res.p2 = res2.hmMax;
      res.usedSlice = useSlice1 ? 1 : 2;
      res.usedRoi = false;
      res.xy1 = res1.topScore >= 0.18 ? [Math.round(res1.bxy[0] * inW), Math.round(res1.bxy[1] * inH)] : null;
      res.xy2 = res2.topScore >= 0.18 ? [Math.round(res2.bxy[0] * inW), Math.round(res2.bxy[1] * inH)] : null;
      return res;
    };

    const pushFrameOnly = () => {
      if (disposed) return;
      const enc = device.createCommandEncoder();
      if (!primed) {
        enc.copyBufferToBuffer(currFrameBuf, 0, prev2Buf, 0, frameBytes);
        enc.copyBufferToBuffer(currFrameBuf, 0, prev1Buf, 0, frameBytes);
        primed = true;
      } else {
        enc.copyBufferToBuffer(prev1Buf, 0, prev2Buf, 0, frameBytes);
        enc.copyBufferToBuffer(currFrameBuf, 0, prev1Buf, 0, frameBytes);
      }
      device.queue.submit([enc.finish()]);
    };

    const run = async (cpuFrameF32, padX = 0, padY = 0, contentW = inW, contentH = inH) => {
      device.queue.writeBuffer(currFrameBuf, 0, cpuFrameF32.buffer, cpuFrameF32.byteOffset, frameElems * 4);
      return runFromGpu(padX, padY, contentW, contentH);
    };

    return {
      device, inW, inH, roiW, roiH, hasRoi: Boolean(roiSession && cropPackPipe),
      currFrameBuf, inBuf, outBuf, inTensor, outTensor, inName, outName, resetRing, pushFrameOnly, runFromGpu, run,
      dispose() {
        disposed = true;
        try { currFrameBuf.destroy(); } catch (_) {}
        try { prev1Buf.destroy(); } catch (_) {}
        try { prev2Buf.destroy(); } catch (_) {}
        try { inBuf.destroy(); } catch (_) {}
        try { outBuf.destroy(); } catch (_) {}
        try { tileOutBuf.destroy(); } catch (_) {}
        try { tileReadBuf.destroy(); } catch (_) {}
        try { paramBuf.destroy(); } catch (_) {}
        try { hmSliceReadBuf.destroy(); } catch (_) {}
        try { probeReadBuf.destroy(); } catch (_) {}
        if (roiInBuf) { try { roiInBuf.destroy(); } catch (_) {} }
        if (roiOutBuf) { try { roiOutBuf.destroy(); } catch (_) {} }
        if (roiSliceReadBuf) { try { roiSliceReadBuf.destroy(); } catch (_) {} }
        if (roiParamBuf) { try { roiParamBuf.destroy(); } catch (_) {} }
      },
    };
  }

  _extBallLetterbox(effW, effH) {
    // Exact mirror of WASB-SBDT get_affine_transform(center=[W/2,H/2], scale=max(W,H), 0, [512,288])
    const s = Math.max(1, effW, effH);
    const k = this.extBallW / s;
    const contentW = effW * k;
    const contentH = effH * k;
    const padX = (this.extBallW - contentW) * 0.5;
    const padY = (this.extBallH - contentH) * 0.5;
    return { padX, padY, contentW, contentH };
  }

  async _runExtBallCpu(sourceEl, r, effW, effH) {
    const bw = this.extBallW, bh = this.extBallH;
    const { padX, padY, contentW, contentH } = this._extBallLetterbox(effW, effH);
    if (this.extBallCanvas.width !== bw || this.extBallCanvas.height !== bh) {
      this.extBallCanvas.width = bw; this.extBallCanvas.height = bh;
    }
    this.extBallCtx.fillStyle = '#000';
    this.extBallCtx.fillRect(0, 0, bw, bh);
    this.extBallCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, padX, padY, contentW, contentH);
    const imgData = this.extBallCtx.getImageData(0, 0, bw, bh).data;
    const plane = bw * bh;
    if (!this.extBallFrameCpu || this.extBallFrameCpu.length !== 3 * plane) {
      this.extBallFrameCpu = new Float32Array(3 * plane);
    }
    const f = this.extBallFrameCpu;
    const lR = this.lutR, lG = this.lutG, lB = this.lutB;
    for (let i = 0; i < plane; i++) {
      const p = i << 2;
      f[i] = lR[imgData[p]];
      f[i + plane] = lG[imgData[p + 1]];
      f[i + (plane << 1)] = lB[imgData[p + 2]];
    }
    if (this.extBallGpuIO) {
      return this.extBallGpuIO.run(f, padX, padY, contentW, contentH);
    }
    const frameElems = 3 * plane;
    if (!this.extBallRingCpu || this.extBallRingCpu.length !== 3 * frameElems) {
      this.extBallRingCpu = new Float32Array(3 * frameElems);
    }
    if (!this.extBallRingPrimed) {
      this.extBallRingCpu.set(f, 0);
      this.extBallRingCpu.set(f, frameElems);
      this.extBallRingCpu.set(f, 2 * frameElems);
      this.extBallRingPrimed = true;
    } else {
      this.extBallRingCpu.copyWithin(0, frameElems, 3 * frameElems);
      this.extBallRingCpu.set(f, 2 * frameElems);
    }
    const inName = this.extBallSession.inputNames[0] || 'frames_9ch';
    const res = await this.extBallSession.run({
      [inName]: new this.ort.Tensor('float32', this.extBallRingCpu, [1, 9, bh, bw]),
    });
    const outName = this.extBallSession.outputNames[0] || 'heatmaps';
    const hm = await res[outName].getData(true);
    const off = 2 * plane;
    let bestV = 0, bestIdx = -1;
    for (let i = 0; i < plane; i++) {
      const v = hm[off + i];
      if (v > bestV) { bestV = v; bestIdx = i; }
    }
    const bxy = new Float32Array(2);
    const bvp = new Float32Array([1.0, 0.0, 0.0, 0.0]);
    if (bestV >= 0.18 && bestIdx >= 0) {
      const bx = bestIdx % bw, by = Math.floor(bestIdx / bw);
      let wsum = 0, xsum = 0, ysum = 0;
      const thr = Math.max(0.12, bestV * 0.35);
      for (let dy = -4; dy <= 4; dy++) {
        const ny = by + dy;
        if (ny < 0 || ny >= bh) continue;
        for (let dx = -4; dx <= 4; dx++) {
          const nx = bx + dx;
          if (nx < 0 || nx >= bw) continue;
          const wv = hm[off + ny * bw + nx];
          if (wv >= thr) { wsum += wv; xsum += nx * wv; ysum += ny * wv; }
        }
      }
      const cx = wsum > 1e-6 ? xsum / wsum : bx;
      const cy = wsum > 1e-6 ? ysum / wsum : by;
      bxy[0] = (cx - padX) / Math.max(1e-3, contentW);
      bxy[1] = (cy - padY) / Math.max(1e-3, contentH);
      bvp[0] = 1.0 - bestV;
      bvp[1] = bestV;
      return { bxy, bvp, topK: new Float32Array([bxy[0], bxy[1], bestV]), topScore: bestV };
    }
    return { bxy, bvp, topK: new Float32Array(0), topScore: 0 };
  }

  setCropRoi(roi) {
    if (!roi || roi.w < 0.05 || roi.h < 0.05) {
      this.cropRoi = null;
    } else {
      const x = Math.max(0, Math.min(0.95, roi.x));
      const y = Math.max(0, Math.min(0.95, roi.y));
      const w = Math.max(0.05, Math.min(1 - x, roi.w));
      const h = Math.max(0.05, Math.min(1 - y, roi.h));
      this.cropRoi = { x, y, w, h };
    }
    this.resetTracking();
  }

  _resolveRoiPx(origW, origH) {
    if (!this.cropRoi) return { sx: 0, sy: 0, sw: origW, sh: origH, nx: 0, ny: 0, nw: 1, nh: 1 };
    const { x, y, w, h } = this.cropRoi;
    return {
      sx: Math.round(x * origW),
      sy: Math.round(y * origH),
      sw: Math.max(16, Math.round(w * origW)),
      sh: Math.max(16, Math.round(h * origH)),
      nx: x, ny: y, nw: w, nh: h,
    };
  }

  _initGpuPreproc(device) {
    // Zero-copy WebGPU compute shader: copyExternalImageToTexture(<video>) -> hardware bilinear resize
    // + ROI crop + RGB normalize directly into GraphCapture's input GPUBuffer in NCHW float32 layout (~0.25ms!).
    if (this.gpuPreproc && this.gpuPreproc.device === device) return this.gpuPreproc;
    if (this.gpuPreproc) { this.gpuPreproc.dispose(); this.gpuPreproc = null; }

    const wgsl = /* wgsl */ `
      struct Params {
        outW: u32,
        outH: u32,
        pad0: u32,
        pad1: u32,
        mean: vec4<f32>,
        invStd: vec4<f32>,
        crop: vec4<f32>,   // padX, padY, contentW, contentH (in output pixel coords)
        srcRoi: vec4<f32>, // roiX, roiY, roiW, roiH (normalized [0,1] sub-rectangle)
      };
      @group(0) @binding(0) var srcTex: texture_2d<f32>;
      @group(0) @binding(1) var srcSamp: sampler;
      @group(0) @binding(2) var<uniform> params: Params;
      @group(0) @binding(3) var<storage, read_write> outBuf: array<f32>;

      @compute @workgroup_size(16, 16)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        if (gid.x >= params.outW || gid.y >= params.outH) { return; }
        let u = (f32(gid.x) + 0.5 - params.crop.x) / params.crop.z;
        let v = (f32(gid.y) + 0.5 - params.crop.y) / params.crop.w;
        var rgb = vec3<f32>(0.0, 0.0, 0.0);
        if (u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) {
          let tu = params.srcRoi.x + u * params.srcRoi.z;
          let tv = params.srcRoi.y + v * params.srcRoi.w;
          rgb = textureSampleLevel(srcTex, srcSamp, vec2<f32>(tu, tv), 0.0).rgb;
        }
        let norm = (rgb - params.mean.xyz) * params.invStd.xyz;
        let idx = gid.y * params.outW + gid.x;
        let plane = params.outW * params.outH;
        outBuf[idx] = norm.r;
        outBuf[idx + plane] = norm.g;
        outBuf[idx + 2u * plane] = norm.b;
      }
    `;
    const module = device.createShaderModule({ code: wgsl });
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const uniformBuf = device.createBuffer({
      size: 80, // 20 floats/u32s
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const uniformArr = new ArrayBuffer(80);
    const u32View = new Uint32Array(uniformArr);
    const f32View = new Float32Array(uniformArr);

    let srcTex = null, srcW = 0, srcH = 0;
    const bindGroupCache = new WeakMap(); // outBuf -> { tex, bg }

    const ensureTex = (w, h) => {
      if (srcTex && srcW === w && srcH === h) return srcTex;
      if (srcTex) { try { srcTex.destroy(); } catch (_) {} }
      srcW = w; srcH = h;
      srcTex = device.createTexture({
        size: [w, h, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      return srcTex;
    };

    this.gpuPreproc = {
      device,
      upload(sourceEl, w, h) {
        const tex = ensureTex(w, h);
        device.queue.copyExternalImageToTexture(
          { source: sourceEl, flipY: false },
          { texture: tex },
          [w, h]
        );
        return tex;
      },
      dispatch(tex, outBuf, outW, outH, mean, invStd, padX, padY, contentW, contentH, roiNorm = [0, 0, 1, 1]) {
        u32View[0] = outW; u32View[1] = outH; u32View[2] = 0; u32View[3] = 0;
        f32View[4] = mean[0]; f32View[5] = mean[1]; f32View[6] = mean[2]; f32View[7] = 0;
        f32View[8] = invStd[0]; f32View[9] = invStd[1]; f32View[10] = invStd[2]; f32View[11] = 0;
        f32View[12] = padX; f32View[13] = padY; f32View[14] = contentW; f32View[15] = contentH;
        f32View[16] = roiNorm[0]; f32View[17] = roiNorm[1]; f32View[18] = roiNorm[2]; f32View[19] = roiNorm[3];
        device.queue.writeBuffer(uniformBuf, 0, uniformArr);

        let cached = bindGroupCache.get(outBuf);
        if (!cached || cached.tex !== tex) {
          const bg = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: tex.createView() },
              { binding: 1, resource: sampler },
              { binding: 2, resource: { buffer: uniformBuf } },
              { binding: 3, resource: { buffer: outBuf } },
            ],
          });
          cached = { tex, bg };
          bindGroupCache.set(outBuf, cached);
        }
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, cached.bg);
        pass.dispatchWorkgroups(Math.ceil(outW / 16), Math.ceil(outH / 16));
        pass.end();
        device.queue.submit([enc.finish()]);
      },
      dispose() {
        if (srcTex) { try { srcTex.destroy(); } catch (_) {} srcTex = null; }
        try { uniformBuf.destroy(); } catch (_) {}
      },
    };
    return this.gpuPreproc;
  }

  _initGpuLineSnap(device) {
    // Zero-readback WebGPU WGSL White-Line Ridge Sampler:
    // Samples up to 96 oriented court-line normals directly on the ALREADY-uploaded srcTex,
    // computing 1D normal-perpendicular white-line ridge peaks and reading back only 768 bytes (~0.3ms)!
    if (this.gpuLineSnap && this.gpuLineSnap.device === device) return this.gpuLineSnap;
    if (this.gpuLineSnap) { this.gpuLineSnap.dispose(); this.gpuLineSnap = null; }

    const MAX_N = 96;
    const wgsl = /* wgsl */ `
      struct LineParams {
        count: u32,
        searchPx: i32,
        pad0: u32,
        pad1: u32,
      };
      @group(0) @binding(0) var srcTex: texture_2d<f32>;
      @group(0) @binding(1) var srcSamp: sampler;
      @group(0) @binding(2) var<uniform> lp: LineParams;
      @group(0) @binding(3) var<storage, read> queries: array<vec4<f32>>;
      @group(0) @binding(4) var<storage, read_write> results: array<vec2<f32>>;

      fn luma(uv: vec2<f32>) -> f32 {
        let c = textureSampleLevel(srcTex, srcSamp, clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
        return dot(c, vec3<f32>(0.299, 0.587, 0.114));
      }

      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let idx = gid.x;
        if (idx >= lp.count) { return; }
        let q = queries[idx];
        let uv0 = q.xy;
        let step = q.zw;
        var vals: array<f32, 21>;
        var bestS: i32 = 0;
        var bestScore: f32 = -1e9;
        var bestVal: f32 = -1e9;
        for (var k: i32 = 0; k < 21; k = k + 1) {
          let s = k - 10;
          let p = uv0 + step * f32(s);
          let c0 = luma(p);
          let bg = 0.5 * (luma(p - step * 5.0) + luma(p + step * 5.0));
          let ridge = c0 - bg;
          vals[k] = ridge;
          let sc = ridge - 0.0022 * abs(f32(s));
          if (sc > bestScore) {
            bestScore = sc;
            bestVal = ridge;
            bestS = s;
          }
        }
        var sub: f32 = 0.0;
        let bk = bestS + 10;
        if (bk > 0 && bk < 20) {
          let vm = vals[bk - 1];
          let v0 = vals[bk];
          let vp = vals[bk + 1];
          let denom = vm - 2.0 * v0 + vp;
          if (abs(denom) > 1e-4) {
            sub = clamp(0.5 * (vm - vp) / denom, -0.5, 0.5);
          }
        }
        results[idx] = vec2<f32>(f32(bestS) + sub, bestVal);
      }
    `;
    const module = device.createShaderModule({ code: wgsl });
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const paramBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const queryBuf = device.createBuffer({ size: MAX_N * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const outBuf = device.createBuffer({ size: MAX_N * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readBuf = device.createBuffer({ size: MAX_N * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const paramArr = new Int32Array(4);
    const queryArr = new Float32Array(MAX_N * 4);
    const outCopy = new Float32Array(MAX_N * 2);
    let cachedTex = null, cachedBg = null;

    this.gpuLineSnap = {
      device, MAX_N, queryArr,
      async sample(tex, count) {
        const n = Math.min(MAX_N, count);
        if (n < 12) return null;
        paramArr[0] = n; paramArr[1] = 10; paramArr[2] = 0; paramArr[3] = 0;
        device.queue.writeBuffer(paramBuf, 0, paramArr);
        device.queue.writeBuffer(queryBuf, 0, queryArr.buffer, 0, n * 16);
        if (cachedTex !== tex || !cachedBg) {
          cachedTex = tex;
          cachedBg = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: tex.createView() },
              { binding: 1, resource: sampler },
              { binding: 2, resource: { buffer: paramBuf } },
              { binding: 3, resource: { buffer: queryBuf } },
              { binding: 4, resource: { buffer: outBuf } },
            ],
          });
        }
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, cachedBg);
        pass.dispatchWorkgroups(Math.ceil(n / 64));
        pass.end();
        enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, n * 8);
        device.queue.submit([enc.finish()]);
        await readBuf.mapAsync(GPUMapMode.READ);
        const mapped = new Float32Array(readBuf.getMappedRange(), 0, n * 2);
        outCopy.set(mapped);
        readBuf.unmap();
        return outCopy;
      },
      dispose() {
        try { paramBuf.destroy(); } catch (_) {}
        try { queryBuf.destroy(); } catch (_) {}
        try { outBuf.destroy(); } catch (_) {}
        try { readBuf.destroy(); } catch (_) {}
      },
    };
    return this.gpuLineSnap;
  }

  _initGpuPanTrack(device) {
    // Zero-stall WebGPU WGSL Sparse Patch Pan Tracker:
    // Tracks up to 24 high-contrast court-line patches from prevTex -> currTex directly on GPU (~0.1ms)
    // and overlaps its tiny 384-byte readback with BallStep inference (~0.0ms added wall-clock latency!).
    if (this.gpuPanTrack && this.gpuPanTrack.device === device) return this.gpuPanTrack;
    if (this.gpuPanTrack) { this.gpuPanTrack.dispose(); this.gpuPanTrack = null; }

    const MAX_A = 24;
    const wgsl = /* wgsl */ `
      struct PanParams {
        count: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
      };
      @group(0) @binding(0) var prevTex: texture_2d<f32>;
      @group(0) @binding(1) var currTex: texture_2d<f32>;
      @group(0) @binding(2) var samp: sampler;
      @group(0) @binding(3) var<uniform> pp: PanParams;
      @group(0) @binding(4) var<storage, read> anchors: array<vec4<f32>>; // (u, v, duPx, dvPx) in [0,1]
      @group(0) @binding(5) var<storage, read_write> results: array<vec4<f32>>; // (dxPx, dyPx, quality, contrast)

      fn lumaP(uv: vec2<f32>) -> f32 {
        let c = textureSampleLevel(prevTex, samp, clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
        return dot(c, vec3<f32>(0.299, 0.587, 0.114));
      }
      fn lumaC(uv: vec2<f32>) -> f32 {
        let c = textureSampleLevel(currTex, samp, clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0).rgb;
        return dot(c, vec3<f32>(0.299, 0.587, 0.114));
      }

      @compute @workgroup_size(24)
      fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
        let idx = gid.x;
        if (idx >= pp.count) { return; }
        let a = anchors[idx];
        let uv0 = a.xy;
        let px = a.zw;

        // Sample 3x3 patch (step 3px = 9x9 footprint) in prevTex & remove mean for illumination invariance
        var tpl: array<f32, 9>;
        var m0: f32 = 0.0;
        var k: u32 = 0u;
        for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
          for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            let v = lumaP(uv0 + vec2<f32>(f32(ox * 3) * px.x, f32(oy * 3) * px.y));
            tpl[k] = v;
            m0 = m0 + v;
            k = k + 1u;
          }
        }
        m0 = m0 / 9.0;
        var mad0: f32 = 0.0;
        for (var i: u32 = 0u; i < 9u; i = i + 1u) {
          tpl[i] = tpl[i] - m0;
          mad0 = mad0 + abs(tpl[i]);
        }
        let contrast = mad0 / 9.0;
        if (contrast < 0.025) {
          results[idx] = vec4<f32>(0.0, 0.0, 0.0, contrast);
          return;
        }

        // Coarse search: dx in [-14..+14 step 2], dy in [-6..+6 step 2]
        var bestDx: i32 = 0;
        var bestDy: i32 = 0;
        var bestSad: f32 = 1e9;
        for (var dy: i32 = -6; dy <= 6; dy = dy + 2) {
          for (var dx: i32 = -14; dx <= 14; dx = dx + 2) {
            let base = uv0 + vec2<f32>(f32(dx) * px.x, f32(dy) * px.y);
            var cur: array<f32, 9>;
            var m1: f32 = 0.0;
            var j: u32 = 0u;
            for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
              for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
                let v = lumaC(base + vec2<f32>(f32(ox * 3) * px.x, f32(oy * 3) * px.y));
                cur[j] = v;
                m1 = m1 + v;
                j = j + 1u;
              }
            }
            m1 = m1 / 9.0;
            var sad: f32 = 0.0;
            for (var i: u32 = 0u; i < 9u; i = i + 1u) {
              sad = sad + abs((cur[i] - m1) - tpl[i]);
            }
            if (sad < bestSad) {
              bestSad = sad;
              bestDx = dx;
              bestDy = dy;
            }
          }
        }

        // Fine search: +-2px step 1 around coarse optimum + 1D parabolic subpixel polish
        var fDx: i32 = bestDx;
        var fDy: i32 = bestDy;
        var fSad: f32 = 1e9;
        var grid: array<f32, 25>;
        for (var sy: i32 = -2; sy <= 2; sy = sy + 1) {
          for (var sx: i32 = -2; sx <= 2; sx = sx + 1) {
            let ddx = bestDx + sx;
            let ddy = bestDy + sy;
            let base = uv0 + vec2<f32>(f32(ddx) * px.x, f32(ddy) * px.y);
            var cur: array<f32, 9>;
            var m1: f32 = 0.0;
            var j: u32 = 0u;
            for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
              for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
                let v = lumaC(base + vec2<f32>(f32(ox * 3) * px.x, f32(oy * 3) * px.y));
                cur[j] = v;
                m1 = m1 + v;
                j = j + 1u;
              }
            }
            m1 = m1 / 9.0;
            var sad: f32 = 0.0;
            for (var i: u32 = 0u; i < 9u; i = i + 1u) {
              sad = sad + abs((cur[i] - m1) - tpl[i]);
            }
            let gi = u32((sy + 2) * 5 + (sx + 2));
            grid[gi] = sad;
            if (sad < fSad) {
              fSad = sad;
              fDx = ddx;
              fDy = ddy;
            }
          }
        }
        let ix = fDx - bestDx + 2;
        let iy = fDy - bestDy + 2;
        var subX: f32 = 0.0;
        var subY: f32 = 0.0;
        if (ix > 0 && ix < 4) {
          let sm = grid[u32(iy * 5 + ix - 1)];
          let s0 = grid[u32(iy * 5 + ix)];
          let sp = grid[u32(iy * 5 + ix + 1)];
          let den = sm - 2.0 * s0 + sp;
          if (abs(den) > 1e-4) { subX = clamp(0.5 * (sm - sp) / den, -0.5, 0.5); }
        }
        if (iy > 0 && iy < 4) {
          let sm = grid[u32((iy - 1) * 5 + ix)];
          let s0 = grid[u32(iy * 5 + ix)];
          let sp = grid[u32((iy + 1) * 5 + ix)];
          let den = sm - 2.0 * s0 + sp;
          if (abs(den) > 1e-4) { subY = clamp(0.5 * (sm - sp) / den, -0.5, 0.5); }
        }
        let meanSad = fSad / 9.0;
        let qual = clamp(1.0 - meanSad / (contrast + 0.015), 0.0, 1.0);
        results[idx] = vec4<f32>(f32(fDx) + subX, f32(fDy) + subY, qual, contrast);
      }
    `;
    const module = device.createShaderModule({ code: wgsl });
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const paramBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const anchorBuf = device.createBuffer({ size: MAX_A * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const outBuf = device.createBuffer({ size: MAX_A * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readBuf = device.createBuffer({ size: MAX_A * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const paramArr = new Uint32Array(4);
    const anchorArr = new Float32Array(MAX_A * 4);
    const outCopy = new Float32Array(MAX_A * 4);

    let prevTex = null, prevW = 0, prevH = 0, prevValid = false;
    let cachedCurr = null, cachedPrev = null, cachedBg = null;
    let mappingBusy = false;

    const ensurePrev = (w, h) => {
      if (prevTex && prevW === w && prevH === h) return prevTex;
      if (prevTex) { try { prevTex.destroy(); } catch (_) {} }
      prevW = w; prevH = h; prevValid = false; cachedBg = null;
      prevTex = device.createTexture({
        size: [w, h, 1],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      return prevTex;
    };

    this.gpuPanTrack = {
      device, MAX_A, anchorArr,
      isReady: () => Boolean(prevValid && !mappingBusy),
      invalidate() { prevValid = false; },
      savePrev(srcTex, w, h) {
        if (!srcTex || !w || !h) return;
        const pTex = ensurePrev(w, h);
        const enc = device.createCommandEncoder();
        enc.copyTextureToTexture({ texture: srcTex }, { texture: pTex }, [w, h, 1]);
        device.queue.submit([enc.finish()]);
        prevValid = true;
      },
      startMeasure(currTex, count) {
        const n = Math.min(MAX_A, count);
        if (!prevValid || !prevTex || !currTex || currTex.width !== prevW || currTex.height !== prevH || n < 6 || mappingBusy) return Promise.resolve(null);
        paramArr[0] = n; paramArr[1] = 0; paramArr[2] = 0; paramArr[3] = 0;
        device.queue.writeBuffer(paramBuf, 0, paramArr);
        device.queue.writeBuffer(anchorBuf, 0, anchorArr.buffer, 0, n * 16);
        if (cachedCurr !== currTex || cachedPrev !== prevTex || !cachedBg) {
          cachedCurr = currTex; cachedPrev = prevTex;
          cachedBg = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: prevTex.createView() },
              { binding: 1, resource: currTex.createView() },
              { binding: 2, resource: sampler },
              { binding: 3, resource: { buffer: paramBuf } },
              { binding: 4, resource: { buffer: anchorBuf } },
              { binding: 5, resource: { buffer: outBuf } },
            ],
          });
        }
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, cachedBg);
        pass.dispatchWorkgroups(1);
        pass.end();
        enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, n * 16);
        device.queue.submit([enc.finish()]);
        mappingBusy = true;
        return readBuf.mapAsync(GPUMapMode.READ).then(() => {
          const mapped = new Float32Array(readBuf.getMappedRange(), 0, n * 4);
          outCopy.set(mapped);
          readBuf.unmap();
          mappingBusy = false;
          return { data: outCopy, count: n };
        }).catch(() => {
          mappingBusy = false;
          return null;
        });
      },
      dispose() {
        if (prevTex) { try { prevTex.destroy(); } catch (_) {} prevTex = null; }
        try { paramBuf.destroy(); } catch (_) {}
        try { anchorBuf.destroy(); } catch (_) {}
        try { outBuf.destroy(); } catch (_) {}
        try { readBuf.destroy(); } catch (_) {}
      },
    };
    return this.gpuPanTrack;
  }

  _buildPanAnchors(cal, effW, effH, league, roiPx, players = []) {
    // Select up to 24 static high-contrast court-line landmarks (avoiding player boxes & crowd!) for WGSL pan tracking
    if (!cal?.ok || !cal.H || !this.gpuPanTrack) return 0;
    const world = buildCourtWorldXYZ(league);
    const cx = effW * 0.5, cy = effH * 0.5, invHalfW = 2.0 / Math.max(1, effW);
    const kappa = cal.kappa || 0.0;
    const aArr = this.gpuPanTrack.anchorArr;
    const maxA = this.gpuPanTrack.MAX_A;
    const marginX = Math.max(28, effW * 0.045);
    const marginY = Math.max(24, effH * 0.06);
    const invW = roiPx.nw / Math.max(1, effW);
    const invH = roiPx.nh / Math.max(1, effH);

    const insideAnyPlayer = (u, v) => {
      for (let i = 0; i < players.length; i++) {
        const b = players[i]._local;
        if (!b) continue;
        if (u >= b[0] - 10 && u <= b[2] + 10 && v >= b[1] - 8 && v <= b[3] + 8) return true;
      }
      return false;
    };

    let n = 0;
    const addPt = (wx, wy) => {
      if (n >= maxA) return;
      const [u, v] = projectDistortedH(cal.H, wx, wy, cx, cy, invHalfW, kappa);
      if (!Number.isFinite(u) || !Number.isFinite(v)) return;
      if (u < marginX || u > effW - marginX || v < marginY || v > effH * 0.78) return;
      if (insideAnyPlayer(u, v)) return;
      const bi = n * 4;
      aArr[bi] = roiPx.nx + (u / effW) * roiPx.nw;
      aArr[bi + 1] = roiPx.ny + (v / effH) * roiPx.nh;
      aArr[bi + 2] = invW;
      aArr[bi + 3] = invH;
      n++;
    };

    // Priority 1: Reliable structural court keypoints (lines/corners/paint/3pt intersections)
    for (let k = 0; k < 57 && n < maxA; k++) {
      if (HOOP_SET.has(k) || UNRELIABLE_FLOOR.has(k)) continue;
      addPt(world[k][0], world[k][1]);
    }
    // Priority 2: Supplement along oriented court lines if fewer than 16 visible keypoints
    if (n < 16) {
      const lines = buildOrientedCourtLinesJS(league, 1.8);
      for (let i = 0; i < lines.length && n < maxA; i += 2) {
        addPt(lines[i][0], lines[i][1]);
      }
    }
    return n;
  }

  _applyMeasuredPan(cal, panRes, effW, effH) {
    if (!cal?.ok || !cal.H || !panRes || !panRes.data || panRes.count < 6) return null;
    const d = panRes.data;
    const dxs = [], dys = [];
    for (let i = 0; i < panRes.count; i++) {
      const dx = d[i * 4], dy = d[i * 4 + 1], qual = d[i * 4 + 2], cont = d[i * 4 + 3];
      if (cont >= 0.030 && qual >= 0.48 && Number.isFinite(dx) && Number.isFinite(dy)) {
        dxs.push(dx);
        dys.push(dy);
      }
    }
    if (dxs.length < 6) return null;
    const sx = [...dxs].sort((a, b) => a - b);
    const sy = [...dys].sort((a, b) => a - b);
    const medDx = sx[Math.floor(sx.length / 2)];
    const medDy = sy[Math.floor(sy.length / 2)];
    // Consensus check: MAD must be tight (< 3.5px) so scene cuts or occlusions don't inject noise!
    const devs = dxs.map((x, i) => Math.abs(x - medDx) + Math.abs(dys[i] - medDy)).sort((a, b) => a - b);
    const mad = devs[Math.floor(devs.length / 2)];
    if (mad > 3.5 || Math.hypot(medDx, medDy) > 22.0) return null;

    // Left-multiply H by screen translation T(medDx, medDy)
    const H = cal.H;
    const Hnew = [
      [H[0][0] + medDx * H[2][0], H[0][1] + medDx * H[2][1], H[0][2] + medDx * H[2][2]],
      [H[1][0] + medDy * H[2][0], H[1][1] + medDy * H[2][1], H[1][2] + medDy * H[2][2]],
      [H[2][0], H[2][1], H[2][2]],
    ];
    const s3 = Math.abs(Hnew[2][2]) > 1e-8 ? Hnew[2][2] : 1;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Hnew[r][c] /= s3;

    this.panAccumDx += medDx;
    this.panAccumDy += medDy;
    this.panTrackCount++;
    if (cal.K) {
      const pose = decomposePoseFromH(Hnew, cal.K[0][0], effW / 2, effH / 2);
      if (pose) return { ...cal, H: Hnew, K: pose.K, R: pose.R, t: pose.t, camPos: pose.camPos, panDx: medDx, panDy: medDy };
    }
    return { ...cal, H: Hnew, panDx: medDx, panDy: medDy };
  }

  async _refineWithGpuLines(tex, cal, kp57Local, effW, effH, league, roiPx) {
    // Anchored 2-iteration WGSL White-Line Gauss-Newton snapping with strict no-regression guard (~0.5ms!)
    if (!cal?.ok || !cal.H || !tex || !this.gpuLineSnapActive || !this.gpuLineSnap) return cal;
    const lines = buildOrientedCourtLinesJS(league, 0.65);
    const cx = effW * 0.5, cy = effH * 0.5, invHalfW = 2.0 / Math.max(1, effW);
    const kappa = cal.kappa || 0.0;
    const world = buildCourtWorldXYZ(league);

    // Collect reliable non-logo/non-hash floor keypoint anchors
    const kpW = [], kpU = [], kpWt = [];
    for (let k = 0; k < 57; k++) {
      if (HOOP_SET.has(k) || UNRELIABLE_FLOOR.has(k)) continue;
      const [u, v, sc] = kp57Local[k];
      if (sc < 0.38 || !Number.isFinite(u) || !Number.isFinite(v)) continue;
      const [pu, pv] = projectDistortedH(cal.H, world[k][0], world[k][1], cx, cy, invHalfW, kappa);
      if (Math.hypot(pu - u, pv - v) < 10.0) {
        kpW.push([world[k][0], world[k][1]]);
        kpU.push([u, v]);
        kpWt.push(Math.sqrt(sc));
      }
    }
    const evalKpMed = (Hm) => {
      if (kpW.length < 4) return 0;
      const es = kpW.map((w, i) => {
        const [pu, pv] = projectDistortedH(Hm, w[0], w[1], cx, cy, invHalfW, kappa);
        return Math.hypot(pu - kpU[i][0], pv - kpU[i][1]);
      });
      es.sort((a, b) => a - b);
      return es[Math.floor(es.length / 2)];
    };
    const baseKpErr = evalKpMed(cal.H);

    const buildQueries = (Hm) => {
      const qArr = this.gpuLineSnap.queryArr;
      const meta = [];
      const stride = Math.max(1, Math.floor(lines.length / this.gpuLineSnap.MAX_N));
      for (let i = 0; i < lines.length && meta.length < this.gpuLineSnap.MAX_N; i += stride) {
        const [wx, wy, nx, ny] = lines[i];
        const [u0, v0] = projectDistortedH(Hm, wx, wy, cx, cy, invHalfW, kappa);
        if (u0 < 28 || u0 > effW - 28 || v0 < 24 || v0 > effH * 0.80) continue;
        const [u1, v1] = projectDistortedH(Hm, wx + nx * 0.25, wy + ny * 0.25, cx, cy, invHalfW, kappa);
        const du = u1 - u0, dv = v1 - v0;
        const dlen = Math.hypot(du, dv);
        if (dlen < 0.5) continue;
        const nux = du / dlen, nuy = dv / dlen;
        const qi = meta.length * 4;
        // Convert ROI-local pixel coords -> full srcTex normalized [0,1] coords!
        qArr[qi] = roiPx.nx + (u0 / effW) * roiPx.nw;
        qArr[qi + 1] = roiPx.ny + (v0 / effH) * roiPx.nh;
        qArr[qi + 2] = (nux / effW) * roiPx.nw;
        qArr[qi + 3] = (nuy / effH) * roiPx.nh;
        meta.push({ wx, wy, nux, nuy, u0, v0 });
      }
      return meta;
    };

    let H = cal.H.map((r) => [...r]);
    const s3 = Math.abs(H[2][2]) > 1e-8 ? H[2][2] : 1;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) H[r][c] /= s3;

    let initMedLine = Infinity;
    let applied = false;
    // 1 fast WGSL ridge-sample + Gauss-Newton iteration (eliminates 2 redundant ~4ms D3D12 mapAsync stalls!)
    for (let it = 0; it < 1; it++) {
      const meta = buildQueries(H);
      if (meta.length < 16) break;
      const res = await this.gpuLineSnap.sample(tex, meta.length);
      if (!res) break;

      const good = [];
      const absD = [];
      const maxJump = it === 0 ? 11.0 : 7.0;
      for (let i = 0; i < meta.length; i++) {
        const dPx = res[i * 2];
        const ridge = res[i * 2 + 1];
        if (ridge > 0.062 && Math.abs(dPx) <= maxJump) {
          good.push({ ...meta[i], dPx });
          absD.push(Math.abs(dPx));
        }
      }
      if (good.length < 12) break;
      absD.sort((a, b) => a - b);
      const medLine = absD[Math.floor(absD.length / 2)];
      if (it === 0) initMedLine = medLine;

      // Build anchored 8-DOF Gauss-Newton normal equations
      const h = [H[0][0], H[0][1], H[0][2], H[1][0], H[1][1], H[1][2], H[2][0], H[2][1]];
      const AtA = Array.from({ length: 8 }, () => new Array(8).fill(0));
      const Atb = new Array(8).fill(0);
      for (const g of good) {
        const D = h[6] * g.wx + h[7] * g.wy + 1.0;
        if (Math.abs(D) < 1e-6) continue;
        const invD = 1.0 / D;
        const up = (h[0] * g.wx + h[1] * g.wy + h[2]) * invD;
        const vp = (h[3] * g.wx + h[4] * g.wy + h[5]) * invD;
        const r = -g.dPx;
        const wt = Math.min(1.0, 2.5 / Math.max(0.5, Math.abs(r))) * 0.85;
        const w2 = wt * wt;
        const J = [
          g.nux * g.wx * invD, g.nux * g.wy * invD, g.nux * invD,
          g.nuy * g.wx * invD, g.nuy * g.wy * invD, g.nuy * invD,
          -(g.nux * up + g.nuy * vp) * g.wx * invD,
          -(g.nux * up + g.nuy * vp) * g.wy * invD,
        ];
        for (let a = 0; a < 8; a++) {
          Atb[a] -= w2 * J[a] * r;
          for (let b = a; b < 8; b++) AtA[a][b] += w2 * J[a] * J[b];
        }
      }
      if (kpW.length >= 4) {
        for (let i = 0; i < kpW.length; i++) {
          const [kx, ky] = kpW[i];
          const D = h[6] * kx + h[7] * ky + 1.0;
          if (Math.abs(D) < 1e-6) continue;
          const invD = 1.0 / D;
          const [ukD, vkD] = projectDistortedH(H, kx, ky, cx, cy, invHalfW, kappa);
          const uk = (h[0] * kx + h[1] * ky + h[2]) * invD;
          const vk = (h[3] * kx + h[4] * ky + h[5]) * invD;
          const ru = ukD - kpU[i][0], rv = vkD - kpU[i][1];
          const w2 = (kpWt[i] * 0.60) ** 2;
          const ju = [kx * invD, ky * invD, invD, 0, 0, 0, -uk * kx * invD, -uk * ky * invD];
          const jv = [0, 0, 0, kx * invD, ky * invD, invD, -vk * kx * invD, -vk * ky * invD];
          for (let a = 0; a < 8; a++) {
            Atb[a] -= w2 * (ju[a] * ru + jv[a] * rv);
            for (let b = a; b < 8; b++) AtA[a][b] += w2 * (ju[a] * ju[b] + jv[a] * jv[b]);
          }
        }
      }
      for (let a = 0; a < 8; a++) {
        for (let b = 0; b < a; b++) AtA[a][b] = AtA[b][a];
        AtA[a][a] += 1e-4 * Math.max(1.0, AtA[a][a]);
      }
      const dh = solveLinearSystem(AtA, Atb);
      if (!dh) break;
      const Hcand = [
        [h[0] + dh[0], h[1] + dh[1], h[2] + dh[2]],
        [h[3] + dh[3], h[4] + dh[4], h[5] + dh[5]],
        [h[6] + dh[6], h[7] + dh[7], 1.0],
      ];
      // Sanity check shift
      const shifts = good.map((g) => {
        const [pu, pv] = projectDistortedH(Hcand, g.wx, g.wy, cx, cy, invHalfW, kappa);
        return Math.hypot(pu - g.u0, pv - g.v0);
      });
      shifts.sort((a, b) => a - b);
      if (!Number.isFinite(shifts[Math.floor(shifts.length / 2)]) || shifts[Math.floor(shifts.length / 2)] > 12.0) break;
      H = Hcand;
      applied = true;
    }

    if (!applied || !isValidHomographyJS(H, league, effW, effH)) return cal;
    if (kpW.length >= 4 && evalKpMed(H) > baseKpErr + 2.5) return cal;

    this.lineSnapCount++;
    let Kout = cal.K, Rout = cal.R, tout = cal.t, posOut = cal.camPos;
    if (Kout) {
      const pose = decomposePoseFromH(H, Kout[0][0], cx, cy);
      if (pose && pose.camPos[2] >= 0.8 && pose.camPos[2] <= 45.0) {
        Kout = pose.K; Rout = pose.R; tout = pose.t; posOut = pose.camPos;
      }
    }
    return { ...cal, H, K: Kout, R: Rout, t: tout, camPos: posOut, snapped: true };
  }

  async init(courtModelUrl, yoloModelUrl = null, onStatus = () => {}, meta = {}) {
    // Release old ONNX sessions FIRST before destroying bound GPU buffers (prevents ORT WebGPU reload hang!)
    if (this.courtSession) { try { await this.courtSession.release(); } catch (_) {} this.courtSession = null; }
    if (this.yoloSession) { try { await this.yoloSession.release(); } catch (_) {} this.yoloSession = null; }
    if (this.omniBallStepSession) { try { await this.omniBallStepSession.release(); } catch (_) {} this.omniBallStepSession = null; }
    if (this.extBallRoiSession) { try { await this.extBallRoiSession.release(); } catch (_) {} this.extBallRoiSession = null; }
    if (this.extBallSession) { try { await this.extBallSession.release(); } catch (_) {} this.extBallSession = null; }
    if (this.ball3dSession) { this.ball3dSession = null; }
    if (this.courtGpuIO) { this.courtGpuIO.dispose(); this.courtGpuIO = null; }
    if (this.yoloGpuIO) { this.yoloGpuIO.dispose(); this.yoloGpuIO = null; }
    if (this.omniGpuIO) { this.omniGpuIO.dispose(); this.omniGpuIO = null; }
    if (this.extBallGpuIO) { this.extBallGpuIO.dispose(); this.extBallGpuIO = null; }
    this.omniBallStepCaptured = false;
    this.extBallCaptured = false;
    this.extBallLabel = '';
    this.isOmniMode = Boolean(meta.is_omni || (courtModelUrl && courtModelUrl.includes('omni')));
    this.gpuPreprocActive = false;
    this.gpuPreprocErr = '';
    if (!window.ort) {
      throw new Error('onnxruntime-web (window.ort) failed to load.');
    }
    this.ort = window.ort;
    const adapter = meta.adapter ?? await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU is unavailable in this browser or on this device.');
    this.hasShaderF16 = adapter.features.has('shader-f16');
    this.gpuName = adapter.info?.description || adapter.info?.device || 'WebGPU';
    this.ort.env.webgpu.powerPreference = 'high-performance';

    // Set input dims from server metadata (fallback 640x384 for Omni; 320x192 / 384x224 / 512x288 for Court)
    const cw = meta.court_w || (this.isOmniMode ? 640 : (courtModelUrl.includes('320') ? 320 : (courtModelUrl.includes('384') ? 384 : 512)));
    const ch = meta.court_h || (this.isOmniMode ? 384 : (courtModelUrl.includes('320') ? 192 : (courtModelUrl.includes('384') ? 224 : 288)));
    this._resizeCourtBuf(cw, ch);

    const createFastSession = async (url, label, allowCapture = true, gpuBuffers = false) => {
      const options = { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' };
      let capErr = '';
      if (allowCapture) {
        try {
          const session = await this.ort.InferenceSession.create(url, {
            ...options, enableGraphCapture: true, preferredOutputLocation: 'gpu-buffer',
          });
          return { session, provider: 'webgpu', captured: true, capErr };
        } catch (error) {
          capErr = error.message;
          console.warn(`${label}: WebGPU graph capture unavailable:`, capErr);
        }
      }
      if (gpuBuffers) {
        try {
          const session = await this.ort.InferenceSession.create(url, {
            ...options, preferredOutputLocation: 'gpu-buffer',
          });
          return { session, provider: 'webgpu', captured: false, capErr };
        } catch (error) {
          console.warn(`${label}: GPU-buffer output unavailable, using standard WebGPU:`, error.message);
        }
      }
      const session = await this.ort.InferenceSession.create(url, options);
      return { session, provider: 'webgpu', captured: false, capErr };
    };

    // On ORT Web 1.31.1, GPU-bound I/O (preferredOutputLocation:'gpu-buffer') is fast & rock-solid for Omni without GraphCapture!
    // When an external temporal ball tracker (MonoTrack/WASB/ResTrackNetV2) is active and a pruned Court+Det Omni model exists,
    // load the pruned model (removes 314 unused ball-head/MDD nodes: 54ms -> 33.7ms with maxDiff=2.4e-4!).
    const usePrunedCourtDet = Boolean(this.isOmniMode && meta.ext_ball_url && meta.court_det_url);
    const effectiveCourtUrl = usePrunedCourtDet ? meta.court_det_url : courtModelUrl;
    this.omniCourtDetOnly = usePrunedCourtDet;
    const allowGC = this.isOmniMode ? Boolean(meta.force_graph_capture) : !meta.no_graph_capture;
    onStatus(`Loading ${this.isOmniMode ? (usePrunedCourtDet ? 'Sim2Rim-Omni Fast Court+Det' : 'Sim2Rim-Omni') : 'Court'} ${cw}×${ch} (${allowGC ? 'WebGPU GraphCapture' : 'WebGPU GPU-IO'})...`);
    const cInit = await createFastSession(effectiveCourtUrl, this.isOmniMode ? 'Sim2Rim-Omni' : 'Court', allowGC, this.isOmniMode);
    this.courtSession = cInit.session;
    this.provider = cInit.provider;
    this.courtGraphCaptured = cInit.captured;
    this.courtCaptureErr = cInit.capErr;
    // Detect Omni automatically from inputNames/outputNames even if URL didn't say 'omni'
    if (this.courtSession.inputNames.includes('prev_feat_1') || this.courtSession.outputNames.includes('det_boxes')) this.isOmniMode = true;

    onStatus(`Compiling ${this.provider.toUpperCase()} shaders${this.courtGraphCaptured ? ' [GraphCapture]' : ''}...`);
    if (this.isOmniMode) {
      const fh = Math.floor(this.courtH / 4), fw = Math.floor(this.courtW / 4);
      const mh = Math.floor(fh / 2), mw = Math.floor(fw / 2);
      const hasTemporalFeatures = this.courtSession.inputNames.includes('prev_feat_1');
      this.omniFeat1Cpu = hasTemporalFeatures ? new Float32Array(32 * fh * fw) : null;
      this.omniFeat2Cpu = hasTemporalFeatures ? new Float32Array(32 * fh * fw) : null;
      this.omniMemCpu = this.courtSession.inputNames.includes('prev_mem') ? new Float32Array(32 * mh * mw) : null;
      this.omniPix1Cpu = this.courtSession.inputNames.includes('prev_pixel_1') ? new Float32Array(3 * this.courtH * this.courtW) : null;
      this.omniPix2Cpu = this.courtSession.inputNames.includes('prev_pixel_2') ? new Float32Array(3 * this.courtH * this.courtW) : null;
      this.omniP2BallCpu = null;
      this.omniRingPrimed = false;
      // Optional external pretrained 3-frame temporal ball tracker (MonoTrack-NBA / WASB-NBA / ResTrackNetV2-NBA)
      if (meta.ext_ball_url) {
        try {
          this.extBallW = meta.ext_ball_w || 512;
          this.extBallH = meta.ext_ball_h || 288;
          this.extBallLabel = meta.ext_ball_label || 'ExtBall';
          this.extBallForceCpuPre = Boolean(meta.force_ext_ball_cpu_pre);
          onStatus(`Loading ${this.extBallLabel}...`);
          // NEVER attempt GraphCapture on ORT WebGPU 1.31.1 multi-session pipelines (failed GC warmup corrupts ORT's shared buffer pool!)
          const ebAllowGC = Boolean(meta.force_ext_ball_gc);
          let ebInit = await createFastSession(meta.ext_ball_url, 'ExtBall', ebAllowGC, true);
          this.extBallSession = ebInit.session;
          this.extBallCaptured = Boolean(ebInit.captured);
          this.extBallRoiW = meta.ext_ball_roi_w || 224;
          this.extBallRoiH = meta.ext_ball_roi_h || 144;
          this.extBallRoiMissStreak = 0;
          this.extBallFullMissStreak = 0;
          if (ebInit.provider === 'webgpu' && meta.ext_ball_roi_url) {
            try {
              const roiInit = await createFastSession(meta.ext_ball_roi_url, 'ExtBall-ROI', false, true);
              if (roiInit.provider === 'webgpu') this.extBallRoiSession = roiInit.session;
              else { try { await roiInit.session.release(); } catch (_) {} }
            } catch (errRoi) {
              console.warn('ExtBall ROI model unavailable, using full-frame only:', errRoi?.message || errRoi);
            }
          }
          if (ebInit.provider === 'webgpu' && this.ort.env?.webgpu?.device) {
            const warmFrame = new Float32Array(3 * this.extBallW * this.extBallH);
            try {
              this.extBallGpuIO = this._createExtBallGpuRunner(
                this.extBallSession, this.extBallW, this.extBallH,
                this.extBallRoiSession, this.extBallRoiW, this.extBallRoiH
              );
              await this.extBallGpuIO.run(warmFrame);
              await this.extBallGpuIO.run(warmFrame);
              if (this.extBallGpuIO.hasRoi) {
                await this.extBallGpuIO.runFromGpu(0, 0, this.extBallW, this.extBallH, { cx: this.extBallW * 0.5, cy: this.extBallH * 0.5 });
              }
              this.extBallGpuIO.resetRing();
            } catch (errEbWarm) {
              if (this.extBallCaptured) {
                console.warn('ExtBall GraphCapture warmup failed, retrying standard WebGPU GPU-IO:', errEbWarm?.message || errEbWarm);
                if (this.extBallGpuIO) { this.extBallGpuIO.dispose(); this.extBallGpuIO = null; }
                try { await this.extBallSession.release(); } catch (_) {}
                ebInit = await createFastSession(meta.ext_ball_url, 'ExtBall', false, true);
                this.extBallSession = ebInit.session;
                this.extBallCaptured = false;
                this.extBallGpuIO = this._createExtBallGpuRunner(
                  this.extBallSession, this.extBallW, this.extBallH,
                  this.extBallRoiSession, this.extBallRoiW, this.extBallRoiH
                );
                await this.extBallGpuIO.run(warmFrame);
                await this.extBallGpuIO.run(warmFrame);
                this.extBallGpuIO.resetRing();
              } else {
                throw errEbWarm;
              }
            }
          }
        } catch (errEb) {
          console.warn('External temporal ball tracker unavailable, falling back to Omni BallStep:', errEb?.message || errEb);
          if (this.extBallGpuIO) { this.extBallGpuIO.dispose(); this.extBallGpuIO = null; }
          if (this.extBallRoiSession) { try { await this.extBallRoiSession.release(); } catch (_) {} this.extBallRoiSession = null; }
          if (this.extBallSession) { try { await this.extBallSession.release(); } catch (_) {} this.extBallSession = null; }
          this.extBallCaptured = false;
          this.extBallLabel = '';
          if (usePrunedCourtDet) {
            return this.init(courtModelUrl, yoloModelUrl, onStatus, { ...meta, ext_ball_url: null });
          }
        }
      }
      // Optional 1MB 640x384 Motion-Ball Fast Step session (only needed when no external temporal ball model is loaded)
      if (!this.extBallSession && meta.ball_step_url && this.courtSession.outputNames.includes('p2_ball')) {
        try {
          onStatus('Loading 640×384 Motion-Ball Fast Step (1 MB)...');
          // GPU-IO for BallStep gives 28.4 FPS with 0ms GC fallback spike (vs 219ms GC fallback)!
          const bAllowGC = Boolean(meta.force_ball_step_gc);
          const bInit = await createFastSession(meta.ball_step_url, 'Omni-BallStep', bAllowGC, true);
          this.omniBallStepSession = bInit.session;
          this.omniBallStepCaptured = Boolean(bInit.captured);
        } catch (errBs) {
          console.warn('Optional Omni Ball-Step unavailable:', errBs?.message || errBs);
          this.omniBallStepSession = null;
        }
      }
      // Optional tiny 653 KB pure-JS Causal 3D Ball Lifter (~0.31ms/frame, zero ORT/WASM/WebGPU contention!)
      if (meta.ball3d_json_url && meta.ball3d_bin_url && !meta.disable_ball3d) {
        try {
          onStatus('Loading Temporal 3D Ball Lifter (0.65 MB)...');
          this.ball3dSession = await Ball3DCausalEngine.load(meta.ball3d_json_url, meta.ball3d_bin_url);
        } catch (errB3) {
          console.warn('Optional 3D Ball Lifter unavailable:', errB3?.message || errB3);
          this.ball3dSession = null;
        }
      }
      // Use zero-copy GPU-only ring buffer whenever provider === 'webgpu' (works with BOTH GraphCapture ON and OFF!)
      if (this.ort.env?.webgpu?.device) {
        try {
          this.omniGpuIO = this._createOmniGpuRunner(
            this.courtSession, this.courtW, this.courtH,
            this.omniBallStepSession
          );
          await this.omniGpuIO.run(this.courtBuf);
          await this.omniGpuIO.run(this.courtBuf);
          if (this.omniGpuIO.hasBallStep) {
            try {
              await this.omniGpuIO.runBallStep(this.courtBuf);
              await this.omniGpuIO.runBallStep(this.courtBuf);
            } catch (errBsWarm) {
              // If BallStep GraphCapture fails at first run, safely reload BallStep without GC while keeping main GPU-IO intact!
              console.warn('Omni-BallStep warmup failed, retrying without GraphCapture:', errBsWarm?.message || errBsWarm);
              this.omniBallStepCaptured = false;
              const bInit2 = await createFastSession(meta.ball_step_url, 'Omni-BallStep', false, true);
              this.omniBallStepSession = bInit2.session;
              this.omniGpuIO.dispose();
              this.omniGpuIO = this._createOmniGpuRunner(this.courtSession, this.courtW, this.courtH, this.omniBallStepSession);
              await this.omniGpuIO.run(this.courtBuf);
              await this.omniGpuIO.runBallStep(this.courtBuf);
            }
          }
          this.omniGpuIO.resetRing();
        } catch (errWarm) {
          this.courtCaptureErr = 'omniGpuRun: ' + String(errWarm?.message || errWarm);
          console.warn('Sim2Rim-Omni GPU IO failed, falling back to CPU-tensor WebGPU:', this.courtCaptureErr);
          if (this.omniGpuIO) { this.omniGpuIO.dispose(); this.omniGpuIO = null; }
          this.courtGraphCaptured = false;
          this.omniBallStepCaptured = false;
          await this.courtSession.release();
          this.courtSession = (await createFastSession(effectiveCourtUrl, 'Sim2Rim-Omni', false)).session;
          await this._runOmniWithCpuTensors(0);
        }
      } else {
        await this.courtSession.release();
        this.courtSession = (await createFastSession(effectiveCourtUrl, 'Sim2Rim-Omni', false)).session;
        await this._runOmniWithCpuTensors(0);
      }
      this.yoloSession = null;
      this.yoloGraphCaptured = false;
    } else {
      this.courtFetches = this.courtSession.outputNames.filter((n) => n === 'coords' || n === 'scores');
      if (this.courtFetches.length < 2) this.courtFetches = this.courtSession.outputNames.slice(0, 2);

      // GraphCapture requires ALL session outputs to have GPU buffers bound; only use on 2-output court models
      if (this.courtGraphCaptured && this.courtSession.outputNames.length === 2) {
        try {
          this.courtGpuIO = this._createGpuRunner(
            this.courtSession,
            this.courtSession.inputNames[0],
            [1, 3, this.courtH, this.courtW],
            [
              { name: this.courtSession.outputNames[0], dims: [1, 57, 2] },
              { name: this.courtSession.outputNames[1], dims: [1, 57] },
            ]
          );
          await this.courtGpuIO.run(this.courtBuf);
          await this.courtGpuIO.run(this.courtBuf);
        } catch (errWarm) {
          this.courtCaptureErr = 'gpuRun: ' + String(errWarm?.message || errWarm);
          console.warn('Court GraphCapture GPU run failed, falling back to standard WebGPU:', this.courtCaptureErr);
          if (this.courtGpuIO) { this.courtGpuIO.dispose(); this.courtGpuIO = null; }
          this.courtGraphCaptured = false;
          this.courtSession = await this.ort.InferenceSession.create(courtModelUrl, {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
          });
          const warmTensor = new this.ort.Tensor('float32', this.courtBuf, [1, 3, this.courtH, this.courtW]);
          await this.courtSession.run({ [this.courtSession.inputNames[0]]: warmTensor }, this.courtFetches);
        }
      } else {
        if (this.courtGraphCaptured) {
          this.courtCaptureErr = 'skipped: 3 outputs (has heatmaps)';
          this.courtGraphCaptured = false;
          this.courtSession = await this.ort.InferenceSession.create(courtModelUrl, {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
          });
        }
        const warmTensor = new this.ort.Tensor('float32', this.courtBuf, [1, 3, this.courtH, this.courtW]);
        await this.courtSession.run({ [this.courtSession.inputNames[0]]: warmTensor }, this.courtFetches);
        await this.courtSession.run({ [this.courtSession.inputNames[0]]: warmTensor }, this.courtFetches);
      }
    }

    if (yoloModelUrl && !this.isOmniMode) {
      const yw = meta.yolo_w || (yoloModelUrl.includes('480') ? 480 : 640);
      const yh = meta.yolo_h || (yoloModelUrl.includes('480') ? 288 : 384);
      this._resizeYoloBuf(yw, yh);
      onStatus(`Loading YOLO-seg ${yw}×${yh}...`);
      try {
        const yInit = await createFastSession(yoloModelUrl, 'YOLO');
        this.yoloSession = yInit.session;
        this.yoloGraphCaptured = yInit.captured;
        this.yoloCaptureErr = yInit.capErr;
        if (this.yoloGraphCaptured && this.yoloSession.outputNames.length === 2) {
          try {
            const numBoxes = (yw / 8) * (yh / 8) + (yw / 16) * (yh / 16) + (yw / 32) * (yh / 32);
            const detDims = yoloModelUrl.includes('yolo26') ? [1, 300, 38] : [1, 116, numBoxes];
            this.yoloGpuIO = this._createGpuRunner(
              this.yoloSession,
              this.yoloSession.inputNames[0],
              [1, 3, yh, yw],
              [
                { name: this.yoloSession.outputNames[0], dims: detDims },
                { name: this.yoloSession.outputNames[1], dims: [1, 32, yh / 4, yw / 4] },
              ]
            );
            await this.yoloGpuIO.run(this.yoloBuf);
            await this.yoloGpuIO.run(this.yoloBuf);
          } catch (errYWarm) {
            this.yoloCaptureErr = 'gpuRun: ' + String(errYWarm?.message || errYWarm);
            console.warn('YOLO GraphCapture GPU run failed, falling back to standard WebGPU:', this.yoloCaptureErr);
            if (this.yoloGpuIO) { this.yoloGpuIO.dispose(); this.yoloGpuIO = null; }
            this.yoloGraphCaptured = false;
            this.yoloSession = await this.ort.InferenceSession.create(yoloModelUrl, {
              executionProviders: ['webgpu'],
              graphOptimizationLevel: 'all',
            });
            const yWarm = new this.ort.Tensor('float32', this.yoloBuf, [1, 3, yh, yw]);
            await this.yoloSession.run({ [this.yoloSession.inputNames[0]]: yWarm });
          }
        } else {
          const yWarm = new this.ort.Tensor('float32', this.yoloBuf, [1, 3, yh, yw]);
          await this.yoloSession.run({ [this.yoloSession.inputNames[0]]: yWarm });
        }
      } catch (err) {
        console.warn('Optional YOLO-seg failed to load (continuing court-only):', err);
        this.yoloSession = null;
        this.yoloGraphCaptured = false;
      }
    }
    // Initialize zero-copy WebGPU WGSL preprocessor + zero-readback WGSL White-Line Snapper once WebGPU device is active
    if (this.provider === 'webgpu' && (this.courtGpuIO || this.yoloGpuIO || this.omniGpuIO) && this.ort.env?.webgpu?.device) {
      try {
        this._initGpuPreproc(this.ort.env.webgpu.device);
        this.gpuPreprocActive = true;
      } catch (errPre) {
        this.gpuPreprocActive = false;
        this.gpuPreprocErr = String(errPre?.message || errPre);
        console.warn('WGSL GPU preprocessor init failed (using CPU canvas fallback):', this.gpuPreprocErr);
      }
      try {
        this._initGpuLineSnap(this.ort.env.webgpu.device);
        this.gpuLineSnapActive = true;
      } catch (errLs) {
        this.gpuLineSnapActive = false;
        console.warn('WGSL GPU white-line snapper unavailable:', errLs?.message || errLs);
      }
      // Keep gpuPanTrack opt-in (D3D12 mapAsync costs 4-18ms/frame; damped _extrapolateCalib + temporal kp filter costs <0.1ms!)
      if (meta.enable_pan_track) {
        try {
          this._initGpuPanTrack(this.ort.env.webgpu.device);
          this.gpuPanTrackActive = true;
        } catch (errPt) {
          this.gpuPanTrackActive = false;
          console.warn('WGSL GPU pan tracker unavailable:', errPt?.message || errPt);
        }
      } else {
        this.gpuPanTrackActive = false;
      }
    }
    this.resetTracking();
    onStatus(`Ready (${this.provider.toUpperCase()} · ${cw}×${ch})`);
  }

  resetTracking() {
    this.gpuPreprocFailStreak = 0;
    if (this.gpuPreproc) this.gpuPreprocActive = true;
    this.smoothState = null;
    this.tripodAnchor = null;
    this.kpTemporalState = null;
    this.panAccumDx = 0;
    this.panAccumDy = 0;
    this.lastBallStepCal = null;
    if (this.gpuPanTrack) this.gpuPanTrack.invalidate();
    this.omniPlayerTracks = [];
    this.lastPlayerStepMs = null;
    this.omniBallArc = [];
    this.ball3dSeq.fill(0);
    if (this.ball3dSession && this.ball3dSession.reset) this.ball3dSession.reset();
    this.ball3dCount = 0;
    this.ball3dLastMs = 0;
    this.ball3dState = null;
    this.lastBallChosenInfo = null;
    this.lostCount = 0;
    this.frameCounter = 0;
    this.stepsSinceCourt = 0;
    this.lastCourtRes = null;
    this.lastPlayerRes = { players: [], ball: null, preMs: 0, onnxMs: 0, postMs: 0, spriteSize: [1024, 128] };
    this.omniBallSmooth = null;
    this.omniBallTrack = null;
    this.omniBallPending = null;
    this.omniBallStaticSince = null;
    this.omniLastRimBoxes = [];
    this.omniLastPlayers = [];
    this.omniLastKp57 = null;
    this.omniLastMaxPersonConf = 0;
    this.omniP2BallCpu = null;
    this.lastSceneCut = false;
    this.teamLab = null;
    this.teamRgb = null;
    this.teamSpread = [18, 18];
    this.teamFrames = 0;
    this.teamColors = ['#f8fafc', '#9333ea'];
    if (this.omniGpuIO) this.omniGpuIO.resetRing();
    if (this.extBallGpuIO) this.extBallGpuIO.resetRing();
    this.extBallRingPrimed = false;
    this.lastExtBallVidTime = -1;
    this.lastExtBallVidFrameId = -1;
    this.lastProcessedVidTime = -1;
    this.lastProcessedVidFrameId = -1;
    this.lastOmniResult = null;
    this.lastVideoTimeSec = -1;
    this.lastExtBallOut = null;
    this.extBallRoiMissStreak = 0;
    this.extBallFullMissStreak = 0;
    this.lastExtBallDiag = null;
    if (this.omniFeat1Cpu) this.omniFeat1Cpu.fill(0);
    if (this.omniFeat2Cpu) this.omniFeat2Cpu.fill(0);
    if (this.omniMemCpu) this.omniMemCpu.fill(0);
    if (this.omniPix1Cpu) this.omniPix1Cpu.fill(0);
    if (this.omniPix2Cpu) this.omniPix2Cpu.fill(0);
    this.omniRingPrimed = false;
  }

  _resetOnCameraCut() {
    // Cleanly reset ball & temporal motion buffers on a true camera angle change (so ball re-locks immediately!)
    this.omniBallTrack = null;
    this.omniBallSmooth = null;
    this.omniBallPending = null;
    this.omniBallStaticSince = null;
    this.omniBallArc = [];
    this.ball3dSeq.fill(0);
    if (this.ball3dSession && this.ball3dSession.reset) this.ball3dSession.reset();
    this.ball3dCount = 0;
    this.ball3dLastMs = 0;
    this.ball3dState = null;
    this.lastBallChosenInfo = null;
    this.kpTemporalState = null;
    this.panAccumDx = 0;
    this.panAccumDy = 0;
    this.lastBallStepCal = null;
    this.omniPlayerTracks = [];
    this.lastPlayerStepMs = null;
    if (this.gpuPanTrack) this.gpuPanTrack.invalidate();
    if (this.omniGpuIO) this.omniGpuIO.resetRing();
    if (this.extBallGpuIO) this.extBallGpuIO.resetRing();
    this.extBallRingPrimed = false;
    this.lastExtBallVidTime = -1;
    this.lastExtBallVidFrameId = -1;
    this.lastProcessedVidTime = -1;
    this.lastProcessedVidFrameId = -1;
    this.lastOmniResult = null;
    this.lastVideoTimeSec = -1;
    this.lastExtBallOut = null;
    this.extBallRoiMissStreak = 0;
    this.extBallFullMissStreak = 0;
    this.lastExtBallDiag = null;
    if (this.omniFeat1Cpu) this.omniFeat1Cpu.fill(0);
    if (this.omniFeat2Cpu) this.omniFeat2Cpu.fill(0);
    if (this.omniMemCpu) this.omniMemCpu.fill(0);
    if (this.omniPix1Cpu) this.omniPix1Cpu.fill(0);
    if (this.omniPix2Cpu) this.omniPix2Cpu.fill(0);
    this.omniRingPrimed = false;
  }

  _updateTripodAnchor(cal) {
    if (!cal?.ok || !cal.camPos || cal.held || cal.n_inliers < 12 || cal.medErr > 5.0) return;
    const p = cal.camPos;
    if (!this.tripodAnchor) {
      this.tripodAnchor = { pos: [...p], count: 1, jumpStreak: 0 };
      return;
    }
    const d = Math.hypot(p[0] - this.tripodAnchor.pos[0], p[1] - this.tripodAnchor.pos[1], p[2] - this.tripodAnchor.pos[2]);
    if (d < 3.5) {
      const a = 1 / Math.min(10, this.tripodAnchor.count + 1);
      this.tripodAnchor.pos = [
        this.tripodAnchor.pos[0] * (1 - a) + p[0] * a,
        this.tripodAnchor.pos[1] * (1 - a) + p[1] * a,
        this.tripodAnchor.pos[2] * (1 - a) + p[2] * a,
      ];
      this.tripodAnchor.count++;
      this.tripodAnchor.jumpStreak = 0;
    } else {
      this.tripodAnchor.jumpStreak++;
      // 2 consecutive strong locks from a new camera angle -> real camera cut, reset tripod anchor!
      if (this.tripodAnchor.jumpStreak >= 2) {
        this.tripodAnchor = { pos: [...p], count: 1, jumpStreak: 0 };
      }
    }
  }

  _smoothCalib(cal, imgW, imgH, stride = 1, nConf = 0) {
    // Instant cutaway rejection: on close-ups / graphics (nConf < 6 or < 4 inliers), NEVER hold stale homography!
    const maxErr = Math.max(12.0, imgW * 0.012);
    if (!cal.ok || cal.n_inliers < 5 || cal.medErr > maxErr) {
      if (nConf < 6 || cal.n_inliers < 4) {
        this.lostCount = 99;
        this.gpuPreprocFailStreak = 0;
        if (this.gpuPreproc) this.gpuPreprocActive = true;
        this.smoothState = null;
        return { ...cal, ok: false };
      }
      this.lostCount++;
      if (this.smoothState && this.lostCount <= 2) {
        return { ...this.smoothState, ok: true, held: true, n_inliers: cal.n_inliers, n_hoop_inliers: cal.n_hoop_inliers };
      }
      this.gpuPreprocFailStreak = 0;
      if (this.gpuPreproc) this.gpuPreprocActive = true;
      this.smoothState = null;
      return { ...cal, ok: false };
    }

    const kCur = Number.isFinite(cal.kappa) ? cal.kappa : 0.0;
    if (!this.smoothState || !this.smoothState.H) {
      this.lostCount = 0;
      this.smoothState = { H: cal.H, dH: null, kappa: kCur, K: cal.K, R: cal.R, t: cal.t, camPos: cal.camPos, inliers: cal.n_inliers || 0 };
      // Initial lock after startup/reset is NOT a mid-stream camera cut (don't wipe the freshly primed p2_ball cache!)
      return { ...cal, sceneCut: false };
    }

    // Scene cut detection: require large 2D court shift (never trigger on focal-depth camPos jitter during smooth pans!)
    const prev = this.smoothState;
    const [u0, v0] = projectH(prev.H, 0, 0);
    const [u1, v1] = projectH(cal.H, 0, 0);
    const shift = Math.hypot(u1 - u0, v1 - v0);
    const posJump = (prev.camPos && cal.camPos)
      ? Math.hypot(cal.camPos[0] - prev.camPos[0], cal.camPos[1] - prev.camPos[1], cal.camPos[2] - prev.camPos[2])
      : 0;
    // Sudden inlier-collapse guard: if a single frame drops from >=14 inliers down to <=9 with a big shift (>20px),
    // hold the previous lock (up to 2 frames) instead of violently shaking the court!
    const inlDrop = (prev.inliers || 0) >= 14 && (cal.n_inliers || 0) <= Math.max(9, Math.floor((prev.inliers || 0) * 0.58));
    if (inlDrop && shift > 20.0 && this.lostCount < 2) {
      this.lostCount++;
      return { ...prev, ok: true, held: true, sceneCut: false, n_inliers: cal.n_inliers, n_hoop_inliers: cal.n_hoop_inliers };
    }
    this.lostCount = 0;
    if (shift > imgW * 0.18 || (posJump > 12.0 && shift > imgW * 0.08)) {
      this.smoothState = { H: cal.H, dH: null, kappa: kCur, K: cal.K, R: cal.R, t: cal.t, camPos: cal.camPos, inliers: cal.n_inliers || 0 };
      return { ...cal, sceneCut: true };
    }

    // Adaptive One-Euro-style smoothing: rock-steady when stationary (alpha~0.62), near-zero lag on pans (alpha~0.98)!
    const speedRatio = Math.min(1.0, Math.max(0.0, (shift - 1.2) / 6.0));
    const alpha = 0.62 + 0.36 * speedRatio;
    const Hsm = [0, 1, 2].map((r) => [0, 1, 2].map((c) => prev.H[r][c] * (1 - alpha) + cal.H[r][c] * alpha));
    const s3 = Math.abs(Hsm[2][2]) > 1e-8 ? Hsm[2][2] : 1;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Hsm[r][c] /= s3;
    // Smooth lens distortion kappa slowly (broadcast lens distortion changes only when zooming!)
    const kappaSm = (prev.kappa || 0.0) * 0.72 + kCur * 0.28;

    // With frame-synchronized floorCanvas, we do NOT need aggressive velocity extrapolation that can overshoot
    let dH = null;
    if (stride > 1 && shift < imgW * 0.06 && shift > 1.5) {
      const invStep = 0.35 / Math.max(1, stride);
      dH = [0, 1, 2].map((r) => [0, 1, 2].map((c) => (Hsm[r][c] - prev.H[r][c]) * invStep));
    }

    let Ksm = cal.K, Rsm = cal.R, tsm = cal.t, posSm = cal.camPos;
    if (prev.K && cal.K) {
      const fSm = prev.K[0][0] * (1 - alpha) + cal.K[0][0] * alpha;
      const poseSm = decomposePoseFromH(Hsm, fSm, imgW / 2, imgH / 2);
      if (poseSm) {
        Ksm = poseSm.K; Rsm = poseSm.R; tsm = poseSm.t; posSm = poseSm.camPos;
      }
    }
    this.smoothState = { H: Hsm, dH, kappa: kappaSm, K: Ksm, R: Rsm, t: tsm, camPos: posSm, inliers: Math.round((prev.inliers || cal.n_inliers) * 0.5 + (cal.n_inliers || 0) * 0.5) };
    return { ...cal, H: Hsm, kappa: kappaSm, K: Ksm, R: Rsm, t: tsm, camPos: posSm };
  }

  _extrapolateCalib(cal, imgW, imgH, step) {
    if (!cal?.ok || !this.smoothState?.dH || step <= 0 || step > 3) return cal;
    const { H, dH, K } = this.smoothState;
    const Hext = [0, 1, 2].map((r) => [0, 1, 2].map((c) => H[r][c] + dH[r][c] * step));
    const s3 = Math.abs(Hext[2][2]) > 1e-8 ? Hext[2][2] : 1;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Hext[r][c] /= s3;
    if (K) {
      const pose = decomposePoseFromH(Hext, K[0][0], imgW / 2, imgH / 2);
      if (pose) return { ...cal, H: Hext, K: pose.K, R: pose.R, t: pose.t, camPos: pose.camPos };
    }
    return { ...cal, H: Hext };
  }

  async _runYoloPlayers(sourceEl, origW, origH, H, league, uploadedTex = null, roiPx = null, kappa = 0.0) {
    if (!this.yoloSession) return { players: [], ball: null, preMs: 0, onnxMs: 0, postMs: 0, spriteSize: [1024, 128] };
    const r = roiPx || this._resolveRoiPx(origW, origH);
    const effW = r.sw, effH = r.sh;

    const tPre = performance.now();
    let usedGpuPre = false;
    if (this.yoloGpuIO && this.gpuPreprocActive && this.gpuPreproc) {
      try {
        const tex = uploadedTex || this.gpuPreproc.upload(sourceEl, origW, origH);
        this.gpuPreproc.dispatch(
          tex, this.yoloGpuIO.inBuf, this.yoloW, this.yoloH,
          [0, 0, 0], [1, 1, 1], 0, 0, this.yoloW, this.yoloH,
          [r.nx, r.ny, r.nw, r.nh]
        );
        usedGpuPre = true;
      } catch (err) {
        this.gpuPreprocErr = 'yoloPre: ' + String(err?.message || err);
        this.gpuPreprocActive = false;
      }
    }
    if (!usedGpuPre) {
      this.yoloCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, 0, 0, this.yoloW, this.yoloH);
      const img = this.yoloCtx.getImageData(0, 0, this.yoloW, this.yoloH).data;
      const plane = this.yoloW * this.yoloH;
      const buf = this.yoloBuf;
      const lut = this.lut255;
      for (let i = 0; i < plane; i++) {
        const p = i << 2;
        buf[i] = lut[img[p]];
        buf[i + plane] = lut[img[p + 1]];
        buf[i + (plane << 1)] = lut[img[p + 2]];
      }
    }
    const preMs = performance.now() - tPre;

    const t0 = performance.now();
    let res;
    if (this.yoloGpuIO) {
      res = usedGpuPre ? await this.yoloGpuIO.runFromGpu() : await this.yoloGpuIO.run(this.yoloBuf);
    } else {
      const inputName = this.yoloSession.inputNames[0];
      const tensor = new this.ort.Tensor('float32', this.yoloBuf, [1, 3, this.yoloH, this.yoloW]);
      res = await this.yoloSession.run({ [inputName]: tensor });
    }
    const onnxMs = performance.now() - t0;

    const tPost = performance.now();
    const det = res[this.yoloSession.outputNames[0]];
    const proto = res[this.yoloSession.outputNames[1]];
    const data = det.data;
    const sx = effW / this.yoloW, sy = effH / this.yoloH;

    const cands = [];
    let maxPersonConf = 0;
    // Support BOTH YOLO26-seg NMS-free [1, 300, 38] AND YOLO11/26-seg [1, 116, N]
    if (det.dims.length === 3 && det.dims[2] === 38) {
      const nDet = det.dims[1];
      for (let i = 0; i < nDet; i++) {
        const base = i * 38;
        const score = data[base + 4];
        const cls = Math.round(data[base + 5]);
        if (cls === 0 && score > maxPersonConf) maxPersonConf = score;
        if ((cls !== 0 && cls !== 32) || score < (cls === 32 ? 0.22 : 0.20)) continue;
        const coeffs = new Float32Array(32);
        for (let m = 0; m < 32; m++) coeffs[m] = data[base + 6 + m];
        cands.push({
          cls, score,
          x1: Math.max(0, data[base] * sx), y1: Math.max(0, data[base + 1] * sy),
          x2: Math.min(effW, data[base + 2] * sx), y2: Math.min(effH, data[base + 3] * sy),
          coeffs,
        });
      }
    } else {
      const numBoxes = det.dims[2];
      for (let i = 0; i < numBoxes; i++) {
        const pScore = data[4 * numBoxes + i];
        if (pScore > maxPersonConf) maxPersonConf = pScore;
        const bScore = data[36 * numBoxes + i];
        const isBall = bScore > pScore && bScore > 0.20;
        const score = isBall ? bScore : pScore;
        if (score < 0.18) continue;
        const cx = data[i] * sx, cy = data[numBoxes + i] * sy;
        const bw = data[2 * numBoxes + i] * sx, bh = data[3 * numBoxes + i] * sy;
        const coeffs = new Float32Array(32);
        for (let m = 0; m < 32; m++) coeffs[m] = data[(84 + m) * numBoxes + i];
        cands.push({
          cls: isBall ? 32 : 0, score,
          x1: Math.max(0, cx - bw * 0.5), y1: Math.max(0, cy - bh * 0.5),
          x2: Math.min(effW, cx + bw * 0.5), y2: Math.min(effH, cy + bh * 0.5),
          coeffs,
        });
      }
    }
    const Hinv = H ? invert3x3(H) : null;
    const spec = LEAGUE_SPECS[league] || LEAGUE_SPECS.nba;
    const L = spec.length / 2 + 2.0, W = spec.width / 2 + 2.0;
    const cxEff = effW * 0.5, cyEff = effH * 0.5, invHalfWEff = 2.0 / Math.max(1, effW);

    cands.sort((a, b) => b.score - a.score);
    const keep = [];
    for (const c of cands) {
      // Pre-filter against court bounds BEFORE NMS & cap so front-row fans never steal player slots!
      if (Hinv) {
        const footU = (c.x1 + c.x2) * 0.5, footV = c.y2;
        const [uUnd, vUnd] = undistortPixelJS(footU, footV, cxEff, cyEff, invHalfWEff, kappa);
        const [wx, wy] = projectH(Hinv, uUnd, vUnd);
        if (Math.abs(wx) > L || wy > W || wy < -(spec.width / 2) + 0.25) continue;
        if (wy < -(spec.width / 2) + 2.2 && ((c.x2 - c.x1) / Math.max(1, c.y2 - c.y1)) > 0.62 && footV > 0.72 * effH) continue;
        c.wx = wx; c.wy = wy; c.footU = footU; c.footV = footV;
      }
      let overlap = false;
      for (const k of keep) {
        if (k.cls !== c.cls) continue;
        const ix1 = Math.max(k.x1, c.x1), iy1 = Math.max(k.y1, c.y1);
        const ix2 = Math.min(k.x2, c.x2), iy2 = Math.min(k.y2, c.y2);
        const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
        const area = (k.x2 - k.x1) * (k.y2 - k.y1) + (c.x2 - c.x1) * (c.y2 - c.y1) - inter;
        if (inter / Math.max(1, area) > 0.45) { overlap = true; break; }
      }
      if (!overlap) keep.push(c);
      if (keep.length >= 16) break;
    }

    this.spriteCtx.clearRect(0, 0, this.spriteCanvas.width, this.spriteCanvas.height);
    let xCursor = 0;
    const players = [];
    let ball = null;
    const pData = proto ? proto.data : null;
    const pH = proto ? proto.dims[2] : 0;
    const pW = proto ? proto.dims[3] : 0;
    const pStride = pH * pW;

    let spriteSrcDrawn = false;
    const srcCanvas = usedGpuPre ? this.spriteSrcCanvas : this.yoloCanvas;
    const srcCW = srcCanvas.width, srcCH = srcCanvas.height;

    for (const c of keep) {
      if (!Hinv) continue;
      const footU = c.footU, footV = c.footV, wx = c.wx, wy = c.wy;
      if (c.cls === 32 && !ball) {
        ball = { x: wx, y: wy, z: 1.5, uv: [r.sx + (c.x1 + c.x2) * 0.5, r.sy + (c.y1 + c.y2) * 0.5], conf: c.score };
        continue;
      }
      if (c.cls !== 0) continue;

      const bw = Math.max(4, c.x2 - c.x1), bh = Math.max(8, c.y2 - c.y1);
      const sw = Math.max(20, Math.min(96, Math.round((bw / bh) * 128)));
      if (xCursor + sw > this.spriteCanvas.width) break;

      if (usedGpuPre && !spriteSrcDrawn) {
        // Pure GPU-to-GPU 2D drawImage of cropped ROI (NO willReadFrequently, NO getImageData -> ~0.2ms!)
        this.spriteSrcCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, 0, 0, srcCW, srcCH);
        spriteSrcDrawn = true;
      }

      // FAST GPU MASK COMPOSITING: compute mask ONLY on tiny proto crop (~12x24 px!) then destination-in
      if (pData && pW > 0 && pH > 0) {
        const mx1 = Math.max(0, Math.floor((c.x1 / effW) * pW));
        const my1 = Math.max(0, Math.floor((c.y1 / effH) * pH));
        const mx2 = Math.min(pW, Math.max(mx1 + 1, Math.ceil((c.x2 / effW) * pW)));
        const my2 = Math.min(pH, Math.max(my1 + 1, Math.ceil((c.y2 / effH) * pH)));
        const mw = mx2 - mx1, mh = my2 - my1;

        if (this.maskCanvas.width !== mw || this.maskCanvas.height !== mh) {
          this.maskCanvas.width = mw; this.maskCanvas.height = mh;
        }
        const mImg = this.maskCtx.createImageData(mw, mh);
        const md = mImg.data;
        const coeffs = c.coeffs;
        for (let py = 0; py < mh; py++) {
          const rowOff = (my1 + py) * pW + mx1;
          for (let px = 0; px < mw; px++) {
            let val = 0;
            const off = rowOff + px;
            for (let m = 0; m < 32; m++) val += coeffs[m] * pData[m * pStride + off];
            const prob = 1 / (1 + Math.exp(-val));
            const a = prob > 0.48 ? 255 : (prob > 0.25 ? ((prob - 0.25) * 1108) | 0 : 0);
            const oi = (py * mw + px) << 2;
            md[oi] = 255; md[oi + 1] = 255; md[oi + 2] = 255; md[oi + 3] = a;
          }
        }
        this.maskCtx.putImageData(mImg, 0, 0);

        const cx1 = (c.x1 / effW) * srcCW;
        const cy1 = (c.y1 / effH) * srcCH;
        const cbw = (bw / effW) * srcCW;
        const cbh = (bh / effH) * srcCH;
        this.tmpCropCtx.globalCompositeOperation = 'source-over';
        this.tmpCropCtx.clearRect(0, 0, sw, 128);
        this.tmpCropCtx.drawImage(srcCanvas, cx1, cy1, cbw, cbh, 0, 0, sw, 128);
        this.tmpCropCtx.globalCompositeOperation = 'destination-in';
        this.tmpCropCtx.drawImage(this.maskCanvas, 0, 0, mw, mh, 0, 0, sw, 128);
        this.tmpCropCtx.globalCompositeOperation = 'source-over';
        this.spriteCtx.drawImage(this.tmpCropCanvas, 0, 0, sw, 128, xCursor, 0, sw, 128);
      } else {
        const cx1 = (c.x1 / effW) * srcCW;
        const cy1 = (c.y1 / effH) * srcCH;
        const cbw = (bw / effW) * srcCW;
        const cbh = (bh / effH) * srcCH;
        this.spriteCtx.drawImage(srcCanvas, cx1, cy1, cbw, cbh, xCursor, 0, sw, 128);
      }

      players.push({
        x: wx, y: wy, height_m: 1.98, aspect: bw / bh,
        bbox: [r.sx + c.x1, r.sy + c.y1, r.sx + c.x2, r.sy + c.y2],
        foot_uv: [r.sx + footU, r.sy + footV], conf: c.score,
        sprite_rect: [xCursor, 0, sw, 128],
      });
      xCursor += sw;
    }

    const postMs = performance.now() - tPost;
    return { players, ball, preMs, onnxMs, postMs, maxPersonConf, spriteSize: [this.spriteCanvas.width, 128] };
  }

  async _runCourtOnly(sourceEl, origW, origH, league, uploadedTex = null, stride = 1, roiPx = null) {
    const r = roiPx || this._resolveRoiPx(origW, origH);
    const effW = r.sw, effH = r.sh;

    const tPre = performance.now();
    // Snapshot the EXACT cropped source frame onto GPU floorCanvas so 3D floor video & uH have 0.00ms temporal skew!
    const fw = Math.min(960, effW), fh = Math.min(540, effH);
    if (this.floorCanvas.width !== fw || this.floorCanvas.height !== fh) {
      this.floorCanvas.width = fw; this.floorCanvas.height = fh;
    }
    this.floorCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, 0, 0, fw, fh);

    const targetAspect = this.courtW / this.courtH;
    const srcAspect = effW / effH;
    const useLetterbox = Math.abs(srcAspect - targetAspect) / targetAspect > 0.06;
    let lbScale = 1, lbPadX = 0, lbPadY = 0, contentW = this.courtW, contentH = this.courtH;
    if (useLetterbox) {
      lbScale = Math.min(this.courtW / effW, this.courtH / effH);
      contentW = Math.round(effW * lbScale);
      contentH = Math.round(effH * lbScale);
      lbPadX = Math.floor((this.courtW - contentW) / 2);
      lbPadY = Math.floor((this.courtH - contentH) / 2);
    }

    let usedGpuPre = false;
    let srcTexForSnap = uploadedTex;
    if (this.courtGpuIO && this.gpuPreprocActive && this.gpuPreproc) {
      try {
        const tex = uploadedTex || this.gpuPreproc.upload(sourceEl, origW, origH);
        srcTexForSnap = tex;
        this.gpuPreproc.dispatch(
          tex, this.courtGpuIO.inBuf, this.courtW, this.courtH,
          IMAGENET_MEAN,
          [1 / IMAGENET_STD[0], 1 / IMAGENET_STD[1], 1 / IMAGENET_STD[2]],
          lbPadX, lbPadY, contentW, contentH,
          [r.nx, r.ny, r.nw, r.nh]
        );
        usedGpuPre = true;
      } catch (err) {
        this.gpuPreprocErr = 'courtPre: ' + String(err?.message || err);
        this.gpuPreprocActive = false;
      }
    }

    if (!usedGpuPre) {
      if (useLetterbox) {
        this.courtCtx.fillStyle = '#000';
        this.courtCtx.fillRect(0, 0, this.courtW, this.courtH);
        this.courtCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, lbPadX, lbPadY, contentW, contentH);
      } else {
        this.courtCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, 0, 0, this.courtW, this.courtH);
      }
      const imgData = this.courtCtx.getImageData(0, 0, this.courtW, this.courtH).data;
      const plane = this.courtW * this.courtH;
      const buf = this.courtBuf;
      const lR = this.lutR, lG = this.lutG, lB = this.lutB;
      for (let i = 0; i < plane; i++) {
        const p = i << 2;
        buf[i] = lR[imgData[p]];
        buf[i + plane] = lG[imgData[p + 1]];
        buf[i + (plane << 1)] = lB[imgData[p + 2]];
      }
    }
    const preMs = performance.now() - tPre;

    const tOnnx = performance.now();
    let out;
    if (this.courtGpuIO) {
      out = usedGpuPre ? await this.courtGpuIO.runFromGpu() : await this.courtGpuIO.run(this.courtBuf);
    } else {
      const inputTensor = new this.ort.Tensor('float32', this.courtBuf, [1, 3, this.courtH, this.courtW]);
      out = await this.courtSession.run({ [this.courtSession.inputNames[0]]: inputTensor }, this.courtFetches);
    }
    const coords = (out.coords || out[this.courtFetches[0]]).data;
    const scores = (out.scores || out[this.courtFetches[1]]).data;
    const onnxMs = performance.now() - tOnnx;

    const kp57Local = new Array(57);
    const kp57Display = new Array(57);
    let nConf = 0;
    for (let k = 0; k < 57; k++) {
      let u, v;
      if (useLetterbox) {
        u = (coords[k * 2] * this.courtW - lbPadX) / lbScale;
        v = (coords[k * 2 + 1] * this.courtH - lbPadY) / lbScale;
      } else {
        u = coords[k * 2] * effW;
        v = coords[k * 2 + 1] * effH;
      }
      const sc = scores[k];
      if (Number.isFinite(sc) && sc >= 0.35) nConf++;
      kp57Local[k] = [u, v, sc];
      kp57Display[k] = [r.sx + u, r.sy + v, sc];
    }

    const tCal = performance.now();
    let rawCal = solveCamera3DJS(kp57Local, effW, effH, league, 0.35, this.tripodAnchor, this.smoothState?.H || null, this.smoothState?.kappa || 0.0);
    if (rawCal.ok && srcTexForSnap && this.gpuLineSnapActive) {
      try {
        rawCal = await this._refineWithGpuLines(srcTexForSnap, rawCal, kp57Local, effW, effH, league, r);
      } catch (errSnap) {
        console.warn('WGSL line snap skipped:', errSnap?.message || errSnap);
      }
    }
    this._updateTripodAnchor(rawCal);
    const cal = this._smoothCalib(rawCal, effW, effH, stride, nConf);
    const sceneCut = Boolean(cal.sceneCut);
    if (sceneCut) this._resetOnCameraCut();
    const calibMs = performance.now() - tCal;

    return { cal, kp57: kp57Display, effW, effH, nConf, preMs, onnxMs, calibMs };
  }

  _rgbToLab(r, g, b) {
    // Fast exact sRGB [0..255] -> CIE L*a*b* (L:0..100, a,b:-128..127)
    let R = r / 255, G = g / 255, B = b / 255;
    R = R > 0.04045 ? Math.pow((R + 0.055) / 1.055, 2.4) : R / 12.92;
    G = G > 0.04045 ? Math.pow((G + 0.055) / 1.055, 2.4) : G / 12.92;
    B = B > 0.04045 ? Math.pow((B + 0.055) / 1.055, 2.4) : B / 12.92;
    let x = (R * 0.4124564 + G * 0.3575761 + B * 0.1804375) / 0.95047;
    let y = (R * 0.2126729 + G * 0.7151522 + B * 0.0721750);
    let z = (R * 0.0193339 + G * 0.1191920 + B * 0.9503041) / 1.08883;
    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const fx = f(x), fy = f(y), fz = f(z);
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
  }

  _extractUniformLab(data, cw, ch, localBox, effW, effH) {
    // Background-subtracted foreground jersey+shorts CIE Lab descriptor:
    // strips local hardwood/paint pixels (using outer border ring) and skin tone!
    const [x1, y1, x2, y2] = localBox;
    const bx0 = (x1 / effW) * cw, by0 = (y1 / effH) * ch;
    const bx1 = (x2 / effW) * cw, by1 = (y2 / effH) * ch;
    const bw = Math.max(2, bx1 - bx0), bh = Math.max(4, by1 - by0);

    // 1. Sample local court/arena background ring immediately left & right of torso
    const ry0 = Math.max(0, Math.floor(by0 + bh * 0.18));
    const ry1 = Math.min(ch - 1, Math.ceil(by0 + bh * 0.60));
    const lx0 = Math.max(0, Math.floor(bx0 - bw * 0.22));
    const lx1 = Math.max(0, Math.floor(bx0 - bw * 0.02));
    const rx0 = Math.min(cw - 1, Math.ceil(bx1 + bw * 0.02));
    const rx1 = Math.min(cw - 1, Math.ceil(bx1 + bw * 0.22));
    const bgR = [], bgG = [], bgB = [];
    for (let yy = ry0; yy <= ry1; yy++) {
      for (let xx = lx0; xx < lx1; xx++) {
        const i = (yy * cw + xx) << 2;
        bgR.push(data[i]); bgG.push(data[i + 1]); bgB.push(data[i + 2]);
      }
      for (let xx = rx0; xx < rx1; xx++) {
        const i = (yy * cw + xx) << 2;
        bgR.push(data[i]); bgG.push(data[i + 1]); bgB.push(data[i + 2]);
      }
    }
    const med = (arr, defVal) => {
      if (!arr.length) return defVal;
      arr.sort((a, b) => a - b);
      return arr[arr.length >> 1];
    };
    const bgMedR = med(bgR, 140), bgMedG = med(bgG, 130), bgMedB = med(bgB, 120);

    // Sample the midsection and shorts, away from exposed shoulders and arms.
    const ux0 = Math.max(0, Math.floor(bx0 + bw * UNIFORM_SAMPLE.left));
    const ux1 = Math.min(cw - 1, Math.ceil(bx0 + bw * UNIFORM_SAMPLE.right));
    const uy0 = Math.max(0, Math.floor(by0 + bh * UNIFORM_SAMPLE.top));
    const uy1 = Math.min(ch - 1, Math.ceil(by0 + bh * UNIFORM_SAMPLE.bottom));
    const fgR = [], fgG = [], fgB = [];
    const nbR = [], nbG = [], nbB = [];
    for (let yy = uy0; yy <= uy1; yy++) {
      for (let xx = ux0; xx <= ux1; xx++) {
        const i = (yy * cw + xx) << 2;
        const r = data[i], g = data[i + 1], b = data[i + 2];
        const dr = r - bgMedR, dg = g - bgMedG, db = b - bgMedB;
        if (dr * dr + dg * dg + db * db <= 26 * 26) continue;
        nbR.push(r); nbG.push(g); nbB.push(b);
        const isSkin = r > 105 && g > 60 && b > 40 && r > g + 14 && g > b + 6 && (r - b) < 115 && r < 225;
        if (!isSkin) {
          fgR.push(r); fgG.push(g); fgB.push(b);
        }
      }
    }
    let useR = fgR, useG = fgG, useB = fgB;
    if (useR.length < 6) { useR = nbR; useG = nbG; useB = nbB; }
    if (useR.length < 4) {
      // Tight dead-center torso fallback
      const cx0 = Math.max(0, Math.floor(bx0 + bw * 0.36)), cx1 = Math.min(cw - 1, Math.ceil(bx0 + bw * 0.64));
      const cy0 = Math.max(0, Math.floor(by0 + bh * 0.22)), cy1 = Math.min(ch - 1, Math.ceil(by0 + bh * 0.46));
      useR = []; useG = []; useB = [];
      for (let yy = cy0; yy <= cy1; yy++) {
        for (let xx = cx0; xx <= cx1; xx++) {
          const i = (yy * cw + xx) << 2;
          useR.push(data[i]); useG.push(data[i + 1]); useB.push(data[i + 2]);
        }
      }
    }
    // Compute median Lab over the surviving foreground pixels
    const Ls = [], As = [], Bs = [];
    for (let k = 0; k < useR.length; k++) {
      const [L, a, b] = this._rgbToLab(useR[k], useG[k], useB[k]);
      Ls.push(L); As.push(a); Bs.push(b);
    }
    return {
      lab: [med(Ls, 50), med(As, 0), med(Bs, 0)],
      rgb: [med(useR, 128), med(useG, 128), med(useB, 128)],
    };
  }

  _labDist(a, b) {
    return Math.sqrt(
      1.5 * (a[0] - b[0]) * (a[0] - b[0])
      + 1.8 * (a[1] - b[1]) * (a[1] - b[1])
      + 1.8 * (a[2] - b[2]) * (a[2] - b[2])
    );
  }

  _ballOrangeScore(data, cw, ch, bu, bv, effW, effH) {
    // Keep the image-space neighborhood stable across color canvas resolutions.
    if (!data) return 0.0;
    const cx = Math.round((bu / effW) * cw), cy = Math.round((bv / effH) * ch);
    const rad = Math.max(1, Math.round(cw * 3 / 160));
    const x0 = Math.max(0, cx - rad), x1 = Math.min(cw - 1, cx + rad);
    const y0 = Math.max(0, cy - rad), y1 = Math.min(ch - 1, cy + rad);
    let hits = 0, total = 0;
    for (let yy = y0; yy <= y1; yy++) {
      for (let xx = x0; xx <= x1; xx++) {
        const i = (yy * cw + xx) << 2;
        const r = data[i], g = data[i + 1], b = data[i + 2];
        if (r > 88 && r < 235 && (r - g) > 18 && (g - b) > 10 && (r - b) > 36 && g < 170) hits++;
        total++;
      }
    }
    return total > 0 ? hits / total : 0.0;
  }

  _isValidRefUniform(data, cw, ch, localBox, effW, effH) {
    // True NBA Referee Signature: neutral gray/striped top (L* 32..82, low chroma) + jet-black pants (L* < 44, low chroma) + top-to-bottom contrast!
    const [x1, y1, x2, y2] = localBox;
    const bx0 = (x1 / effW) * cw, by0 = (y1 / effH) * ch;
    const bx1 = (x2 / effW) * cw, by1 = (y2 / effH) * ch;
    const bw = Math.max(2, bx1 - bx0), bh = Math.max(4, by1 - by0);
    const tx0 = Math.max(0, Math.floor(bx0 + bw * 0.28)), tx1 = Math.min(cw - 1, Math.ceil(bx0 + bw * 0.72));
    const ty0 = Math.max(0, Math.floor(by0 + bh * 0.20)), ty1 = Math.min(ch - 1, Math.ceil(by0 + bh * 0.48));
    const px0 = Math.max(0, Math.floor(bx0 + bw * 0.26)), px1 = Math.min(cw - 1, Math.ceil(bx0 + bw * 0.74));
    const py0 = Math.max(0, Math.floor(by0 + bh * 0.54)), py1 = Math.min(ch - 1, Math.ceil(by0 + bh * 0.86));
    const tL = [], tC = [], bL = [], bC = [];
    for (let yy = ty0; yy <= ty1; yy++) {
      for (let xx = tx0; xx <= tx1; xx++) {
        const i = (yy * cw + xx) << 2;
        const [L, a, b] = this._rgbToLab(data[i], data[i + 1], data[i + 2]);
        tL.push(L); tC.push(Math.hypot(a, b));
      }
    }
    for (let yy = py0; yy <= py1; yy++) {
      for (let xx = px0; xx <= px1; xx++) {
        const i = (yy * cw + xx) << 2;
        const [L, a, b] = this._rgbToLab(data[i], data[i + 1], data[i + 2]);
        bL.push(L); bC.push(Math.hypot(a, b));
      }
    }
    if (!tC.length || !bL.length) return true;
    tL.sort((a, b) => a - b); tC.sort((a, b) => a - b); bL.sort((a, b) => a - b); bC.sort((a, b) => a - b);
    const topL = tL[tL.length >> 1], topChroma = tC[tC.length >> 1];
    const botL = bL[bL.length >> 1], botChroma = bC[bC.length >> 1];
    return topChroma < 20 && topL >= 20 && topL <= 84 && botL < 44 && botChroma < 18 && (topL - botL) >= 7;
  }

  _classifyPlayerTeams(colorData, cw, ch, effW, effH, players, halfL = 14.33, halfW = 7.62) {
    // Background-subtracted CIE Lab 2-team uniform distribution classifier + ref verifier + sideline ref promotion + color outlier cutoff!
    const data = colorData;
    const labDist = (a, b) => this._labDist(a, b);

    // 1. Verify referee uniforms (kills green-shirt fans & blue-jeans spectators misdetected as refs!)
    const validRefs = [];
    const playerOnly = [];
    for (const p of players) {
      if (p.role === 'referee') {
        if (this._isValidRefUniform(data, cw, ch, p._local, effW, effH) || (p.conf || 0) >= 0.72) validRefs.push(p);
      } else {
        playerOnly.push(p);
      }
    }
    if (playerOnly.length === 0) return { colors: this.teamColors, filtered: validRefs.slice(0, 3) };

    const samples = [];
    for (const pl of playerOnly) {
      const ext = pl._uniform || this._extractUniformLab(data, cw, ch, pl._local, effW, effH);
      const isInterior = Math.abs(pl.x) < halfL - 0.55 && Math.abs(pl.y) < halfW - 0.55 && (pl.conf || 0) >= 0.58;
      samples.push({ pl, lab: ext.lab, rgb: ext.rgb, isInterior });
    }

    // 2. Seed the palette from two supported uniform groups. A single bright highlight or
    // off-court detection should not become a team color just because it is far from the rest.
    const seedPool = samples.filter((s) => s.isInterior);
    const initPool = seedPool.length >= 4 ? seedPool : samples;
    if (!this.teamLab && initPool.length >= 4) {
      const distances = initPool.map((a) => initPool.map((b) => labDist(a.lab, b.lab)));
      let bestCost = Infinity;
      let centers = null;
      for (let i = 0; i < distances.length; i++) {
        for (let j = i + 1; j < distances.length; j++) {
          if (distances[i][j] < 24) continue;
          let supportA = 0, supportB = 0, cost = 0;
          for (let k = 0; k < distances.length; k++) {
            const a = distances[i][k], b = distances[j][k];
            const closest = Math.min(a, b);
            if (closest <= 24) {
              if (a <= b) supportA++;
              else supportB++;
            }
            cost += Math.min(32, closest) ** 2;
          }
          if (supportA < 2 || supportB < 2 || cost >= bestCost) continue;
          bestCost = cost;
          centers = [initPool[i], initPool[j]];
        }
      }
      if (centers) {
        centers.sort((a, b) => b.lab[0] - a.lab[0]);
        this.teamLab = centers.map(({ lab }) => [...lab]);
        this.teamRgb = centers.map(({ rgb }) => [...rgb]);
        this.teamSpread = [18, 18];
        this.teamFrames = 1;
      }
    }

    if (!this.teamLab) return { colors: this.teamColors, filtered: [...playerOnly, ...validRefs] };

    // 3. Median-based 3-iteration 2-means refinement in CIE Lab (immune to outlier coaches/fans!)
    const medOf = (list, idx) => {
      const a = list.map((v) => v[idx]).sort((x, y) => x - y);
      return a[a.length >> 1];
    };
    let c0 = [...this.teamLab[0]], c1 = [...this.teamLab[1]];
    let g0 = [], g1 = [];
    for (let it = 0; it < 3; it++) {
      g0 = []; g1 = [];
      for (const s of samples) {
        const d0 = labDist(s.lab, c0), d1 = labDist(s.lab, c1);
        const dm = Math.min(d0, d1);
        if (s.isInterior && (this.teamFrames < 4 || dm < 48)) {
          if (d0 <= d1) g0.push(s); else g1.push(s);
        }
      }
      if (g0.length > 0) c0 = [medOf(g0.map((x) => x.lab), 0), medOf(g0.map((x) => x.lab), 1), medOf(g0.map((x) => x.lab), 2)];
      if (g1.length > 0) c1 = [medOf(g1.map((x) => x.lab), 0), medOf(g1.map((x) => x.lab), 1), medOf(g1.map((x) => x.lab), 2)];
    }

    if (g0.length >= 1 && g1.length >= 1 && labDist(c0, c1) > 22) {
      const r0 = [medOf(g0.map((x) => x.rgb), 0), medOf(g0.map((x) => x.rgb), 1), medOf(g0.map((x) => x.rgb), 2)];
      const r1 = [medOf(g1.map((x) => x.rgb), 0), medOf(g1.map((x) => x.rgb), 1), medOf(g1.map((x) => x.rgb), 2)];
      const a = 0.10;
      for (let k = 0; k < 3; k++) {
        this.teamLab[0][k] = this.teamLab[0][k] * (1 - a) + c0[k] * a;
        this.teamLab[1][k] = this.teamLab[1][k] * (1 - a) + c1[k] * a;
        this.teamRgb[0][k] = this.teamRgb[0][k] * (1 - a) + r0[k] * a;
        this.teamRgb[1][k] = this.teamRgb[1][k] * (1 - a) + r1[k] * a;
      }
      const d0Mean = g0.reduce((acc, x) => acc + labDist(x.lab, this.teamLab[0]), 0) / g0.length;
      const d1Mean = g1.reduce((acc, x) => acc + labDist(x.lab, this.teamLab[1]), 0) / g1.length;
      this.teamSpread[0] = this.teamSpread[0] * 0.90 + Math.max(14, Math.min(32, d0Mean * 1.4 + 6)) * 0.10;
      this.teamSpread[1] = this.teamSpread[1] * 0.90 + Math.max(14, Math.min(32, d1Mean * 1.4 + 6)) * 0.10;
      this.teamFrames++;
    }

    // 4. Assign each player to nearest team Lab distribution, promote sideline refs, & reject off-uniform color outliers!
    const kept = [];
    const canCut = this.teamFrames >= 5;
    for (const s of samples) {
      const d0 = labDist(s.lab, this.teamLab[0]);
      const d1 = labDist(s.lab, this.teamLab[1]);
      const team = d0 <= d1 ? 0 : 1;
      const dm = Math.min(d0, d1);
      const z = dm / Math.max(15, this.teamSpread[team]);
      const nearBoundary = Math.abs(s.pl.x) > halfL - 1.15 || Math.abs(s.pl.y) > halfW - 1.05;
      // Sideline/baseline referee rescue: if a boundary box doesn't match either team uniform AND wears gray top + black pants -> promote to referee!
      if (nearBoundary && s.pl.y > -(halfW - 0.95) && dm > 22 && this._isValidRefUniform(data, cw, ch, s.pl._local, effW, effH)) {
        s.pl.role = 'referee';
        s.pl.team = -1;
        s.pl.height_m = 1.84;
        validRefs.push(s.pl);
        continue;
      }
      s.pl.team = team;
      s.pl.colorZ = z;
      s.pl.colorMargin = Math.abs(d0 - d1);
      if (canCut) {
        const nearFarBench = s.pl.y > halfW - 0.90;
        const nearEdge = Math.abs(s.pl.x) > halfL - 0.85 || Math.abs(s.pl.y) > halfW - 0.85;
        if (nearFarBench && z > 1.8 && dm > 28) continue;
        if (nearEdge && z > 2.2 && dm > 36) continue;
        if ((s.pl.conf || 0) < 0.65 && z > 2.4 && dm > 42) continue;
        if (z > 3.2 && dm > 58) continue;
      }
      kept.push(s.pl);
    }

    validRefs.sort((a, b) => (b.conf || 0) - (a.conf || 0));
    // Apply the five-per-team display cap after matching, when track history is available.
    const filtered = [...kept, ...validRefs.slice(0, 3)];

    // 5. Crisp, high-contrast team display colors from true background-subtracted Lab+RGB
    const toTeamHex = (lab, rgb) => {
      const L = lab[0], chroma = Math.hypot(lab[1], lab[2]);
      if (L > 54 && chroma < 14) return '#f8fafc'; // Crisp pure white uniform!
      if (L < 32 && chroma < 6.5) return '#334155'; // Sleek black/charcoal uniform!
      const [r, g, b] = rgb;
      const avg = (r + g + b) / 3;
      const rr = Math.min(255, Math.max(30, avg + (r - avg) * 2.5 + 38));
      const gg = Math.min(255, Math.max(30, avg + (g - avg) * 2.5 + 24));
      const bb = Math.min(255, Math.max(30, avg + (b - avg) * 2.5 + 38));
      const hx = (v) => Math.round(v).toString(16).padStart(2, '0');
      return `#${hx(rr)}${hx(gg)}${hx(bb)}`;
    };
    this.teamColors = [
      toTeamHex(this.teamLab[0], this.teamRgb[0]),
      toTeamHex(this.teamLab[1], this.teamRgb[1]),
    ];
    return { colors: this.teamColors, filtered };
  }

  _expectedPersonHeightPx(cal, wx, wy, heightM = 1.96) {
    // 3D projective height sanity check: exact expected pixel height of a standing player at (wx, wy)!
    if (!cal || !cal.K || !cal.R || !cal.t) return null;
    const f = cal.K[0][0], R = cal.R, t = cal.t;
    const y0 = R[1][0] * wx + R[1][1] * wy + t[1];
    const z0 = R[2][0] * wx + R[2][1] * wy + t[2];
    const y1 = y0 + R[1][2] * heightM;
    const z1 = z0 + R[2][2] * heightM;
    if (z0 < 1.0 || z1 < 1.0) return null;
    const pxH = Math.abs(f * (y0 / z0 - y1 / z1));
    return (Number.isFinite(pxH) && pxH > 10) ? pxH : null;
  }

  _projectRayToZ(cal, uUnd, vUnd, zPlane, Hinv) {
    // True 3D camera ray intersection with horizontal plane Z = zPlane (eliminates Z=0 floor parallax error!)
    if (cal && cal.K && cal.R && cal.t && zPlane > 1e-3) {
      const f = cal.K[0][0], cx = cal.K[0][2], cy = cal.K[1][2];
      const R = cal.R, t = cal.t;
      const Cx = -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]);
      const Cy = -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]);
      const Cz = -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]);
      const xc = (uUnd - cx) / f, yc = (vUnd - cy) / f, zc = 1.0;
      const dx = R[0][0] * xc + R[1][0] * yc + R[2][0] * zc;
      const dy = R[0][1] * xc + R[1][1] * yc + R[2][1] * zc;
      const dz = R[0][2] * xc + R[1][2] * yc + R[2][2] * zc;
      if (dz < -1e-4) {
        const lam = (zPlane - Cz) / dz;
        if (lam > 0.5 && lam < 90.0) {
          return [Cx + lam * dx, Cy + lam * dy, zPlane];
        }
      }
    }
    if (Hinv) {
      const [gx, gy] = projectH(Hinv, uUnd, vUnd);
      if (Number.isFinite(gx) && Number.isFinite(gy)) return [gx, gy, zPlane];
    }
    return null;
  }

  _projectRayToVerticalCourtPlane(cal, uUnd, vUnd, yTarget, halfL, halfW) {
    // Intersect 3D camera ray with vertical court plane Y = yTarget (parallel to broadcast sidelines).
    // Perfectly conditioned at ANY shot height (3m..12m), even when dz >= 0 near the top of the frame!
    if (!cal || !cal.K || !cal.R || !cal.t) return null;
    const f = cal.K[0][0], cx = cal.K[0][2], cy = cal.K[1][2];
    const R = cal.R, t = cal.t;
    const Cx = -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]);
    const Cy = -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]);
    const Cz = -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]);
    const xc = (uUnd - cx) / f, yc = (vUnd - cy) / f, zc = 1.0;
    const dx = R[0][0] * xc + R[1][0] * yc + R[2][0] * zc;
    const dy = R[0][1] * xc + R[1][1] * yc + R[2][1] * zc;
    const dz = R[0][2] * xc + R[1][2] * yc + R[2][2] * zc;
    if (Math.abs(dy) >= Math.abs(dx) * 0.45 && Math.abs(dy) > 1e-3) {
      const yPlane = Math.max(-halfW, Math.min(halfW, yTarget));
      const lam = (yPlane - Cy) / dy;
      if (lam > 1.0 && lam < 95.0) {
        const wx = Cx + lam * dx;
        const wz = Cz + lam * dz;
        if (Math.abs(wx) <= halfL + 1.8 && wz >= 0.4 && wz <= 12.5) {
          return [wx, yPlane, wz];
        }
      }
    }
    return null;
  }

  _projectWorldToPixel(cal, wx, wy, wz, cxEff, cyEff, invHalfWEff, kappa = 0.0) {
    // Exact pinhole projection of 3D world point (wx, wy, wz) -> distorted local pixel [u, v]
    if (!cal || !cal.K || !cal.R || !cal.t) return null;
    const f = cal.K[0][0], cx = cal.K[0][2], cy = cal.K[1][2];
    const R = cal.R, t = cal.t;
    const Xc = R[0][0] * wx + R[0][1] * wy + R[0][2] * wz + t[0];
    const Yc = R[1][0] * wx + R[1][1] * wy + R[1][2] * wz + t[1];
    const Zc = R[2][0] * wx + R[2][1] * wy + R[2][2] * wz + t[2];
    if (!Number.isFinite(Zc) || Zc <= 0.5) return null;
    const uUnd = f * (Xc / Zc) + cx;
    const vUnd = f * (Yc / Zc) + cy;
    const k = kappa || 0.0;
    if (Math.abs(k) < 1e-6) return [uUnd, vUnd];
    const xn = (uUnd - cxEff) * invHalfWEff, yn = (vUnd - cyEff) * invHalfWEff;
    const s = 1.0 + k * (xn * xn + yn * yn);
    return [cxEff + (uUnd - cxEff) * s, cyEff + (vUnd - cyEff) * s];
  }

  _extractBallTopK(out, k = 5) {
    if (!out) return null;
    if (out.ball_topk && out.ball_topk.data) return out.ball_topk.data;
    const grid = out.ball_hm_grid && out.ball_hm_grid.data;
    if (!grid || grid.length < 48 * 80) return null;
    const H = 48, W = 80;
    const topP = new Float32Array(k);
    const topX = new Float32Array(k);
    const topY = new Float32Array(k);
    let minVal = 0.095;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y < H - 1 ? y + 1 : H - 1;
      for (let x = 0; x < W; x++) {
        const v = grid[row + x];
        if (v <= minVal) continue;
        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x < W - 1 ? x + 1 : W - 1;
        let isMax = true;
        for (let yy = y0; yy <= y1 && isMax; yy++) {
          const r2 = yy * W;
          for (let xx = x0; xx <= x1; xx++) {
            if (grid[r2 + xx] > v) { isMax = false; break; }
          }
        }
        if (!isMax) continue;
        // Insert into sorted top-k (tiny k=5)
        let pos = k - 1;
        if (v <= topP[pos]) continue;
        while (pos > 0 && v > topP[pos - 1]) {
          topP[pos] = topP[pos - 1];
          topX[pos] = topX[pos - 1];
          topY[pos] = topY[pos - 1];
          pos--;
        }
        topP[pos] = v;
        topX[pos] = (x + 0.5) / W;
        topY[pos] = (y + 0.5) / H;
        if (topP[k - 1] > minVal) minVal = topP[k - 1];
      }
    }
    const res = new Float32Array(k * 3);
    for (let i = 0; i < k; i++) {
      res[i * 3] = topX[i];
      res[i * 3 + 1] = topY[i];
      res[i * 3 + 2] = topP[i];
    }
    return res;
  }

  _fitBallParabola(arc, tNow) {
    // Closed-form weighted 3D gravity parabola fit (<0.02ms):
    //   x(tau) = x0 + vx*tau,  y(tau) = y0 + vy*tau,  z(tau) + 0.5*g*tau^2 = z0 + vz*tau
    if (!arc || arc.length < 3) return null;
    const span = tNow - arc[0].t;
    if (span < 0.045 || span > 0.65) return null;
    let sw = 0, st = 0, stt = 0;
    let sx = 0, stx = 0, sy = 0, sty = 0, sz = 0, stz = 0;
    const G = 9.81;
    for (let i = 0; i < arc.length; i++) {
      const p = arc[i];
      const tau = p.t - tNow; // <= 0
      // Slightly higher weight on recent samples
      const w = (p.w || 1.0) * Math.exp(tau * 2.2);
      const zAdj = p.z + 0.5 * G * tau * tau;
      sw += w; st += w * tau; stt += w * tau * tau;
      sx += w * p.x; stx += w * tau * p.x;
      sy += w * p.y; sty += w * tau * p.y;
      sz += w * zAdj; stz += w * tau * zAdj;
    }
    const det = sw * stt - st * st;
    if (det < 1e-6) return null;
    const invDet = 1.0 / det;
    const x0 = (stt * sx - st * stx) * invDet;
    const vx = (sw * stx - st * sx) * invDet;
    const y0 = (stt * sy - st * sty) * invDet;
    const vy = (sw * sty - st * sy) * invDet;
    const z0 = (stt * sz - st * stz) * invDet;
    const vz = (sw * stz - st * sz) * invDet;
    if (!Number.isFinite(x0) || !Number.isFinite(z0) || Math.hypot(vx, vy) > 22.0 || Math.abs(vz) > 13.0) return null;

    // Validate RMS 3D fit residual so bounces/deflections never smear across a discontinuous impact
    let err2 = 0;
    for (let i = 0; i < arc.length; i++) {
      const p = arc[i];
      const tau = p.t - tNow;
      const dx = (x0 + vx * tau) - p.x;
      const dy = (y0 + vy * tau) - p.y;
      const dz = (z0 + vz * tau - 0.5 * G * tau * tau) - p.z;
      err2 += dx * dx + dy * dy + dz * dz;
    }
    const rms = Math.sqrt(err2 / arc.length);
    if (rms > 0.85) return null;
    return { x0, y0, z0: Math.max(0.18, Math.min(5.2, z0)), vx, vy, vz, rms };
  }

  _updateOmniPlayerKalman(highPlayers, lowCands, cal, spec, effW, effH, r, hasFreshColor, nowMs) {
    // Predict court motion, then match high- and low-confidence detections in two passes.
    const halfL = spec.length / 2, halfW = spec.width / 2;
    const cxEff = effW * 0.5, cyEff = effH * 0.5, invHalfWEff = 2.0 / Math.max(1, effW);
    const kappa = cal.kappa || 0.0;
    const dtSec = this.lastPlayerStepMs != null
      ? Math.max(0, Math.min(0.25, (nowMs - this.lastPlayerStepMs) / 1000))
      : 0.10;
    this.lastPlayerStepMs = nowMs;
    const maxGapMs = 500;
    this.omniPlayerTracks = this.omniPlayerTracks.filter((tr) => nowMs - tr.lastSeenMs <= maxGapMs);

    // 1. Kalman Predict step for all active tracks
    const damp = Math.exp(-1.6 * dtSec);
    const qPos = 0.06 * dtSec;
    const qVel = 5.5 * dtSec;
    for (const tr of this.omniPlayerTracks) {
      tr.x = Math.max(-halfL - 1.2, Math.min(halfL + 1.2, tr.x + tr.vx * dtSec));
      tr.y = Math.max(-halfW - 0.9, Math.min(halfW + 0.9, tr.y + tr.vy * dtSec));
      tr.vx *= damp;
      tr.vy *= damp;
      const p0 = tr.pPos + 2.0 * tr.pCov * dtSec + tr.pVel * dtSec * dtSec + qPos;
      const p1 = tr.pCov + tr.pVel * dtSec;
      const p2 = tr.pVel + qVel;
      tr.pPos = Math.min(2.5, p0);
      tr.pCov = Math.min(3.0, p1);
      tr.pVel = Math.min(18.0, p2);
    }

    const boxIou = (a, b) => {
      if (!a || !b) return 0;
      const ix1 = Math.max(a[0], b[0]), iy1 = Math.max(a[1], b[1]);
      const ix2 = Math.min(a[2], b[2]), iy2 = Math.min(a[3], b[3]);
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      if (inter <= 0) return 0;
      const aa = Math.max(1, (a[2] - a[0]) * (a[3] - a[1]));
      const ab = Math.max(1, (b[2] - b[0]) * (b[3] - b[1]));
      return inter / Math.max(1, aa + ab - inter);
    };
    const kalmanUpdate = (tr, mx, my, rMeas) => {
      const S = tr.pPos + rMeas;
      const kPos = tr.pPos / S;
      const kVel = tr.pCov / S;
      const ex = mx - tr.x, ey = my - tr.y;
      tr.x = Math.max(-halfL - 1.1, Math.min(halfL + 1.1, tr.x + kPos * ex));
      tr.y = Math.max(-halfW - 0.8, Math.min(halfW + 0.8, tr.y + kPos * ey));
      tr.vx = Math.max(-7.5, Math.min(7.5, tr.vx + kVel * ex));
      tr.vy = Math.max(-7.5, Math.min(7.5, tr.vy + kVel * ey));
      const newP0 = Math.max(0.01, (1.0 - kPos) * tr.pPos);
      const newP1 = (1.0 - kPos) * tr.pCov;
      const newP2 = Math.max(0.15, tr.pVel - kVel * tr.pCov);
      tr.pPos = newP0; tr.pCov = newP1; tr.pVel = newP2;
    };
    const sampledTeam = highPlayers.map((d) => {
      const hasEvidence = hasFreshColor && this.teamLab && d.role !== 'referee'
        && d.team >= 0 && d.colorZ <= 2.6 && d.colorMargin >= 5;
      return hasEvidence ? d.team : -1;
    });
    const reliableColor = highPlayers.map((d, di) => sampledTeam[di] >= 0 && d.colorZ <= 1.8 && d.colorMargin >= 9);
    const occluded = highPlayers.map((d, di) => {
      if (!reliableColor[di]) return false;
      // Color in the uniform region can belong to a player standing in front.
      const [x1, y1, x2, y2] = d._local;
      const width = x2 - x1, height = y2 - y1;
      const left = x1 + width * UNIFORM_SAMPLE.left, right = x1 + width * UNIFORM_SAMPLE.right;
      const top = y1 + height * UNIFORM_SAMPLE.top, bottom = y1 + height * UNIFORM_SAMPLE.bottom;
      const area = (right - left) * (bottom - top);
      return highPlayers.some((other) => {
        if (other === d || other._local[3] <= y2) return false;
        const [ox1, oy1, ox2, oy2] = other._local;
        const overlap = Math.max(0, Math.min(right, ox2) - Math.max(left, ox1))
          * Math.max(0, Math.min(bottom, oy2) - Math.max(top, oy1));
        return overlap > area * 0.35;
      });
    });

    // 2. Stage-1 Association: High-confidence detections -> Active Tracks
    const maxDist1 = Math.min(2.4, 1.35 + 4.5 * dtSec);
    const pairs1 = assignPlayers(this.omniPlayerTracks.length, highPlayers.length, (ti, di) => {
      const tr = this.omniPlayerTracks[ti];
      const d = highPlayers[di];
      if (d.role !== tr.role) return Infinity;
      const gap = nowMs - tr.lastSeenMs;
      const dist3d = Math.hypot(d.x - tr.x, d.y - tr.y);
      const gate = Math.min(2.4, Math.max(maxDist1, 1.35 + gap * 0.0045));
      if (dist3d > gate) return Infinity;
      const iou = boxIou(tr._local, d._local);
      // A player still holding the ball is useful evidence when boxes merge.
      // Keep it a bounded preference because possession can change within a step.
      const holderMatch = Math.max(0, Math.min(tr.holderConf, d.holderConf || 0) - 0.40);
      const holderBonus = Math.min(0.85, holderMatch * 5.5);
      let appearanceCost = 0;
      if (reliableColor[di] && !occluded[di] && tr.team >= 0) {
        if (d.team !== tr.team) appearanceCost = (tr.teamSamples >= 2 ? 1.0 : 0.35) * (1 - holderBonus);
        else if (tr.uniformLab && d._uniform) {
          appearanceCost = Math.min(0.30, this._labDist(tr.uniformLab, d._uniform.lab) * 0.006);
        }
      }
      return dist3d - 0.60 * iou - holderBonus + appearanceCost + Math.min(0.55, tr.miss * 0.16);
    }, maxDist1 + 0.25);
    const matchedTr = new Set();
    const matchedHi = new Set();
    for (const [ti, di] of pairs1) {
      matchedTr.add(ti);
      matchedHi.add(di);
      const tr = this.omniPlayerTracks[ti];
      const d = highPlayers[di];
      kalmanUpdate(tr, d.x, d.y, 0.055);
      if (hasFreshColor && tr.role !== 'referee' && nowMs > tr.lastColorMs) {
        tr.lastColorMs = nowMs;
        if (tr.team < 0 && sampledTeam[di] >= 0) {
          tr.team = d.team;
          tr.teamSamples = Number(reliableColor[di]);
          tr.uniformLab = reliableColor[di] ? d._uniform?.lab : null;
        } else if (!reliableColor[di] || occluded[di]) {
          tr.opposingSamples = 0;
        } else {
          if (tr.team >= 0 && d.team !== tr.team) tr.opposingSamples++;
          const samplesToSwitch = tr.teamSamples >= 2 ? 3 : 2;
          if (tr.opposingSamples >= samplesToSwitch) {
            tr.team = d.team;
            tr.teamSamples = 0;
            tr.uniformLab = null;
          }
          if (d.team === tr.team) {
            tr.opposingSamples = 0;
            tr.teamSamples = Math.min(2, tr.teamSamples + 1);
            if (d._uniform) {
              const lab = d._uniform.lab;
              tr.uniformLab = tr.uniformLab?.map((value, i) => value * 0.8 + lab[i] * 0.2) || lab;
            }
          }
        }
      }
      tr.bbox = d.bbox;
      tr._local = d._local;
      if (d._uniform) tr._uniform = d._uniform;
      tr.foot_uv = d.foot_uv;
      tr.conf = d.conf;
      tr.holderConf = d.holderConf || 0.0;
      tr.height_m = d.height_m || tr.height_m;
      tr.aspect = d.aspect || tr.aspect;
      tr.hits++;
      tr.lastSeenMs = nowMs;
      tr.miss = 0;
      tr.rescued = false;
      tr.coasted = false;
    }

    // 3. Stage-2 ByteTrack Rescue: Low-conf (0.22..detConfPlayer) -> Unmatched Active Player Tracks ONLY!
    if (lowCands && lowCands.length > 0) {
      const rescueTracks = this.omniPlayerTracks.map((_, index) => index).filter((index) => {
        const tr = this.omniPlayerTracks[index];
        return !matchedTr.has(index) && tr.role !== 'referee' && tr.hits >= 2;
      });
      const rescueCands = lowCands.filter((lc) => {
        // Never rescue a low-confidence box that duplicates a matched high-confidence detection.
        for (const index of matchedTr) {
          const tr = this.omniPlayerTracks[index];
          if (Math.hypot(lc.wx - tr.x, lc.wy - tr.y) < 0.28) return false;
        }
        return true;
      });
      const pairs2 = assignPlayers(rescueTracks.length, rescueCands.length, (index, li) => {
        const tr = this.omniPlayerTracks[rescueTracks[index]];
        const lc = rescueCands[li];
        const dist3d = Math.hypot(lc.wx - tr.x, lc.wy - tr.y);
        if (dist3d > 0.95) return Infinity;
        if (hasFreshColor && lc.uniform && this.teamLab && tr.team >= 0) {
          const dMine = this._labDist(lc.uniform.lab, this.teamLab[tr.team]);
          const dOther = this._labDist(lc.uniform.lab, this.teamLab[1 - tr.team]);
          if (dOther + 10.0 < dMine) return Infinity;
        }
        const iou = boxIou(tr._local, [lc.x1, lc.y1, lc.x2, lc.y2]);
        return dist3d - 0.45 * iou;
      }, 0.95);
      for (const [index, li] of pairs2) {
        const ti = rescueTracks[index];
        const tr = this.omniPlayerTracks[ti];
        const lc = rescueCands[li];
        matchedTr.add(ti);
        kalmanUpdate(tr, lc.wx, lc.wy, 0.16);
        tr._local = [lc.x1, lc.y1, lc.x2, lc.y2];
        tr.bbox = [r.sx + lc.x1, r.sy + lc.y1, r.sx + lc.x2, r.sy + lc.y2];
        tr.foot_uv = [r.sx + lc.footU, r.sy + lc.footV];
        if (lc.uniform) tr._uniform = lc.uniform;
        tr.conf = lc.sc;
        tr.holderConf = lc.holderConf || 0.0;
        tr.hits++;
        tr.lastSeenMs = nowMs;
        tr.miss = 0;
        tr.rescued = true;
        tr.coasted = false;
      }
    }

    // 4. Create new tracks for unmatched Stage-1 high-confidence detections
    for (let di = 0; di < highPlayers.length; di++) {
      if (matchedHi.has(di)) continue;
      const d = highPlayers[di];
      const team = sampledTeam[di];
      const newIdx = this.omniPlayerTracks.length;
      this.omniPlayerTracks.push({
        id: this._nextOmniTrackId++,
        x: d.x, y: d.y, vx: 0, vy: 0,
        pPos: 0.15, pCov: 0.0, pVel: 3.0,
        role: d.role,
        team,
        teamSamples: Number(reliableColor[di]),
        opposingSamples: 0,
        lastColorMs: hasFreshColor ? nowMs : -Infinity,
        uniformLab: reliableColor[di] ? d._uniform?.lab : null,
        height_m: d.height_m || (d.role === 'referee' ? 1.84 : 1.98),
        aspect: d.aspect || 0.42,
        holderConf: d.holderConf || 0.0,
        conf: d.conf,
        bbox: d.bbox,
        _local: d._local,
        _uniform: d._uniform || null,
        foot_uv: d.foot_uv,
        hits: 1,
        lastSeenMs: nowMs,
        miss: 0,
        rescued: false,
        coasted: false,
      });
      matchedTr.add(newIdx);
    }

    // 5. Keep occluded identities available for reassociation. Only render a brief prediction.
    const visible = [];
    const observed = [...matchedTr].map((index) => this.omniPlayerTracks[index]);
    this.omniPlayerTracks = this.omniPlayerTracks.filter((tr, index) => {
      if (matchedTr.has(index)) {
        visible.push(tr);
        return true;
      }
      tr.miss++;
      const insideCourt = Math.abs(tr.x) <= halfL - 0.15 && Math.abs(tr.y) <= halfW - 0.15;
      if (tr.hits < 3 || !insideCourt) return false;
      if (tr.miss > 1 || nowMs - tr.lastSeenMs > 180 || !cal.H) return true;
      const duplicate = observed.some((other) => other.role === tr.role
        && Math.hypot(other.x - tr.x, other.y - tr.y) < 0.34);
      if (duplicate) return true;
      // Project coasted 3D foot back to 2D so left 2D box and right 3D figure stay perfectly synchronized!
      const [fu, fv] = projectDistortedH(cal.H, tr.x, tr.y, cxEff, cyEff, invHalfWEff, kappa);
      if (!Number.isFinite(fu) || !Number.isFinite(fv) || fu < 10 || fu > effW - 10 || fv < 20 || fv > effH * 0.90) return true;
      const prevB = tr._local || [fu - 25, fv - 90, fu + 25, fv];
      const bw = Math.max(12, prevB[2] - prevB[0]);
      const bh = Math.max(24, prevB[3] - prevB[1]);
      const x1 = Math.max(0, fu - bw * 0.5), x2 = Math.min(effW, fu + bw * 0.5);
      const y1 = Math.max(0, fv - bh), y2 = Math.min(effH, fv);
      tr._local = [x1, y1, x2, y2];
      tr.bbox = [r.sx + x1, r.sy + y1, r.sx + x2, r.sy + y2];
      tr.foot_uv = [r.sx + fu, r.sy + fv];
      tr.holderConf = (tr.holderConf || 0) * 0.65;
      tr.coasted = true;
      visible.push(tr);
      return true;
    });

    // 6. Known teams have five slots each. Unclassified players can fill unoccupied slots.
    const k0 = [], k1 = [], unknown = [], refs = [];
    for (const tr of visible) {
      if (tr.role === 'referee') refs.push(tr);
      else if (tr.team < 0) unknown.push(tr);
      else if (tr.team === 1) k1.push(tr);
      else k0.push(tr);
    }
    const rankTrack = (a, b) => {
      if ((a.miss === 0) !== (b.miss === 0)) return a.miss - b.miss;
      if (Boolean(a.rescued) !== Boolean(b.rescued)) return a.rescued ? 1 : -1;
      return (b.conf + Math.min(0.3, b.hits * 0.03)) - (a.conf + Math.min(0.3, a.hits * 0.03));
    };
    k0.sort(rankTrack); k1.sort(rankTrack); unknown.sort(rankTrack); refs.sort(rankTrack);
    const kept = [...k0.slice(0, 5), ...k1.slice(0, 5)];
    kept.push(...unknown.slice(0, 10 - kept.length), ...refs.slice(0, 3));
    return kept.map((tr) => ({
      trackId: tr.id,
      x: tr.x,
      y: tr.y,
      vx: tr.vx,
      vy: tr.vy,
      height_m: tr.height_m,
      aspect: tr.aspect,
      role: tr.role,
      team: tr.team,
      holderConf: tr.holderConf,
      isBallHolder: false,
      bbox: tr.bbox,
      _local: tr._local,
      _uniform: tr._uniform,
      foot_uv: tr.foot_uv,
      conf: tr.conf,
      rescued: Boolean(tr.rescued),
      coasted: Boolean(tr.coasted),
    }));
  }

  _stepOmniPlayersOnBallStep(cal, spec, effW, effH, r, nowMs) {
    // Advance active player tracks smoothly at 30 FPS on BallStep frames using their Kalman velocities + updated H!
    if (!cal?.ok || !cal.H || !this.omniLastPlayers || this.omniLastPlayers.length === 0) {
      return this.omniLastPlayers || [];
    }
    const dtSec = this.lastPlayerStepMs != null
      ? Math.max(0, Math.min(0.25, (nowMs - this.lastPlayerStepMs) / 1000))
      : 0.033;
    this.lastPlayerStepMs = nowMs;
    const halfL = spec.length / 2, halfW = spec.width / 2;
    const cxEff = effW * 0.5, cyEff = effH * 0.5, invHalfWEff = 2.0 / Math.max(1, effW);
    const kappa = cal.kappa || 0.0;
    const damp = Math.exp(-1.6 * dtSec);

    const byId = new Map();
    for (const tr of this.omniPlayerTracks) {
      tr.x = Math.max(-halfL - 1.1, Math.min(halfL + 1.1, tr.x + tr.vx * dtSec));
      tr.y = Math.max(-halfW - 0.8, Math.min(halfW + 0.8, tr.y + tr.vy * dtSec));
      tr.vx *= damp;
      tr.vy *= damp;
      byId.set(tr.id, tr);
    }

    const stepped = [];
    for (const pl of this.omniLastPlayers) {
      const tr = pl.trackId != null ? byId.get(pl.trackId) : null;
      if (tr && nowMs - tr.lastSeenMs > 180) continue;
      const nx = tr ? tr.x : Math.max(-halfL - 1.1, Math.min(halfL + 1.1, pl.x + (pl.vx || 0) * dtSec));
      const ny = tr ? tr.y : Math.max(-halfW - 0.8, Math.min(halfW + 0.8, pl.y + (pl.vy || 0) * dtSec));
      const [fu, fv] = projectDistortedH(cal.H, nx, ny, cxEff, cyEff, invHalfWEff, kappa);
      let loc = pl._local;
      let bbox = pl.bbox;
      let footUv = pl.foot_uv;
      if (Number.isFinite(fu) && Number.isFinite(fv) && loc) {
        const bw = Math.max(12, loc[2] - loc[0]);
        const bh = Math.max(24, loc[3] - loc[1]);
        const x1 = Math.max(0, fu - bw * 0.5), x2 = Math.min(effW, fu + bw * 0.5);
        const y1 = Math.max(0, fv - bh), y2 = Math.min(effH, fv);
        loc = [x1, y1, x2, y2];
        bbox = [r.sx + x1, r.sy + y1, r.sx + x2, r.sy + y2];
        footUv = [r.sx + fu, r.sy + fv];
        if (tr) { tr._local = loc; tr.bbox = bbox; tr.foot_uv = footUv; }
      }
      stepped.push({
        ...pl,
        x: nx,
        y: ny,
        vx: tr ? tr.vx : (pl.vx || 0) * damp,
        vy: tr ? tr.vy : (pl.vy || 0) * damp,
        bbox,
        _local: loc,
        foot_uv: footUv,
      });
    }
    this.omniLastPlayers = stepped;
    return stepped;
  }

  _liftOmniBall3D(bxy, bvp, detBallCands, players, rimBoxes, cal, Hinv, spec, effW, effH, r, kappa, isBallStep = false, colorData = null, colorW = 0, colorH = 0, ballTopK = null, isExtBall = false) {
    const halfL = spec.length / 2, halfW = spec.width / 2;
    const cxEff = effW * 0.5, cyEff = effH * 0.5, invHalfWEff = 2.0 / Math.max(1, effW);
    const pClearBlur = (bvp[1] || 0) + (bvp[2] || 0);
    const pOcc = bvp[3] || 0;
    const pPresent = Math.max(0, 1.0 - (bvp[0] || 0));
    const activePlayers = players.filter((p) => p.role !== 'referee');
    for (const pl of players) pl.isBallHolder = false;
    const nowMs = performance.now();
    const prev = this.omniBallTrack;

    // Evaluate a 2D ball candidate -> strict court-gated 3D position (NEVER clamps crowd/scorebug/far-stands FPs!)
    const liftCandidate = (bu, bv, conf, src, isOcc = false, lowConf = false) => {
      const org = colorData ? this._ballOrangeScore(colorData, colorW, colorH, bu, bv, effW, effH) : 0.05;
      // 1. Check tight player torso/hands snap (avoids snapping high skip-passes onto background defenders!)
      const risingShot = Boolean(prev && !prev.possessed) || Boolean(prev && prev.u != null && (prev.v - bv) > 28);
      let bestH = null, bestHd = Infinity;
      for (const pl of activePlayers) {
        const [px1, py1, px2, py2] = pl._local;
        const pw = px2 - px1, ph = py2 - py1;
        if (bu >= px1 - pw * 0.42 && bu <= px2 + pw * 0.42 && bv >= py1 - ph * 0.22 && bv <= py2 + 8) {
          const aboveHead = bv < py1 + ph * 0.05;
          const dPrev = prev ? Math.hypot(pl.x - prev.x, pl.y - prev.y) : 99;
          if (aboveHead && (pl.holderConf || 0) < 0.18 && dPrev > 2.2) continue;
          // Don't let a rising shot / pass flying in front of a background defender steal possession onto them!
          if (risingShot && dPrev > 2.0 && (pl.holderConf || 0) < 0.28) continue;
          const d = Math.hypot(bu - (px1 + px2) * 0.5, bv - (py1 + ph * 0.42));
          if (d < bestHd) { bestHd = d; bestH = pl; }
        }
      }
      if (bestH) {
        const [px1, py1, px2, py2] = bestH._local;
        const pw = Math.max(8, px2 - px1);
        const relH = (py2 - bv) / Math.max(12, py2 - py1);
        const inHeadZone = relH >= 0.80 && relH <= 1.02 && Math.abs(bu - (px1 + px2) * 0.5) <= pw * 0.32;
        const z = Math.max(0.20, Math.min(3.4, relH * bestH.height_m));
        return { x: bestH.x, y: bestH.y, z, u: bu, v: bv, conf, src, occluded: isOcc, holder: bestH, nearObj: true, likelyStands: false, nearRim: false, inHeadZone, highArc: false, lowConf, org };
      }

      // 2. Check rim proximity (for shots / rebounds around the hoop!)
      const [uUnd, vUnd] = undistortPixelJS(bu, bv, cxEff, cyEff, invHalfWEff, kappa);
      for (const rb of rimBoxes) {
        if (Math.hypot(bu - rb.cx, bv - rb.cy) < effW * 0.055) {
          const pRim = this._projectRayToZ(cal, uUnd, vUnd, spec.rimHeight, Hinv);
          if (pRim) {
            const rx = pRim[0] >= 0 ? (halfL - spec.basketDist) : -(halfL - spec.basketDist);
            return { x: rx, y: 0, z: spec.rimHeight + 0.20, u: bu, v: bv, conf, src, occluded: isOcc, holder: null, nearObj: true, likelyStands: false, nearRim: true, inHeadZone: false, highArc: false, lowConf, org };
          }
        }
      }

      // 3. True 3D ray-plane intersection + vertical-court-plane high-arc rescue (works even above camera horizon dz >= 0!)
      const zEst = (prev && !prev.possessed) ? Math.max(1.2, Math.min(6.0, prev.z)) : 2.15;
      let p3 = this._projectRayToZ(cal, uUnd, vUnd, zEst, Hinv);
      let highArc = false;
      if (!p3 || Math.abs(p3[0]) > halfL + 0.65 || Math.abs(p3[1]) > halfW + 0.60) {
        // High-arcing 3pt shots near the top of the frame (v < 0.62) have nearly horizontal rays (dz ~ 0 or > 0):
        // intersect the vertical sideline plane Y = yTarget instead of horizontal Z-plane!
        if (bv < effH * 0.62) {
          const yTarget = prev ? (prev.y * 0.72) : 0.0;
          let rescued = this._projectRayToVerticalCourtPlane(cal, uUnd, vUnd, yTarget, halfL, halfW);
          if (!rescued) {
            rescued = this._projectRayToVerticalCourtPlane(cal, uUnd, vUnd, 0.0, halfL, halfW);
          }
          if (!rescued) {
            for (const zTry of [3.8, 5.0, 6.5, 8.0]) {
              const pArc = this._projectRayToZ(cal, uUnd, vUnd, zTry, Hinv);
              if (pArc && Math.abs(pArc[0]) <= halfL + 1.0 && Math.abs(pArc[1]) <= halfW + 1.0) {
                rescued = pArc;
                break;
              }
            }
          }
          if (rescued) {
            p3 = rescued;
            highArc = true;
          } else {
            return null;
          }
        } else {
          return null;
        }
      }
      const [wx, wy, wz] = p3;
      if (bv > effH * 0.83 && wy < -(halfW - 0.55)) return null;
      const [fx, fy] = projectH(Hinv, uUnd, vUnd);
      const likelyStands = highArc || !Number.isFinite(fx) || !Number.isFinite(fy) || Math.abs(fx) > halfL + 0.55 || Math.abs(fy) > halfW + 0.55;
      return { x: wx, y: wy, z: wz, u: bu, v: bv, conf, src, occluded: isOcc, holder: null, nearObj: false, likelyStands, nearRim: false, inHeadZone: false, highArc, lowConf, org };
    };

    const rawCands = [];
    const primarySrc = isExtBall ? 'ext_ball' : (isBallStep ? 'tmp_step' : 'tmp_full');
    const peakSrc = isExtBall ? 'ext_ball' : (isBallStep ? 'tmp_step' : 'tmp_peak');
    if (pClearBlur >= (isExtBall ? 0.26 : 0.38)) {
      const c = liftCandidate(bxy[0] * effW, bxy[1] * effH, pClearBlur, primarySrc, false, false);
      if (c) rawCands.push(c);
    } else if (pPresent >= 0.52 && pOcc >= 0.25) {
      const c = liftCandidate(bxy[0] * effW, bxy[1] * effH, pPresent * 0.85, 'tmp_occ', true, false);
      if (c && c.nearObj) rawCands.push(c);
    }
    // Multi-Hypothesis Top-5 local heatmap peaks: rescues real ball even when a rim/logo briefly outscores peak #1!
    if (ballTopK && ballTopK.length >= 3) {
      const kCount = Math.floor(ballTopK.length / 3);
      for (let ki = 0; ki < kCount; ki++) {
        const px = ballTopK[ki * 3], py = ballTopK[ki * 3 + 1], pp = ballTopK[ki * 3 + 2];
        if (!Number.isFinite(pp) || pp < (isExtBall ? 0.18 : 0.10)) continue;
        const pu = px * effW, pv = py * effH;
        // Skip duplicate right on top of primary ball_xy candidate
        if (rawCands.length > 0 && Math.hypot(pu - rawCands[0].u, pv - rawCands[0].v) < 18) continue;
        const lowConf = pp < 0.28;
        const c = liftCandidate(pu, pv, Math.min(0.95, pp), peakSrc, false, lowConf);
        if (!c) continue;
        if (lowConf) {
          // Secondary low-confidence peaks only rescue continuity near the tracked ball or a confident ball-holder!
          const nearPrev = prev && (Math.hypot(c.x - prev.x, c.y - prev.y) <= 2.4 || (prev.u != null && Math.hypot(c.u - prev.u, c.v - prev.v) <= 95));
          const onHolder = Boolean(c.holder && (c.holder.holderConf || 0) >= 0.16);
          if (!nearPrev && !onHolder) continue;
        }
        rawCands.push(c);
      }
    }
    if (detBallCands && detBallCands.length > 0) {
      for (const db of detBallCands) {
        const lowConf = db.sc < 0.30;
        const c = liftCandidate(db.u, db.v, db.sc, 'det', false, lowConf);
        if (!c) continue;
        if (lowConf) {
          // Local proximity-boosted DET (0.16..0.30): ONLY keep near the currently tracked ball/holder!
          if (!prev) continue;
          const d3p = Math.hypot(c.x - prev.x, c.y - prev.y);
          const d2p = (prev.u != null) ? Math.hypot(c.u - prev.u, c.v - prev.v) : 999;
          if (d3p > 2.0 && d2p > 85) continue;
        }
        rawCands.push(c);
      }
    }

    // Cross-head consensus (visible DET + visible TMP within 55px; tmp_occ never grants consensus!)
    const isVisTmp = (x) => x.src !== 'det' && x.src !== 'tmp_occ';
    for (const c of rawCands) {
      c.hasConsensus = false;
      c.detConf = c.src === 'det' ? c.conf : 0;
      c.tmpConf = isVisTmp(c) ? c.conf : 0;
      for (const o of rawCands) {
        const pairOk = (c.src === 'det' && isVisTmp(o)) || (isVisTmp(c) && o.src === 'det');
        if (o !== c && pairOk && Math.hypot(o.u - c.u, o.v - c.v) < 55) {
          c.hasConsensus = true;
          if (o.src === 'det') c.detConf = Math.max(c.detConf, o.conf);
          else c.tmpConf = Math.max(c.tmpConf, o.conf);
        }
      }
    }
    const maxHolderOnCourt = activePlayers.reduce((m, p) => Math.max(m, p.holderConf || 0), 0);
    const cands = rawCands.filter((c) => {
      const strongExt = Boolean(isExtBall && c.src === 'ext_ball' && c.conf >= 0.55);
      // Block bald-head / scalp-zone single-head FPs (e.g. low-conf DET firing on a player's head without TMP consensus)
      if (!strongExt && c.holder && c.inHeadZone && !c.hasConsensus && c.conf < 0.55) return false;
      if (c.likelyStands && !c.holder && !c.nearRim) {
        // Allow genuine high-arcing shots in mid-air when BOTH heads agree strongly, ball is already in flight,
        // or pretrained MonoTrack/WASB sees a clean high-arc shot!
        const strongAirConsensus = c.hasConsensus && c.detConf >= 0.45 && c.tmpConf >= 0.70;
        const alreadyInFlight = Boolean(prev && !prev.possessed && (c.hasConsensus || c.tmpConf >= 0.60));
        const nearPrevAir = Boolean(c.highArc && c.tmpConf >= 0.55 && prev && prev.u != null && Math.hypot(c.u - prev.u, c.v - prev.v) < effW * 0.25);
        const extHighArc = Boolean(isExtBall && c.src === 'ext_ball' && (c.conf >= 0.50 || ((c.highArc || c.v < effH * 0.58) && c.conf >= 0.32)));
        if (!strongAirConsensus && !alreadyInFlight && !nearPrevAir && !extHighArc) return false;
      }
      // Reject static orange-rim false locks when no shot was approaching the rim and a player holds the ball!
      if (c.nearRim) {
        if (c.src === 'det' && !c.hasConsensus) return false;
        const shotNearRim = prev && (Math.hypot(prev.x - c.x, prev.y - c.y) < 3.6 || (!prev.possessed && prev.z > 2.0));
        if (!shotNearRim && maxHolderOnCourt >= 0.16 && !(isExtBall && c.tmpConf >= 0.65)) return false;
      }
      if (c.src === 'tmp_step' && prev && Math.hypot(c.x - prev.x, c.y - prev.y) > 1.8) return false;
      return true;
    });

    // Score candidates with cross-head consensus, 3D ballistic parabola continuity, and strict physical speed bounds!
    const dtSec = prev ? Math.max(0.02, Math.min(0.40, (nowMs - (prev.lastSeenMs || nowMs)) / 1000)) : 0.033;
    const lostMs = prev ? (nowMs - (prev.lastSeenMs || nowMs)) : 9999;
    const maxPhysStep = lostMs < 200 ? Math.min(3.8, 1.5 + 20.0 * dtSec) : (1.8 + 20.0 * dtSec);
    // 3D ballistic kinematic prediction (HELD -> follows handler velocity; IN_FLIGHT -> parabolic gravity arc!)
    let predX = prev ? prev.x : 0, predY = prev ? prev.y : 0, predZ = prev ? prev.z : 1.5;
    if (prev) {
      if (prev.possessed) {
        predX = prev.x + (prev.holderVx || 0) * Math.min(1.5, dtSec * 30.0);
        predY = prev.y + (prev.holderVy || 0) * Math.min(1.5, dtSec * 30.0);
        predZ = prev.z;
      } else {
        predX = prev.x + (prev.vx || 0) * dtSec;
        predY = prev.y + (prev.vy || 0) * dtSec;
        predZ = Math.max(0.2, prev.z + (prev.vz || 0) * dtSec - 0.5 * 9.81 * dtSec * dtSec);
      }
    }

    let chosen = null;
    let distantCand = null;
    if (cands.length > 0 && Hinv) {
      let bestScore = -1e9;
      let bestDistScore = -1e9;
      for (const c of cands) {
        let sc = c.conf;
        if (c.src === 'ext_ball') sc += 0.35;
        if (c.nearObj) sc += 0.24;
        if (c.holder) sc += 0.28 * (c.holder.holderConf || 0);
        if (c.hasConsensus) sc += 0.55;
        if (c.org >= 0.05) sc += 0.14;
        if (prev) {
          const d3 = Math.hypot(c.x - prev.x, c.y - prev.y);
          const d3Pred = Math.hypot(c.x - predX, c.y - predY);
          const d2 = (prev.u != null) ? Math.hypot(c.u - prev.u, c.v - prev.v) : 999;
          // While ball is actively held by a recently confirmed player, block 1-frame weak jumps (>2.2m) onto a DIFFERENT player!
          // (NEVER block pretrained MonoTrack/WASB high-confidence pass/shot detections!)
          const staleOrOccPrev = lostMs > 280 || Boolean(prev.occluded);
          const strongExtPass = Boolean(isExtBall && c.src === 'ext_ball' && (c.conf >= 0.52 || ((c.highArc || c.v < effH * 0.58) && c.conf >= 0.35)));
          const strongJumpConsensus = strongExtPass || (c.hasConsensus && c.detConf >= 0.40 && c.tmpConf >= 0.50);
          const weakHolderJump = prev.possessed && !staleOrOccPrev && c.holder && d3 > 2.2 && !strongJumpConsensus;
          const highArcConsensus = Boolean((c.highArc || (isExtBall && c.v < effH * 0.58)) && (strongExtPass || (c.hasConsensus && c.detConf >= 0.45 && c.tmpConf >= 0.80) || (c.tmpConf >= 0.55 && d2 <= 220)));
          const extD2Gate = (isExtBall && c.src === 'ext_ball' && c.conf >= 0.52) ? 380 : (strongExtPass ? 220 : 75);
          const inRange = !weakHolderJump && (Math.min(d3, d3Pred) <= maxPhysStep || d2 <= extD2Gate || highArcConsensus);
          if (!inRange) {
            if (c.lowConf || c.src === 'tmp_step') continue;
            const pen = (!strongExtPass && c.org < 0.01 && c.detConf < 0.62) ? -0.25 : 0.0;
            if (sc + pen > bestDistScore) { bestDistScore = sc + pen; distantCand = c; }
            continue;
          } else {
            sc += 0.45 * Math.max(0, 1.0 - Math.min(d3, d3Pred) / Math.max(0.5, maxPhysStep));
            // Bonus for matching 3D parabolic flight height during passes/shots
            if (!prev.possessed && Math.abs(c.z - predZ) < 0.9) sc += 0.12;
          }
        }
        if (sc > bestScore) { bestScore = sc; chosen = c; }
      }
      if (chosen && bestScore < 0.34) chosen = null;
    }

    // Static background false-positive guard BEFORE pending confirmation so a frozen off-player object never blocks real re-lock!
    if (chosen && !chosen.holder && !(isExtBall && chosen.src === 'ext_ball' && chosen.conf >= 0.70)) {
      const st = this.omniBallStaticSince;
      if (st && Math.hypot(chosen.x - st.x, chosen.y - st.y) < 0.55) {
        if ((nowMs - st.ts) > 900 && !chosen.hasConsensus) {
          chosen = null;
        }
      } else {
        this.omniBallStaticSince = { x: chosen.x, y: chosen.y, ts: nowMs };
      }
    } else if (chosen) {
      this.omniBallStaticSince = null;
    }

    // Multi-frame confirmation for distant transitions (MonoTrack/WASB re-locks in 1-2 frames; legacy Omni requires 3-5!)
    if (!chosen && (isExtBall || !isBallStep) && distantCand && distantCand.conf >= 0.45) {
      if (isExtBall && distantCand.src === 'ext_ball' && distantCand.conf >= 0.80 && (lostMs > 120 || !prev?.possessed)) {
        chosen = distantCand;
        this.omniBallPending = null;
      } else {
        const pend = this.omniBallPending;
        const strongPair = (isExtBall && distantCand.src === 'ext_ball' && distantCand.conf >= 0.65)
          || (distantCand.detConf >= 0.62 && distantCand.tmpConf >= 0.88);
        if (pend && (nowMs - pend.ts) < 280 && Math.hypot(distantCand.x - pend.x, distantCand.y - pend.y) < 3.2) {
          pend.hits++;
          if (strongPair) pend.strongHits++;
          pend.x = distantCand.x; pend.y = distantCand.y; pend.z = distantCand.z; pend.ts = nowMs;
          const spanMs = nowMs - pend.firstTs;
          let okConfirm = false;
          if (isExtBall && distantCand.src === 'ext_ball') {
            okConfirm = pend.strongHits >= 2 || pend.hits >= 2;
          } else if (lostMs < 350) {
            const needHits = (distantCand.org < 0.01 && distantCand.detConf < 0.62) ? 6 : 5;
            okConfirm = (pend.strongHits >= 3 && spanMs >= 90) || (pend.hits >= needHits && spanMs >= 150);
          } else {
            okConfirm = (pend.strongHits >= 2) || (pend.hits >= 3 && spanMs >= 60);
          }
          if (okConfirm) {
            chosen = distantCand;
            this.omniBallPending = null;
          }
        } else {
          this.omniBallPending = {
            x: distantCand.x, y: distantCand.y, z: distantCand.z,
            hits: 1, strongHits: strongPair ? 1 : 0, firstTs: nowMs, ts: nowMs,
          };
        }
      }
    } else if (chosen) {
      this.omniBallPending = null;
    }

    // Fallback: sticky occluded possession carry (short 750ms for MonoTrack/WASB; up to 5.0s for legacy Omni) or parabolic bridge
    if (!chosen) {
      this.lastBallChosenInfo = null;
      const tr = this.omniBallTrack;
      const maxStickyMs = isExtBall ? 750 : 5000;
      let topHolderPl = null;
      if (!isExtBall) {
        for (const pl of activePlayers) {
          if ((pl.holderConf || 0) >= 0.45 && (!topHolderPl || pl.holderConf > topHolderPl.holderConf)) {
            topHolderPl = pl;
          }
        }
      }
      if (tr && Hinv) {
        tr.missed++;
        const lostM = nowMs - (tr.lastSeenMs || nowMs);
        const stepDt = Math.max(0.016, Math.min(0.10, (nowMs - (tr.lastUpdateMs || nowMs)) / 1000));
        tr.lastUpdateMs = nowMs;
        if (tr.possessed && lostM <= maxStickyMs) {
          const predHX = tr.holderX + (tr.holderVx || 0);
          const predHY = tr.holderY + (tr.holderVy || 0);
          // Stay glued to the ACTUAL ball-handler (tight 1.85m radius, mild holderConf bonus so off-ball screeners never steal carry!)
          let bestPl = null, bestS = 1.85;
          for (const pl of activePlayers) {
            const d = Math.hypot(pl.x - predHX, pl.y - predHY);
            const teamBonus = tr.holderTeam < 0 || pl.team < 0 ? 0 : (pl.team === tr.holderTeam ? -0.28 : 0.35);
            const holderBonus = -0.18 * (pl.holderConf || 0);
            if (d < 1.85 && (d + teamBonus + holderBonus) < bestS) {
              bestS = d + teamBonus + holderBonus;
              bestPl = pl;
            }
          }
          if (bestPl) {
            tr.holderVx = Math.max(-0.8, Math.min(0.8, (bestPl.x - tr.holderX) * 0.45 + (tr.holderVx || 0) * 0.55));
            tr.holderVy = Math.max(-0.8, Math.min(0.8, (bestPl.y - tr.holderY) * 0.45 + (tr.holderVy || 0) * 0.55));
            tr.holderX = bestPl.x; tr.holderY = bestPl.y; tr.holderMiss = 0;
            tr.x = tr.x * 0.35 + bestPl.x * 0.65;
            tr.y = tr.y * 0.35 + bestPl.y * 0.65;
            tr.z = tr.z * 0.65 + 1.05 * 0.35;
            this.omniBallSmooth = { x: tr.x, y: tr.y, z: tr.z };
            const [pbx1, pby1, pbx2, pby2] = bestPl.bbox || [0, 0, 0, 0];
            const estUv = bestPl.bbox ? [(pbx1 + pbx2) * 0.5, pby1 + (pby2 - pby1) * 0.42] : null;
            if (estUv) { tr.u = estUv[0] - r.sx; tr.v = estUv[1] - r.sy; }
            bestPl.isBallHolder = true;
            return { x: tr.x, y: tr.y, z: tr.z, uv: estUv, conf: Math.max(0.28, pPresent), occluded: true };
          }
          tr.holderMiss = (tr.holderMiss || 0) + 1;
          if (tr.holderMiss <= 6) {
            tr.holderX += (tr.holderVx || 0) * 0.5;
            tr.holderY += (tr.holderVy || 0) * 0.5;
            tr.holderVx = (tr.holderVx || 0) * 0.7;
            tr.holderVy = (tr.holderVy || 0) * 0.7;
            tr.x = tr.holderX; tr.y = tr.holderY;
            return { x: tr.x, y: tr.y, z: tr.z, uv: null, conf: 0.25, occluded: true };
          }
        }
        // Parabolic gravity-assisted flight bridge during brief mid-air occlusions (<= 260ms with parabola, <= 220ms otherwise)
        const maxFlightBridgeMs = tr.hasParabola ? 260 : 220;
        if (!tr.possessed && lostM <= maxFlightBridgeMs) {
          const gScale = tr.hasParabola ? 0.90 : 0.45;
          tr.vz = Math.max(-7.5, (tr.vz || 0) - 9.81 * stepDt * gScale);
          tr.x = Math.max(-halfL, Math.min(halfL, tr.x + (tr.vx || 0) * stepDt));
          tr.y = Math.max(-halfW, Math.min(halfW, tr.y + (tr.vy || 0) * stepDt));
          tr.z = Math.max(0.20, Math.min(8.5, tr.z + (tr.vz || 0) * stepDt));
          const xyDamp = tr.hasParabola ? 0.97 : 0.90;
          tr.vx *= xyDamp; tr.vy *= xyDamp;
          this.omniBallSmooth = { x: tr.x, y: tr.y, z: tr.z };
          const projUv = this._projectWorldToPixel(cal, tr.x, tr.y, tr.z, cxEff, cyEff, invHalfWEff, kappa);
          const estUv = (projUv && projUv[0] >= 0 && projUv[0] <= effW && projUv[1] >= 0 && projUv[1] <= effH)
            ? [r.sx + projUv[0], r.sy + projUv[1]]
            : null;
          if (projUv) { tr.u = projUv[0]; tr.v = projUv[1]; }
          return { x: tr.x, y: tr.y, z: tr.z, uv: estUv, conf: 0.35, occluded: true };
        }
        if (lostM > 5000) this.omniBallTrack = null;
      } else if (topHolderPl) {
        const [pbx1, pby1, pbx2, pby2] = topHolderPl.bbox || [0, 0, 0, 0];
        const estUv = topHolderPl.bbox ? [(pbx1 + pbx2) * 0.5, pby1 + (pby2 - pby1) * 0.42] : null;
        topHolderPl.isBallHolder = true;
        return { x: topHolderPl.x, y: topHolderPl.y, z: 1.05, uv: estUv, conf: topHolderPl.holderConf, occluded: true };
      }
      return null;
    }

    let wx = chosen.x, wy = chosen.y, zEst = chosen.holder ? Math.max(0.22, Math.min(2.40, chosen.z)) : Math.max(0.16, Math.min(8.5, chosen.z));
    const snappedHolder = chosen.holder;
    const tNowSec = nowMs / 1000;
    let paraFit = null;
    if (snappedHolder || chosen.nearRim || chosen.occluded) {
      this.omniBallArc = [];
    } else {
      const lastArc = this.omniBallArc.length > 0 ? this.omniBallArc[this.omniBallArc.length - 1] : null;
      if (lastArc && ((tNowSec - lastArc.t) > 0.35 || Math.hypot(wx - lastArc.x, wy - lastArc.y) > 4.5)) {
        this.omniBallArc = [];
      }
      this.omniBallArc.push({ t: tNowSec, x: wx, y: wy, z: zEst, w: Math.max(0.35, chosen.conf) });
      if (this.omniBallArc.length > 6) this.omniBallArc.shift();
      paraFit = this._fitBallParabola(this.omniBallArc, tNowSec);
      if (paraFit) {
        const pxC = Math.max(-halfL - 0.4, Math.min(halfL + 0.4, paraFit.x0));
        const pyC = Math.max(-halfW - 0.3, Math.min(halfW + 0.3, paraFit.y0));
        wx = pxC * 0.52 + wx * 0.48;
        wy = pyC * 0.52 + wy * 0.48;
        zEst = paraFit.z0 * 0.52 + zEst * 0.48;
      }
    }
    if (!paraFit && this.omniBallSmooth && Math.hypot(wx - this.omniBallSmooth.x, wy - this.omniBallSmooth.y) < 4.5) {
      wx = this.omniBallSmooth.x * 0.30 + wx * 0.70;
      wy = this.omniBallSmooth.y * 0.30 + wy * 0.70;
      zEst = this.omniBallSmooth.z * 0.30 + zEst * 0.70;
    }
    this.omniBallSmooth = { x: wx, y: wy, z: zEst };

    if (snappedHolder) snappedHolder.isBallHolder = true;
    const dtV = prev ? Math.max(0.02, Math.min(0.25, (nowMs - (prev.lastUpdateMs || nowMs)) / 1000)) : 0.033;
    // Never differentiate across a discontinuous player-snap <-> ray-plane lifting transition!
    const sameLiftMode = Boolean(prev && (prev.possessed === Boolean(snappedHolder)));
    const rawVx = sameLiftMode ? Math.max(-14, Math.min(14, (wx - prev.x) / dtV)) : 0;
    const rawVy = sameLiftMode ? Math.max(-14, Math.min(14, (wy - prev.y) / dtV)) : 0;
    const rawVz = sameLiftMode ? Math.max(-8, Math.min(8, (zEst - prev.z) / dtV)) : 0;
    const vx = paraFit ? paraFit.vx : (sameLiftMode ? rawVx * 0.45 + (prev.vx || 0) * 0.55 : 0);
    const vy = paraFit ? paraFit.vy : (sameLiftMode ? rawVy * 0.45 + (prev.vy || 0) * 0.55 : 0);
    const vz = paraFit ? paraFit.vz : (sameLiftMode ? rawVz * 0.45 + (prev.vz || 0) * 0.55 : 0);
    this.omniBallTrack = {
      x: wx, y: wy, z: zEst, u: chosen.u, v: chosen.v, vx, vy, vz,
      hasParabola: Boolean(paraFit),
      possessed: Boolean(snappedHolder),
      occluded: Boolean(chosen.occluded),
      holderX: snappedHolder ? snappedHolder.x : (prev ? prev.holderX : wx),
      holderY: snappedHolder ? snappedHolder.y : (prev ? prev.holderY : wy),
      holderVx: (snappedHolder && prev) ? Math.max(-0.8, Math.min(0.8, (snappedHolder.x - prev.holderX) * 0.45 + (prev.holderVx || 0) * 0.55)) : 0,
      holderVy: (snappedHolder && prev) ? Math.max(-0.8, Math.min(0.8, (snappedHolder.y - prev.holderY) * 0.45 + (prev.holderVy || 0) * 0.55)) : 0,
      holderTeam: snappedHolder ? snappedHolder.team : (prev ? prev.holderTeam : -1),
      holderMiss: 0,
      lastSeenMs: chosen.occluded ? (prev ? prev.lastSeenMs : nowMs) : nowMs,
      lastUpdateMs: nowMs,
      missed: 0,
    };
    this.lastBallChosenInfo = {
      u: chosen.u,
      v: chosen.v,
      conf: chosen.conf,
      hasConsensus: Boolean(chosen.hasConsensus),
      holder: snappedHolder || null,
      occluded: Boolean(chosen.occluded),
    };
    return { x: wx, y: wy, z: zEst, uv: [r.sx + chosen.u, r.sy + chosen.v], conf: chosen.conf, occluded: chosen.occluded };
  }

  async _refineBallWithLifter3D(ballRes, players, cal, spec, effW, effH, r, kappa, nowMs) {
    // Runs the trained Temporal Geometric 3D Ball Lifter (~0.25ms WASM) to lift visible 2D ball rays
    // into true court-normalized 3D (x, y, z) — fixing mid-air 3pt shot & skip-pass depth/height placement!
    if (!this.ball3dSession || !cal?.ok || !cal.K || !cal.R || !cal.t) return ballRes;
    const f = cal.K[0][0], cx = cal.K[0][2], cy = cal.K[1][2];
    const R = cal.R, t = cal.t;
    const Cx = -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]);
    const Cy = -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]);
    const Cz = -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]);
    const camPos = [Cx, Cy, Cz];
    const camNorm = Math.hypot(Cx, Cy, Cz);
    if (!Number.isFinite(camNorm) || camNorm < 2.0) return ballRes;

    const info = this.lastBallChosenInfo;
    const visFlag = (info && !info.occluded && Number.isFinite(info.u) && Number.isFinite(info.v)) ? 1.0 : 0.0;
    let rayDir = null;
    if (visFlag > 0.5) {
      const cxEff = effW * 0.5, cyEff = effH * 0.5, invHalfWEff = 2.0 / Math.max(1, effW);
      const [uUnd, vUnd] = undistortPixelJS(info.u, info.v, cxEff, cyEff, invHalfWEff, kappa);
      const xc = (uUnd - cx) / f, yc = (vUnd - cy) / f, zc = 1.0;
      const dx = R[0][0] * xc + R[1][0] * yc + R[2][0] * zc;
      const dy = R[0][1] * xc + R[1][1] * yc + R[2][1] * zc;
      const dz = R[0][2] * xc + R[1][2] * yc + R[2][2] * zc;
      const nrm = Math.hypot(dx, dy, dz);
      if (nrm > 1e-6) rayDir = [dx / nrm, dy / nrm, dz / nrm];
    }

    const dtSec = this.ball3dLastMs > 0
      ? Math.max(0.008, Math.min(0.20, (nowMs - this.ball3dLastMs) / 1000))
      : 0.0333333;
    this.ball3dLastMs = nowMs;
    const lastXY = this.omniBallTrack ? [this.omniBallTrack.x, this.omniBallTrack.y] : null;
    const frameFeat = buildBall3DFrameFeaturesJS(
      camPos, rayDir, visFlag,
      info ? info.conf : 0.0,
      info && info.hasConsensus ? 1.0 : 0.0,
      dtSec, players, spec, lastXY
    );

    const res3d = this.ball3dSession.step(frameFeat);
    if (!res3d) return ballRes;
    const lamRatio = res3d.lamRatio;
    const predState = BALL3D_STATES[res3d.stateIdx] || 'held';
    this.ball3dState = predState;

    const halfL = spec.length * 0.5, halfW = spec.width * 0.5;
    const clamp = (v, lo, hi) => (v < lo ? lo : (v > hi ? hi : v));
    const dirX = clamp(res3d.xyzNorm[0] * halfL, -halfL - 0.6, halfL + 0.6);
    const dirY = clamp(res3d.xyzNorm[1] * halfW, -halfW - 0.5, halfW + 0.5);
    const dirZ = clamp(res3d.xyzNorm[2] * BALL3D_Z_SCALE, 0.14, 8.0);

    if (visFlag > 0.5 && rayDir && ballRes) {
      const lamM = Math.max(2.0, lamRatio * camNorm);
      let rx = clamp(Cx + lamM * rayDir[0], -halfL - 0.65, halfL + 0.65);
      let ry = clamp(Cy + lamM * rayDir[1], -halfW - 0.55, halfW + 0.55);
      let rz = clamp(Cz + lamM * rayDir[2], 0.14, 8.0);

      // 1. Learned 3D Ray-vs-Direct Consistency Gate & Fusion:
      //    When a single-frame 2D outlier ray jumps away from the 32-frame temporal xyz_direct trajectory,
      //    ramp smoothly toward xyz_direct instead of letting the 3D ball teleport across the court!
      const rayDirDiff = Math.hypot(rx - dirX, ry - dirY, rz - dirZ);
      let wDir = 0.28;
      if (rayDirDiff > 2.6) {
        wDir = 0.85;
      } else if (rayDirDiff > 1.2) {
        wDir = 0.28 + 0.52 * ((rayDirDiff - 1.2) / 1.4);
      }
      rx = rx * (1.0 - wDir) + dirX * wDir;
      ry = ry * (1.0 - wDir) + dirY * wDir;
      rz = rz * (1.0 - wDir) + dirZ * wDir;

      // 2. Only anchor to a detected holder if the 3D model ACTUALLY places the ball near that player
      //    (prevents background defenders from hijacking a soaring 3pt shot or skip pass!)
      const holder = info?.holder || null;
      const inFlightPred = (predState === 'pass' || predState === 'shot' || predState === 'loose');
      if (holder) {
        const dHolder = Math.hypot(rx - holder.x, ry - holder.y);
        if (!inFlightPred && dHolder < 1.25 && rz < (holder.height_m || 1.98) + 0.35) {
          rx = holder.x * 0.55 + rx * 0.45;
          ry = holder.y * 0.55 + ry * 0.45;
          rz = clamp(rz * 0.65 + ballRes.z * 0.35, 0.18, 2.6);
        } else if (dHolder >= 1.5 || rz > (holder.height_m || 1.98) + 0.40) {
          holder.isBallHolder = false;
        }
      }

      // 3. Adaptive 3D One-Euro Smoother + Physical Velocity-Clamp (kills single-frame ball teleports!)
      if (this.omniBallSmooth) {
        const dxS = rx - this.omniBallSmooth.x;
        const dyS = ry - this.omniBallSmooth.y;
        const dzS = rz - this.omniBallSmooth.z;
        const step3 = Math.hypot(dxS, dyS, dzS);
        const maxPhysStep = 0.85 + 18.0 * dtSec; // ~1.45m @ 30fps, ~2.65m @ 10fps, ~4.45m @ 5fps
        if (step3 > maxPhysStep) {
          // Slew-rate clamp impossible single-frame jumps (real passes/cuts still converge in 2-3 frames!)
          const sc = maxPhysStep / step3;
          rx = this.omniBallSmooth.x + dxS * sc;
          ry = this.omniBallSmooth.y + dyS * sc;
          rz = this.omniBallSmooth.z + dzS * sc;
        } else {
          // One-Euro adaptive alpha: firm damping on small jitter (0.42), crisp zero-lag on fast passes/shots (0.86)
          const tSpd = clamp((step3 - 0.12) / 0.85, 0.0, 1.0);
          const alpha = 0.42 + 0.44 * tSpd;
          rx = this.omniBallSmooth.x * (1.0 - alpha) + rx * alpha;
          ry = this.omniBallSmooth.y * (1.0 - alpha) + ry * alpha;
          rz = this.omniBallSmooth.z * (1.0 - alpha) + rz * alpha;
        }
      }
      const prevSmooth = this.omniBallSmooth;
      this.omniBallSmooth = { x: rx, y: ry, z: rz };
      if (this.omniBallTrack) {
        if (prevSmooth && dtSec >= 0.012 && !this.omniBallTrack.possessed) {
          const rvx = clamp((rx - prevSmooth.x) / dtSec, -15, 15);
          const rvy = clamp((ry - prevSmooth.y) / dtSec, -15, 15);
          const rvz = clamp((rz - prevSmooth.z) / dtSec, -10, 10);
          this.omniBallTrack.vx = (this.omniBallTrack.vx || 0) * 0.4 + rvx * 0.6;
          this.omniBallTrack.vy = (this.omniBallTrack.vy || 0) * 0.4 + rvy * 0.6;
          this.omniBallTrack.vz = (this.omniBallTrack.vz || 0) * 0.4 + rvz * 0.6;
        }
        this.omniBallTrack.x = rx;
        this.omniBallTrack.y = ry;
        this.omniBallTrack.z = rz;
      }
      return { ...ballRes, x: rx, y: ry, z: rz, state3d: predState };
    }

    // Occluded / missing 2D ray: use smooth temporal xyz_direct prediction with physical velocity clamp!
    if (ballRes && ballRes.occluded) {
      const wDirOcc = !this.omniBallTrack?.possessed ? 0.72 : 0.35;
      let bx = ballRes.x * (1.0 - wDirOcc) + dirX * wDirOcc;
      let by = ballRes.y * (1.0 - wDirOcc) + dirY * wDirOcc;
      let bz = ballRes.z * (1.0 - wDirOcc) + dirZ * wDirOcc;
      if (this.omniBallSmooth) {
        const dxS = bx - this.omniBallSmooth.x, dyS = by - this.omniBallSmooth.y, dzS = bz - this.omniBallSmooth.z;
        const step3 = Math.hypot(dxS, dyS, dzS);
        const maxStep = 0.75 + 15.0 * dtSec;
        if (step3 > maxStep) {
          const sc = maxStep / step3;
          bx = this.omniBallSmooth.x + dxS * sc;
          by = this.omniBallSmooth.y + dyS * sc;
          bz = this.omniBallSmooth.z + dzS * sc;
        } else {
          bx = this.omniBallSmooth.x * 0.45 + bx * 0.55;
          by = this.omniBallSmooth.y * 0.45 + by * 0.55;
          bz = this.omniBallSmooth.z * 0.45 + bz * 0.55;
        }
      }
      this.omniBallSmooth = { x: bx, y: by, z: bz };
      return { ...ballRes, x: bx, y: by, z: bz, state3d: predState };
    }
    return ballRes ? { ...ballRes, state3d: predState } : null;
  }

  _getVideoFrameId(sourceEl) {
    // Track exact decoded video frame presentation via requestVideoFrameCallback so running >30 FPS
    // on a 29.97 FPS video NEVER pushes duplicate frames into MonoTrack's 3-frame temporal ring!
    if (!sourceEl || sourceEl.tagName !== 'VIDEO') return -1;
    if (typeof sourceEl.requestVideoFrameCallback === 'function') {
      if (!sourceEl._rvfcAttached) {
        sourceEl._rvfcAttached = true;
        sourceEl._rvfcId = 0;
        const onFrame = (_now, meta) => {
          sourceEl._rvfcId = (meta && typeof meta.presentedFrames === 'number')
            ? meta.presentedFrames
            : (sourceEl._rvfcId + 1);
          sourceEl.requestVideoFrameCallback(onFrame);
        };
        sourceEl.requestVideoFrameCallback(onFrame);
      }
      return sourceEl._rvfcId;
    }
    return -1;
  }

  async _runOmniWithCpuTensors(index) {
    const Tensor = this.ort.Tensor;
    const fH = Math.floor(this.courtH / 4), fW = Math.floor(this.courtW / 4);
    const imageDims = [1, 3, this.courtH, this.courtW];
    const feeds = { pixel_values: new Tensor('float32', this.courtBuf, imageDims) };
    if (this.omniFeat1Cpu) {
      feeds.prev_feat_1 = new Tensor('float32', this.omniFeat1Cpu, [1, 32, fH, fW]);
      feeds.prev_feat_2 = new Tensor('float32', this.omniFeat2Cpu, [1, 32, fH, fW]);
    }
    if (this.omniMemCpu) {
      feeds.prev_mem = new Tensor('float32', this.omniMemCpu, [1, 32, Math.floor(fH / 2), Math.floor(fW / 2)]);
    }
    if (this.omniPix1Cpu && this.omniPix2Cpu) {
      if (!this.omniRingPrimed) {
        this.omniPix1Cpu.set(this.courtBuf);
        this.omniPix2Cpu.set(this.courtBuf);
      }
      feeds.prev_pixel_1 = new Tensor('float32', this.omniPix1Cpu, imageDims);
      feeds.prev_pixel_2 = new Tensor('float32', this.omniPix2Cpu, imageDims);
    }
    const out = await this.courtSession.run(feeds);
    if (this.omniFeat1Cpu && out.curr_feat) {
      const features = await out.curr_feat.getData();
      this.omniFeat2Cpu.set(this.omniRingPrimed ? this.omniFeat1Cpu : features);
      this.omniFeat1Cpu.set(features);
    }
    if (this.omniPix1Cpu && this.omniPix2Cpu) {
      this.omniPix2Cpu.set(this.omniPix1Cpu);
      this.omniPix1Cpu.set(this.courtBuf);
    }
    if (this.omniMemCpu && out.curr_mem && (!this.omniRingPrimed || index % 10 === 0)) {
      this.omniMemCpu.set(await out.curr_mem.getData());
    }
    this.omniRingPrimed = true;
    return out;
  }

  async _runOmniFrame(sourceEl, origW, origH, league, runPlayers, roiPx, stride, runBall, mediaTime) {
    // Detect <video loop> wrap-around (backward jump in currentTime) and cleanly reset all temporal ring buffers!
    let loopedVideo = false;
    if (sourceEl && sourceEl.tagName === 'VIDEO' && Number.isFinite(sourceEl.currentTime)) {
      const vt = sourceEl.currentTime;
      if (this.lastVideoTimeSec >= 0 && vt + 0.25 < this.lastVideoTimeSec) {
        this.resetTracking();
        loopedVideo = true;
      }
      this.lastVideoTimeSec = vt;
    }
    // Capture video timestamp & decoded frame ID BEFORE incrementing frameCounter so running >30 FPS on a 30 FPS video
    // never wastes 34ms re-running Full Omni OR pushes duplicate frames into MonoTrack's 3-frame temporal ring!
    const capturedVidT = (sourceEl && sourceEl.tagName === 'VIDEO' && Number.isFinite(sourceEl.currentTime)) ? sourceEl.currentTime : -1;
    const playerTime = Number.isFinite(mediaTime) ? mediaTime : capturedVidT;
    const playerTimeMs = playerTime >= 0 ? playerTime * 1000 : performance.now();
    const capturedVidFrameId = this._getVideoFrameId(sourceEl);
    const isSameDecodedFrame = (prevT, prevFid) => {
      // Only trust rvfc presentedFrames when the tab is visible (Chrome throttles rvfc to 1Hz in hidden background tabs!)
      if (!document.hidden && capturedVidFrameId > 0 && prevFid > 0) {
        if (capturedVidFrameId === prevFid && (capturedVidT < 0 || prevT < 0 || Math.abs(capturedVidT - prevT) < 0.055)) {
          return true;
        }
        return false;
      }
      // On 29.97/30fps video (33.37ms/frame), dt < 29ms means the decoded video frame hasn't advanced yet
      return (capturedVidT >= 0 && prevT >= 0 && Math.abs(capturedVidT - prevT) < 0.029);
    };
    if (!loopedVideo && this.lastOmniResult && this.lastCourtRes?.cal?.ok
        && isSameDecodedFrame(this.lastProcessedVidTime, this.lastProcessedVidFrameId)) {
      return {
        ...this.lastOmniResult,
        timing: {
          ...this.lastOmniResult.timing,
          courtPreMs: 0, courtOnnxMs: 0, calibMs: 0, segOnnxMs: 0, segPostMs: 0, ball3dMs: 0, panMs: 0,
          ranCourt: false, skippedDuplicate: true,
        },
      };
    }
    this.lastProcessedVidTime = capturedVidT;
    this.lastProcessedVidFrameId = capturedVidFrameId;

    const r = roiPx || this._resolveRoiPx(origW, origH);
    const effW = r.sw, effH = r.sh;
    const idx = this.frameCounter++;
    const hasExtBall = Boolean(this.extBallSession);
    const canBallStep = Boolean(
      stride > 1 && runBall
      && (hasExtBall || (this.omniGpuIO && this.omniGpuIO.canRunBallStep()))
      && this.lastCourtRes && this.lastCourtRes.cal && this.lastCourtRes.cal.ok
    );
    const runFullNow = !canBallStep || (idx % stride === 0);

    const tPre = performance.now();
    // Only update floorCanvas on Full Omni frames (scene3d only uploads live floor texture on ranCourt frames!)
    if (runFullNow) {
      const fw = Math.min(640, effW), fh = Math.min(360, effH);
      if (this.floorCanvas.width !== fw || this.floorCanvas.height !== fh) {
        this.floorCanvas.width = fw; this.floorCanvas.height = fh;
      }
      this.floorCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, 0, 0, fw, fh);
    }

    let usedGpuPre = false;
    let usedExtGpuPre = false;
    let srcTexForSnap = null;
    const extLb = hasExtBall ? this._extBallLetterbox(effW, effH) : null;
    if (this.gpuPreprocActive && this.gpuPreproc && (this.omniGpuIO || this.extBallGpuIO)) {
      try {
        const tex = this.gpuPreproc.upload(sourceEl, origW, origH);
        srcTexForSnap = tex;
        const invStd = [1 / IMAGENET_STD[0], 1 / IMAGENET_STD[1], 1 / IMAGENET_STD[2]];
        if (this.omniGpuIO && (runFullNow || !hasExtBall)) {
          this.gpuPreproc.dispatch(
            tex, this.omniGpuIO.inBuf, this.courtW, this.courtH,
            IMAGENET_MEAN, invStd,
            0, 0, this.courtW, this.courtH,
            [r.nx, r.ny, r.nw, r.nh]
          );
          usedGpuPre = true;
        }
        if (runBall && this.extBallGpuIO && extLb && !this.extBallForceCpuPre) {
          this.gpuPreproc.dispatch(
            tex, this.extBallGpuIO.currFrameBuf, this.extBallW, this.extBallH,
            IMAGENET_MEAN, invStd,
            extLb.padX, extLb.padY, extLb.contentW, extLb.contentH,
            [r.nx, r.ny, r.nw, r.nh]
          );
          usedExtGpuPre = true;
        }
        this.gpuPreprocFailStreak = 0;
      } catch (err) {
        this.gpuPreprocErr = 'omniPre: ' + String(err?.message || err);
        this.gpuPreprocFailStreak = (this.gpuPreprocFailStreak || 0) + 1;
        // Never permanently kill WGSL preprocessing on a single transient clip-switch video frame!
        if (this.gpuPreprocFailStreak >= 8) {
          this.gpuPreprocActive = false;
        }
      }
    }
    if (!usedGpuPre && (runFullNow || !hasExtBall)) {
      this.courtCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, 0, 0, this.courtW, this.courtH);
      const imgData = this.courtCtx.getImageData(0, 0, this.courtW, this.courtH).data;
      const plane = this.courtW * this.courtH;
      const buf = this.courtBuf;
      const lR = this.lutR, lG = this.lutG, lB = this.lutB;
      for (let i = 0; i < plane; i++) {
        const p = i << 2;
        buf[i] = lR[imgData[p]];
        buf[i + plane] = lG[imgData[p + 1]];
        buf[i + (plane << 1)] = lB[imgData[p + 2]];
      }
    }
    const preMs = performance.now() - tPre;

    // Fast interleaved ball step on in-between frames (MonoTrack-NBA / WASB-NBA 3-frame tracker OR built-in Omni BallStep!)
    if (!runFullNow) {
      const tOnnx = performance.now();
      const baseCal = this.lastBallStepCal || this.lastCourtRes.cal;
      let extOut = null;
      let out = null;
      if (hasExtBall) {
        const curVidT = capturedVidT;
        const sameVidFrame = Boolean(this.lastExtBallOut && isSameDecodedFrame(this.lastExtBallVidTime, this.lastExtBallVidFrameId));
        // When ball has been absent across >=3 consecutive full-frame scans, run full 512x288 acquire on alternating
        // BallStep frames (still ~15-20 Hz full-court re-acquisition, while keeping GPU throughput >40 FPS on occluded scenes!)
        const throttleAcquire = Boolean(!sameVidFrame && this.extBallGpuIO?.hasRoi && (this.extBallFullMissStreak || 0) >= 3 && (idx % 2 === 1));
        if (sameVidFrame) {
          extOut = this.lastExtBallOut;
        } else if (throttleAcquire && usedExtGpuPre && this.extBallGpuIO) {
          this.extBallGpuIO.pushFrameOnly();
          this.lastExtBallVidTime = curVidT;
          this.lastExtBallVidFrameId = capturedVidFrameId;
          extOut = { bxy: new Float32Array(2), bvp: new Float32Array([1, 0, 0, 0]), topK: new Float32Array(0), topScore: 0, p1: 0, p2: 0, usedSlice: 2, usedRoi: false };
        } else {
          // Use fast 224x144 native-scale ROI (~10.5ms, 0.00px medErr!) whenever ball is recently locked (<2 consecutive misses)
          let roiHint = null;
          const tr = this.omniBallTrack;
          if (this.extBallGpuIO?.hasRoi && (this.extBallRoiMissStreak || 0) < 2 && tr && tr.u != null && tr.v != null
              && (performance.now() - (tr.lastSeenMs || 0)) < 350) {
            roiHint = {
              cx: extLb.padX + (tr.u / Math.max(1, effW)) * extLb.contentW,
              cy: extLb.padY + (tr.v / Math.max(1, effH)) * extLb.contentH,
            };
          }
          extOut = (usedExtGpuPre && this.extBallGpuIO)
            ? await this.extBallGpuIO.runFromGpu(extLb.padX, extLb.padY, extLb.contentW, extLb.contentH, roiHint)
            : await this._runExtBallCpu(sourceEl, r, effW, effH);
          // Tolerate 1 brief occlusion miss inside the huge 560x360px 720p ROI window; fall back to full 512x288 on 2 consecutive misses!
          if ((extOut.topScore || 0) >= 0.28) {
            this.extBallRoiMissStreak = 0;
            this.extBallFullMissStreak = 0;
          } else if (extOut.usedRoi) {
            this.extBallRoiMissStreak = (this.extBallRoiMissStreak || 0) + 1;
          } else {
            this.extBallRoiMissStreak = 2;
            this.extBallFullMissStreak = (this.extBallFullMissStreak || 0) + 1;
          }
          this.lastExtBallVidTime = curVidT;
          this.lastExtBallVidFrameId = capturedVidFrameId;
          this.lastExtBallOut = extOut;
        }
        this.lastExtBallDiag = {
          topP: Number((extOut.topScore || 0).toFixed(3)),
          p1: Number((extOut.p1 || 0).toFixed(3)),
          p2: Number((extOut.p2 || 0).toFixed(3)),
          sl: extOut.usedSlice || 2,
          roi: Boolean(extOut.usedRoi),
          rawUV: extOut.topScore >= 0.18 ? [Math.round(extOut.bxy[0] * effW), Math.round(extOut.bxy[1] * effH)] : null,
          nPeaks: Math.floor((extOut.topK?.length || 0) / 3),
          sameFrame: Boolean(sameVidFrame),
        };
      } else {
        out = usedGpuPre ? await this.omniGpuIO.runBallStepFromGpu() : await this.omniGpuIO.runBallStep(this.courtBuf);
      }
      const onnxMs = performance.now() - tOnnx;
      const tPan = performance.now();
      let panRes = null;
      if (srcTexForSnap && this.gpuPanTrackActive && this.gpuPanTrack && this.gpuPanTrack.isReady() && baseCal?.ok) {
        const nAnc = this._buildPanAnchors(baseCal, effW, effH, league, r, this.omniLastPlayers);
        if (nAnc >= 6) {
          panRes = await this.gpuPanTrack.startMeasure(srcTexForSnap, nAnc);
        }
      }
      if (srcTexForSnap && this.gpuPanTrackActive && this.gpuPanTrack) {
        this.gpuPanTrack.savePrev(srcTexForSnap, origW, origH);
      }
      const panMs = performance.now() - tPan;
      this.stepsSinceCourt++;
      const tPost = performance.now();
      const panCal = panRes ? this._applyMeasuredPan(baseCal, panRes, effW, effH) : null;
      const cal = panCal || this._extrapolateCalib(this.lastCourtRes.cal, effW, effH, this.stepsSinceCourt);
      if (panCal) {
        this.lastBallStepCal = panCal;
        if (this.omniLastKp57 && (panCal.panDx || panCal.panDy)) {
          this.omniLastKp57 = this.omniLastKp57.map((p) => [p[0] + panCal.panDx, p[1] + panCal.panDy, p[2]]);
        }
      }
      const spec = LEAGUE_SPECS[league] || LEAGUE_SPECS.nba;
      const Hinv = (cal && cal.ok && cal.H) ? invert3x3(cal.H) : null;
      const steppedPlayers = runPlayers ? this._stepOmniPlayersOnBallStep(cal, spec, effW, effH, r, playerTimeMs) : [];
      let ball = null;
      if (Hinv) {
        if (extOut) {
          ball = this._liftOmniBall3D(extOut.bxy, extOut.bvp, null, steppedPlayers, this.omniLastRimBoxes, cal, Hinv, spec, effW, effH, r, cal.kappa || 0.0, true, null, 0, 0, extOut.topK, true);
        } else {
          ball = this._liftOmniBall3D(out.ball_xy.data, out.ball_vis_probs.data, null, steppedPlayers, this.omniLastRimBoxes, cal, Hinv, spec, effW, effH, r, cal.kappa || 0.0, true, null, 0, 0, this._extractBallTopK(out), false);
        }
      }
      const tB3 = performance.now();
      if (Hinv && runBall && this.ball3dSession) {
        ball = await this._refineBallWithLifter3D(ball, steppedPlayers, cal, spec, effW, effH, r, cal.kappa || 0.0, performance.now());
      }
      const ball3dMs = performance.now() - tB3;
      const postMs = performance.now() - tPost;
      const stepRes = {
        ok: Boolean(cal && cal.ok),
        held: Boolean(cal && cal.held),
        K: cal.K, R: cal.R, t: cal.t, H: cal.H, kappa: cal.kappa || 0.0,
        kp57: this.omniLastKp57,
        n_conf: this.lastCourtRes.nConf,
        n_inliers: cal.n_inliers,
        n_hoop_inliers: cal.n_hoop_inliers,
        videoW: origW, videoH: origH, floorW: effW, floorH: effH,
        roi: { sx: r.sx, sy: r.sy, sw: r.sw, sh: r.sh },
        hasCustomRoi: Boolean(this.cropRoi),
        players: steppedPlayers,
        ball: runBall ? ball : null,
        teamColors: this.teamColors,
        maxPersonConf: this.omniLastMaxPersonConf,
        spriteSize: [this.spriteCanvas.width, 128],
        timing: {
          courtPreMs: preMs, courtOnnxMs: 0, courtMs: preMs, calibMs: 0,
          segPreMs: 0, segOnnxMs: onnxMs, segPostMs: postMs, segMs: onnxMs + postMs,
          ball3dMs, panMs, ranCourt: true, ranYolo: false, isOmni: true, isBallStep: true,
          extBallActive: hasExtBall, panTracked: Boolean(panCal), provider: this.provider,
        },
      };
      this.lastOmniResult = stepRes;
      return stepRes;
    }

    const tOnnx = performance.now();
    let out;
    if (this.omniGpuIO) {
      out = usedGpuPre ? await this.omniGpuIO.runFromGpu() : await this.omniGpuIO.run(this.courtBuf);
    } else {
      out = await this._runOmniWithCpuTensors(idx);
    }
    if (srcTexForSnap && this.gpuPanTrackActive && this.gpuPanTrack) {
      this.gpuPanTrack.savePrev(srcTexForSnap, origW, origH);
    }
    const onnxMs = performance.now() - tOnnx;
    let extFullOut = null;
    let extBallMs = 0;
    if (runBall && hasExtBall) {
      const curVidT = capturedVidT;
      const sameVidFrame = isSameDecodedFrame(this.lastExtBallVidTime, this.lastExtBallVidFrameId);
      if (canBallStep && usedExtGpuPre && this.extBallGpuIO) {
        // Interleaved 30+fps mode: push current NEW video frame into MonoTrack/WASB GPU ring (0.1ms!) so [t-2,t-1,t] stays 100% continuous,
        // without paying +31ms to run BOTH Omni AND MonoTrack on the same frame!
        if (!sameVidFrame) {
          this.extBallGpuIO.pushFrameOnly();
          this.lastExtBallVidTime = curVidT;
          this.lastExtBallVidFrameId = capturedVidFrameId;
        }
      } else if (sameVidFrame && this.lastExtBallOut) {
        extFullOut = this.lastExtBallOut;
      } else {
        const tEb = performance.now();
        extFullOut = (usedExtGpuPre && this.extBallGpuIO)
          ? await this.extBallGpuIO.runFromGpu(extLb.padX, extLb.padY, extLb.contentW, extLb.contentH)
          : await this._runExtBallCpu(sourceEl, r, effW, effH);
        extBallMs = performance.now() - tEb;
        this.lastExtBallVidTime = curVidT;
        this.lastExtBallVidFrameId = capturedVidFrameId;
        this.lastExtBallOut = extFullOut;
      }
    }

    // 1. Decode 57 court keypoints -> temporal outlier gating & pan-compensated One-Euro smoothing -> solve 3D camera
    const coords = out.court_coords.data;
    const scores = out.court_scores.data;
    const kp57Local = new Array(57);
    const kp57Display = new Array(57);
    let nConf = 0;
    for (let k = 0; k < 57; k++) {
      const u = coords[k * 2] * effW;
      const v = coords[k * 2 + 1] * effH;
      const sc = scores[k];
      if (Number.isFinite(sc) && sc >= 0.35) nConf++;
      kp57Local[k] = [u, v, sc];
      kp57Display[k] = [r.sx + u, r.sy + v, sc];
    }

    const tCal = performance.now();
    const kpFilt = filterKeypointsTemporalJS(
      kp57Local, this.kpTemporalState, this.smoothState, effW, effH, league, this.panAccumDx, this.panAccumDy
    );
    const warmH = this.lastBallStepCal?.H || this.smoothState?.H || null;
    let rawCal = solveCamera3DJS(kpFilt.kp57, effW, effH, league, 0.35, this.tripodAnchor, warmH, this.smoothState?.kappa || 0.0);
    const wantLineSnap = false; // Disabled in Omni v8 mode (avoids 8-15ms D3D12 mapAsync stalls; Omni v8 is already 1.5-3.0px!)
    if (wantLineSnap) {
      try {
        rawCal = await this._refineWithGpuLines(srcTexForSnap, rawCal, kpFilt.kp57, effW, effH, league, r);
      } catch (_) {}
    }
    this._updateTripodAnchor(rawCal);
    const cal = this._smoothCalib(rawCal, effW, effH, stride, nConf);
    const sceneCut = Boolean(cal.sceneCut);
    this.panAccumDx = 0;
    this.panAccumDy = 0;
    this.lastBallStepCal = null;
    if (sceneCut) {
      this._resetOnCameraCut();
    } else if (cal.ok) {
      this.kpTemporalState = kpFilt.state;
    } else {
      this.kpTemporalState = null;
    }
    const calibMs = performance.now() - tCal;
    this.lastCourtRes = { cal, kp57: kp57Display, effW, effH, nConf };
    this.omniLastKp57 = kp57Display;
    this.stepsSinceCourt = 0;

    // 2. Decode NMS-free 64-query players, referees, rims + 3D Kalman/ByteTrack + 3-frame temporal ball
    const tPost = performance.now();
    const players = [];
    let ball = null;
    let maxPersonConf = 0;
    let ball3dMs = 0;
    const rimBoxes = [];
    if (!cal.ok) {
      this.omniPlayerTracks = [];
      this.lastPlayerStepMs = null;
    }
    if (cal.ok && cal.H) {
      const Hinv = invert3x3(cal.H);
      const spec = LEAGUE_SPECS[league] || LEAGUE_SPECS.nba;
      const halfL = spec.length / 2, halfW = spec.width / 2;
      const cxEff = effW * 0.5, cyEff = effH * 0.5, invHalfWEff = 2.0 / Math.max(1, effW);
      const kappa = cal.kappa || 0.0;

      // Seed rimBoxes with predicted 3D rim centers (kp57[29]=left rim, kp57[52]=right rim) so static orange-rim DET FPs are ALWAYS caught!
      for (const rk of [29, 52]) {
        const [ru, rv, rsc] = kp57Local[rk];
        if (Number.isFinite(ru) && Number.isFinite(rv) && rsc >= 0.35) {
          rimBoxes.push({ x1: ru - 18, y1: rv - 18, x2: ru + 18, y2: rv + 18, cx: ru, cy: rv, sc: rsc });
        }
      }
      // Read color during palette initialization and then once every three detection frames.
      const needColorNow = Boolean(runPlayers && (this.teamFrames < 2 || this.colorFrameTick % 3 === 0));
      this.colorFrameTick++;
      const colorW = this.colorCanvas.width, colorH = this.colorCanvas.height;
      let colorData = null;
      if (needColorNow) {
        this.colorCtx.drawImage(sourceEl, r.sx, r.sy, r.sw, r.sh, 0, 0, colorW, colorH);
        colorData = this.colorCtx.getImageData(0, 0, colorW, colorH).data;
      }

      const dBoxes = out.det_boxes.data;
      const dScores = out.det_scores.data;
      const dHolder = out.det_holder_scores ? out.det_holder_scores.data : null;
      const cands = [];
      const lowCands = [];
      const detBallCands = [];

      for (let q = 0; q < 64; q++) {
        const s0 = dScores[q * 4], s1 = dScores[q * 4 + 1], s2 = dScores[q * 4 + 2], s3 = dScores[q * 4 + 3];
        if (s0 > maxPersonConf) maxPersonConf = s0;
        const bcx = dBoxes[q * 4] * effW, bcy = dBoxes[q * 4 + 1] * effH;
        const bw = dBoxes[q * 4 + 2] * effW, bh = dBoxes[q * 4 + 3] * effH;
        const x1 = Math.max(0, bcx - bw * 0.5), y1 = Math.max(0, bcy - bh * 0.5);
        const x2 = Math.min(effW, bcx + bw * 0.5), y2 = Math.min(effH, bcy + bh * 0.5);

        if (s2 >= 0.45 && s2 >= Math.max(s0, s1, s3)) {
          rimBoxes.push({ x1, y1, x2, y2, cx: bcx, cy: bcy, sc: s2 });
          continue;
        }
        if (s3 >= 0.16 && s3 >= Math.max(s0, s1, s2)) {
          detBallCands.push({ u: bcx, v: bcy, sc: s3 });
          continue;
        }
        if (runPlayers && Hinv) {
          if (bh < effH * 0.055 || bh > effH * 0.54 || bw < effW * 0.012 || (bw / Math.max(1, bh)) > 1.15) continue;
          const footU = (x1 + x2) * 0.5, footV = y2;
          const [uUnd, vUnd] = undistortPixelJS(footU, footV, cxEff, cyEff, invHalfWEff, kappa);
          const [wx, wy] = projectH(Hinv, uUnd, vUnd);
          // Uniform-verified referee promotion (blocks front-row seated fans while catching baseline/sideline refs!)
          let isRefCand = (s1 >= this.detConfRef && s1 >= s0 * 0.80);
          if (!isRefCand && colorData && s1 >= 0.38 && s0 >= 0.30 && wy > -(halfW - 1.0) && this._isValidRefUniform(colorData, colorW, colorH, [x1, y1, x2, y2], effW, effH)) {
            isRefCand = true;
          }
          let cls = -1, sc = 0, isLow = false;
          if (isRefCand) {
            cls = 1; sc = Math.max(s1, s0 * 0.85);
          } else if (s0 >= this.detConfPlayer) {
            cls = 0; sc = s0;
          } else if (s0 >= 0.22 && s0 > s1 && s0 > s2 && s0 > s3) {
            // ByteTrack Stage-2 low-conf player candidate (can ONLY rescue unmatched active tracks!)
            cls = 0; sc = s0; isLow = true;
          } else {
            continue;
          }
          if ((x1 <= 4 || x2 >= effW - 4) && sc < 0.78) continue;
          // Strict game-court boundary: objects outside playing floor are noise (benches/coaches/fans)!
          const padL = cls === 1 ? 0.95 : (isLow ? 0.25 : 0.35);
          const padW = cls === 1 ? 0.65 : (isLow ? 0.05 : 0.14);
          if (Math.abs(wx) > halfL + padL || Math.abs(wy) > halfW + padW) continue;
          // Far sideline (team benches/coaches): require player feet actually inside court unless very high confidence
          if (cls === 0 && wy > halfW - 0.08 && sc < 0.80) continue;
          if (wy < -(halfW - 0.55) && y2 > effH * 0.76) continue;
          if (cls === 1 && wy < -(halfW - 0.95) && y2 > effH * 0.76 && s1 < 0.55) continue;
          const expH = this._expectedPersonHeightPx(cal, wx, wy, cls === 1 ? 1.84 : 1.96);
          if (expH && (bh < expH * 0.52 || bh > expH * 1.48)) continue;
          if (y2 > effH * 0.92) {
            // The bottom of a zoomed-in broadcast can still be well inside the playing floor.
            // Require a strong player detection, an in-court foot point, and a plausible height.
            const insideCourt = Math.abs(wx) <= halfL - 0.35 && Math.abs(wy) <= halfW - 0.55;
            if (cls !== 0 || sc < 0.78 || !insideCourt || !expH || bh < expH * 0.72 || bh > expH * 1.28) continue;
          }
          const holderConf = (cls === 0 && dHolder) ? (s0 * dHolder[q]) : 0.0;
          const uniform = (cls === 0 && colorData) ? this._extractUniformLab(colorData, colorW, colorH, [x1, y1, x2, y2], effW, effH) : null;
          if (isLow) {
            lowCands.push({ cls: 0, sc, holderConf, x1, y1, x2, y2, wx, wy, footU, footV, uniform });
          } else {
            cands.push({ cls, sc, holderConf, x1, y1, x2, y2, wx, wy, footU, footV, uniform });
          }
        }
      }

      if (runPlayers) {
        const highPlayers = [];
        if (cands.length > 0) {
          cands.sort((a, b) => b.sc - a.sc);
          let nPlayers = 0, nRefs = 0;
          for (const c of cands) {
            if (c.cls === 0 && nPlayers >= 14) continue;
            if (c.cls === 1 && nRefs >= 3) continue;
            const areaC = Math.max(1, (c.x2 - c.x1) * (c.y2 - c.y1));
            let dup = false;
            for (const prev of highPlayers) {
              const pb = prev._local;
              const ix1 = Math.max(pb[0], c.x1), iy1 = Math.max(pb[1], c.y1);
              const ix2 = Math.min(pb[2], c.x2), iy2 = Math.min(pb[3], c.y2);
              const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
              const areaP = Math.max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]));
              const iou = inter / Math.max(1, areaP + areaC - inter);
              const cont = inter / Math.min(areaP, areaC);
              const dist3d = Math.hypot(prev.x - c.wx, prev.y - c.wy);
              // 3D-Aware + Color-Aware NMS:
              // - Two players whose feet are >= 0.58m apart on the 3D court are genuinely distinct even with 2D perspective overlap!
              // - Opposing-jersey players guarding/screening tightly can overlap up to IoU 0.72 / cont 0.86!
              const diffJersey = c.cls === 0 && prev.role !== 'referee' && c.uniform && prev._uniform
                && this._labDist(c.uniform.lab, prev._uniform.lab) > 24;
              const wellSeparated3D = dist3d >= 0.58;
              const iouLim = wellSeparated3D ? 0.78 : (diffJersey ? 0.72 : this.detNmsIou);
              const contLim = wellSeparated3D ? 0.90 : (diffJersey ? 0.86 : this.detContainment);
              const d3Lim = diffJersey ? 0.22 : this.detMinFootDistM;
              if (iou > iouLim || cont > contLim || dist3d < d3Lim) {
                dup = true;
                break;
              }
            }
            if (dup) continue;

            const bw = Math.max(4, c.x2 - c.x1), bh = Math.max(8, c.y2 - c.y1);
            highPlayers.push({
              x: c.wx, y: c.wy, height_m: c.cls === 1 ? 1.84 : 1.98, aspect: bw / bh,
              role: c.cls === 1 ? 'referee' : 'player',
              team: -1,
              holderConf: c.holderConf || 0.0,
              isBallHolder: false,
              bbox: [r.sx + c.x1, r.sy + c.y1, r.sx + c.x2, r.sy + c.y2],
              _local: [c.x1, c.y1, c.x2, c.y2],
              _uniform: c.uniform,
              foot_uv: [r.sx + c.footU, r.sy + c.footV], conf: c.sc,
            });
            if (c.cls === 1) nRefs++; else nPlayers++;
          }
          if (colorData) {
            const teamRes = this._classifyPlayerTeams(colorData, colorW, colorH, effW, effH, highPlayers, halfL, halfW);
            highPlayers.length = 0;
            highPlayers.push(...teamRes.filtered);
          }
        }
        // Filter Stage-2 lowCands against Stage-1 highPlayers so they never duplicate an existing Stage-1 detection
        const filteredLowCands = [];
        for (const lc of lowCands) {
          const areaC = Math.max(1, (lc.x2 - lc.x1) * (lc.y2 - lc.y1));
          let dup = false;
          for (const hp of highPlayers) {
            const pb = hp._local;
            const inter = Math.max(0, Math.min(pb[2], lc.x2) - Math.max(pb[0], lc.x1))
              * Math.max(0, Math.min(pb[3], lc.y2) - Math.max(pb[1], lc.y1));
            const areaP = Math.max(1, (pb[2] - pb[0]) * (pb[3] - pb[1]));
            const iou = inter / Math.max(1, areaP + areaC - inter);
            const dist3d = Math.hypot(hp.x - lc.wx, hp.y - lc.wy);
            if (iou > 0.65 || dist3d < 0.32) { dup = true; break; }
          }
          if (!dup) filteredLowCands.push(lc);
        }
        // Unified 3D Constant-Velocity Kalman + ByteTrack 2-Stage Rescue (keeps 2D & 3D 1-to-1 synced!)
        const trackedPlayers = this._updateOmniPlayerKalman(
          highPlayers, filteredLowCands, cal, spec, effW, effH, r, Boolean(colorData), playerTimeMs
        );
        players.push(...trackedPlayers);
      }

      // Include high-confidence 57-keypoint rim centers (idx 29=rim_center_L, 52=rim_center_R) in rimBoxes
      for (const rkIdx of [29, 52]) {
        const rk = kp57Local[rkIdx];
        if (rk && rk[2] >= 0.40) {
          rimBoxes.push({ cx: rk[0], cy: rk[1], sc: rk[2] });
        }
      }
      if (runBall) {
        let skippedExtBall = false;
        if (extFullOut) {
          ball = this._liftOmniBall3D(extFullOut.bxy, extFullOut.bvp, detBallCands, players, rimBoxes, cal, Hinv, spec, effW, effH, r, kappa, false, colorData, colorW, colorH, extFullOut.topK, true);
        } else if (hasExtBall) {
          // On 1-in-3 Full Omni frames while MonoTrack/WASB is active: NEVER let Omni's legacy ball head hijack MonoTrack!
          // Coast cleanly for 1 single frame (~40ms) with projected 2D uv (zero blinking!) and don't feed a fake occlusion into Ball3DLifterNet!
          const emptyBxy = new Float32Array(2);
          const emptyBvp = new Float32Array([1.0, 0.0, 0.0, 0.0]);
          const nearDet = this.omniBallTrack
            ? detBallCands.filter((d) => this.omniBallTrack.u != null && Math.hypot(d.u - this.omniBallTrack.u, d.v - this.omniBallTrack.v) < 65)
            : [];
          ball = this._liftOmniBall3D(emptyBxy, emptyBvp, nearDet, players, rimBoxes, cal, Hinv, spec, effW, effH, r, kappa, true, colorData, colorW, colorH, null, true);
          skippedExtBall = nearDet.length === 0;
        } else {
          ball = this._liftOmniBall3D(out.ball_xy.data, out.ball_vis_probs.data, detBallCands, players, rimBoxes, cal, Hinv, spec, effW, effH, r, kappa, false, colorData, colorW, colorH, this._extractBallTopK(out), false);
        }
        if (this.ball3dSession && !skippedExtBall) {
          const tB3 = performance.now();
          ball = await this._refineBallWithLifter3D(ball, players, cal, spec, effW, effH, r, kappa, performance.now());
          ball3dMs = performance.now() - tB3;
        }
      } else {
        this.omniBallTrack = null;
        this.omniBallSmooth = null;
        this.omniBallPending = null;
      }
    }
    this.omniLastPlayers = players;
    this.omniLastRimBoxes = rimBoxes;
    this.omniLastMaxPersonConf = maxPersonConf;
    const postMs = performance.now() - tPost;

    const fullRes = {
      ok: cal.ok,
      held: Boolean(cal.held),
      sceneCut: sceneCut || loopedVideo,
      K: cal.K, R: cal.R, t: cal.t, H: cal.H, kappa: cal.kappa || 0.0,
      kp57: kp57Display,
      n_conf: nConf,
      n_inliers: cal.n_inliers,
      n_hoop_inliers: cal.n_hoop_inliers,
      reprojectionErrorPx: cal.ok && !cal.held ? cal.medErr : undefined,
      videoW: origW, videoH: origH, floorW: effW, floorH: effH,
      roi: { sx: r.sx, sy: r.sy, sw: r.sw, sh: r.sh },
      hasCustomRoi: Boolean(this.cropRoi),
      players, ball, teamColors: this.teamColors, maxPersonConf,
      spriteSize: [this.spriteCanvas.width, 128],
      timing: {
        courtPreMs: preMs, courtOnnxMs: onnxMs, courtMs: preMs + onnxMs, calibMs,
        segPreMs: 0, segOnnxMs: extBallMs, segPostMs: postMs, segMs: postMs + extBallMs,
        ball3dMs: typeof ball3dMs === 'number' ? ball3dMs : 0,
        ranCourt: true, ranYolo: Boolean(cal.ok && runPlayers && players.length > 0),
        isOmni: true, isBallStep: false, extBallActive: hasExtBall, provider: this.provider,
      },
    };
    this.lastOmniResult = fullRes;
    return fullRes;
  }

  async processFrame(sourceEl, league = 'nba', runPlayers = true, courtEveryN = 3, runBall = true, mediaTime) {
    const origW = sourceEl.videoWidth || sourceEl.naturalWidth || sourceEl.width;
    const origH = sourceEl.videoHeight || sourceEl.naturalHeight || sourceEl.height;
    if (!origW || !origH || !this.courtSession) return null;
    const roiPx = this._resolveRoiPx(origW, origH);
    const stride = (typeof courtEveryN === 'boolean') ? (courtEveryN ? 3 : 1) : Math.max(1, courtEveryN | 0);

    // Unified single-pass / Motion-Ball interleaved Sim2Rim-Omni streaming path (640x384 Court + Players + Refs + Ball!)
    if (this.isOmniMode) {
      return this._runOmniFrame(sourceEl, origW, origH, league, runPlayers, roiPx, stride, runBall, mediaTime);
    }
    const idx = this.frameCounter++;
    const doBoth = (stride <= 1) || !runPlayers || !this.yoloSession || !this.lastCourtRes || !this.lastCourtRes.cal.ok;
    const runCourtNow = doBoth || (idx % stride === 0);
    const runYoloNow = runPlayers && this.yoloSession && (doBoth || !runCourtNow);

    // Upload video frame to WebGPU texture ONCE per frame if both Court and YOLO run together
    let uploadedTex = null;
    if (runCourtNow && runYoloNow && this.gpuPreprocActive && this.gpuPreproc) {
      try {
        uploadedTex = this.gpuPreproc.upload(sourceEl, origW, origH);
      } catch (err) {
        this.gpuPreprocErr = 'sharedUpload: ' + String(err?.message || err);
        this.gpuPreprocActive = false;
      }
    }

    let courtRes = this.lastCourtRes;
    if (runCourtNow) {
      courtRes = await this._runCourtOnly(sourceEl, origW, origH, league, uploadedTex, stride, roiPx);
      this.lastCourtRes = courtRes;
      this.stepsSinceCourt = 0;
    } else {
      this.stepsSinceCourt++;
    }

    const cal = runCourtNow
      ? courtRes.cal
      : this._extrapolateCalib(courtRes.cal, courtRes.effW || roiPx.sw, courtRes.effH || roiPx.sh, this.stepsSinceCourt);

    let playerRes = this.lastPlayerRes;
    if (!cal || !cal.ok) {
      // No court visible (cutaway / close-up): clear stale players immediately!
      playerRes = { players: [], ball: null, preMs: 0, onnxMs: 0, postMs: 0, maxPersonConf: 0, spriteSize: [1024, 128] };
      this.lastPlayerRes = playerRes;
    } else if (runYoloNow) {
      playerRes = await this._runYoloPlayers(sourceEl, origW, origH, cal.H, league, uploadedTex, roiPx, cal.kappa || 0.0);
      this.lastPlayerRes = playerRes;
    } else if (!runPlayers) {
      playerRes = { players: [], ball: null, preMs: 0, onnxMs: 0, postMs: 0, maxPersonConf: 0, spriteSize: [1024, 128] };
    }

    return {
      ok: cal.ok,
      held: Boolean(cal.held),
      K: cal.K,
      R: cal.R,
      t: cal.t,
      H: cal.H,
      kappa: cal.kappa || 0.0,
      kp57: courtRes.kp57,
      n_conf: courtRes.nConf,
      n_inliers: cal.n_inliers,
      n_hoop_inliers: cal.n_hoop_inliers,
      reprojectionErrorPx: runCourtNow && cal.ok && !cal.held ? cal.medErr : undefined,
      videoW: origW,
      videoH: origH,
      floorW: courtRes.effW || roiPx.sw,
      floorH: courtRes.effH || roiPx.sh,
      roi: { sx: roiPx.sx, sy: roiPx.sy, sw: roiPx.sw, sh: roiPx.sh },
      hasCustomRoi: Boolean(this.cropRoi),
      players: runPlayers ? (playerRes.players || []) : [],
      ball: runBall ? (playerRes.ball || null) : null,
      maxPersonConf: playerRes.maxPersonConf || 0,
      spriteSize: playerRes.spriteSize,
      timing: {
        courtPreMs: runCourtNow ? courtRes.preMs : 0,
        courtOnnxMs: runCourtNow ? courtRes.onnxMs : 0,
        courtMs: runCourtNow ? (courtRes.preMs + courtRes.onnxMs) : 0,
        calibMs: runCourtNow ? courtRes.calibMs : 0,
        segPreMs: (runYoloNow && cal && cal.ok) ? playerRes.preMs : 0,
        segOnnxMs: (runYoloNow && cal && cal.ok) ? playerRes.onnxMs : 0,
        segPostMs: (runYoloNow && cal && cal.ok) ? playerRes.postMs : 0,
        segMs: (runYoloNow && cal && cal.ok) ? (playerRes.preMs + playerRes.onnxMs + playerRes.postMs) : 0,
        ranCourt: runCourtNow,
        ranYolo: Boolean(runYoloNow && cal && cal.ok),
        provider: this.provider,
      },
    };
  }
}

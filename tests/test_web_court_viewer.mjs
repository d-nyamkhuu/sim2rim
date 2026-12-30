import assert from 'node:assert/strict';
import test from 'node:test';

import { courtCalibrationState, sourceToCourtMapping } from '../tools/court_kp/viewer/court_overlay.js';
import { drawCourt } from '../tools/court_kp/viewer/court_view.js';
import { WebGPUBackend, projectH } from '../tools/court_kp/viewer/webgpu_backend.js';

test('court markers put the near sideline at the bottom for a broadcast camera', () => {
  globalThis.window = { devicePixelRatio: 1 };
  const context = new Proxy({}, {
    get: (target, key) => target[key] ?? (() => {}),
  });
  const canvas = { clientWidth: 944, clientHeight: 504, getContext: () => context };
  const near = { x: -5, y: -3, team: 0, key: 'near' };
  const far = { x: 5, y: 3, team: 1, key: 'far' };
  const camera = [[70, 0, 640], [0, -30, 360], [0, 0, 1]];
  const [nearHit, farHit] = drawCourt(canvas, 'nba', [near, far], null, null, null, camera);
  assert(nearHit.y > canvas.clientHeight / 2);
  assert(farHit.y < canvas.clientHeight / 2);
  assert(nearHit.x < farHit.x);

  const reverse = [[-70, 0, 640], [0, 30, 360], [0, 0, 1]];
  const [reverseNear, reverseFar] = drawCourt(canvas, 'nba', [near, far], null, null, null, reverse);
  assert(reverseNear.y < reverseFar.y);
  assert(reverseNear.x > reverseFar.x);
});

test('a source foot point maps to the same court position with a crop and lens distortion', () => {
  const frame = {
    H: [[50, 8, 631], [3, -30, 338], [.004, .012, 1]],
    roi: { sx: 184, sy: 63, sw: 1280, sh: 720 },
    kappa: -.04,
  };
  const world = [-7, -3];
  const [u, v] = projectH(frame.H, ...world);
  const dx = u - frame.roi.sw / 2;
  const dy = v - frame.roi.sh / 2;
  const radialScale = 1 + frame.kappa * ((dx ** 2 + dy ** 2) / (frame.roi.sw / 2) ** 2);
  const pixel = [
    frame.roi.sx + frame.roi.sw / 2 + dx * radialScale,
    frame.roi.sy + frame.roi.sh / 2 + dy * radialScale,
  ];
  const [x, y] = sourceToCourtMapping(frame)(pixel);
  assert(Math.hypot(x - world[0], y - world[1]) < .001);
});

test('held and interleaved camera poses are estimated rather than locked', () => {
  const frame = { ok: true, H: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] };
  assert.equal(courtCalibrationState(frame), 'Locked');
  assert.equal(courtCalibrationState({ ...frame, held: true }), 'Estimated');
  assert.equal(courtCalibrationState({ ...frame, timing: { isBallStep: true } }), 'Estimated');
  assert.equal(courtCalibrationState({ ...frame, timing: { ranCourt: false } }), 'Estimated');
});

test('an inlier collapse cannot hold an old camera pose indefinitely', () => {
  const backend = Object.create(WebGPUBackend.prototype);
  backend.lostCount = 0;
  const pose = (offset, n_inliers) => ({
    ok: true, H: [[70, 0, offset], [0, -30, 360], [0, 0, 1]],
    n_inliers, n_hoop_inliers: 0, medErr: 2,
  });
  const solve = (camera) => backend._smoothCalib(camera, 1280, 720, 1, camera.n_inliers);
  solve(pose(500, 18));
  const moved = pose(770, 8);
  assert.equal(solve(moved).held, true);
  assert.equal(solve(moved).held, true);
  assert.equal(solve(moved).sceneCut, true);
  assert.equal(backend.lostCount, 0);
});

test('Omni keeps strong, court-sized player boxes at the bottom of a zoomed frame', async (t) => {
  const context = {
    drawImage() {},
    getImageData: (_x, _y, width, height) => ({ data: new Uint8ClampedArray(width * height * 4) }),
  };
  const previousDocument = globalThis.document;
  globalThis.document = { createElement: () => ({ getContext: () => context }) };
  t.after(() => { globalThis.document = previousDocument; });
  const backend = new WebGPUBackend();
  backend.isOmniMode = true;
  backend.courtSession = {};
  backend._resizeCourtBuf(8, 8);
  backend.teamFrames = 2;
  backend.colorFrameTick = 1;
  backend._smoothCalib = () => ({ ok: true, H: [[22, 0, 480], [0, -28, 500], [0, 0, 1]] });
  backend._expectedPersonHeightPx = () => 150;
  const boxes = new Float32Array(64 * 4);
  const scores = new Float32Array(64 * 4);
  const candidates = [
    [590, 541, 150, .86], // Player whose shoes meet the frame edge.
    [700, 517, 150, .87], // Player entirely visible in the bottom band.
    [840, 517, 150, .88], // High score, but projected off the court.
    [410, 517, 95, .88], // Too short for a player at this depth.
    [300, 517, 150, .67], // Insufficient score in the bottom band.
    [250, 460, 150, .67], // The ordinary player threshold still applies higher up.
  ];
  for (const [index, [u, v, height, score]] of candidates.entries()) {
    boxes.set([u / 960, (v - height / 2) / 540, 46 / 960, height / 540], index * 4);
    scores[index * 4] = score;
  }
  backend._runOmniWithCpuTensors = async () => ({
    court_coords: { data: new Float32Array(57 * 2) },
    court_scores: { data: new Float32Array(57) },
    det_boxes: { data: boxes },
    det_scores: { data: scores },
  });
  const frame = await backend.processFrame({ width: 960, height: 540 }, 'nba', true, 1, false, 0);
  assert.deepEqual(frame.players.map((p) => Math.round(p.foot_uv[0])).sort((a, b) => a - b), [250, 590, 700]);
});

test('uniform sampling favors a red midsection over a brightly lit shoulder', () => {
  const backend = Object.create(WebGPUBackend.prototype);
  const width = 320;
  const height = 180;
  const pixels = new Uint8ClampedArray(width * height * 4);
  const paint = (x0, y0, x1, y1, rgb) => {
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) pixels.set(rgb, (y * width + x) * 4);
    }
  };
  paint(0, 0, width, height, [184, 142, 100]);
  paint(82, 55, 110, 79, [245, 224, 216]);
  paint(83, 79, 109, 100, [225, 35, 40]);
  const uniform = backend._extractUniformLab(pixels, width, height, [80, 40, 112, 128], width, height);
  assert.deepEqual(uniform.rgb, [225, 35, 40]);
});

test('a bright outlier cannot seed a team when two dark uniform groups are visible', () => {
  const backend = Object.create(WebGPUBackend.prototype);
  const labs = [[20, 30, 20], [24, 32, 20], [18, 28, 22], [16, 4, 5], [20, 5, 6], [14, 6, 4], [85, 3, 4]];
  const players = labs.map((lab, i) => ({
    ...playerDetection(i - 3),
    _uniform: { lab, rgb: i < 3 ? [85, 20, 20] : [35, 30, 29] },
  }));
  backend._classifyPlayerTeams(null, 320, 180, 640, 360, players);
  assert.equal(backend.teamLab.length, 2);
  assert(backend.teamLab.every(([lightness]) => lightness < 30));
  assert.deepEqual(players.slice(0, 6).map(({ team }) => team), [0, 0, 0, 1, 1, 1]);
});

function playerTracker() {
  const backend = Object.create(WebGPUBackend.prototype);
  backend.omniPlayerTracks = [];
  backend._nextOmniTrackId = 1;
  backend.lastPlayerStepMs = null;
  backend.teamLab = [[94, 2, 2], [42, 55, 36]];
  const spec = { length: 28.65, width: 15.24 };
  const roi = { sx: 0, sy: 0 };
  return (players, time, freshColor = true) => backend._updateOmniPlayerKalman(
    players, [], {}, spec, 640, 360, roi, freshColor, time
  );
}

function playerDetection(x, team = 1, colorZ = .9, colorMargin = 30) {
  const u = 320 + x * 40;
  const bbox = [u - 15, 130, u + 15, 240];
  return { x, y: -1, team, colorZ, colorMargin, role: 'player', conf: .9, bbox, _local: bbox, foot_uv: [u, 240] };
}

test('a team correction needs two distinct reliable color observations', () => {
  const step = playerTracker();
  const detect = (team, colorZ, time, margin) => step([playerDetection(-2, team, colorZ, margin)], time)[0];
  const original = detect(1, .9, 100);
  const weak = detect(0, 2.1, 200);
  assert.equal(weak.trackId, original.trackId);
  assert.equal(weak.team, 1);
  assert.equal(detect(0, .7, 300, 3).team, 1);
  assert.equal(detect(0, .7, 400).team, 1);
  assert.equal(detect(0, .7, 400).team, 1);
  assert.equal(detect(0, .7, 500).team, 0);
});

test('a merged ball-handler box keeps its track and does not overwrite a confirmed team', () => {
  const step = playerTracker();
  const holder = { ...playerDetection(0), holderConf: .65 };
  const defender = { ...playerDetection(.65, 0), holderConf: .3 };
  const [red] = step([holder, defender], 0).filter((p) => p.team === 1);
  step([holder, defender], 40);
  const merged = { ...playerDetection(.35, 0), holderConf: .6 };
  for (const time of [80, 120]) {
    const [player] = step([merged], time);
    assert.equal(player.trackId, red.trackId);
    assert.equal(player.team, 1);
  }
});

test('nearby detections are assigned together so the closest pair cannot take the only good match', () => {
  const step = playerTracker();
  const [first, second] = step([playerDetection(0), playerDetection(1)], 0);
  const left = playerDetection(-.7);
  const middle = playerDetection(.3);
  const matched = step([middle, left], 100, false);
  assert.deepEqual(matched.find((p) => p.trackId === first.trackId).foot_uv, left.foot_uv);
  assert.deepEqual(matched.find((p) => p.trackId === second.trackId).foot_uv, middle.foot_uv);
});

test('confirmed tracks survive a short occlusion, then expire on the source timeline', () => {
  const step = playerTracker();
  const box = playerDetection(0);
  const [player] = step([box], 0);
  step([box], 40, false);
  step([box], 80, false);
  assert.deepEqual(step([], 200), []);
  assert.deepEqual(step([], 350), []);
  const [returned] = step([box], 470, false);
  assert.equal(returned.trackId, player.trackId);
  assert.equal(returned.team, player.team);
  const [newPlayer] = step([box], 1000, false);
  assert.notEqual(newPlayer.trackId, player.trackId);
  assert.equal(newPlayer.team, -1);
  assert.equal(step([box], 1040)[0].team, 1);
});

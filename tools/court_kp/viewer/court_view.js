import { LEAGUE_SPECS } from './court_specs.js';

export const TEAM_COLORS = ['#0d4cc5', '#b8320d'];
const COURT_INK = '#152b59';
const BALL_COLOR = '#e8920e';

export function trackColor(player) {
  return TEAM_COLORS[player.team] || '#526584';
}

export function drawCourt(canvas, league, players, ball, selected, trail, homography) {
  const spec = LEAGUE_SPECS[league];
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return [];
  const dpr = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * dpr);
  const pixelHeight = Math.round(height * dpr);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const scale = Math.min((width - 4) / spec.length, (height - 4) / spec.width);
  const halfLength = spec.length / 2;
  const halfWidth = spec.width / 2;

  ctx.save();
  ctx.translate(width / 2, height / 2);
  ctx.scale(scale, scale);
  ctx.lineWidth = 2.6 / scale;
  ctx.strokeStyle = COURT_INK;
  ctx.strokeRect(-halfLength, -halfWidth, spec.length, spec.width);
  ctx.beginPath();
  ctx.moveTo(0, -halfWidth);
  ctx.lineTo(0, halfWidth);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(0, 0, spec.centerRadius, 0, 2 * Math.PI);
  ctx.stroke();

  // Draw the left half, then mirror its markings across midcourt.
  for (const direction of [1, -1]) {
    ctx.save();
    ctx.scale(direction, 1);
    const baseline = -halfLength;
    const hoop = baseline + spec.basketDist;
    const freeThrow = baseline + spec.ftDist;
    const cornerAngle = Math.asin(spec.threeCorner / spec.threeRadius);
    const arcStart = hoop + Math.cos(cornerAngle) * spec.threeRadius;
    ctx.strokeRect(baseline, -spec.laneWidth / 2, spec.ftDist, spec.laneWidth);
    ctx.beginPath();
    ctx.arc(freeThrow, 0, spec.ftRadius, -Math.PI / 2, Math.PI / 2);
    ctx.stroke();
    ctx.setLineDash([5 / scale, 4 / scale]);
    ctx.beginPath();
    ctx.arc(freeThrow, 0, spec.ftRadius, Math.PI / 2, 3 * Math.PI / 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(baseline, -spec.threeCorner);
    ctx.lineTo(arcStart, -spec.threeCorner);
    ctx.arc(hoop, 0, spec.threeRadius, -cornerAngle, cornerAngle);
    ctx.lineTo(baseline, spec.threeCorner);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(baseline + spec.backboardDist, -.78);
    ctx.lineTo(baseline + spec.backboardDist, .78);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(hoop, 0, .23, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.restore();
  }
  ctx.restore();

  // World -Y is the near sideline. Rotate the court for an opposite-side camera.
  const xSlope = homography && homography[0][0] * homography[2][2] - homography[0][2] * homography[2][0];
  const direction = xSlope < 0 ? -1 : 1;
  const point = ({ x, y }) => ({
    x: width / 2 + x * scale * direction,
    y: height / 2 - y * scale * direction,
  });
  const radius = Math.max(7, Math.min(15, width * .016));
  const onCourt = ({ x, y }) => Math.abs(x) <= halfLength && Math.abs(y) <= halfWidth;
  if (trail?.length > 1 && selected) {
    ctx.strokeStyle = trackColor(selected);
    ctx.lineWidth = 2;
    for (let index = 1; index < trail.length; index++) {
      const from = trail[index - 1];
      const to = trail[index];
      if (!onCourt(from) || !onCourt(to) || to.time - from.time > .25) continue;
      const start = point(from);
      const end = point(to);
      ctx.setLineDash(from.estimated || to.estimated ? [4, 4] : []);
      ctx.globalAlpha = .25 + .55 * index / trail.length;
      ctx.beginPath();
      ctx.moveTo(start.x, start.y);
      ctx.lineTo(end.x, end.y);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
  }

  const hits = [];
  for (const player of players) {
    if (!onCourt(player)) continue;
    const pos = point(player);
    const active = player.key === selected?.key;
    const size = active ? radius * 1.32 : radius;
    ctx.lineWidth = 2;
    ctx.fillStyle = player.team === 1 ? '#eff5fc' : trackColor(player);
    ctx.strokeStyle = trackColor(player);
    ctx.setLineDash(player.estimated ? [3, 3] : []);
    ctx.globalAlpha = player.estimated ? .65 : 1;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, size, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    hits.push({ ...pos, radius: size, key: player.key });
  }

  if (ball && onCourt(ball)) {
    const pos = point(ball);
    const size = Math.max(4, radius * .48);
    ctx.fillStyle = BALL_COLOR;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, size, 0, 2 * Math.PI);
    ctx.fill();
    if (ball.occluded) {
      ctx.strokeStyle = BALL_COLOR;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 2]);
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, size + 3, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  return hits;
}

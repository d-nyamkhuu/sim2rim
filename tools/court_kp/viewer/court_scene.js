// Shared Three.js 3D Basketball Court Scene (used by BOTH Python GPU and Browser WebGPU backends).
// Coordinate mapping from Sim2Rim (X=length, Y=width, Z=up) -> Three.js (X=length, Y=up, Z=-width):
//   three_x =  sim_x
//   three_y =  sim_z
//   three_z = -sim_y

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { LEAGUE_SPECS } from './court_specs.js';

export { LEAGUE_SPECS };

function makeShadowTexture() {
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 4, 32, 32, 30);
  g.addColorStop(0, 'rgba(0,0,0,0.55)');
  g.addColorStop(0.55, 'rgba(0,0,0,0.22)');
  g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

function makeProceduralWoodTexture() {
  const c = document.createElement('canvas');
  c.width = 512; c.height = 256;
  const ctx = c.getContext('2d');
  // Classic NBA maple hardwood planks with subtle warm tone variation
  ctx.fillStyle = '#c89b63';
  ctx.fillRect(0, 0, 512, 256);
  const plankH = 8;
  for (let y = 0; y < 256; y += plankH) {
    let x = -((y * 37) % 96);
    while (x < 512) {
      const w = 64 + (((x * 13 + y * 7) & 3) * 24);
      const tone = (((x * 17 + y * 31) % 21) - 10);
      const r = Math.max(150, Math.min(225, 198 + tone));
      const g = Math.max(115, Math.min(185, 152 + Math.round(tone * 0.85)));
      const b = Math.max(70, Math.min(130, 96 + Math.round(tone * 0.65)));
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(x, y, w - 1, plankH - 1);
      ctx.fillStyle = 'rgba(72, 44, 18, 0.14)';
      ctx.fillRect(x, y + plankH - 1, w, 1);
      ctx.fillRect(x + w - 1, y, 1, plankH);
      x += w;
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(5, 3);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeRefStripeTexture() {
  const c = document.createElement('canvas');
  c.width = 64; c.height = 64;
  const ctx = c.getContext('2d');
  for (let x = 0; x < 64; x += 8) {
    ctx.fillStyle = ((x / 8) % 2 === 0) ? '#f1f5f9' : '#1e293b';
    ctx.fillRect(x, 0, 8, 64);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeBasketballTexture() {
  const c = document.createElement('canvas');
  c.width = 128; c.height = 64;
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#ea580c';
  ctx.fillRect(0, 0, 128, 64);
  ctx.strokeStyle = '#1c1917';
  ctx.lineWidth = 2.4;
  // Equator & meridian seams
  ctx.beginPath(); ctx.moveTo(0, 32); ctx.lineTo(128, 32); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(32, 0); ctx.lineTo(32, 64); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(96, 0); ctx.lineTo(96, 64); ctx.stroke();
  // Curved side ribs
  ctx.beginPath(); ctx.arc(0, 32, 22, -Math.PI / 2, Math.PI / 2); ctx.stroke();
  ctx.beginPath(); ctx.arc(64, 32, 22, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.arc(128, 32, 22, Math.PI / 2, 1.5 * Math.PI); ctx.stroke();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class Court3DScene {
  constructor(container) {
    this.container = container;
    this.league = 'nba';
    this.cameraMode = 'oblique'; // 'broadcast' | 'oblique' | 'top' | 'baseline' | 'free'
    this.showLines = true;
    this.showHoops = true;
    this.showPlayers = true;
    this.showBall = true;
    this.showFloorTexture = false; // Clean 3D tactical hardwood by default (no video overlay!)

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b0e14);
    this.scene.fog = new THREE.Fog(0x0b0e14, 48, 115);

    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.2, 250);
    this.camera.position.set(0, 16.5, 30.0);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.domElement.style.display = 'block';
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 75;
    this._orbitActiveUntil = 0;
    this.controls.addEventListener('start', () => {
      this._orbitActiveUntil = performance.now() + 600;
      if (this.cameraMode !== 'free') {
        this.cameraMode = 'free';
        if (this.onCameraModeChange) this.onCameraModeChange('free');
      }
    });
    this.controls.addEventListener('change', () => {
      if (this.cameraMode === 'free') {
        this._orbitActiveUntil = performance.now() + 350;
      }
    });

    // Arena studio lighting
    const hemi = new THREE.HemisphereLight(0xfff8ee, 0x1a2230, 0.95);
    this.scene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xffffff, 0.9);
    keyLight.position.set(8, 24, 14);
    this.scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xcce0ff, 0.45);
    fillLight.position.set(-14, 16, -12);
    this.scene.add(fillLight);

    // Outer arena apron
    const apronGeo = new THREE.PlaneGeometry(140, 140);
    const apronMat = new THREE.MeshStandardMaterial({ color: 0x111622, roughness: 0.95, metalness: 0.05 });
    const apron = new THREE.Mesh(apronGeo, apronMat);
    apron.rotation.x = -Math.PI / 2;
    apron.position.y = -0.04;
    this.scene.add(apron);

    this.woodTex = makeProceduralWoodTexture();
    this.shadowTex = makeShadowTexture();

    this.courtGroup = new THREE.Group();
    this.scene.add(this.courtGroup);
    this.linesGroup = new THREE.Group();
    this.scene.add(this.linesGroup);
    this.hoopsGroup = new THREE.Group();
    this.scene.add(this.hoopsGroup);
    this.playersGroup = new THREE.Group();
    this.scene.add(this.playersGroup);

    // Live / precomputed hardwood mosaic overlay mesh
    this.mosaicMesh = null;
    this.mosaicTex = null;

    // Stylized 3D basketball player figure pool (shared geometries, per-team materials!)
    this.playerPool = [];
    this.slotByTrackId = new Map();
    this.trackedEntities = [];
    this._nextTrackId = 1;
    this._animClock = 0;

    this.shadowGeo = new THREE.PlaneGeometry(1.15, 1.15);
    this.shadowMat = new THREE.MeshBasicMaterial({
      map: this.shadowTex, transparent: true, depthWrite: false, opacity: 0.72,
    });
    this.ringGeo = new THREE.RingGeometry(0.38, 0.50, 28);
    this.arrowGeo = new THREE.ConeGeometry(0.11, 0.24, 3);
    this.arrowGeo.rotateX(Math.PI / 2);

    // Shared 3D humanoid figure geometries (normalized for ~1.96m basketball player)
    this.headGeo = new THREE.SphereGeometry(0.135, 16, 12);
    this.torsoGeo = new THREE.CapsuleGeometry(0.175, 0.34, 6, 12);
    this.shortsGeo = new THREE.CylinderGeometry(0.17, 0.195, 0.26, 12);
    this.armGeo = new THREE.CapsuleGeometry(0.055, 0.34, 4, 8);
    this.legGeo = new THREE.CapsuleGeometry(0.068, 0.48, 4, 8);
    this.shoeGeo = new THREE.BoxGeometry(0.13, 0.09, 0.24);

    // Team A / Team B / Referee materials (dynamically tinted by detected jersey colors!)
    this.skinMat = new THREE.MeshStandardMaterial({ color: 0xe2c7a8, roughness: 0.65, metalness: 0.04 });
    this.shoeMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.55 });
    this.teamAMat = new THREE.MeshStandardMaterial({ color: 0x38bdf8, roughness: 0.42, metalness: 0.08 });
    this.teamAShortsMat = new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.52 });
    this.teamARingMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false });
    this.teamBMat = new THREE.MeshStandardMaterial({ color: 0xf43f5e, roughness: 0.42, metalness: 0.08 });
    this.teamBShortsMat = new THREE.MeshStandardMaterial({ color: 0xbe123c, roughness: 0.52 });
    this.teamBRingMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e, transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false });

    this.refTex = makeRefStripeTexture();
    this.refJerseyMat = new THREE.MeshStandardMaterial({ map: this.refTex, roughness: 0.55 });
    this.refPantsMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.65 });
    this.refRingMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.92, side: THREE.DoubleSide, depthWrite: false });
    this.holderRingMat = new THREE.MeshBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.98, side: THREE.DoubleSide, depthWrite: false });

    // Textured 3D Basketball + ground shadow + vertical elevation drop-line + fading arc trail
    this.ballTex = makeBasketballTexture();
    this.ballMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.145, 24, 18),
      new THREE.MeshStandardMaterial({
        map: this.ballTex, emissive: 0xff5500, emissiveIntensity: 0.22, roughness: 0.42, metalness: 0.05,
      })
    );
    this.ballMesh.visible = false;
    this.scene.add(this.ballMesh);

    this.ballShadow = new THREE.Mesh(
      new THREE.CircleGeometry(0.28, 20),
      new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.45, depthWrite: false })
    );
    this.ballShadow.rotation.x = -Math.PI / 2;
    this.ballShadow.position.y = 0.016;
    this.ballShadow.visible = false;
    this.scene.add(this.ballShadow);

    this.ballDropRing = new THREE.Mesh(
      new THREE.RingGeometry(0.18, 0.27, 24),
      new THREE.MeshBasicMaterial({ color: 0xff7a1a, transparent: true, opacity: 0.85, side: THREE.DoubleSide, depthWrite: false })
    );
    this.ballDropRing.rotation.x = -Math.PI / 2;
    this.ballDropRing.position.y = 0.018;
    this.ballDropRing.visible = false;
    this.scene.add(this.ballDropRing);

    this.ballDropLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: 0xff8c2b, transparent: true, opacity: 0.55 })
    );
    this.ballDropLine.visible = false;
    this.scene.add(this.ballDropLine);

    this.ballTrailPts = [];
    const trailGeo = new THREE.BufferGeometry();
    this.ballTrailLine = new THREE.Line(
      trailGeo,
      new THREE.LineBasicMaterial({ color: 0xff8c2b, transparent: true, opacity: 0.9 })
    );
    this.scene.add(this.ballTrailLine);
    this.lastBallPos = null;

    // Live broadcast camera target state
    this.lastBroadcastCam = null;
    this._targetCamPos = new THREE.Vector3(0, 14, 24);
    this._targetLookAt = new THREE.Vector3(0, 0, 0);
    this._targetFov = 42;
    this._animatingPreset = false;

    this.buildCourt('nba');
    this.setCameraMode('oblique');

    this._onResize = () => this.resize();
    window.addEventListener('resize', this._onResize);
    if (typeof ResizeObserver !== 'undefined') {
      this._resizeObs = new ResizeObserver(() => this.resize());
      this._resizeObs.observe(container);
    }
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  buildCourt(league = 'nba', mosaicPadM = 1.5) {
    this.league = LEAGUE_SPECS[league] ? league : 'nba';
    const s = LEAGUE_SPECS[this.league];
    const L = s.length / 2;
    const W = s.width / 2;

    this.courtGroup.clear();
    this.linesGroup.clear();
    this.hoopsGroup.clear();

    // Base procedural maple hardwood + pro-arena colored apron & painted key lanes
    const apronW = s.length + mosaicPadM * 2;
    const apronH = s.width + mosaicPadM * 2;
    const borderMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(apronW + 1.4, apronH + 1.4),
      new THREE.MeshStandardMaterial({ color: 0x162238, roughness: 0.75, metalness: 0.08 })
    );
    borderMesh.rotation.x = -Math.PI / 2;
    borderMesh.position.y = -0.02;
    this.courtGroup.add(borderMesh);

    const floorMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(s.length, s.width),
      new THREE.MeshStandardMaterial({ map: this.woodTex, roughness: 0.42, metalness: 0.04 })
    );
    floorMesh.rotation.x = -Math.PI / 2;
    floorMesh.position.y = -0.006;
    this.courtGroup.add(floorMesh);

    // Painted key lanes & subtle center-court circle tint (NBA arena feel!)
    const paintMat = new THREE.MeshStandardMaterial({
      color: 0x1d3557, roughness: 0.48, metalness: 0.05, transparent: true, opacity: 0.88,
    });
    const centerFillMat = new THREE.MeshStandardMaterial({
      color: 0x1e3a5f, roughness: 0.48, metalness: 0.05, transparent: true, opacity: 0.38,
    });
    for (const side of [-1, 1]) {
      const paint = new THREE.Mesh(new THREE.PlaneGeometry(s.ftDist, s.laneWidth), paintMat);
      paint.rotation.x = -Math.PI / 2;
      paint.position.set(side * (L - s.ftDist * 0.5), -0.002, 0);
      this.courtGroup.add(paint);
    }
    const centerDisc = new THREE.Mesh(new THREE.CircleGeometry(s.centerRadius, 48), centerFillMat);
    centerDisc.rotation.x = -Math.PI / 2;
    centerDisc.position.y = -0.002;
    this.courtGroup.add(centerDisc);

    // Unwarped broadcast hardwood texture overlay plane (Python GPU precomputed mosaic)
    const mosaicGeo = new THREE.PlaneGeometry(apronW, apronH);
    const mosaicMat = new THREE.MeshBasicMaterial({
      map: this.mosaicTex || null,
      transparent: true,
      opacity: this.mosaicTex ? 1.0 : 0.0,
      depthWrite: false,
    });
    this.mosaicMesh = new THREE.Mesh(mosaicGeo, mosaicMat);
    this.mosaicMesh.rotation.x = -Math.PI / 2;
    this.mosaicMesh.position.y = 0.002;
    this.mosaicMesh.visible = this.showFloorTexture;
    this.courtGroup.add(this.mosaicMesh);

    // 60 FPS GPU ShaderMaterial projecting live <video> VideoTexture via homography uH (0.05 ms!)
    const liveFloorMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        uVideo: { value: this.liveVideoTex || null },
        uH: { value: new THREE.Matrix3() },
        uHasLive: { value: 0.0 },
        uBottomClip: { value: 0.88 },
        uKappa: { value: 0.0 },
        uInvAspect: { value: 9.0 / 16.0 },
      },
      vertexShader: `
        varying vec2 vWorldXY;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorldXY = vec2(wp.x, -wp.z);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: `
        varying vec2 vWorldXY;
        uniform sampler2D uVideo;
        uniform mat3 uH;
        uniform float uHasLive;
        uniform float uBottomClip;
        uniform float uKappa;
        uniform float uInvAspect;
        void main() {
          if (uHasLive < 0.5) discard;
          vec3 p = uH * vec3(vWorldXY, 1.0);
          if (p.z <= 1e-5) discard;
          vec2 uv0 = p.xy / p.z;
          // Apply image-normalized radial lens distortion (undoing broadcast telephoto pincushion/barrel bow!)
          vec2 duv = uv0 - 0.5;
          vec2 dn = duv * vec2(2.0, 2.0 * uInvAspect);
          float r2 = dot(dn, dn);
          vec2 uv = 0.5 + duv * (1.0 + uKappa * r2);
          if (uv.x < 0.008 || uv.x > 0.992 || uv.y < 0.008 || uv.y > uBottomClip) discard;
          vec4 col = texture2D(uVideo, vec2(uv.x, 1.0 - uv.y));
          float fx = smoothstep(0.008, 0.045, uv.x) * smoothstep(0.992, 0.955, uv.x);
          float fy = smoothstep(0.008, 0.045, uv.y) * smoothstep(uBottomClip, uBottomClip - 0.055, uv.y);
          gl_FragColor = vec4(col.rgb, fx * fy);
        }
      `,
    });
    this.liveFloorMesh = new THREE.Mesh(new THREE.PlaneGeometry(apronW, apronH), liveFloorMat);
    this.liveFloorMesh.rotation.x = -Math.PI / 2;
    this.liveFloorMesh.position.y = 0.004;
    this.liveFloorMesh.visible = false;
    this.courtGroup.add(this.liveFloorMesh);

    // Crisp 3D court markings slightly above floor
    const lineMat = new THREE.LineBasicMaterial({ color: 0xf4f7fb, transparent: true, opacity: 0.85 });
    const addPolyline = (ptsSim, y = 0.012) => {
      const vecs = ptsSim.map(([x, yy]) => new THREE.Vector3(x, y, -yy));
      const geo = new THREE.BufferGeometry().setFromPoints(vecs);
      this.linesGroup.add(new THREE.Line(geo, lineMat));
    };
    const addArc = (cx, cy, r, a0Deg, a1Deg, n = 48) => {
      const pts = [];
      for (let i = 0; i <= n; i++) {
        const th = ((a0Deg + (a1Deg - a0Deg) * (i / n)) * Math.PI) / 180;
        pts.push([cx + r * Math.cos(th), cy + r * Math.sin(th)]);
      }
      addPolyline(pts);
    };

    // Boundary + midcourt + center circle
    addPolyline([[-L, -W], [L, -W], [L, W], [-L, W], [-L, -W]]);
    addPolyline([[0, -W], [0, W]]);
    addArc(0, 0, s.centerRadius, 0, 360, 64);

    for (const side of [-1, 1]) {
      const base = side * L;
      const ftx = side * (L - s.ftDist);
      const bx = side * (L - s.basketDist);
      const bbx = side * (L - s.backboardDist);
      const lw = s.laneWidth / 2;
      const inward = -side;

      // Key / paint
      addPolyline([[base, -lw], [ftx, -lw], [ftx, lw], [base, lw]]);
      addArc(ftx, 0, s.ftRadius, 0, 360, 48);

      // 3-point arc + corner lines
      const ac = inward > 0 ? 0 : 180;
      const beta = (Math.asin(Math.min(1, s.threeCorner / s.threeRadius)) * 180) / Math.PI;
      const arcPts = [];
      for (let i = 0; i <= 48; i++) {
        const th = ((ac - beta + 2 * beta * (i / 48)) * Math.PI) / 180;
        arcPts.push([bx + s.threeRadius * Math.cos(th), s.threeRadius * Math.sin(th)]);
      }
      if (arcPts[0][1] > arcPts[arcPts.length - 1][1]) arcPts.reverse();
      addPolyline([[base, -s.threeCorner], ...arcPts, [base, s.threeCorner]]);

      // Restricted area arc
      addArc(bx, 0, s.restrictedRadius, ac - 90, ac + 90, 28);

      // 3D Stanchion + Glass Backboard + Orange Rim + Net
      this._buildHoop(side, base, bbx, bx, s);
    }

    this.linesGroup.visible = this.showLines;
    this.hoopsGroup.visible = this.showHoops;
  }

  _buildHoop(side, baseX, bbx, bx, s) {
    const g = new THREE.Group();
    const postMat = new THREE.MeshStandardMaterial({ color: 0x262c38, roughness: 0.45, metalness: 0.4 });
    const padMat = new THREE.MeshStandardMaterial({ color: 0x1d4ed8, roughness: 0.7 });

    // Padded base sitting behind baseline
    const baseOut = baseX + side * 1.45;
    const baseBox = new THREE.Mesh(new THREE.BoxGeometry(1.15, 0.95, 1.05), padMat);
    baseBox.position.set(baseOut, 0.475, 0);
    g.add(baseBox);

    // Vertical column
    const col = new THREE.Mesh(new THREE.BoxGeometry(0.28, 3.15, 0.28), postMat);
    col.position.set(baseOut - side * 0.15, 1.9, 0);
    g.add(col);

    // Horizontal boom arm to backboard
    const armLen = Math.abs(baseOut - side * 0.15 - bbx);
    const arm = new THREE.Mesh(new THREE.BoxGeometry(armLen, 0.22, 0.22), postMat);
    arm.position.set((baseOut - side * 0.15 + bbx) * 0.5, 3.35, 0);
    g.add(arm);

    // Tempered glass backboard
    const bbCenterY = s.bbBottom + s.bbHeight / 2;
    const glassMat = new THREE.MeshPhysicalMaterial({
      color: 0xdbeafe, transparent: true, opacity: 0.26, roughness: 0.1, metalness: 0.1,
    });
    const glass = new THREE.Mesh(new THREE.BoxGeometry(0.04, s.bbHeight, s.bbWidth), glassMat);
    glass.position.set(bbx, bbCenterY, 0);
    g.add(glass);

    // Backboard outer white frame + shooter's square
    const frameMat = new THREE.LineBasicMaterial({ color: 0xf8fafc });
    const hw = s.bbWidth / 2;
    const top = s.bbBottom + s.bbHeight;
    const mkRect = (x, y0, y1, z0, z1) => {
      const pts = [
        new THREE.Vector3(x, y0, z0), new THREE.Vector3(x, y0, z1),
        new THREE.Vector3(x, y1, z1), new THREE.Vector3(x, y1, z0),
        new THREE.Vector3(x, y0, z0),
      ];
      return new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), frameMat);
    };
    g.add(mkRect(bbx - side * 0.025, s.bbBottom, top, -hw, hw));
    g.add(mkRect(bbx - side * 0.026, s.rimHeight - 0.02, s.rimHeight + 0.45, -0.30, 0.30));

    // Orange rim torus
    const rim = new THREE.Mesh(
      new THREE.TorusGeometry(0.2286, 0.016, 10, 28),
      new THREE.MeshStandardMaterial({ color: 0xff5a1f, metalness: 0.5, roughness: 0.3 })
    );
    rim.rotation.x = Math.PI / 2;
    rim.position.set(bx, s.rimHeight, 0);
    g.add(rim);

    // Simple tapered net wireframe
    const netMat = new THREE.LineBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0.72 });
    const nStrands = 12;
    for (let i = 0; i < nStrands; i++) {
      const a0 = (i / nStrands) * Math.PI * 2;
      const a1 = ((i + 1) / nStrands) * Math.PI * 2;
      const pTop = new THREE.Vector3(bx + 0.22 * Math.cos(a0), s.rimHeight, 0.22 * Math.sin(a0));
      const pMid = new THREE.Vector3(bx + 0.14 * Math.cos((a0 + a1) / 2), s.rimHeight - 0.22, 0.14 * Math.sin((a0 + a1) / 2));
      const pBot = new THREE.Vector3(bx + 0.12 * Math.cos(a0), s.rimHeight - 0.42, 0.12 * Math.sin(a0));
      g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([pTop, pMid, pBot]), netMat));
    }

    this.hoopsGroup.add(g);
  }

  setFloorTextureFromImage(imgOrCanvas) {
    if (this.mosaicTex) this.mosaicTex.dispose();
    this.mosaicTex = new THREE.Texture(imgOrCanvas);
    this.mosaicTex.colorSpace = THREE.SRGBColorSpace;
    this.mosaicTex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    this.mosaicTex.needsUpdate = true;
    if (this.mosaicMesh) {
      this.mosaicMesh.material.map = this.mosaicTex;
      this.mosaicMesh.material.opacity = 1.0;
      this.mosaicMesh.material.needsUpdate = true;
    }
    if (this.liveFloorMesh) {
      this.liveFloorMesh.visible = false;
      this.liveFloorMesh.material.uniforms.uHasLive.value = 0.0;
    }
  }

  setLiveVideoSource(videoOrImgEl) {
    if (this.liveVideoTex) this.liveVideoTex.dispose();
    if (videoOrImgEl && videoOrImgEl.tagName === 'VIDEO') {
      this.liveVideoTex = new THREE.VideoTexture(videoOrImgEl);
    } else if (videoOrImgEl && videoOrImgEl.tagName === 'CANVAS') {
      this.liveVideoTex = new THREE.CanvasTexture(videoOrImgEl);
      this.liveVideoTex.needsUpdate = true;
    } else if (videoOrImgEl) {
      this.liveVideoTex = new THREE.Texture(videoOrImgEl);
      this.liveVideoTex.needsUpdate = true;
    } else {
      this.liveVideoTex = null;
    }
    if (this.liveVideoTex) {
      this.liveVideoTex.colorSpace = THREE.SRGBColorSpace;
      this.liveVideoTex.minFilter = THREE.LinearFilter;
      this.liveVideoTex.magFilter = THREE.LinearFilter;
    }
    if (this.liveFloorMesh) {
      this.liveFloorMesh.material.uniforms.uVideo.value = this.liveVideoTex;
    }
  }

  markLiveFloorDirty() {
    if (this.liveVideoTex && this.liveVideoTex.isCanvasTexture) {
      this.liveVideoTex.needsUpdate = true;
    }
  }

  updateLiveFloorHomography(H, videoW, videoH, bottomClip = 0.88, kappa = 0.0) {
    if (!this.liveFloorMesh || !this.liveVideoTex || !H) return;
    // Normalize H from pixel space -> [0, 1] UV space: u_norm = u / W, v_norm = v / H
    // Three.js Matrix3.set takes row-major arguments and stores column-major for GLSL!
    const invW = 1.0 / Math.max(1, videoW);
    const invH = 1.0 / Math.max(1, videoH);
    this.liveFloorMesh.material.uniforms.uH.value.set(
      H[0][0] * invW, H[0][1] * invW, H[0][2] * invW,
      H[1][0] * invH, H[1][1] * invH, H[1][2] * invH,
      H[2][0], H[2][1], H[2][2]
    );
    this.liveFloorMesh.material.uniforms.uBottomClip.value = bottomClip;
    this.liveFloorMesh.material.uniforms.uKappa.value = Number.isFinite(kappa) ? kappa : 0.0;
    this.liveFloorMesh.material.uniforms.uInvAspect.value = Math.max(1, videoH) / Math.max(1, videoW);
    this.liveFloorMesh.material.uniforms.uHasLive.value = 1.0;
    this.liveFloorMesh.visible = this.showFloorTexture;
    if (this.mosaicMesh) this.mosaicMesh.material.opacity = 0.0;
  }

  clearLiveFloor() {
    if (this.liveFloorMesh) {
      this.liveFloorMesh.visible = false;
      this.liveFloorMesh.material.uniforms.uHasLive.value = 0.0;
    }
  }

  markFloorTextureDirty() {
    if (this.mosaicTex) this.mosaicTex.needsUpdate = true;
  }

  setCameraMode(mode) {
    this.cameraMode = mode;
    if (mode === 'oblique') {
      // Frame the full court + both 3D stanchions & backboards cleanly
      this._targetCamPos.set(0, 16.5, 30.0);
      this._targetLookAt.set(0, 0.8, 0);
      this._targetFov = 42;
      this._animatingPreset = true;
    } else if (mode === 'top') {
      this._targetCamPos.set(0, 38, 0.01);
      this._targetLookAt.set(0, 0, 0);
      this._targetFov = 46;
      this._animatingPreset = true;
    } else if (mode === 'baseline') {
      const L = LEAGUE_SPECS[this.league].length / 2;
      this._targetCamPos.set(-L - 6.5, 6.2, 8.5);
      this._targetLookAt.set(2.0, 1.5, 0);
      this._targetFov = 46;
      this._animatingPreset = true;
    } else if (mode === 'broadcast') {
      this._animatingPreset = false;
      if (this.lastBroadcastCam) this._applyBroadcastCamera(this.lastBroadcastCam);
    }
  }

  _applyBroadcastCamera(cam) {
    // cam: { K, R, t, videoW, videoH }
    const { K, R, t, videoW, videoH } = cam;
    if (!K || !R || !t) return;
    // Sim2Rim (X, Y, Z) -> Three (X, Z, -Y): M = [[1,0,0],[0,0,1],[0,-1,0]]
    // OpenCV cam -> Three cam: F = diag(1, -1, -1)
    // pos_sim = -R^T t
    const Rt = [
      [R[0][0], R[1][0], R[2][0]],
      [R[0][1], R[1][1], R[2][1]],
      [R[0][2], R[1][2], R[2][2]],
    ];
    const px = -(Rt[0][0] * t[0] + Rt[0][1] * t[1] + Rt[0][2] * t[2]);
    const py = -(Rt[1][0] * t[0] + Rt[1][1] * t[1] + Rt[1][2] * t[2]);
    const pz = -(Rt[2][0] * t[0] + Rt[2][1] * t[1] + Rt[2][2] * t[2]);

    // R_wc_three = M @ R^T @ F
    // Columns of R^T are rows of R: c0 = R[0], c1 = R[1], c2 = R[2]
    // Multiply columns by F = (1, -1, -1) and map each col through M: (x, y, z) -> (x, z, -y)
    const mapM = (v) => [v[0], v[2], -v[1]];
    const c0 = mapM([R[0][0], R[0][1], R[0][2]]);
    const c1 = mapM([-R[1][0], -R[1][1], -R[1][2]]);
    const c2 = mapM([-R[2][0], -R[2][1], -R[2][2]]);

    const m4 = new THREE.Matrix4();
    m4.set(
      c0[0], c1[0], c2[0], px,
      c0[1], c1[1], c2[1], pz,
      c0[2], c1[2], c2[2], -py,
      0, 0, 0, 1
    );
    const pos = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    const scl = new THREE.Vector3();
    m4.decompose(pos, quat, scl);

    const fy = K[1][1];
    const fov = (2 * Math.atan((videoH * 0.5) / Math.max(1, fy)) * 180) / Math.PI;
    this.camera.fov = Math.min(85, Math.max(12, fov));
    this.camera.updateProjectionMatrix();
    this.camera.position.copy(pos);
    this.camera.quaternion.copy(quat);

    // Keep OrbitControls target aligned along camera forward ray so switching to free-orbit is seamless
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(quat);
    const dist = Math.min(28, Math.max(8, pos.length()));
    this.controls.target.copy(pos).addScaledVector(fwd, dist);
  }

  setTeamColors(hexA, hexB) {
    if (hexA) {
      const cA = new THREE.Color(hexA);
      this.teamAMat.color.copy(cA);
      this.teamAShortsMat.color.copy(cA).multiplyScalar(0.76);
      this.teamARingMat.color.copy(cA);
    }
    if (hexB) {
      const cB = new THREE.Color(hexB);
      this.teamBMat.color.copy(cB);
      this.teamBShortsMat.color.copy(cB).multiplyScalar(0.76);
      this.teamBRingMat.color.copy(cB);
    }
  }

  _ensurePlayerSlot(idx) {
    while (this.playerPool.length <= idx) {
      const grp = new THREE.Group();

      const shadow = new THREE.Mesh(this.shadowGeo, this.shadowMat);
      shadow.rotation.x = -Math.PI / 2;
      shadow.position.y = 0.014;
      grp.add(shadow);

      const ring = new THREE.Mesh(this.ringGeo, this.teamARingMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.019;
      grp.add(ring);

      // Articulated 3D basketball figure pivoted at feet (Y=0), non-directional
      const body = new THREE.Group();

      // Left & right legs + shoes (pivoted at hip Y=0.88 for subtle running stride!)
      const leftHip = new THREE.Group();
      leftHip.position.set(-0.105, 0.88, 0);
      const leftLeg = new THREE.Mesh(this.legGeo, this.skinMat);
      leftLeg.position.y = -0.40;
      const leftShoe = new THREE.Mesh(this.shoeGeo, this.shoeMat);
      leftShoe.position.set(0, -0.83, 0);
      leftHip.add(leftLeg, leftShoe);

      const rightHip = new THREE.Group();
      rightHip.position.set(0.105, 0.88, 0);
      const rightLeg = new THREE.Mesh(this.legGeo, this.skinMat);
      rightLeg.position.y = -0.40;
      const rightShoe = new THREE.Mesh(this.shoeGeo, this.shoeMat);
      rightShoe.position.set(0, -0.83, 0);
      rightHip.add(rightLeg, rightShoe);

      // Shorts & torso jersey
      const shorts = new THREE.Mesh(this.shortsGeo, this.teamAShortsMat);
      shorts.position.y = 0.94;
      const torso = new THREE.Mesh(this.torsoGeo, this.teamAMat);
      torso.position.y = 1.32;

      // Neutral athletic arms (no facing orientation)
      const leftArm = new THREE.Mesh(this.armGeo, this.skinMat);
      leftArm.position.set(-0.26, 1.24, 0);
      leftArm.rotation.z = 0.20;

      const rightArm = new THREE.Mesh(this.armGeo, this.skinMat);
      rightArm.position.set(0.26, 1.24, 0);
      rightArm.rotation.z = -0.20;

      const head = new THREE.Mesh(this.headGeo, this.skinMat);
      head.position.y = 1.76;

      body.add(leftHip, rightHip, shorts, torso, leftArm, rightArm, head);
      grp.add(body);
      grp.visible = false;
      this.playersGroup.add(grp);
      this.playerPool.push({
        grp, body, shadow, ring, torso, shorts, leftHip, rightHip, leftLeg, rightLeg, leftArm, rightArm,
        curX: 0, curZ: 0, tgtX: 0, tgtZ: 0, speed: 0, initialized: false,
      });
    }
    return this.playerPool[idx];
  }

  resetEntities() {
    this.trackedEntities = [];
    this.slotByTrackId.clear();
    this.ballTrailPts = [];
    this.lastBallPos = null;
    if (this.ballMesh) this.ballMesh.visible = false;
    if (this.ballShadow) this.ballShadow.visible = false;
    if (this.ballDropRing) this.ballDropRing.visible = false;
    if (this.ballDropLine) this.ballDropLine.visible = false;
    if (this.ballTrailLine) this.ballTrailLine.visible = false;
    for (const slot of this.playerPool) {
      slot.grp.visible = false;
      slot.initialized = false;
      slot.trackId = null;
    }
  }

  updateFrame(frameState) {
    // frameState: { K, R, t, videoW, videoH, players, ball, teamColors, sceneCut }
    if (frameState.sceneCut) {
      this.resetEntities();
    }
    if (frameState.K && frameState.R && frameState.t) {
      this.lastBroadcastCam = {
        K: frameState.K, R: frameState.R, t: frameState.t,
        videoW: frameState.videoW || 1280, videoH: frameState.videoH || 720,
      };
      if (this.cameraMode === 'broadcast') {
        this._applyBroadcastCamera(this.lastBroadcastCam);
      }
    }
    if (frameState.teamColors && frameState.teamColors.length >= 2) {
      this.setTeamColors(frameState.teamColors[0], frameState.teamColors[1]);
    }

    // Match incoming detections to persistent 3D entity tracks:
    // Priority 1: Direct 1-to-1 binding by upstream Kalman trackId (when provided by webgpu_backend.js -> zero track-ID churn!)
    // Priority 2: Team-aware proximity matching fallback (for Python GPU bundles without trackId)
    const dets = (this.showPlayers && frameState.players) ? frameState.players : [];
    const matchedTrack = new Set();
    const matchedDet = new Set();
    const applyMatch = (ti, di) => {
      matchedTrack.add(ti);
      matchedDet.add(di);
      const tr = this.trackedEntities[ti];
      const d = dets[di];
      const dx = d.x - tr.x, dy = d.y - tr.y;
      const step = Math.hypot(dx, dy);
      tr.vx = typeof d.vx === 'number' ? d.vx : (tr.vx * 0.50 + dx * 0.50);
      tr.vy = typeof d.vy === 'number' ? d.vy : (tr.vy * 0.50 + dy * 0.50);
      tr.x = d.x;
      tr.y = d.y;
      const velMag = (typeof d.vx === 'number' && typeof d.vy === 'number') ? Math.hypot(d.vx, d.vy) : (step * 12.0);
      tr.speed = Math.min(8.0, tr.speed * 0.6 + velMag * 0.4);
      tr.height_m = d.height_m || tr.height_m;
      tr.holderConf = (tr.holderConf || 0) * 0.45 + (d.holderConf || 0) * 0.55;
      tr.isBallHolder = Boolean(d.isBallHolder);
      tr.hits = (tr.hits || 1) + 1;
      if (typeof d.team === 'number' && d.team >= 0) {
        // Keep 3D figure jersey color strictly consistent with the 2D detection box!
        tr.team = d.team;
        tr.teamVote = d.team === 1 ? 1.0 : -1.0;
      }
      tr.miss = 0;
    };

    // Pass 1: exact upstream trackId binding
    for (let ti = 0; ti < this.trackedEntities.length; ti++) {
      const tr = this.trackedEntities[ti];
      if (tr.extId == null) continue;
      for (let di = 0; di < dets.length; di++) {
        if (matchedDet.has(di)) continue;
        if (dets[di].trackId != null && dets[di].trackId === tr.extId) {
          applyMatch(ti, di);
          break;
        }
      }
    }

    // Pass 2: proximity fallback for detections without an upstream trackId
    const pairs = [];
    for (let ti = 0; ti < this.trackedEntities.length; ti++) {
      if (matchedTrack.has(ti)) continue;
      const tr = this.trackedEntities[ti];
      for (let di = 0; di < dets.length; di++) {
        if (matchedDet.has(di)) continue;
        const d = dets[di];
        if (d.trackId != null && tr.extId != null) continue;
        if ((d.role === 'referee') !== (tr.role === 'referee')) continue;
        const dist = Math.hypot(d.x - tr.x, d.y - tr.y);
        if (dist >= 2.0) continue;
        const sameTeam = (d.role === 'referee') || (typeof d.team !== 'number') || (d.team === tr.team);
        const cost = dist + (sameTeam ? 0.0 : 1.35);
        if (cost < 2.2) pairs.push({ cost, ti, di });
      }
    }
    pairs.sort((a, b) => a.cost - b.cost);
    for (const p of pairs) {
      if (matchedTrack.has(p.ti) || matchedDet.has(p.di)) continue;
      applyMatch(p.ti, p.di);
    }
    for (let di = 0; di < dets.length; di++) {
      if (matchedDet.has(di)) continue;
      const d = dets[di];
      const team = typeof d.team === 'number' ? d.team : 0;
      this.trackedEntities.push({
        id: this._nextTrackId++,
        extId: d.trackId != null ? d.trackId : null,
        x: d.x, y: d.y, vx: d.vx || 0, vy: d.vy || 0, speed: 0,
        role: d.role || 'player',
        team,
        teamVote: team === 1 ? 1.0 : -1.0,
        holderConf: d.holderConf || 0,
        isBallHolder: Boolean(d.isBallHolder),
        hits: 2,
        height_m: d.height_m || (d.role === 'referee' ? 1.84 : 1.98),
        miss: 0,
      });
    }
    for (let ti = this.trackedEntities.length - 1; ti >= 0; ti--) {
      if (!matchedTrack.has(ti)) {
        const tr = this.trackedEntities[ti];
        tr.miss++;
        // Drop unmatched tracks quickly (1-frame grace only) so 3D figure count ALWAYS matches 2D boxes!
        if (tr.miss > 1 || dets.length === 0) {
          this.trackedEntities.splice(ti, 1);
        } else {
          tr.x += (tr.vx || 0) * 0.35;
          tr.y += (tr.vy || 0) * 0.35;
          tr.isBallHolder = false;
        }
      }
    }

    // Update 3D basketball + shadow + vertical height drop-line + fading arc trail
    if (this.showBall && frameState.ball) {
      const b = frameState.ball;
      let bx = b.x, by = b.y, bz = Math.max(0.145, b.z || 1.5);
      // If held directly at a player's center, offset slightly outward toward the viewer (+Z = -Y) so the 3D ball
      // is clearly visible at the handler's hands instead of hidden inside their opaque torso!
      for (const tr of this.trackedEntities) {
        if (tr.miss === 0 && tr.role !== 'referee' && Math.hypot(bx - tr.x, by - tr.y) < 0.28 && bz < 1.9) {
          by -= 0.34;
          bz = Math.max(1.02, bz);
          break;
        }
      }
      const p3 = new THREE.Vector3(bx, bz, -by);
      if (this.lastBallPos && Math.hypot(bx - this.lastBallPos.x, by - this.lastBallPos.y) > 4.5) {
        this.ballTrailPts = [];
      } else if (this.lastBallPos) {
        // Gentle visual smoothing between frames in 3D scene so fast arcs glide seamlessly
        bx = this.lastBallPos.x * 0.25 + bx * 0.75;
        by = this.lastBallPos.y * 0.25 + by * 0.75;
        bz = this.lastBallPos.z * 0.25 + bz * 0.75;
        p3.set(bx, bz, -by);
      }
      this.ballMesh.position.copy(p3);
      this.ballMesh.rotation.x += 0.14;
      this.ballMesh.rotation.z += 0.08;
      this.ballMesh.visible = true;

      this.ballShadow.position.set(bx, 0.016, -by);
      const sScale = Math.max(0.45, 1.15 - bz * 0.16);
      this.ballShadow.scale.set(sScale, sScale, 1);
      this.ballShadow.visible = true;

      this.ballDropRing.position.set(bx, 0.018, -by);
      this.ballDropRing.visible = true;

      const linePos = this.ballDropLine.geometry.attributes.position;
      linePos.setXYZ(0, bx, 0.02, -by);
      linePos.setXYZ(1, bx, bz - 0.14, -by);
      linePos.needsUpdate = true;
      this.ballDropLine.visible = bz > 0.35;

      this.lastBallPos = { x: bx, y: by, z: bz };
      this.ballTrailPts.push(p3.clone());
      if (this.ballTrailPts.length > 28) this.ballTrailPts.shift();
      this.ballTrailLine.geometry.setFromPoints(this.ballTrailPts);
      this.ballTrailLine.visible = this.ballTrailPts.length >= 2;
    } else {
      this.ballMesh.visible = false;
      this.ballShadow.visible = false;
      this.ballDropRing.visible = false;
      this.ballDropLine.visible = false;
      if (this.ballTrailPts.length > 0) this.ballTrailPts.shift();
      this.ballTrailLine.visible = this.ballTrailPts.length >= 2;
    }

    // Render active detected tracks 1-to-1 with 2D detections (up to 10 players + 3 refs; never silently hide a detected player!)
    const visibleTracks = this.trackedEntities
      .filter((tr) => tr.miss === 0)
      .slice(0, 14);
    const nTr = visibleTracks.length;
    const renderPos = visibleTracks.map((tr) => ({ x: tr.x, y: tr.y }));
    const minSep = 0.42;
    for (let it = 0; it < 2; it++) {
      for (let i = 0; i < nTr; i++) {
        for (let j = i + 1; j < nTr; j++) {
          const dx = renderPos[j].x - renderPos[i].x;
          const dy = renderPos[j].y - renderPos[i].y;
          const d = Math.hypot(dx, dy);
          if (d < minSep) {
            const push = (minSep - d) * 0.5;
            const nx = d > 1e-4 ? dx / d : 1.0;
            const ny = d > 1e-4 ? dy / d : 0.0;
            renderPos[i].x -= nx * push;
            renderPos[i].y -= ny * push;
            renderPos[j].x += nx * push;
            renderPos[j].y += ny * push;
          }
        }
      }
    }

    // Push tracked 3D figures to stable trackId-bound pool slots (prevents figures from ever sliding across other rings!)
    const activeIds = new Set(visibleTracks.map((tr) => tr.id));
    for (const [tid, slotIdx] of this.slotByTrackId.entries()) {
      if (!activeIds.has(tid)) {
        const s = this.playerPool[slotIdx];
        if (s) { s.grp.visible = false; s.initialized = false; s.trackId = null; }
        this.slotByTrackId.delete(tid);
      }
    }
    const usedSlots = new Set(this.slotByTrackId.values());
    const hasExplicitHolder = visibleTracks.some((tr) => tr.isBallHolder);
    for (let i = 0; i < nTr; i++) {
      const tr = visibleTracks[i];
      let slotIdx = this.slotByTrackId.get(tr.id);
      if (slotIdx === undefined) {
        slotIdx = 0;
        while (usedSlots.has(slotIdx)) slotIdx++;
        this._ensurePlayerSlot(slotIdx);
        this.slotByTrackId.set(tr.id, slotIdx);
        usedSlots.add(slotIdx);
      }
      const slot = this._ensurePlayerSlot(slotIdx);
      slot.trackId = tr.id;
      const scaleH = Math.max(0.75, Math.min(1.22, (tr.height_m || 1.96) / 1.92));
      slot.body.scale.set(scaleH, scaleH, scaleH);
      slot.tgtX = renderPos[i].x;
      slot.tgtZ = -renderPos[i].y;
      if (!slot.initialized || Math.hypot(slot.tgtX - slot.curX, slot.tgtZ - slot.curZ) > 3.5) {
        slot.curX = slot.tgtX;
        slot.curZ = slot.tgtZ;
        slot.initialized = true;
      }
      slot.speed = tr.speed;

      const isHolder = tr.role !== 'referee' && (hasExplicitHolder ? Boolean(tr.isBallHolder) : false);
      if (tr.role === 'referee') {
        slot.torso.material = this.refJerseyMat;
        slot.shorts.material = this.refPantsMat;
        slot.leftLeg.material = this.refPantsMat;
        slot.rightLeg.material = this.refPantsMat;
        slot.ring.material = this.refRingMat;
      } else if (tr.team === 1) {
        slot.torso.material = this.teamBMat;
        slot.shorts.material = this.teamBShortsMat;
        slot.leftLeg.material = this.skinMat;
        slot.rightLeg.material = this.skinMat;
        slot.ring.material = isHolder ? this.holderRingMat : this.teamBRingMat;
      } else {
        slot.torso.material = this.teamAMat;
        slot.shorts.material = this.teamAShortsMat;
        slot.leftLeg.material = this.skinMat;
        slot.rightLeg.material = this.skinMat;
        slot.ring.material = isHolder ? this.holderRingMat : this.teamARingMat;
      }
      slot.grp.visible = true;
    }
  }

  render() {
    this._animClock += 0.016;
    if (this._animatingPreset && this.cameraMode !== 'broadcast' && this.cameraMode !== 'free') {
      this.camera.position.lerp(this._targetCamPos, 0.12);
      this.controls.target.lerp(this._targetLookAt, 0.12);
      if (Math.abs(this.camera.fov - this._targetFov) > 0.05) {
        this.camera.fov += (this._targetFov - this.camera.fov) * 0.12;
        this.camera.updateProjectionMatrix();
      }
      if (this.camera.position.distanceTo(this._targetCamPos) < 0.04) {
        this._animatingPreset = false;
      }
    }
    if (this.cameraMode !== 'broadcast') {
      this.controls.update();
    }

    // Smooth figure gliding matched to 25-30 FPS Kalman-smoothed inference cadence (0.80 lerp = crisp, zero double-lag!)
    for (let i = 0; i < this.playerPool.length; i++) {
      const slot = this.playerPool[i];
      if (!slot.grp.visible) continue;
      slot.curX += (slot.tgtX - slot.curX) * 0.80;
      slot.curZ += (slot.tgtZ - slot.curZ) * 0.80;
      slot.grp.position.set(slot.curX, 0, slot.curZ);

      const strideAmp = Math.min(0.45, slot.speed * 0.11);
      const swing = Math.sin(this._animClock * 10.5 + i * 1.7) * strideAmp;
      slot.leftHip.rotation.x = swing;
      slot.rightHip.rotation.x = -swing;
      slot.leftArm.rotation.x = -swing * 0.55;
      slot.rightArm.rotation.x = swing * 0.55;
    }

    this.linesGroup.visible = this.showLines;
    this.hoopsGroup.visible = this.showHoops;
    this.playersGroup.visible = this.showPlayers;
    if (!this.showBall) {
      this.ballMesh.visible = false;
      this.ballShadow.visible = false;
      this.ballDropRing.visible = false;
      this.ballDropLine.visible = false;
      this.ballTrailLine.visible = false;
    }
    if (this.mosaicMesh) this.mosaicMesh.visible = this.showFloorTexture;
    if (this.liveFloorMesh) {
      this.liveFloorMesh.visible = this.showFloorTexture && this.liveFloorMesh.material.uniforms.uHasLive.value > 0.5;
    }

    this.renderer.render(this.scene, this.camera);
  }
}

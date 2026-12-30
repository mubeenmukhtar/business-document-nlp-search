const canvas = document.getElementById("constellationBgCanvas");
const sceneState = window.__constellationScene || {
  targetX: 0,
  targetY: 0,
  scrollProgress: 0,
  pulseEnergy: 0,
  activeCluster: -1,
};

const FOLDER_COUNT = 6;
const FIELD_CENTER_X = 0.65;
const FIELD_BASE_Y = -1.72;
const TROUGH_RADIUS = 3.25;

// Sculpted Mexican-hat Higgs potential surface: V(r) = -a*r^2 + b*r^4
function higgsHeight(x, z, t = 0, pulse = 0, activeX = 0, activeZ = 0) {
  const r2 = (x * x + z * z) / 6.8;
  const bowl = (0.36 * r2 * r2 - 1.18 * r2) * 0.92 + 0.56;
  const breath = 0.045 * Math.sin(Math.sqrt(x * x + z * z) * 1.45 - t * 0.85);
  let ripple = 0;
  if (pulse > 0.005) {
    const dx = x - activeX;
    const dz = z - activeZ;
    const d = Math.sqrt(dx * dx + dz * dz);
    ripple = pulse * 0.24 * Math.exp(-d * 0.65) * Math.cos(d * 3.8 - (1 - pulse) * 8.0);
  }
  return bowl + breath + ripple;
}

// Smooth 4-stage camera choreography orbiting the Higgs field & real-world objects
const CAMERA_KEYFRAMES = [
  { p: 0.00, pos: [0.35, 2.15, 7.65], look: [0.65, -0.35, 0.0] },
  { p: 0.35, pos: [4.35, 2.85, 5.45], look: [0.70, -0.55, 0.0] },
  { p: 0.70, pos: [0.65, 5.95, 4.35], look: [0.65, -0.65, 0.0] },
  { p: 1.00, pos: [-3.25, 2.25, 6.35], look: [0.75, -0.45, 0.0] },
];

function sampleCameraPose(scrollP) {
  const p = Math.min(Math.max(scrollP, 0), 1);
  let a = CAMERA_KEYFRAMES[0];
  let b = CAMERA_KEYFRAMES[CAMERA_KEYFRAMES.length - 1];
  for (let i = 0; i < CAMERA_KEYFRAMES.length - 1; i++) {
    if (p >= CAMERA_KEYFRAMES[i].p && p <= CAMERA_KEYFRAMES[i + 1].p) {
      a = CAMERA_KEYFRAMES[i];
      b = CAMERA_KEYFRAMES[i + 1];
      break;
    }
  }
  const span = Math.max(b.p - a.p, 1e-6);
  const u = Math.min(Math.max((p - a.p) / span, 0), 1);
  const e = u * u * (3 - 2 * u);
  return {
    pos: [
      a.pos[0] + (b.pos[0] - a.pos[0]) * e,
      a.pos[1] + (b.pos[1] - a.pos[1]) * e,
      a.pos[2] + (b.pos[2] - a.pos[2]) * e,
    ],
    look: [
      a.look[0] + (b.look[0] - a.look[0]) * e,
      a.look[1] + (b.look[1] - a.look[1]) * e,
      a.look[2] + (b.look[2] - a.look[2]) * e,
    ],
  };
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Folder rim angles (6 departments balanced around the Higgs potential minimum ring)
const FOLDER_LAYOUT = Array.from({ length: FOLDER_COUNT }, (_, idx) => {
  const ang = idx * (Math.PI * 2 / FOLDER_COUNT) - 0.38;
  const x = Math.cos(ang) * TROUGH_RADIUS;
  const z = Math.sin(ang) * (TROUGH_RADIUS * 0.86);
  return { idx, ang, x, z };
});

// High-resolution crisp procedural textures (zero blur at any viewing angle)
function makeCanvasTexture(THREE, width, height, drawFn, maxAniso) {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const g = c.getContext("2d");
  drawFn(g, width, height);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAniso;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

function createDocumentTexture(THREE, maxAniso, variant = 0) {
  return makeCanvasTexture(THREE, 512, 640, (g, w, h) => {
    g.fillStyle = "#fffefb";
    g.fillRect(0, 0, w, h);

    // Crisp hairline page border
    g.strokeStyle = "#cbc3b4";
    g.lineWidth = 4;
    g.strokeRect(2, 2, w - 4, h - 4);

    // Letterhead strip
    g.fillStyle = "#14533c";
    g.fillRect(42, 42, 46, 46);
    g.fillStyle = "#14533c";
    g.fillRect(108, 48, 210, 14);
    g.fillStyle = "#95a39b";
    g.fillRect(108, 72, 130, 8);

    // Header divider
    g.fillStyle = "#dcd6ca";
    g.fillRect(42, 114, w - 84, 3);

    // Terracotta section marker
    g.fillStyle = "#b4532a";
    g.fillRect(42, 144, 96, 10);

    // Crisp ruled text lines
    const rows = [184, 216, 248, 280, 332, 364, 396, 428, 460];
    rows.forEach((y, i) => {
      const lineW = (i === 3 || i === 8) ? (w - 190) : (w - 84 - ((i + variant) % 3) * 28);
      g.fillStyle = i % 4 === 0 ? "#2c3832" : "#6c7871";
      g.fillRect(42, y, lineW, i % 4 === 0 ? 11 : 8);
    });

    // Subtle summary box
    g.fillStyle = "#f4f0e7";
    g.fillRect(42, 502, w - 84, 72);
    g.strokeStyle = "#dcd6ca";
    g.lineWidth = 2;
    g.strokeRect(42, 502, w - 84, 72);
    g.fillStyle = "#14533c";
    g.fillRect(62, 524, 140, 10);
    g.fillStyle = "#b4532a";
    g.fillRect(w - 142, 524, 78, 26);
    g.fillStyle = "#7b867f";
    g.fillRect(62, 548, 200, 8);
  }, maxAniso);
}

function createEnvelopeTexture(THREE, maxAniso) {
  return makeCanvasTexture(THREE, 512, 320, (g, w, h) => {
    g.fillStyle = "#faf6ed";
    g.fillRect(0, 0, w, h);
    g.strokeStyle = "#b9b09f";
    g.lineWidth = 4;
    g.strokeRect(2, 2, w - 4, h - 4);

    // V-flap crisp fold lines
    g.strokeStyle = "#b9b09f";
    g.lineWidth = 3;
    g.beginPath();
    g.moveTo(0, 0);
    g.lineTo(w * 0.5, h * 0.56);
    g.lineTo(w, 0);
    g.stroke();

    // Lower fold diagonals
    g.strokeStyle = "#d9d1c2";
    g.lineWidth = 2;
    g.beginPath();
    g.moveTo(0, h);
    g.lineTo(w * 0.36, h * 0.41);
    g.moveTo(w, h);
    g.lineTo(w * 0.64, h * 0.41);
    g.stroke();

    // Postage stamp (Forest Emerald)
    g.fillStyle = "#e6f0ec";
    g.fillRect(w - 92, 28, 62, 74);
    g.strokeStyle = "#14533c";
    g.lineWidth = 3;
    g.strokeRect(w - 92, 28, 62, 74);
    g.fillStyle = "#14533c";
    g.fillRect(w - 76, 48, 30, 30);

    // Address lines
    g.fillStyle = "#5c6861";
    g.fillRect(58, 214, 150, 9);
    g.fillStyle = "#8a948e";
    g.fillRect(58, 236, 198, 7);
    g.fillRect(58, 256, 128, 7);

    // Terracotta seal dot at flap point
    g.fillStyle = "#b4532a";
    g.beginPath();
    g.arc(w * 0.5, h * 0.56, 15, 0, Math.PI * 2);
    g.fill();
  }, maxAniso);
}

function createCardTexture(THREE, maxAniso) {
  return makeCanvasTexture(THREE, 512, 320, (g, w, h) => {
    g.fillStyle = "#14533c";
    g.fillRect(0, 0, w, h);

    // Clean geometric accent stripe (no gradients)
    g.fillStyle = "#0f3f2d";
    g.fillRect(0, h - 78, w, 78);
    g.fillStyle = "#b4532a";
    g.fillRect(w - 86, 0, 86, 14);

    // Crisp card border
    g.strokeStyle = "#0b3123";
    g.lineWidth = 4;
    g.strokeRect(2, 2, w - 4, h - 4);

    // Metallic warm-sand EMV chip
    g.fillStyle = "#dfd1ad";
    g.fillRect(52, 108, 74, 56);
    g.strokeStyle = "#9b8c66";
    g.lineWidth = 3;
    g.strokeRect(52, 108, 74, 56);
    g.beginPath();
    g.moveTo(52, 136);
    g.lineTo(126, 136);
    g.moveTo(89, 108);
    g.lineTo(89, 164);
    g.stroke();

    // Contactless wave arcs
    g.strokeStyle = "#c9dfd5";
    g.lineWidth = 3.5;
    for (const r of [14, 24, 34]) {
      g.beginPath();
      g.arc(154, 136, r, -0.58, 0.58);
      g.stroke();
    }

    // Masked card digit bars
    g.fillStyle = "#e8f0ec";
    for (let grp = 0; grp < 4; grp++) {
      g.fillRect(52 + grp * 98, 206, 70, 12);
    }

    // Cardholder & brand mark bars
    g.fillStyle = "#b8cec4";
    g.fillRect(52, 266, 150, 9);
    g.fillStyle = "#f7f5f0";
    g.beginPath();
    g.arc(w - 86, 272, 17, 0, Math.PI * 2);
    g.fill();
    g.fillStyle = "#b4532a";
    g.beginPath();
    g.arc(w - 64, 272, 17, 0, Math.PI * 2);
    g.fill();
  }, maxAniso);
}

function createReceiptTexture(THREE, maxAniso) {
  return makeCanvasTexture(THREE, 384, 580, (g, w, h) => {
    g.fillStyle = "#fffefb";
    g.fillRect(0, 0, w, h);
    g.strokeStyle = "#c8c0b1";
    g.lineWidth = 4;
    g.strokeRect(2, 2, w - 4, h - 4);

    // Receipt header
    g.fillStyle = "#14533c";
    g.fillRect(36, 36, w - 72, 18);
    g.fillStyle = "#8a948e";
    g.fillRect(88, 72, w - 176, 8);

    // Dashed divider
    g.strokeStyle = "#bdb4a4";
    g.lineWidth = 2;
    g.setLineDash([8, 6]);
    g.beginPath();
    g.moveTo(32, 108);
    g.lineTo(w - 32, 108);
    g.stroke();
    g.setLineDash([]);

    // Line items
    const rows = [148, 190, 232, 274, 316, 358];
    rows.forEach((y, i) => {
      g.fillStyle = "#48554e";
      g.fillRect(36, y, 165 - (i % 3) * 22, 9);
      g.fillStyle = "#1c2420";
      g.fillRect(w - 102, y, 66, 9);
    });

    // Total bar (Terracotta accent)
    g.fillStyle = "#dcd6ca";
    g.fillRect(32, 404, w - 64, 3);
    g.fillStyle = "#14533c";
    g.fillRect(36, 428, 92, 14);
    g.fillStyle = "#b4532a";
    g.fillRect(w - 122, 424, 86, 22);

    // Barcode stripes
    for (let x = 58; x < w - 58; x += 10) {
      g.fillStyle = "#2b3530";
      const bw = (x * 7) % 3 === 0 ? 5 : 2.5;
      g.fillRect(x, 488, bw, 52);
    }
  }, maxAniso);
}

// Crisp HiDPI 2D Canvas fallback (if WebGL is unavailable)
function runFallback2D() {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const props = [
    { type: "doc", ang: 0.25, r: 2.35, yOff: 0.65, speed: 0.16 },
    { type: "doc", ang: 1.45, r: 2.95, yOff: 0.95, speed: 0.12 },
    { type: "doc", ang: 2.70, r: 2.55, yOff: 0.45, speed: 0.14 },
    { type: "doc", ang: 4.10, r: 3.10, yOff: 0.72, speed: 0.11 },
    { type: "env", ang: 0.85, r: 3.45, yOff: 0.35, speed: 0.15 },
    { type: "env", ang: 3.35, r: 2.85, yOff: 0.85, speed: 0.13 },
    { type: "card", ang: 5.20, r: 2.25, yOff: 0.55, speed: 0.17 },
  ];

  let curX = 0, curY = 0, curScroll = 0;
  let lastTime = performance.now();

  function project(x, y, z, w, h, rotY, rotX, dist) {
    const cx = x - FIELD_CENTER_X;
    const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
    const x1 = cx * cosY - z * sinY;
    const z1 = cx * sinY + z * cosY;
    const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
    const y2 = y * cosX - z1 * sinX;
    const z2 = y * sinX + z1 * cosX;
    const scale = (Math.min(w, h) * 0.95) / Math.max(dist + z2, 2.0);
    return [w * 0.56 + x1 * scale, h * 0.52 - y2 * scale, scale];
  }

  function render(now) {
    const dt = Math.min(Math.max((now - lastTime) * 0.001, 0.001), 0.1);
    lastTime = now;
    const t = now * 0.001;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = window.innerWidth;
    const h = window.innerHeight;
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    curX += (sceneState.targetX * 0.15 - curX) * 0.05;
    curY += (sceneState.targetY * 0.08 - curY) * 0.05;
    curScroll += (sceneState.scrollProgress - curScroll) * 0.06;
    sceneState.pulseEnergy *= Math.exp(-dt * 1.9);
    if (sceneState.pulseEnergy < 0.002) sceneState.pulseEnergy = 0;

    const rotY = -0.18 + curScroll * 0.9 + curX;
    const rotX = 0.34 + Math.sin(curScroll * Math.PI) * 0.25 + curY;
    const dist = 8.4;

    // Higgs concentric contour rings
    ctx.strokeStyle = "rgba(138, 130, 117, 0.26)";
    ctx.lineWidth = 1;
    for (const rad of [0.8, 1.5, 2.2, 2.9, 3.6, 4.3]) {
      ctx.beginPath();
      for (let i = 0; i <= 48; i++) {
        const ang = (i / 48) * Math.PI * 2;
        const lx = Math.cos(ang) * rad;
        const lz = Math.sin(ang) * rad;
        const ly = FIELD_BASE_Y + higgsHeight(lx, lz, t);
        const [sx, sy] = project(lx + FIELD_CENTER_X, ly, lz, w, h, rotY, rotX, dist);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
    }

    // 6 standing folders with emerald/terracotta tabs
    for (const f of FOLDER_LAYOUT) {
      const fy = FIELD_BASE_Y + higgsHeight(f.x, f.z, t) + 0.34;
      const [sx, sy, sc] = project(f.x + FIELD_CENTER_X, fy, f.z, w, h, rotY, rotX, dist);
      const fw = sc * 0.72, fh = sc * 0.52;
      const isAct = f.idx === sceneState.activeCluster;
      ctx.fillStyle = "#eae3d4";
      ctx.strokeStyle = isAct ? "#b4532a" : "#14533c";
      ctx.lineWidth = 1.4;
      ctx.fillRect(sx - fw / 2, sy - fh / 2, fw, fh);
      ctx.strokeRect(sx - fw / 2, sy - fh / 2, fw, fh);
      ctx.fillStyle = isAct ? "#b4532a" : "#14533c";
      ctx.fillRect(sx - fw / 2, sy - fh / 2 - fh * 0.2, fw * 0.38, fh * 0.2);
      ctx.fillStyle = "#fffefb";
      ctx.fillRect(sx - fw * 0.38, sy - fh * 0.36, fw * 0.76, fh * 0.3);
    }

    // Floating crisp document sheets, envelopes & card
    for (const p of props) {
      const a = p.ang + t * p.speed;
      const lx = Math.cos(a) * p.r;
      const lz = Math.sin(a) * p.r * 0.85;
      const ly = FIELD_BASE_Y + higgsHeight(lx, lz, t) + p.yOff + Math.sin(t * 1.4 + p.ang) * 0.12;
      const [sx, sy, sc] = project(lx + FIELD_CENTER_X, ly, lz, w, h, rotY, rotX, dist);
      if (p.type === "doc") {
        const dw = sc * 0.44, dh = sc * 0.58;
        ctx.fillStyle = "#fffefb";
        ctx.strokeStyle = "#14533c";
        ctx.lineWidth = 1.1;
        ctx.fillRect(sx - dw / 2, sy - dh / 2, dw, dh);
        ctx.strokeRect(sx - dw / 2, sy - dh / 2, dw, dh);
        ctx.fillStyle = "#14533c";
        ctx.fillRect(sx - dw * 0.36, sy - dh * 0.34, dw * 0.72, 2.2);
        ctx.fillStyle = "#8a948e";
        ctx.fillRect(sx - dw * 0.36, sy - dh * 0.14, dw * 0.65, 1.5);
        ctx.fillRect(sx - dw * 0.36, sy + dh * 0.02, dw * 0.56, 1.5);
      } else if (p.type === "env") {
        const ew = sc * 0.56, eh = sc * 0.36;
        ctx.fillStyle = "#faf6ed";
        ctx.strokeStyle = "#8a8275";
        ctx.lineWidth = 1.1;
        ctx.fillRect(sx - ew / 2, sy - eh / 2, ew, eh);
        ctx.strokeRect(sx - ew / 2, sy - eh / 2, ew, eh);
        ctx.beginPath();
        ctx.moveTo(sx - ew / 2, sy - eh / 2);
        ctx.lineTo(sx, sy + eh * 0.08);
        ctx.lineTo(sx + ew / 2, sy - eh / 2);
        ctx.stroke();
      } else {
        const cw = sc * 0.58, ch = sc * 0.38;
        ctx.fillStyle = "#14533c";
        ctx.fillRect(sx - cw / 2, sy - ch / 2, cw, ch);
        ctx.fillStyle = "#dfd1ad";
        ctx.fillRect(sx - cw * 0.34, sy - ch * 0.1, cw * 0.18, ch * 0.24);
      }
    }

    requestAnimationFrame(render);
  }
  requestAnimationFrame(render);
}

async function initThreeHiggsDesk() {
  const THREE = await import("https://cdn.jsdelivr.net/npm/three@0.169.0/build/three.module.min.js");

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const maxAniso = Math.min(16, renderer.capabilities.getMaxAnisotropy());
  const scene = new THREE.Scene();

  // Clean studio lighting — zero fog, zero blur
  scene.add(new THREE.HemisphereLight(0xfffefb, 0xe4ddd0, 1.35));
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.05);
  keyLight.position.set(6, 10, 8);
  scene.add(keyLight);
  const rimLight = new THREE.DirectionalLight(0xf3ece0, 0.52);
  rimLight.position.set(-6, -2, 6);
  scene.add(rimLight);

  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(0.35, 2.15, 7.65);
  const lookTarget = new THREE.Vector3(0.65, -0.35, 0.0);
  camera.lookAt(lookTarget);

  const worldGroup = new THREE.Group();
  worldGroup.position.set(FIELD_CENTER_X, 0, 0);
  scene.add(worldGroup);

  // Shared crisp high-resolution textures
  const docTexA = createDocumentTexture(THREE, maxAniso, 0);
  const docTexB = createDocumentTexture(THREE, maxAniso, 1);
  const envTex = createEnvelopeTexture(THREE, maxAniso);
  const cardTex = createCardTexture(THREE, maxAniso);
  const receiptTex = createReceiptTexture(THREE, maxAniso);

  // Layer 1: Sculpted 3D Higgs Potential Contour Field
  const RINGS = 11;
  const SEGS = 64;
  const MAX_R = 4.6;
  const RADIALS = 16;

  const ringLines = [];
  for (let ri = 0; ri < RINGS; ri++) {
    const rad = 0.45 + (ri / (RINGS - 1)) * (MAX_R - 0.45);
    const pos = new Float32Array((SEGS + 1) * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const isTrough = Math.abs(rad - TROUGH_RADIUS) < 0.35;
    const mat = new THREE.LineBasicMaterial({
      color: isTrough ? 0x14533c : 0x9e9587,
      transparent: true,
      opacity: isTrough ? 0.32 : 0.21,
    });
    const line = new THREE.Line(geo, mat);
    worldGroup.add(line);
    ringLines.push({ rad, geo, pos });
  }

  const radialLines = [];
  for (let ai = 0; ai < RADIALS; ai++) {
    const ang = (ai / RADIALS) * Math.PI * 2;
    const steps = 28;
    const pos = new Float32Array((steps + 1) * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    const mat = new THREE.LineBasicMaterial({
      color: 0xa69d8e,
      transparent: true,
      opacity: 0.16,
    });
    const line = new THREE.Line(geo, mat);
    worldGroup.add(line);
    radialLines.push({ ang, steps, geo, pos });
  }

  function updateHiggsField(t, pulse, activeX, activeZ) {
    for (const r of ringLines) {
      for (let s = 0; s <= SEGS; s++) {
        const ang = (s / SEGS) * Math.PI * 2;
        const x = Math.cos(ang) * r.rad;
        const z = Math.sin(ang) * r.rad;
        const y = FIELD_BASE_Y + higgsHeight(x, z, t, pulse, activeX, activeZ);
        r.pos[s * 3] = x;
        r.pos[s * 3 + 1] = y;
        r.pos[s * 3 + 2] = z;
      }
      r.geo.attributes.position.needsUpdate = true;
    }
    for (const radLine of radialLines) {
      const ca = Math.cos(radLine.ang);
      const sa = Math.sin(radLine.ang);
      for (let k = 0; k <= radLine.steps; k++) {
        const rr = 0.25 + (k / radLine.steps) * (MAX_R - 0.25);
        const x = ca * rr;
        const z = sa * rr;
        const y = FIELD_BASE_Y + higgsHeight(x, z, t, pulse, activeX, activeZ);
        radLine.pos[k * 3] = x;
        radLine.pos[k * 3 + 1] = y;
        radLine.pos[k * 3 + 2] = z;
      }
      radLine.geo.attributes.position.needsUpdate = true;
    }
  }

  // Reusable helper for crisp architectural edge outlines on any box
  function addSharpEdges(mesh, color = 0x14533c, opacity = 0.36) {
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(mesh.geometry),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity })
    );
    mesh.add(edges);
    return edges;
  }

  // Layer 2: 6 Real-World 3D Standing Department Folders along the Higgs Trough
  const folderBackGeo = new THREE.BoxGeometry(1.06, 0.78, 0.032);
  const folderFrontGeo = new THREE.BoxGeometry(1.06, 0.60, 0.032);
  const folderTabGeo = new THREE.BoxGeometry(0.40, 0.14, 0.032);
  const folderSheetGeo = new THREE.BoxGeometry(0.88, 0.68, 0.014);

  const folderBackMat = new THREE.MeshStandardMaterial({
    color: 0xeae3d4,
    roughness: 0.78,
    metalness: 0.0,
  });
  const folderFrontMat = new THREE.MeshStandardMaterial({
    color: 0xf4efe5,
    roughness: 0.74,
    metalness: 0.0,
  });
  const sheetSideMat = new THREE.MeshStandardMaterial({ color: 0xf4efe5, roughness: 0.85 });
  const sheetFaceMatA = new THREE.MeshStandardMaterial({ map: docTexA, roughness: 0.68 });
  const sheetFaceMatB = new THREE.MeshStandardMaterial({ map: docTexB, roughness: 0.68 });
  const sheetMatsA = [sheetSideMat, sheetSideMat, sheetSideMat, sheetSideMat, sheetFaceMatA, sheetFaceMatA];
  const sheetMatsB = [sheetSideMat, sheetSideMat, sheetSideMat, sheetSideMat, sheetFaceMatB, sheetFaceMatB];

  const folders = [];
  for (const fl of FOLDER_LAYOUT) {
    const group = new THREE.Group();

    const back = new THREE.Mesh(folderBackGeo, folderBackMat);
    back.position.set(0, 0.39, -0.055);
    addSharpEdges(back, 0x7b7365, 0.42);
    group.add(back);

    const tabMat = new THREE.MeshStandardMaterial({ color: 0x14533c, roughness: 0.55 });
    const tab = new THREE.Mesh(folderTabGeo, tabMat);
    tab.position.set(-0.30 + (fl.idx % 2) * 0.18, 0.84, -0.055);
    const tabEdges = addSharpEdges(tab, 0x0f3f2d, 0.48);
    group.add(tab);

    // Two crisp ruled document sheets peeking out inside the folder
    const s1 = new THREE.Mesh(folderSheetGeo, sheetMatsA);
    s1.position.set(-0.02, 0.46, -0.015);
    s1.rotation.z = 0.03;
    addSharpEdges(s1, 0xbab1a1, 0.42);
    group.add(s1);

    const s2 = new THREE.Mesh(folderSheetGeo, sheetMatsB);
    s2.position.set(0.03, 0.51, 0.012);
    s2.rotation.z = -0.025;
    addSharpEdges(s2, 0xbab1a1, 0.42);
    group.add(s2);

    const front = new THREE.Mesh(folderFrontGeo, folderFrontMat);
    front.position.set(0, 0.30, 0.058);
    front.rotation.x = 0.06;
    const frontEdges = addSharpEdges(front, 0x14533c, 0.34);
    group.add(front);

    group.position.set(fl.x, FIELD_BASE_Y + higgsHeight(fl.x, fl.z), fl.z);
    group.rotation.y = Math.atan2(-fl.x, -fl.z) * 0.55;
    worldGroup.add(group);
    folders.push({ ...fl, group, tabMat, tabEdges, frontEdges });
  }

  // Layer 3: Floating Real-World 3D Documents, Envelopes, Payment Cards & Receipts
  const rand = mulberry32(20261229);
  const floatingObjects = [];

  const docGeo = new THREE.BoxGeometry(0.58, 0.76, 0.016);
  const envGeo = new THREE.BoxGeometry(0.76, 0.48, 0.022);
  const cardGeo = new THREE.BoxGeometry(0.84, 0.53, 0.026);
  const receiptGeo = new THREE.BoxGeometry(0.46, 0.70, 0.016);

  const envEdgeMat = new THREE.MeshStandardMaterial({ color: 0xede6d8, roughness: 0.75 });
  const envFaceMat = new THREE.MeshStandardMaterial({ map: envTex, roughness: 0.65 });
  const envMats = [envEdgeMat, envEdgeMat, envEdgeMat, envEdgeMat, envFaceMat, envFaceMat];

  const cardSideMat = new THREE.MeshStandardMaterial({ color: 0x0f3f2d, roughness: 0.42, metalness: 0.12 });
  const cardFaceMat = new THREE.MeshStandardMaterial({ map: cardTex, roughness: 0.38, metalness: 0.12 });
  const cardMats = [cardSideMat, cardSideMat, cardSideMat, cardSideMat, cardFaceMat, cardFaceMat];

  const recSideMat = new THREE.MeshStandardMaterial({ color: 0xf1ece2, roughness: 0.80 });
  const recFaceMat = new THREE.MeshStandardMaterial({ map: receiptTex, roughness: 0.68 });
  const recMats = [recSideMat, recSideMat, recSideMat, recSideMat, recFaceMat, recFaceMat];

  // 14 Crisp 3D Document Sheets orbiting the Higgs field
  for (let i = 0; i < 14; i++) {
    const mesh = new THREE.Mesh(docGeo, i % 2 === 0 ? sheetMatsA : sheetMatsB);
    addSharpEdges(mesh, 0x14533c, 0.28);
    worldGroup.add(mesh);
    floatingObjects.push({
      mesh,
      baseAngle: (i / 14) * Math.PI * 2 + (rand() - 0.5) * 0.28,
      radius: 1.55 + rand() * 2.55,
      yOff: 0.85 + rand() * 1.45,
      speed: (0.065 + rand() * 0.045) * (i % 3 === 0 ? -1 : 1),
      bobSpeed: 0.9 + rand() * 0.7,
      phase: rand() * Math.PI * 2,
      tiltX: (rand() - 0.5) * 0.42,
      tiltZ: (rand() - 0.5) * 0.38,
      spinY: (rand() - 0.5) * 0.25,
    });
  }

  // 7 Crisp 3D Support Envelopes
  for (let i = 0; i < 7; i++) {
    const mesh = new THREE.Mesh(envGeo, envMats);
    addSharpEdges(mesh, 0x8a8275, 0.36);
    worldGroup.add(mesh);
    floatingObjects.push({
      mesh,
      baseAngle: (i / 7) * Math.PI * 2 + 0.35,
      radius: 1.85 + rand() * 2.05,
      yOff: 1.05 + rand() * 1.25,
      speed: 0.08 + rand() * 0.04,
      bobSpeed: 1.1 + rand() * 0.6,
      phase: rand() * Math.PI * 2,
      tiltX: -0.18 + (rand() - 0.5) * 0.30,
      tiltZ: (rand() - 0.5) * 0.28,
      spinY: (rand() - 0.5) * 0.20,
    });
  }

  // 2 Real-World Deep Forest Emerald 3D Payment Cards
  for (let i = 0; i < 2; i++) {
    const mesh = new THREE.Mesh(cardGeo, cardMats);
    addSharpEdges(mesh, 0x0b3123, 0.55);
    worldGroup.add(mesh);
    floatingObjects.push({
      mesh,
      baseAngle: i === 0 ? 0.55 : 3.55,
      radius: i === 0 ? 2.15 : 2.55,
      yOff: i === 0 ? 1.55 : 1.15,
      speed: 0.075,
      bobSpeed: 1.05,
      phase: i * 2.4,
      tiltX: -0.22,
      tiltZ: i === 0 ? 0.16 : -0.14,
      spinY: 0.22,
    });
  }

  // 2 Real-World Itemized 3D Receipt Slips
  for (let i = 0; i < 2; i++) {
    const mesh = new THREE.Mesh(receiptGeo, recMats);
    addSharpEdges(mesh, 0xb4532a, 0.30);
    worldGroup.add(mesh);
    floatingObjects.push({
      mesh,
      baseAngle: i === 0 ? 2.15 : 5.05,
      radius: i === 0 ? 2.35 : 1.95,
      yOff: i === 0 ? 1.25 : 1.75,
      speed: -0.07,
      bobSpeed: 1.15,
      phase: i * 1.9 + 0.7,
      tiltX: 0.16,
      tiltZ: i === 0 ? -0.18 : 0.15,
      spinY: -0.20,
    });
  }

  // Active Terracotta Higgs Ripple Ring & Dedicated Routed 3D Envelope
  const pulsePts = [];
  for (let s = 0; s < 64; s++) {
    const ang = (s / 64) * Math.PI * 2;
    pulsePts.push(new THREE.Vector3(Math.cos(ang), 0, Math.sin(ang)));
  }
  const pulseGeo = new THREE.BufferGeometry().setFromPoints(pulsePts);
  const pulseMat = new THREE.LineBasicMaterial({
    color: 0xb4532a,
    transparent: true,
    opacity: 0.0,
  });
  const pulseRing = new THREE.LineLoop(pulseGeo, pulseMat);
  pulseRing.visible = false;
  worldGroup.add(pulseRing);

  const routedEnvelope = new THREE.Mesh(envGeo, envMats);
  addSharpEdges(routedEnvelope, 0xb4532a, 0.65);
  routedEnvelope.visible = false;
  worldGroup.add(routedEnvelope);

  function resize() {
    const w = window.innerWidth;
    const h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();

  let curScroll = 0;
  let lastTime = performance.now();

  function animate(now) {
    const dt = Math.min(Math.max((now - lastTime) * 0.001, 0.001), 0.1);
    lastTime = now;
    const t = now * 0.001;

    curScroll += (sceneState.scrollProgress - curScroll) * 0.06;
    sceneState.pulseEnergy *= Math.exp(-dt * 1.45);
    if (sceneState.pulseEnergy < 0.002) sceneState.pulseEnergy = 0;

    const pulse = sceneState.pulseEnergy;
    const activeIdx = sceneState.activeCluster >= 0 ? sceneState.activeCluster : 0;
    const activeFolder = folders[activeIdx];

    updateHiggsField(t, pulse, activeFolder.x, activeFolder.z);

    // Update 6 standing department folders
    for (const f of folders) {
      const isAct = f.idx === activeIdx && sceneState.activeCluster >= 0;
      const lift = isAct ? pulse * 0.28 : 0;
      f.group.position.y = FIELD_BASE_Y + higgsHeight(f.x, f.z, t, pulse, activeFolder.x, activeFolder.z) + lift;
      f.tabMat.color.setHex(isAct ? 0xb4532a : 0x14533c);
      f.tabEdges.material.color.setHex(isAct ? 0x8f3e1d : 0x0f3f2d);
      f.frontEdges.material.color.setHex(isAct ? 0xb4532a : 0x14533c);
      f.frontEdges.material.opacity = isAct ? Math.min(0.85, 0.45 + pulse * 0.35) : 0.34;
    }

    // Update orbiting real-world 3D objects above the Higgs surface
    for (const obj of floatingObjects) {
      const ang = obj.baseAngle + t * obj.speed;
      const lx = Math.cos(ang) * obj.radius;
      const lz = Math.sin(ang) * (obj.radius * 0.88);
      const fieldY = FIELD_BASE_Y + higgsHeight(lx, lz, t, pulse, activeFolder.x, activeFolder.z);
      const bob = Math.sin(t * obj.bobSpeed + obj.phase) * 0.14;
      obj.mesh.position.set(lx, fieldY + obj.yOff + bob, lz);
      obj.mesh.rotation.x = obj.tiltX + Math.sin(t * 0.55 + obj.phase) * 0.10;
      obj.mesh.rotation.y = -ang + Math.PI / 2 + Math.sin(t * 0.4 + obj.phase) * 0.25 + obj.spinY;
      obj.mesh.rotation.z = obj.tiltZ + Math.cos(t * 0.48 + obj.phase) * 0.08;
    }

    // Live terracotta ripple & routed envelope gliding into matched department folder
    if (pulse > 0.01 && sceneState.activeCluster >= 0) {
      const progress = 1.0 - Math.min(pulse, 1.0);
      const scale = 0.55 + progress * 1.95;
      pulseRing.visible = true;
      pulseRing.position.set(activeFolder.x, activeFolder.group.position.y + 0.06, activeFolder.z);
      pulseRing.scale.set(scale, scale, scale);
      pulseMat.opacity = Math.min(0.85, pulse * 0.78);

      routedEnvelope.visible = true;
      const arcY = Math.sin(progress * Math.PI) * 1.85;
      routedEnvelope.position.set(
        activeFolder.x * progress,
        activeFolder.group.position.y + 0.55 + arcY,
        activeFolder.z * progress
      );
      routedEnvelope.rotation.set(-0.35 + progress * 0.45, Math.atan2(activeFolder.x, activeFolder.z), 0.15 * (1 - progress));
      const envScale = 1.0 - progress * 0.42;
      routedEnvelope.scale.set(envScale, envScale, envScale);
    } else {
      pulseRing.visible = false;
      routedEnvelope.visible = false;
    }

    const pose = sampleCameraPose(curScroll);
    camera.position.x += (pose.pos[0] - camera.position.x) * 0.06;
    camera.position.y += (pose.pos[1] - camera.position.y) * 0.06;
    camera.position.z += (pose.pos[2] - camera.position.z) * 0.06;
    lookTarget.x += (pose.look[0] - lookTarget.x) * 0.06;
    lookTarget.y += (pose.look[1] - lookTarget.y) * 0.06;
    lookTarget.z += (pose.look[2] - lookTarget.z) * 0.06;
    camera.lookAt(lookTarget);

    const ambientY = Math.sin(t * 0.11) * 0.06;
    worldGroup.rotation.y += (sceneState.targetX * 0.14 + ambientY - worldGroup.rotation.y) * 0.05;
    worldGroup.rotation.x += (sceneState.targetY * 0.07 - worldGroup.rotation.x) * 0.05;

    // Smoothly dim background canvas below hero so cards stay crisp and unobstructed
    const bgOpacity = Math.max(0.32, 1.0 - Math.min(curScroll / 0.22, 1.0) * 0.68);
    canvas.style.opacity = bgOpacity.toFixed(3);

    renderer.render(scene, camera);
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}

initThreeHiggsDesk().catch(() => {
  runFallback2D();
});

// A small 3D view on a canvas with the id "view". Used by the pages of the underwater
// vehicle and of the phone. World: x east, y north, z up, in metres.

const view = document.getElementById("view"), g = view.getContext("2d");
const camera = {turn: -0.6, tilt: 0.35, distance: 9, heading: 0, nearest: 3, farthest: 80};
let drag = null;
view.onpointerdown = e => { drag = [e.clientX, e.clientY]; view.setPointerCapture(e.pointerId); };
view.onpointermove = e => {
  if (!drag) return;
  camera.turn -= (e.clientX - drag[0]) / 200;
  camera.tilt = Math.min(1.5, Math.max(-0.4, camera.tilt + (e.clientY - drag[1]) / 200));
  drag = [e.clientX, e.clientY];
};
view.onpointerup = view.onpointercancel = () => drag = null;
view.onwheel = e => {
  camera.chosen = true;  // no automatic zoom any more
  camera.distance = Math.min(camera.farthest, Math.max(camera.nearest, camera.distance * Math.exp(e.deltaY / 800)));
};

const add = (a, b) => a.map((v, i) => v + b[i]), sub = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
const length = a => Math.hypot(...a);
const NEAR = 0.05;  // nothing closer to the camera is drawn
let eye, axes, W, H, dock = 0;  // dock: pixels at the right that are used for something else

function aim(target) {
  const a = camera.heading + camera.turn + Math.PI, c = Math.cos(camera.tilt);
  const back = [Math.cos(a) * c, Math.sin(a) * c, Math.sin(camera.tilt)];
  eye = add(target, back.map(v => v * camera.distance));
  const right = [-Math.sin(a), Math.cos(a), 0];
  axes = [right, cross(back, right), back.map(v => -v)];
}
const seen = p => { const d = sub(p, eye); return axes.map(a => dot(a, d)); };
const flat = c => { const f = 0.9 * H / c[2]; return [W / 2 + c[0] * f, H / 2 - c[1] * f]; };
function line(p, q) {  // cut off what is behind the camera
  let a = seen(p), b = seen(q);
  if (a[2] < NEAR && b[2] < NEAR) return;
  if (a[2] < NEAR || b[2] < NEAR) {
    const s = (NEAR - a[2]) / (b[2] - a[2]), cut = a.map((v, i) => v + s * (b[i] - v));
    if (a[2] < NEAR) a = cut; else b = cut;
  }
  g.moveTo(...flat(a)); g.lineTo(...flat(b));
}
function stroke(color, width, alpha, draw) {
  g.strokeStyle = color; g.lineWidth = width; g.globalAlpha = alpha;
  g.beginPath(); draw(); g.stroke(); g.globalAlpha = 1;
}
function grid(center, z, color, alpha, step) {
  const n = 12;
  const [x, y] = center.map(v => Math.round(v / step) * step);
  for (let i = -n; i <= n; i++) {
    const fade = alpha * (1 - Math.abs(i) / (n + 1));
    for (let j = -n; j < n; j++) {
      const f = fade * (1 - Math.abs(j + 0.5) / (n + 1)), [s, t, u] = [i, j, j + 1].map(v => v * step);
      stroke(color, 1, f, () => { line([x + s, y + t, z], [x + s, y + u, z]); line([x + t, y + s, z], [x + u, y + s, z]); });
    }
  }
}

function fit() {  // to the window
  const ratio = devicePixelRatio || 1;
  W = innerWidth - dock; H = innerHeight;
  if (view.width != W * ratio || view.height != H * ratio) {
    view.width = W * ratio; view.height = H * ratio; view.style.width = W + "px"; view.style.height = H + "px";
  }
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
}

// Things to draw, in metres: x forward, y left, z up
class Shape {
  points = []; faces = []; edges = [];
  ring(k, i, n) { return k * n + i % n; }
  hull(rings, n) {  // [x, radius] of each ring
    rings.forEach(([x, r], k) => { for (let i = 0; i < n; i++) {
      const a = 2 * Math.PI * i / n, here = this.ring(k, i, n), next = this.ring(k, i + 1, n);
      this.points.push([x, r * Math.cos(a), r * Math.sin(a)]);
      this.edges.push([here, next]);
      if (k) { this.faces.push([here, next, next - n, here - n]); if (i % 2 == 0) this.edges.push([here, here - n]); }
    } });
    return this;
  }
  plate(...corners) {
    const k = this.points.length;
    this.points.push(...corners); this.faces.push([k, k+1, k+2, k+3]);
    this.edges.push([k, k+1], [k+1, k+2], [k+2, k+3], [k+3, k]);
    return this;
  }
  box([x, y, z], [X, Y, Z]) {
    return this.plate([x,y,z], [X,y,z], [X,Y,z], [x,Y,z]).plate([x,y,Z], [X,y,Z], [X,Y,Z], [x,Y,Z])
      .plate([x,y,z], [X,y,z], [X,y,Z], [x,y,Z]).plate([x,Y,z], [X,Y,z], [X,Y,Z], [x,Y,Z])
      .plate([x,y,z], [x,Y,z], [x,Y,Z], [x,y,Z]).plate([X,y,z], [X,Y,z], [X,Y,Z], [X,y,Z]);
  }
}

// A pose has a position and a rotation, a list of rows
const place = (shape, pose, scale = 1) =>
  shape.points.map(p => add(pose.position, pose.rotation.map(row => scale * dot(row, p))));

function solid(shape, pose, hue, scale) {
  const p = place(shape, pose, scale), c = p.map(seen);
  const order = shape.faces.map(f => [f, f.reduce((s, i) => s + c[i][2], 0)]).sort((a, b) => b[1] - a[1]);
  for (const [f] of order) {
    if (f.some(i => c[i][2] < NEAR)) continue;
    const n = cross(sub(p[f[1]], p[f[0]]), sub(p[f[3]], p[f[0]]));
    const light = 50 + 22 * Math.abs(n[2] * 0.85 + n[0] * 0.3) / (length(n) || 1);
    g.fillStyle = g.strokeStyle = `hsl(${hue} 95% ${light}%)`;
    g.lineWidth = 1; g.beginPath(); f.forEach(i => g.lineTo(...flat(c[i]))); g.closePath(); g.fill(); g.stroke();
  }
}
function wire(shape, pose, color, scale) {
  const p = place(shape, pose, scale);
  stroke(color, 1.6, 0.95, () => shape.edges.forEach(([a, b]) => line(p[a], p[b])));
}

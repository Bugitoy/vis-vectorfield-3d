// Minimal WebGL2 mesh viewer for meshes prepared by app/backend.py (format "VFM1": positions float32,
// vertex colours uint8 RGB, triangle indices uint32). Meshes are already aligned to the ground truth and
// scaled to the unit sphere, so one camera fits all; the camera matches the evaluation renders
// (distance 3.2, 35 degree vertical field of view, azimuth/elevation as in VTK).

export const VIEWS = [
  { name: "Front (input)", az: 0, el: 0 },
  { name: "45°", az: 45, el: 15 },
  { name: "Side", az: 90, el: 0 },
  { name: "Back", az: 180, el: 0 },
  { name: "Top", az: 0, el: 80 },
];

export class LinkedCamera {
  constructor() {
    this.views = new Set();
    this.reset();
  }
  reset() { this.az = 0; this.el = 0; this.dist = 3.2; this.changed(); }
  set(az, el) { this.az = az; this.el = el; this.changed(); }
  orbit(dAz, dEl) {
    this.az = (this.az + dAz) % 360;
    this.el = Math.max(-89, Math.min(89, this.el + dEl));
    this.changed();
  }
  zoom(f) { this.dist = Math.max(1.4, Math.min(9, this.dist * f)); this.changed(); }
  changed() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; for (const v of this.views) v.draw(); });
  }
  eye() {
    const a = this.az * Math.PI / 180, e = this.el * Math.PI / 180;
    return [this.dist * Math.sin(a) * Math.cos(e), this.dist * Math.sin(e), this.dist * Math.cos(a) * Math.cos(e)];
  }
  attach(canvas) {
    let drag = null;
    canvas.addEventListener("pointerdown", (ev) => { drag = { x: ev.clientX, y: ev.clientY }; canvas.setPointerCapture(ev.pointerId); });
    canvas.addEventListener("pointermove", (ev) => {
      if (!drag) return;
      this.orbit(-(ev.clientX - drag.x) * 0.5, (ev.clientY - drag.y) * 0.5);
      drag = { x: ev.clientX, y: ev.clientY };
    });
    const end = () => { drag = null; };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("wheel", (ev) => { ev.preventDefault(); this.zoom(ev.deltaY > 0 ? 1.08 : 1 / 1.08); }, { passive: false });
    canvas.addEventListener("dblclick", () => this.reset());
  }
}

const VS = `#version 300 es
in vec3 aPos; in vec3 aNrm; in vec3 aCol;
uniform mat4 uView; uniform mat4 uProj;
out vec3 vNrm; out vec3 vCol; out vec3 vPos;
void main() {
  vec4 p = uView * vec4(aPos, 1.0);
  vPos = p.xyz; vNrm = mat3(uView) * aNrm; vCol = aCol;
  gl_Position = uProj * p;
}`;

const FS = `#version 300 es
precision highp float;
in vec3 vNrm; in vec3 vCol; in vec3 vPos;
out vec4 outColor;
void main() {
  vec3 n = normalize(vNrm);
  vec3 v = normalize(-vPos);
  if (dot(n, v) < 0.0) n = -n;            // two-sided: generator meshes do not agree on winding
  vec3 key = normalize(vec3(-0.45, 0.55, 0.70));
  vec3 fill = normalize(vec3(0.60, -0.15, 0.80));
  float d = 0.34 + 0.62 * max(dot(n, key), 0.0) + 0.22 * max(dot(n, fill), 0.0);
  float s = pow(max(dot(n, normalize(key + v)), 0.0), 40.0) * 0.18;
  outColor = vec4(min(vCol * d + s, 1.0), 1.0);
}`;

function compile(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
  return sh;
}

function perspective(fovyDeg, aspect, near, far) {
  const f = 1 / Math.tan(fovyDeg * Math.PI / 360), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}

function lookAt(eye, up) {
  const z = norm(eye), x = norm(cross(up, z)), y = cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
    -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
  ]);
}
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

export function parseMesh(buf) {
  const magic = new TextDecoder().decode(new Uint8Array(buf, 0, 4));
  if (magic !== "VFM1") throw new Error("not a prepared mesh");
  const [nv, nf] = new Uint32Array(buf, 4, 2);
  let off = 12;
  const pos = new Float32Array(buf, off, nv * 3); off += nv * 12;
  const col = new Uint8Array(buf, off, nv * 3); off += nv * 3; off += (4 - (off % 4)) % 4;
  const idx = new Uint32Array(buf, off, nf * 3);
  return { nv, nf, pos, col, idx, nrm: normals(pos, idx, nv) };
}

function normals(pos, idx, nv) {
  const n = new Float32Array(nv * 3);
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2];
    const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;  // area-weighted
    for (const k of [a, b, c]) { n[k] += nx; n[k + 1] += ny; n[k + 2] += nz; }
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
    n[i] /= l; n[i + 1] /= l; n[i + 2] /= l;
  }
  return n;
}

export class MeshView {
  constructor(canvas, camera) {
    this.canvas = canvas;
    this.camera = camera;
    const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    this.gl = gl;
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.uView = gl.getUniformLocation(prog, "uView");
    this.uProj = gl.getUniformLocation(prog, "uProj");
    this.count = 0;
    camera.views.add(this);
    camera.attach(canvas);
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(canvas);
  }
  setMesh(m) {
    const gl = this.gl;
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const attr = (name, data, size, type, normalized) => {
      const b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(this.prog, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, type, normalized, 0, 0);
    };
    attr("aPos", m.pos, 3, gl.FLOAT, false);
    attr("aNrm", m.nrm, 3, gl.FLOAT, false);
    attr("aCol", m.col, 3, gl.UNSIGNED_BYTE, true);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.count = m.idx.length;
    this.draw();
  }
  draw() {
    const gl = this.gl, c = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(c.clientWidth * dpr)), h = Math.max(1, Math.round(c.clientHeight * dpr));
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(1, 1, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.count) return;
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.prog);
    const up = Math.abs(this.camera.el) > 88 ? [0, 0, -1] : [0, 1, 0];
    gl.uniformMatrix4fv(this.uView, false, lookAt(this.camera.eye(), up));
    gl.uniformMatrix4fv(this.uProj, false, perspective(35, w / h, 0.05, 30));
    gl.bindVertexArray(this.vao);
    gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
  }
  dispose() {
    this.camera.views.delete(this);
    this.ro.disconnect();
    const ext = this.gl.getExtension("WEBGL_lose_context");
    if (ext) ext.loseContext();
  }
}

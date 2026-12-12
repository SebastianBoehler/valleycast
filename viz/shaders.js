// ---------------------------------------------------------------- GLSL
const GLSL_BOOK = /* glsl */`
  uniform highp sampler2D uBook;
  uniform int uNF;
  vec4 bk(int f, int k) { f = clamp(f, 0, uNF - 1); return texelFetch(uBook, ivec2((f % ${FPR}) * ${TPF} + k, f / ${FPR}), 0); }
  // signed cumulative depth at relative price p: + ask side, - bid side, 0 inside the spread
  float depthF(int f, float p) {
    vec4 h = bk(f, 17);
    if (p >= h.z) {
      float pp = h.z, pc = 0.0;
      for (int k = 0; k < 17; k++) { vec4 t = bk(f, k); if (p < t.z) return mix(pc, t.w, (p - pp) / max(t.z - pp, 1e-4)); pp = t.z; pc = t.w; }
      return pc;
    }
    if (p <= h.y) {
      float pp = h.y, pc = 0.0;
      for (int k = 0; k < 17; k++) { vec4 t = bk(f, k); if (p > t.x) return -mix(pc, t.y, (pp - p) / max(pp - t.x, 1e-4)); pp = t.x; pc = t.y; }
      return -pc;
    }
    return 0.0;
  }
  // ob200 shows at most 200 levels per side; the last knot is the deepest visible level, so
  // anything beyond it is unobserved (not "no liquidity" and not a plateau).
  bool observed(int f, float p) { vec4 t = bk(f, 16); return p >= t.x && p <= t.z; }
`;
const GLSL_RAMP = /* glsl */`
  float hatch() { return step(mod(gl_FragCoord.x + gl_FragCoord.y, 7.0), 1.2); }
  vec3 ramp(vec3 a, vec3 b, vec3 c, float x) {
    return mix(mix(a,b,min(2.0*x,1.0)),c,clamp(2.0*x-1.0,0.0,1.0)) / 255.0;
  }
  vec3 rampBid(float x) { return ramp(vec3(16,36,43),vec3(34,127,132),vec3(132,219,207),x); }
  vec3 rampAsk(float x) { return ramp(vec3(43,31,24),vec3(180,111,52),vec3(255,205,136),x); }
  float aaLine(float v, float w) { float fw = max(fwidth(v), 1e-5); return 1.0 - smoothstep(0.0, w, abs(fract(v - 0.5) - 0.5) / fw); }
`;

const surfVert = /* glsl */`
  precision highp float; precision highp int;
  ${GLSL_BOOK}
  uniform int uF0;
  uniform float uDt, uNow, uP0, uPStep, uKX, uKZ, uPC, uHgt, uDRef;
  out vec3 vN; out float vD; out float vT; out float vObs;
  float hOf(float d) { return uHgt * abs(d) / uDRef; }
  float hAt(int f, float p) { return observed(f, p) ? hOf(depthF(f, p)) : 0.0; }
  void main() {
    int j = int(position.x + 0.5), i = int(position.y + 0.5);
    int fShow = int(floor(uNow / uDt + 1e-3));
    int fr = uF0 + i;
    int f = clamp(fr, 0, fShow);
    float t = clamp(float(fr) * uDt, 0.0, uNow);
    float p = uP0 + float(j) * uPStep;
    float d = depthF(f, p);
    vObs = observed(f, p) ? 1.0 : 0.0;
    float h = hAt(f, p);
    float hl = hAt(f, p - uPStep), hr = hAt(f, p + uPStep);
    int fb = clamp(f - 2, 0, fShow), ff = clamp(f + 2, 0, fShow);   // ±200 ms: calmer shading, geometry stays exact
    float hb = hAt(fb, p), hf = hAt(ff, p);
    float dx = 2.0 * uPStep * uKX, dz = max(float(ff - fb), 1.0) * uDt * uKZ;
    vN = normalize(vec3(-(hr - hl) / dx, 1.0, -(hf - hb) / dz));
    vec3 vW = vec3((p - uPC) * uKX, h, t * uKZ);
    vD = d; vT = t;
    gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.0);
  }
`;
const surfFrag = /* glsl */`
  precision highp float; precision highp int;
  ${GLSL_BOOK}
  ${GLSL_RAMP}
  uniform float uDt, uDRef, uNow;
  uniform vec3 uCam, uBg;
  in vec3 vN; in float vD; in float vT; in float vObs;
  void main() {
    vec3 N = normalize(vN); if (!gl_FrontFacing) N = -N;
    float x = pow(abs(vD) / uDRef, .78);
    vec3 base = vD > 1e-5 ? rampAsk(x) : vD < -1e-5 ? rampBid(x) : vec3(.086,.106,.133);
    if (vObs < 0.5) base = mix(vec3(.075,.085,.10), vec3(.16,.17,.20), hatch());
    vec3 col = base * (.69 + .33 * abs(N.y));
    col *= 1.0 + .22 * aaLine(vT / 10.0, 1.1);
    col = mix(col, uBg, .52 * clamp((uNow-vT)/90.0,0.0,1.0));
    // the playhead slice
    float nl = 1.0 - smoothstep(0.6, 1.8, abs(vT - uNow) / max(fwidth(vT), 1e-5));
    col = mix(col, vD > 0.0 ? rampAsk(1.) : rampBid(1.), nl);
    gl_FragColor = vec4(col, 1.0);
  }
`;
const floorVert = /* glsl */`
  out vec3 vW;
  void main() { vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }
`;
const floorFrag = /* glsl */`
  precision highp float;
  ${GLSL_RAMP}
  uniform float uKX, uKZ, uPC, uGridP, uGridOff, uNow, uFog, uX0, uX1, uZ0, uZ1;
  uniform vec3 uCam, uBg;
  in vec3 vW;
  void main() {
    float p = vW.x / uKX + uPC, t = vW.z / uKZ;
    vec3 col = uBg;
    float g = max(aaLine((p + uGridOff) / uGridP, 1.0) * 0.55, aaLine(t / 10.0, 1.0) * 0.4);
    col = mix(col, vec3(.20,.23,.28), g);
    float nl = 1.0 - smoothstep(0.8, 2.0, abs(t - uNow) / max(fwidth(t), 1e-5));
    col = mix(col, vec3(.6,.63,.7), nl * 0.6);
    float e = smoothstep(uX0, uX0 + 1.2, vW.x) * smoothstep(uX1, uX1 - 1.2, vW.x) * smoothstep(uZ0, uZ0 + 3.0, vW.z) * smoothstep(uZ1, uZ1 - 1.2, vW.z);
    float dist = length(uCam - vW);
    col = mix(col, uBg, 1.0 - exp(-pow(dist * uFog, 2.0)));
    gl_FragColor = vec4(mix(uBg, col, e), 1.0);
  }
`;
const heatVert = /* glsl */`
  out vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4(position.xy * 2.0, 0.0, 1.0); }
`;
const heatFrag = /* glsl */`
  precision highp float; precision highp int;
  ${GLSL_BOOK}
  ${GLSL_RAMP}
  uniform float uTL, uTR, uPB, uPT, uShow, uDt, uDRef;
  in vec2 vUv;
  void main() {
    float t = mix(uTL, uTR, vUv.x), p = mix(uPB, uPT, vUv.y);
    if (t < 0.0 || t > uShow) discard;
    int f = int(floor(t / uDt + 1e-4));
    float d = depthF(f, p);
    float x = .85 * pow(min(1., abs(d)/uDRef), .76);
    vec3 col = d > 0.0 ? rampAsk(x) : d < 0.0 ? rampBid(x) : vec3(.075,.09,.11);
    if (!observed(f, p)) col = mix(vec3(.06,.07,.085), vec3(.13,.14,.17), hatch());
    gl_FragColor = vec4(col, 1.0);
  }
`;


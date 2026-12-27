import { memo, type MutableRefObject, useEffect, useRef } from "react";
import type { RoutingAction } from "../../api/types";
import type { VoiceAudioFrame } from "../../hooks/useVoiceTriage";

const ACTION_TINT: Record<
  RoutingAction | "idle",
  { rim: string; glowVec: [number, number, number]; accent: string }
> = {
  auto_handle: {
    rim: "rgba(110, 231, 183, 0.58)",
    glowVec: [0.2, 0.83, 0.6],
    accent: "#6EE7B7",
  },
  clarify_with_top_k: {
    rim: "rgba(239, 227, 184, 0.6)",
    glowVec: [0.94, 0.89, 0.72],
    accent: "#EFE3B8",
  },
  human_escalate: {
    rim: "rgba(253, 164, 175, 0.6)",
    glowVec: [0.98, 0.44, 0.52],
    accent: "#FDA4AF",
  },
  suspected_oos_review: {
    rim: "rgba(196, 181, 253, 0.6)",
    glowVec: [0.65, 0.55, 0.98],
    accent: "#C4B5FD",
  },
  idle: {
    rim: "rgba(143, 184, 190, 0.46)",
    glowVec: [0.18, 0.44, 0.39],
    accent: "#EFE3B8",
  },
};

const BIN_COUNT = 24;
const SIZE = 296;
const ORBIT_PTS = 72;

export type AgentPhase = "idle" | "listening" | "triaging" | "speaking" | "done";

// Reusable scratch buffers for zero-GC wavy orbit rendering
const orbitXs = new Float32Array(ORBIT_PTS);
const orbitYs = new Float32Array(ORBIT_PTS);

function sampleSmoothBin(bins: Float32Array, theta: number): number {
  const norm = (((theta / (Math.PI * 2)) % 1) + 1) % 1;
  const pos = norm * BIN_COUNT;
  const i0 = Math.floor(pos) % BIN_COUNT;
  const i1 = (i0 + 1) % BIN_COUNT;
  const frac = pos - Math.floor(pos);
  return bins[i0] * (1 - frac) + bins[i1] * frac;
}

function orbitWaveOffset(
  theta: number,
  phase: number,
  energy: number,
  mid: number,
  treble: number,
  bins: Float32Array,
  lobes: number,
  dir: number
): number {
  if (energy < 0.008) return 0;
  const harmonic =
    Math.sin(theta * lobes + phase * 3.1 * dir) * (energy * 3.8 + mid * 3.6) +
    Math.cos(theta * (lobes + 2) - phase * 4.2 * dir) * (treble * 2.4 + energy * 1.4);
  const binMod = sampleSmoothBin(bins, theta + phase * 0.25 * dir) * (energy * 6.8 + mid * 2.4);
  const raw = harmonic + binMod;
  return Math.max(-5.5, Math.min(11.5, raw));
}

function traceWavyOrbit(
  ctx: CanvasRenderingContext2D,
  baseR: number,
  phase: number,
  energy: number,
  mid: number,
  treble: number,
  bins: Float32Array,
  lobes: number,
  dir: number
) {
  for (let i = 0; i < ORBIT_PTS; i++) {
    const theta = (i / ORBIT_PTS) * Math.PI * 2;
    const r = baseR + orbitWaveOffset(theta, phase, energy, mid, treble, bins, lobes, dir);
    orbitXs[i] = Math.cos(theta) * r;
    orbitYs[i] = Math.sin(theta) * r;
  }

  ctx.beginPath();
  ctx.moveTo(
    (orbitXs[ORBIT_PTS - 1] + orbitXs[0]) * 0.5,
    (orbitYs[ORBIT_PTS - 1] + orbitYs[0]) * 0.5
  );
  for (let i = 0; i < ORBIT_PTS; i++) {
    const next = (i + 1) % ORBIT_PTS;
    ctx.quadraticCurveTo(
      orbitXs[i],
      orbitYs[i],
      (orbitXs[i] + orbitXs[next]) * 0.5,
      (orbitYs[i] + orbitYs[next]) * 0.5
    );
  }
  ctx.closePath();
}

const VERT_SRC = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

// GLSL ES 1.00 compatible: lighter fbm3+fbm4, deep obsidian-teal smoke, smooth liquid contour
const FRAG_SRC = `
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

varying vec2 vUv;

uniform float uTime;
uniform float uRadius;
uniform vec2 uOffset;
uniform vec2 uPointer;
uniform float uHover;
uniform float uLevel;
uniform float uBass;
uniform float uMid;
uniform float uTreble;
uniform float uListening;
uniform float uBins[24];
uniform vec3 uTint;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

float noise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);

  float n000 = hash31(i + vec3(0.0, 0.0, 0.0));
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));

  float nx00 = mix(n000, n100, f.x);
  float nx10 = mix(n010, n110, f.x);
  float nx01 = mix(n001, n101, f.x);
  float nx11 = mix(n011, n111, f.x);

  return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

float fbm3(vec3 p) {
  float value = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 3; i++) {
    value += amp * noise3(p);
    p = p * 2.04 + vec3(13.1, 7.7, 5.3);
    amp *= 0.5;
  }
  return value;
}

float fbm4(vec3 p) {
  float value = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 4; i++) {
    value += amp * noise3(p);
    p = p * 2.06 + vec3(13.1, 7.7, 5.3);
    amp *= 0.5;
  }
  return value;
}

// Smooth circular wrap lookup for WebGL1 GLSL ES 1.00
float sampleBin(float angle) {
  float norm = fract(angle / 6.2831853);
  float pos = norm * 24.0;
  float sum = 0.0;
  float wsum = 0.0;
  for (int i = 0; i < 24; i++) {
    float fi = float(i);
    float d = abs(pos - fi);
    d = min(d, 24.0 - d);
    float w = max(0.0, 1.0 - d);
    sum += uBins[i] * w;
    wsum += w;
  }
  return wsum > 0.0 ? sum / wsum : 0.0;
}

vec2 rot2(vec2 p, float a) {
  float c = cos(a);
  float s = sin(a);
  return vec2(c * p.x - s * p.y, s * p.x + c * p.y);
}

float plasmaGlow(float dist, float ringR, float width, float soft) {
  float d = abs(dist - ringR);
  return width / (d + soft);
}

void main() {
  vec2 p = (vUv - 0.5) * 2.0 - uOffset;
  float dist = length(p);
  float angle = atan(p.y, p.x);

  // Skip 24-bin spectrum loop completely when idle
  float binE = uListening > 0.01 ? sampleBin(angle + uTime * 0.14) : 0.0;

  // Silky low-order contour waves (gracefully round, never egg-shaped)
  float waveIdle = 0.0035 * sin(angle * 2.0 + uTime * 1.05) + 0.002 * cos(angle * 3.0 - uTime * 0.8);
  float waveSpeak = (0.009 * uMid + 0.006 * uBass) * sin(angle * 2.0 - uTime * 2.2)
                  + (0.006 * uMid + 0.004 * uTreble) * cos(angle * 3.0 + uTime * 2.6)
                  + binE * (0.009 * uListening + 0.006 * uLevel);
  float deformedR = uRadius + waveIdle + clamp(waveSpeak, -0.022, 0.022);

  // --- Layer A: Deep Obsidian-Teal Sphere Interior + Silky Emerald Smoke Tendrils ---
  float sphereMask = 1.0 - smoothstep(deformedR - 0.010, deformedR + 0.006, dist);
  vec3 sphereCol = vec3(0.012, 0.022, 0.026);

  if (sphereMask > 0.001) {
    float rNorm = clamp(dist / max(deformedR, 0.001), 0.0, 1.0);
    float z = sqrt(max(0.0, 1.0 - rNorm * rNorm));
    vec3 nPos = vec3(p / max(deformedR, 0.001), z);

    vec2 rXZ = rot2(nPos.xz, uTime * 0.22 + uPointer.x * 0.55);
    nPos.x = rXZ.x;
    nPos.z = rXZ.y;
    vec2 rYZ = rot2(nPos.yz, uTime * 0.15 - uPointer.y * 0.55);
    nPos.y = rYZ.x;
    nPos.z = rYZ.y;

    float curlScale = 1.6 + uMid * 0.45 + uLevel * 0.35;
    float tFlow = uTime * 0.38;

    // 3-octave domain warp + 4-octave final ridge detail
    vec3 q = vec3(
      fbm3(nPos * curlScale + vec3(0.0, tFlow, 0.0)),
      fbm3(nPos * curlScale + vec3(5.2, 1.3, -tFlow * 0.75)),
      fbm3(nPos * curlScale + vec3(-3.4, tFlow * 0.55, 2.7))
    );
    float f = fbm4(nPos * (curlScale * 1.1) + (1.65 + uBass * 0.45) * q - vec3(tFlow * 0.65, 0.0, tFlow * 0.45));
    float ridge = 1.0 - abs(2.0 * f - 1.0);
    float wisp = pow(clamp(ridge, 0.0, 1.0), 2.6);
    float billow = smoothstep(0.32, 0.88, f);

    // Rich dark central vortex pocket preserving sleek glass depth
    float pocketEdge = smoothstep(0.24 + 0.05 * sin(uTime * 0.65), 0.80, rNorm + (f - 0.5) * 0.28);
    float smokeDensity = (billow * 0.38 + wisp * 0.88) * pocketEdge;

    // Subtle champagne micro-glints along brightest silk tendrils
    float grain = hash21(p * 175.0 + fract(uTime * 0.08));
    float dust = smoothstep(0.76, 0.99, grain) * wisp * pocketEdge * (0.28 + uTreble * 0.45);

    vec3 deepTeal = vec3(0.039, 0.118, 0.133);
    vec3 slateTeal = vec3(0.184, 0.435, 0.388);     // #2F6F63
    vec3 seafoamMint = vec3(0.431, 0.906, 0.718);   // #6EE7B7
    vec3 champagneMist = vec3(0.937, 0.890, 0.722); // #EFE3B8

    float speakBoost = 0.36 + uLevel * 0.42 + uMid * 0.18 + uListening * 0.08 + uHover * 0.24;
    vec3 smokeCol = mix(deepTeal, slateTeal, smoothstep(0.15, 0.72, billow));
    smokeCol = mix(smokeCol, seafoamMint, smoothstep(0.32, 0.90, wisp));
    smokeCol += champagneMist * (pow(wisp, 3.0) * 0.34 + dust * 0.65);

    // Subtle glassy rim Fresnel sheen + cursor-tracking champagne-mint specular highlight
    float fresnel = pow(rNorm, 2.9) * (0.24 + 0.28 * uLevel + 0.10 * uListening + 0.34 * uHover);
    float specDist = length(p / max(deformedR, 0.001) - uPointer * 0.68);
    float cursorSheen = exp(-specDist * 2.1) * uHover * 0.42;
    sphereCol += smokeCol * smokeDensity * speakBoost;
    sphereCol += mix(slateTeal, seafoamMint, 0.48) * fresnel * 0.48;
    sphereCol += mix(champagneMist, seafoamMint, 0.42) * cursorSheen;
  }

  // --- Layer B: 4 Tight Orbiting Luminous Eclipse Plasma Rings ---
  float ringSep = 0.008 + uLevel * 0.026 + uListening * 0.006 + uHover * 0.012;
  float waveAmp = 0.004 + uLevel * 0.016 + uMid * 0.009 + uHover * 0.010;

  // Ring 1: Primary ivory-champagne core eclipse ring hugging deformedR
  float g1 = plasmaGlow(dist, deformedR, 0.0042 + uLevel * 0.0022, 0.0052);
  vec3 c1 = vec3(0.996, 0.976, 0.906) * min(1.85, g1);

  // Ring 2: Emerald / seafoam tight orbital ribbon
  vec2 p2 = rot2(p, uTime * 0.58) * vec2(1.0 + ringSep * 0.85, 1.0 - ringSep * 0.55);
  float a2 = atan(p2.y, p2.x);
  float r2 = deformedR + ringSep * 0.75 + waveAmp * sin(a2 * 2.0 + uTime * 1.65) + binE * 0.012 * uListening;
  float g2 = plasmaGlow(length(p2), r2, 0.0045 + uBass * 0.0026, 0.0078);
  vec3 c2 = mix(vec3(0.184, 0.52, 0.46), vec3(0.431, 0.906, 0.718), 0.5 + 0.5 * sin(a2 - uTime)) * min(1.5, g2);

  // Ring 3: Glacial slate-teal counter-orbiting silk plasma ribbon
  vec2 p3 = rot2(p, -uTime * 0.44 + 1.1) * vec2(1.0 - ringSep * 0.65, 1.0 + ringSep * 0.95);
  float a3 = atan(p3.y, p3.x);
  float r3 = deformedR + ringSep * 0.88 + waveAmp * cos(a3 * 2.0 - uTime * 1.9) + binE * 0.014 * uListening;
  float g3 = plasmaGlow(length(p3), r3, 0.0042 + uMid * 0.0028, 0.0082);
  vec3 c3 = mix(vec3(0.14, 0.35, 0.39), vec3(0.561, 0.722, 0.745), 0.5 + 0.5 * cos(a3 + uTime * 1.1)) * min(1.45, g3);

  // Ring 4: Warm champagne-gold flare
  vec2 p4 = rot2(p, uTime * 0.32 + 2.4) * vec2(1.0 + ringSep * 0.6, 1.0 + ringSep * 0.38);
  float a4 = atan(p4.y, p4.x);
  float r4 = deformedR + ringSep * 0.62 + waveAmp * sin(a4 * 2.0 + uTime * 1.4) + binE * 0.01 * uListening;
  float flareArc = 0.45 + 0.55 * smoothstep(-0.35, 0.85, cos(a4 + uTime * 0.65));
  float g4 = plasmaGlow(length(p4), r4, (0.0038 + uTreble * 0.0024) * (0.65 + flareArc * 0.55), 0.0076);
  vec3 c4 = mix(vec3(0.84, 0.73, 0.44), vec3(0.992, 0.902, 0.541), flareArc) * min(1.45, g4 * flareArc * 1.15);

  vec3 ringsCol = c1 + c2 + c3 + c4;

  // --- Layer C: Subtle Outer Atmospheric Halo + Seamless Alpha ---
  float outerDist = max(0.0, dist - deformedR);
  float haloFalloff = exp(-outerDist * 9.5);
  vec3 haloCol = mix(uTint, vec3(0.184, 0.435, 0.388), 0.45) * haloFalloff * (0.28 + uLevel * 0.30 + uListening * 0.12 + uHover * 0.22);

  float canvasEdgeFade = 1.0 - smoothstep(0.84, 0.98, dist);

  vec3 col = sphereCol * sphereMask + ringsCol + haloCol;
  // Smooth filmic roll-off keeps emerald & champagne rich without clipping white
  col = col / (1.0 + col * 0.42);

  float ringIntensity = max(max(c1.r, c2.g), max(c3.b, c4.r));
  float ringAlpha = clamp(ringIntensity * 0.82, 0.0, 1.0);
  float haloAlpha = clamp(haloFalloff * (0.30 + uLevel * 0.24), 0.0, 0.62);
  float alpha = clamp(max(sphereMask * 0.96, max(ringAlpha, haloAlpha)), 0.0, 1.0) * canvasEdgeFade;

  gl_FragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
`;

function compileShader(gl: WebGLRenderingContext, type: number, source: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(gl: WebGLRenderingContext): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const program = gl.createProgram();
  if (!program) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }
  return program;
}

function draw2DFallbackOrb(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  radius: number,
  phase: number,
  level: number,
  isListening: boolean,
  accent: string
) {
  const body = ctx.createRadialGradient(cx, cy, radius * 0.1, cx, cy, radius);
  body.addColorStop(0, "#040708");
  body.addColorStop(0.62, "#0D191D");
  body.addColorStop(1, "#2F6F63");
  ctx.fillStyle = body;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.fill();

  const rings = [
    { color: "#FEF9E7", off: 0, rot: phase * 0.4, sx: 1.0, sy: 1.0, w: 1.6 },
    { color: "#6EE7B7", off: 2 + level * 4, rot: phase * 0.55, sx: 1.04, sy: 0.96, w: 1.4 },
    { color: "#8FB8BE", off: 3 + level * 5, rot: -phase * 0.45, sx: 0.96, sy: 1.05, w: 1.3 },
    { color: isListening ? "#EFE3B8" : accent, off: 2 + level * 3, rot: phase * 0.3 + 1.2, sx: 1.02, sy: 0.98, w: 1.2 },
  ];
  for (const r of rings) {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(r.rot);
    ctx.scale(r.sx, r.sy);
    ctx.beginPath();
    ctx.arc(0, 0, radius + r.off, 0, Math.PI * 2);
    ctx.strokeStyle = r.color;
    ctx.globalAlpha = 0.72;
    ctx.lineWidth = r.w;
    ctx.stroke();
    ctx.restore();
  }
  ctx.globalAlpha = 1;
}

export const ParticleSphereCore = memo(function ParticleSphereCore({
  activeAction = "idle",
  confidence = null,
  label = "EXP-005 + CAL-001",
  sublabel = "POLICY-BALANCED-980",
  audioLevelRef,
  audioDataRef,
  isListening = false,
  agentPhase = "idle",
  showPhaseLabel = true,
  forceReducedMotion = false,
  onOrbClick,
}: {
  activeAction?: RoutingAction | "idle";
  confidence?: number | null;
  label?: string;
  sublabel?: string;
  audioLevelRef?: MutableRefObject<number>;
  audioDataRef?: MutableRefObject<VoiceAudioFrame>;
  isListening?: boolean;
  agentPhase?: AgentPhase;
  showPhaseLabel?: boolean;
  forceReducedMotion?: boolean;
  onOrbClick?: () => void;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const glCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const inViewRef = useRef(true);

  const stateRef = useRef({
    activeAction,
    confidence,
    label,
    sublabel,
    audioLevelRef,
    audioDataRef,
    isListening,
    agentPhase,
    showPhaseLabel,
    forceReducedMotion,
    hasOrbClick: Boolean(onOrbClick),
  });
  stateRef.current = {
    activeAction,
    confidence,
    label,
    sublabel,
    audioLevelRef,
    audioDataRef,
    isListening,
    agentPhase,
    showPhaseLabel,
    forceReducedMotion,
    hasOrbClick: Boolean(onOrbClick),
  };

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        inViewRef.current = entries[0]?.isIntersecting ?? true;
      },
      { threshold: 0.01 }
    );
    io.observe(wrap);
    return () => io.disconnect();
  }, []);

  useEffect(() => {
    const glCanvas = glCanvasRef.current;
    const overlayCanvas = overlayCanvasRef.current;
    if (!overlayCanvas) return;
    const ctx = overlayCanvas.getContext("2d");
    if (!ctx) return;

    let gl: WebGLRenderingContext | null = null;
    let program: WebGLProgram | null = null;
    let quadBuf: WebGLBuffer | null = null;
    let contextLost = false;

    const uLoc: {
      time: WebGLUniformLocation | null;
      radius: WebGLUniformLocation | null;
      offset: WebGLUniformLocation | null;
      pointer: WebGLUniformLocation | null;
      hover: WebGLUniformLocation | null;
      level: WebGLUniformLocation | null;
      bass: WebGLUniformLocation | null;
      mid: WebGLUniformLocation | null;
      treble: WebGLUniformLocation | null;
      listening: WebGLUniformLocation | null;
      bins: WebGLUniformLocation | null;
      tint: WebGLUniformLocation | null;
    } = {
      time: null,
      radius: null,
      offset: null,
      pointer: null,
      hover: null,
      level: null,
      bass: null,
      mid: null,
      treble: null,
      listening: null,
      bins: null,
      tint: null,
    };

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      contextLost = true;
    };
    const handleContextRestored = () => {
      contextLost = false;
    };

    if (glCanvas) {
      glCanvas.addEventListener("webglcontextlost", handleContextLost);
      glCanvas.addEventListener("webglcontextrestored", handleContextRestored);
      try {
        const ctxGl = glCanvas.getContext("webgl", {
          alpha: true,
          premultipliedAlpha: false,
          antialias: true,
        });
        if (ctxGl) {
          const prog = createProgram(ctxGl);
          if (prog) {
            gl = ctxGl;
            program = prog;
            quadBuf = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
            gl.bufferData(
              gl.ARRAY_BUFFER,
              new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
              gl.STATIC_DRAW
            );
            gl.useProgram(program);
            const aPos = gl.getAttribLocation(program, "aPos");
            gl.enableVertexAttribArray(aPos);
            gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

            uLoc.time = gl.getUniformLocation(program, "uTime");
            uLoc.radius = gl.getUniformLocation(program, "uRadius");
            uLoc.offset = gl.getUniformLocation(program, "uOffset");
            uLoc.pointer = gl.getUniformLocation(program, "uPointer");
            uLoc.hover = gl.getUniformLocation(program, "uHover");
            uLoc.level = gl.getUniformLocation(program, "uLevel");
            uLoc.bass = gl.getUniformLocation(program, "uBass");
            uLoc.mid = gl.getUniformLocation(program, "uMid");
            uLoc.treble = gl.getUniformLocation(program, "uTreble");
            uLoc.listening = gl.getUniformLocation(program, "uListening");
            uLoc.bins = gl.getUniformLocation(program, "uBins[0]");
            uLoc.tint = gl.getUniformLocation(program, "uTint");

            gl.enable(gl.BLEND);
            gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
            gl.clearColor(0, 0, 0, 0);
          }
        }
      } catch {
        gl = null;
      }
    }

    const reducedMotion =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;

    let rafId = 0;
    let lastNow = performance.now();
    let flowTime = 0;
    let smoothLevel = 0;
    let smoothBass = 0;
    let smoothMid = 0;
    let smoothTreble = 0;
    let smoothListening = 0;
    // Silky critically damped spring radius (0.38 idle -> 0.46 on strong speech)
    let springRadius = 0.38;
    let springVel = 0;
    // Lagged close-hugging orbital ring follower state
    let ringOffX = 0;
    let ringOffY = 0;
    let ringRadius = 0.38 * (SIZE / 2);
    // Passive magnetic mouse interaction state (zero React re-renders)
    let targetMouseX = 0;
    let targetMouseY = 0;
    let smoothMouseX = 0;
    let smoothMouseY = 0;
    let targetHover = 0;
    let smoothHover = 0;
    let cursorRipple = 0;
    const smoothBins = new Float32Array(BIN_COUNT);

    // Cached orb screen center — zero getBoundingClientRect() thrash during mousemove
    let orbCenterX = 0;
    let orbCenterY = 0;
    let rectDirty = true;
    let rawClientX: number | null = null;
    let rawClientY: number | null = null;
    let lastSampledX: number | null = null;
    let lastSampledY: number | null = null;
    let pointerInside = false;

    const refreshRect = () => {
      const wrap = wrapRef.current;
      if (!wrap) return;
      const rect = wrap.getBoundingClientRect();
      orbCenterX = rect.left + rect.width * 0.5;
      orbCenterY = rect.top + rect.height * 0.5;
      rectDirty = false;
    };

    const markRectDirty = () => {
      rectDirty = true;
    };

    // Ultra-cheap pointer handler: stores 2 floats only, math runs once per rAF
    const handlePointerMove = (e: PointerEvent) => {
      pointerInside = true;
      rawClientX = e.clientX;
      rawClientY = e.clientY;
    };

    const handlePointerLeave = () => {
      pointerInside = false;
      rawClientX = null;
      rawClientY = null;
      lastSampledX = null;
      lastSampledY = null;
      targetMouseX = 0;
      targetMouseY = 0;
      targetHover = 0;
    };

    const wrapForRo = wrapRef.current;
    const ro =
      wrapForRo && typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(markRectDirty)
        : null;
    if (wrapForRo && ro) ro.observe(wrapForRo);

    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    window.addEventListener("resize", markRectDirty, { passive: true });
    window.addEventListener("scroll", markRectDirty, { passive: true, capture: true });
    document.addEventListener("pointerleave", handlePointerLeave);

    // Cached text measurement for bottom policy pill (avoids per-frame Skia measureText)
    let cachedSublabel = "";
    let cachedPillW = 120;
    // Cached static gradient objects rebuilt only when orb radius or DPR changes
    let cachedOrbitR1 = -1;
    let cachedGrad1: CanvasGradient | null = null;
    let cachedOrbitR2 = -1;
    let cachedGrad2: CanvasGradient | null = null;

    const draw = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) / 1000));
      lastNow = now;

      const s = stateRef.current;
      const reduced = Boolean(reducedMotion?.matches || s.forceReducedMotion);
      const textDpr = Math.min(window.devicePixelRatio || 1, 2);
      // Slightly lower WebGL DPR cuts fragment fill ~44% on 2x screens with identical glow smoothness
      const glDpr = Math.min(window.devicePixelRatio || 1, 1.5);

      if (overlayCanvas.width !== SIZE * textDpr || overlayCanvas.height !== SIZE * textDpr) {
        overlayCanvas.width = SIZE * textDpr;
        overlayCanvas.height = SIZE * textDpr;
      }
      if (
        glCanvas &&
        (glCanvas.width !== Math.round(SIZE * glDpr) || glCanvas.height !== Math.round(SIZE * glDpr))
      ) {
        glCanvas.width = Math.round(SIZE * glDpr);
        glCanvas.height = Math.round(SIZE * glDpr);
      }

      const frame = s.isListening ? s.audioDataRef?.current : undefined;
      const fallbackLvl =
        s.isListening && s.audioLevelRef ? Math.max(0, Math.min(1, s.audioLevelRef.current)) : 0;

      const isSpeaking = s.agentPhase === "speaking";
      const isTriaging = s.agentPhase === "triaging";
      const externalSpeakLvl =
        isSpeaking && s.audioLevelRef ? Math.max(0, Math.min(1, s.audioLevelRef.current)) : 0;
      const externalInputLvl =
        !s.isListening && !isSpeaking && s.audioLevelRef
          ? Math.max(0, Math.min(1, s.audioLevelRef.current))
          : 0;
      const synthSpeakLvl =
        isSpeaking && !reduced
          ? 0.28 + 0.16 * Math.sin(flowTime * 5.2) + 0.08 * Math.cos(flowTime * 8.1)
          : 0;
      const synthTriageLvl =
        isTriaging && !reduced
          ? 0.34 + 0.14 * Math.sin(flowTime * 6.5) + 0.08 * Math.cos(flowTime * 9.8)
          : 0;
      const speakLvl = Math.max(externalSpeakLvl, synthSpeakLvl, synthTriageLvl, externalInputLvl);

      const targetLevel = s.isListening
        ? Math.max(frame?.level ?? 0, fallbackLvl)
        : speakLvl;
      const targetBass = s.isListening
        ? (frame?.bass ?? targetLevel * 0.9)
        : speakLvl * 0.72;
      const targetMid = s.isListening
        ? (frame?.mid ?? targetLevel * 0.85)
        : speakLvl * 0.95;
      const targetTreble = s.isListening
        ? (frame?.treble ?? targetLevel * 0.7)
        : speakLvl * 0.6;
      const targetListening =
        s.isListening || isSpeaking || isTriaging || externalInputLvl > 0.05 ? 1 : 0;

      // Smooth silky audio damping
      const blend = reduced ? 1 : Math.min(1, dt * 9);
      smoothLevel += (targetLevel - smoothLevel) * blend;
      smoothBass += (targetBass - smoothBass) * blend;
      smoothMid += (targetMid - smoothMid) * blend;
      smoothTreble += (targetTreble - smoothTreble) * blend;
      smoothListening += (targetListening - smoothListening) * (reduced ? 1 : Math.min(1, dt * 7));

      for (let i = 0; i < BIN_COUNT; i++) {
        const synthWave =
          isSpeaking || isTriaging || externalInputLvl > 0.05
            ? smoothLevel * (0.45 + 0.45 * Math.sin(flowTime * 4.5 + (i / BIN_COUNT) * Math.PI * 4))
            : 0;
        const targetBin = s.isListening ? (frame?.bins[i] ?? smoothLevel * 0.55) : synthWave;
        smoothBins[i] += (targetBin - smoothBins[i]) * (reduced ? 1 : 0.28);
      }

      // Sample coalesced pointer coordinates once per rAF (never thrashing layout on mousemove)
      if (!reduced && pointerInside && rawClientX !== null && rawClientY !== null) {
        if (rectDirty) refreshRect();
        const dx = rawClientX - orbCenterX;
        const dy = rawClientY - orbCenterY;
        const d = Math.hypot(dx, dy);
        const mag = Math.tanh(d / 260);
        if (d > 0.5) {
          targetMouseX = (dx / d) * mag;
          targetMouseY = (dy / d) * mag;
        } else {
          targetMouseX = 0;
          targetMouseY = 0;
        }
        targetHover = Math.max(0, 1 - d / 220);
        if (lastSampledX !== null && lastSampledY !== null && d < 260) {
          const speed = Math.hypot(rawClientX - lastSampledX, rawClientY - lastSampledY);
          const boost = Math.min(0.85, speed * 0.024) * Math.max(0.32, targetHover);
          if (boost > cursorRipple) cursorRipple = Math.min(0.85, boost);
        }
        lastSampledX = rawClientX;
        lastSampledY = rawClientY;
      }

      // Smooth mouse follow & tactile ripple decay
      const mouseBlend = reduced ? 1 : Math.min(1, dt * 8.5);
      smoothMouseX += (targetMouseX - smoothMouseX) * mouseBlend;
      smoothMouseY += (targetMouseY - smoothMouseY) * mouseBlend;
      smoothHover += (targetHover - smoothHover) * (reduced ? 1 : Math.min(1, dt * 7));
      cursorRipple *= reduced ? 0 : Math.exp(-dt * 4.2);
      if (cursorRipple < 0.005) cursorRipple = 0;

      // Advance fluid clock smoothly (noticeably livelier on hover or speech)
      if (!reduced) {
        flowTime += dt * (0.9 + smoothLevel * 2.5 + smoothMid * 1.15 + smoothHover * 1.15);
      }

      // Silky critically damped spring radius (0.38 idle -> responsive hover swell -> 0.48 max)
      const breathe = reduced ? 0 : 0.006 * Math.sin(flowTime * 1.1);
      const hoverLift = reduced ? 0 : smoothHover * 0.036;
      const targetR =
        0.38 +
        breathe +
        hoverLift +
        (reduced ? 0 : Math.min(0.08, smoothLevel * 0.055 + smoothBass * 0.032));
      if (reduced) {
        springRadius = 0.38;
        springVel = 0;
      } else {
        const accel = (targetR - springRadius) * 78 - springVel * 15.5;
        springVel += accel * dt;
        springRadius = Math.max(0.35, Math.min(0.48, springRadius + springVel * dt));
      }

      // Weightless buoyant orb float + magnetic pull toward cursor
      const floatX = reduced ? 0 : Math.sin(flowTime * 0.65) * 3.0;
      const floatY = reduced ? 0 : Math.cos(flowTime * 0.82) * 3.0;
      const orbOffX = reduced ? 0 : floatX + smoothMouseX * 12.0;
      const orbOffY = reduced ? 0 : floatY + smoothMouseY * 12.0;
      const orbPxR = springRadius * (SIZE / 2);

      // Exponentially damped orbital ring follower trails the orb smoothly
      const follow = reduced ? 1 : Math.min(1, dt * 7.5);
      ringOffX += (orbOffX - ringOffX) * follow;
      ringOffY += (orbOffY - ringOffY) * follow;
      ringRadius += (orbPxR - ringRadius) * follow;

      const tint = ACTION_TINT[s.activeAction] ?? ACTION_TINT.idle;

      // Render WebGL shader pass
      const usedWebGL = Boolean(gl && program && !contextLost && glCanvas);
      if (usedWebGL && gl && program && glCanvas) {
        gl.viewport(0, 0, glCanvas.width, glCanvas.height);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(program);

        gl.uniform1f(uLoc.time, flowTime);
        gl.uniform1f(uLoc.radius, springRadius);
        // Flip Y between 2D canvas (down) and WebGL UV (up) so ring & orb move identically
        gl.uniform2f(uLoc.offset, orbOffX / (SIZE / 2), -orbOffY / (SIZE / 2));
        gl.uniform2f(uLoc.pointer, smoothMouseX, -smoothMouseY);
        gl.uniform1f(uLoc.hover, smoothHover);
        gl.uniform1f(uLoc.level, smoothLevel);
        gl.uniform1f(uLoc.bass, smoothBass);
        gl.uniform1f(uLoc.mid, smoothMid);
        gl.uniform1f(uLoc.treble, smoothTreble);
        gl.uniform1f(uLoc.listening, smoothListening);
        if (uLoc.bins) gl.uniform1fv(uLoc.bins, smoothBins);
        gl.uniform3f(uLoc.tint, tint.glowVec[0], tint.glowVec[1], tint.glowVec[2]);

        gl.drawArrays(gl.TRIANGLES, 0, 6);
      }

      // Render crisp 2D overlay: close-hugging orbiting rings + clear labels
      ctx.setTransform(textDpr, 0, 0, textDpr, 0, 0);
      ctx.clearRect(0, 0, SIZE, SIZE);

      const cx = SIZE / 2;
      const cy = SIZE / 2;
      const rcx = cx + ringOffX;
      const rcy = cy + ringOffY;

      if (!usedWebGL) {
        draw2DFallbackOrb(
          ctx,
          cx + orbOffX,
          cy + orbOffY,
          orbPxR,
          flowTime,
          smoothLevel,
          s.isListening,
          tint.accent
        );
      }

      // Voice energy + near/hover proximity + fast mouse sweep morph ellipses into living wavy orbits
      const waveEnergy = reduced
        ? 0
        : Math.min(1, Math.max(smoothLevel * 1.15, cursorRipple * 0.9, smoothHover * 0.42));
      const waveMid = Math.max(smoothMid, cursorRipple * 0.55, smoothHover * 0.32);
      const waveTreble = Math.max(smoothTreble, cursorRipple * 0.42, smoothHover * 0.24);

      // Subtle breathing affordance halo when mouse hovers directly near the orb
      if (!reduced && smoothHover > 0.35) {
        const haloR = ringRadius + 18 + Math.sin(flowTime * 2.2) * 2.2;
        ctx.beginPath();
        ctx.arc(rcx, rcy, haloR, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(110, 231, 183, ${((smoothHover - 0.35) * 0.42).toFixed(3)})`;
        ctx.lineWidth = 1;
        ctx.stroke();
      }

      // Close-hugging Orbit 1: primary tilted champagne-gold -> emerald-mint wavy ring with orbiting pearl
      const rOrbit1 = ringRadius + 7 + smoothLevel * 2 + smoothHover * 3.5;
      const rot1 = flowTime * 0.55 + smoothMouseX * 0.48;
      ctx.save();
      ctx.translate(rcx, rcy);
      ctx.rotate(rot1);
      ctx.scale(1.06, 0.94);

      if (Math.abs(rOrbit1 - cachedOrbitR1) > 0.75 || !cachedGrad1) {
        cachedOrbitR1 = rOrbit1;
        cachedGrad1 = ctx.createLinearGradient(-rOrbit1, -rOrbit1 * 0.4, rOrbit1, rOrbit1 * 0.4);
        cachedGrad1.addColorStop(0, "rgba(239, 227, 184, 0.86)");
        cachedGrad1.addColorStop(0.5, "rgba(110, 231, 183, 0.68)");
        cachedGrad1.addColorStop(1, "rgba(143, 184, 190, 0.2)");
      }

      traceWavyOrbit(
        ctx,
        rOrbit1,
        flowTime,
        waveEnergy,
        waveMid,
        waveTreble,
        smoothBins,
        4,
        1
      );
      ctx.globalAlpha = Math.min(1, 0.72 + smoothLevel * 0.24 + smoothHover * 0.14);
      ctx.strokeStyle = cachedGrad1;
      ctx.lineWidth = s.isListening ? 1.6 + smoothLevel * 0.85 : 1.15 + smoothHover * 0.35;
      ctx.stroke();
      ctx.globalAlpha = 1;

      // Subtle second soft echo stroke on Orbit 1 when speaking or fast mouse sweep
      if (waveEnergy > 0.08) {
        ctx.strokeStyle = `rgba(110, 231, 183, ${(waveEnergy * 0.28).toFixed(3)})`;
        ctx.lineWidth = 3.2;
        ctx.stroke();
      }
      ctx.restore();

      // Close-hugging Orbit 2: delicate counter-rotating wavy slate-teal/emerald ring with satellite beads
      const rOrbit2 = ringRadius + 13 + smoothLevel * 3.5 + smoothHover * 5;
      const rot2 = -flowTime * 0.38 + 0.9 - smoothMouseY * 0.42;
      ctx.save();
      ctx.translate(rcx, rcy);
      ctx.rotate(rot2);
      ctx.scale(0.95, 1.05);

      if (Math.abs(rOrbit2 - cachedOrbitR2) > 0.75 || !cachedGrad2) {
        cachedOrbitR2 = rOrbit2;
        cachedGrad2 = ctx.createLinearGradient(-rOrbit2, 0, rOrbit2, 0);
        cachedGrad2.addColorStop(0, "rgba(143, 184, 190, 0.2)");
        cachedGrad2.addColorStop(0.55, "rgba(110, 231, 183, 0.62)");
        cachedGrad2.addColorStop(1, "rgba(239, 227, 184, 0.56)");
      }

      traceWavyOrbit(
        ctx,
        rOrbit2,
        flowTime * 1.12,
        waveEnergy * 0.92,
        waveMid,
        waveTreble,
        smoothBins,
        5,
        -1
      );
      ctx.globalAlpha = Math.min(1, 0.55 + smoothLevel * 0.32 + smoothHover * 0.16);
      ctx.strokeStyle = cachedGrad2;
      ctx.lineWidth = s.isListening ? 1.15 + smoothLevel * 0.5 : 0.85 + smoothHover * 0.25;
      ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.restore();

      // Top label cleanly outside enlarged orbital rings
      ctx.textAlign = "center";
      ctx.fillStyle = "#f1f5f9";
      ctx.font = '600 12px "Plus Jakarta Sans", "Inter", system-ui, sans-serif';
      ctx.fillText(s.label, cx, cy - 116);

      // Status or confidence readout
      if (s.showPhaseLabel && (s.agentPhase === "listening" || s.isListening)) {
        const pulseAlpha = reduced ? 1 : 0.74 + 0.26 * Math.sin(flowTime * 2.6);
        ctx.fillStyle = `rgba(110, 231, 183, ${pulseAlpha.toFixed(3)})`;
        ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillText("Listening · Speak now", cx, cy - 100);
      } else if (s.showPhaseLabel && s.agentPhase === "triaging") {
        const pulseAlpha = reduced ? 1 : 0.76 + 0.24 * Math.sin(flowTime * 4.2);
        ctx.fillStyle = `rgba(239, 227, 184, ${pulseAlpha.toFixed(3)})`;
        ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillText("Processing · Local GPU", cx, cy - 100);
      } else if (s.showPhaseLabel && s.agentPhase === "speaking") {
        const pulseAlpha = reduced ? 1 : 0.78 + 0.22 * Math.sin(flowTime * 3.4);
        ctx.fillStyle = `rgba(110, 231, 183, ${pulseAlpha.toFixed(3)})`;
        ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillText("Speaking · Grounded reply", cx, cy - 100);
      } else if (s.hasOrbClick) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillText(
          s.confidence !== null
            ? `${(s.confidence * 100).toFixed(1)}% conf · Click orb`
            : "Click orb for voice",
          cx,
          cy - 100
        );
      } else if (s.confidence !== null) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillText(`${(s.confidence * 100).toFixed(1)}% conf`, cx, cy - 100);
      }

      // Auto-sized bottom policy pill (only when sublabel is non-empty)
      if (s.sublabel.trim().length > 0) {
        ctx.font = '500 9.5px "JetBrains Mono", ui-monospace, monospace';
        if (s.sublabel !== cachedSublabel) {
          cachedSublabel = s.sublabel;
          cachedPillW = Math.max(108, Math.min(232, ctx.measureText(s.sublabel).width + 22));
        }
        const pillW = cachedPillW;
        const pillH = 20;
        ctx.beginPath();
        ctx.roundRect(cx - pillW / 2, cy + 96, pillW, pillH, 10);
        ctx.fillStyle = "rgba(8, 17, 20, 0.9)";
        ctx.fill();
        ctx.strokeStyle = "rgba(143, 184, 190, 0.3)";
        ctx.lineWidth = 0.85;
        ctx.stroke();

        ctx.fillStyle = "#e2e8f0";
        ctx.fillText(s.sublabel, cx, cy + 109);
      }
    };

    const tick = (now: number) => {
      if (!document.hidden && inViewRef.current) {
        draw(now);
      } else {
        lastNow = now;
      }
      if (!reducedMotion?.matches) rafId = requestAnimationFrame(tick);
    };

    const handleVis = () => {
      if (!document.hidden && !reducedMotion?.matches) {
        lastNow = performance.now();
        cancelAnimationFrame(rafId);
        rafId = requestAnimationFrame(tick);
      }
    };

    draw(performance.now());
    if (!reducedMotion?.matches) rafId = requestAnimationFrame(tick);
    document.addEventListener("visibilitychange", handleVis);

    return () => {
      cancelAnimationFrame(rafId);
      ro?.disconnect();
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("resize", markRectDirty);
      window.removeEventListener("scroll", markRectDirty, true);
      document.removeEventListener("pointerleave", handlePointerLeave);
      document.removeEventListener("visibilitychange", handleVis);
      if (glCanvas) {
        glCanvas.removeEventListener("webglcontextlost", handleContextLost);
        glCanvas.removeEventListener("webglcontextrestored", handleContextRestored);
      }
      if (gl) {
        if (quadBuf) gl.deleteBuffer(quadBuf);
        if (program) gl.deleteProgram(program);
      }
    };
  }, []);

  return (
    <div ref={wrapRef} className="relative h-[296px] w-[296px] [contain:layout_paint]">
      <canvas
        ref={glCanvasRef}
        width={SIZE}
        height={SIZE}
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 h-[296px] w-[296px]"
      />
      <canvas
        ref={overlayCanvasRef}
        width={SIZE}
        height={SIZE}
        aria-label={
          isListening
            ? "Listening obsidian-teal voice orb with close-hugging orbit rings"
            : "Obsidian-teal routing core orb with close-hugging orbit rings"
        }
        className="pointer-events-none absolute inset-0 h-[296px] w-[296px]"
      />
      {onOrbClick && (
        <button
          type="button"
          onClick={onOrbClick}
          aria-pressed={isListening}
          aria-label={isListening ? "Stop voice listening" : "Activate voice listening"}
          className="absolute inset-[64px] cursor-pointer rounded-full bg-transparent focus:outline-none focus-visible:ring-2 focus-visible:ring-[#6EE7B7]/65"
        />
      )}
    </div>
  );
});

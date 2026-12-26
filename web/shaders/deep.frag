#version 300 es
// J(z² + c) at any depth: perturbation around a reference orbit, in float32. Every linear step has already
// become the factor u_d (crates/core/src/skip.rs), so offsets start near 1e-6 whatever the zoom. A pixel that
// comes closer to 0 than its own offset, or outlives the reference, goes on along the critical orbit.
precision highp float;
precision highp int;
precision highp sampler2D;
#include palette
uniform sampler2D u_orbit;  // main reference from 0, critical orbit from u_crit
uniform vec2  u_origin;
uniform float u_unit;       // view units per rendered px
uniform vec2  u_shift;      // view centre, view units
uniform vec2  u_rot;
uniform vec2  u_d;          // offset at step u_start per view unit (complex)
uniform float u_px;         // |offset| per rendered px at step u_start
uniform float u_res;
uniform int   u_start, u_last, u_crit, u_critLast, u_iter, u_taps;
uniform float u_steps;      // steps taken before u_start
uniform float u_trap;       // min |Z|² over them
uniform float u_aa, u_hue, u_pulse, u_glow, u_detail;
uniform bool  u_periodic;
out vec4 o;

vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 ref(int i) { return texelFetch(u_orbit, ivec2(i & 2047, i >> 11), 0).xy; }

vec3 shade(vec2 d) {
  int base = 0, m = u_start, last = u_last;
  vec2 Z = ref(m), z = Z + d, dz = vec2(1.0, 0.0);
  float m2 = dot(z, z), trap = u_trap, n = 0.0;
  bool escaped = false, inside = false;
  for (int i = 0; i < 4096; i++) {
    if (i >= u_iter) break;
    dz = 2.0 * cmul(z, dz);
    d = cmul(2.0 * Z + d, d);
    m++;
    Z = ref(base + m);
    z = Z + d;
    m2 = dot(z, z);
    trap = min(trap, m2);
    n += 1.0;
    if (m2 > 4096.0) { escaped = true; break; }
    if (dot(dz, dz) < 1e-20) { inside = true; break; }
    if (m2 < dot(d, d) || m >= last) { d = z; base = u_crit; m = 0; last = u_critLast; Z = vec2(0.0); }
  }
  float adz = length(dz);
  if (escaped) {
    float dpx = 0.5 * sqrt(m2) * log(m2) / max(adz * u_px, 1e-30) * u_aa;
    float dv = dpx / (u_res * u_aa);
    float tone = exp(-dv * mix(150.0, 85.0, u_glow) * (1.0 - 0.25 * u_pulse));
    float wash = exp(-dv * 7.0);
    float sn = max(1.0, u_steps + n - log2(log2(m2)) + 4.0);
    float field = u_periodic ? 0.5 : pp(u_hue + 0.14 * log2(sn));
    vec3 col = mix(u_bg, ramp(0.36 + 0.5 * field), clamp(0.035 * wash + 0.4 * tone * tone, 0.0, 1.0));
    float x = log2(max(dv, 1e-9)) * 1.25 + 0.6 * u_pulse;
    float line = 1.0 - smoothstep(0.0, 1.25 * u_aa / max(dpx * 0.6931, 1e-3), abs(fract(x + 0.5) - 0.5));
    col = mix(col, ramp(0.78), line * smoothstep(3.0, 14.0, dpx) * (0.22 + 0.38 * u_detail) * (0.35 + 0.65 * wash));
    vec3 ink = mix(ramp(0.8), u_s3, 0.25 + 0.35 * u_pulse);
    return mix(col, ink, clamp(exp(-dpx * 0.8 / sqrt(u_aa)), 0.0, 1.0));
  }
  // neighbouring pixels already far apart: chaotic, so on the set
  if (!inside && adz * u_px > 4.0) return mix(ramp(0.8), u_s3, 0.25 + 0.35 * u_pulse);
  float tr = sqrt(trap);
  return mix(u_bg, ramp(0.3 + 0.35 * pp(u_hue + tr * 0.6)), 0.06 + 0.12 * exp(-tr * 4.0));
}

vec2 tap(int i, int n) {
  if (n == 1) return vec2(0.0);
  if (n == 2) return i == 0 ? vec2(-0.25, 0.25) : vec2(0.25, -0.25);
  return i == 0 ? vec2(-0.125, -0.375) : i == 1 ? vec2(0.375, -0.125) : i == 2 ? vec2(0.125, 0.375) : vec2(-0.375, 0.125);
}

void main() {
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (i >= u_taps) break;
    vec2 p = cmul((gl_FragCoord.xy + tap(i, u_taps) - u_origin) * u_unit, u_rot) + u_shift;
    acc += shade(cmul(u_d, p));
  }
  o = vec4(acc / float(u_taps), 1.0);
}

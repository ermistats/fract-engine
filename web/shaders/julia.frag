#version 300 es
// J(z² + c) near the surface, in float32. A flat ground, a soft tone hugging the set, one contour line per
// octave of distance (they ripple outwards on beats) and crisp filaments. raster.rs has the same colours.
precision highp float;
#include palette
uniform vec2  u_res;
uniform vec2  u_origin;
uniform vec2  u_center;
uniform float u_px;
uniform vec2  u_rot;    // (cos, sin) of the view's clockwise screen rotation
uniform vec2  u_c;
uniform int   u_iter;
uniform int   u_taps;
uniform float u_aa;
uniform float u_hue;
uniform float u_pulse;
uniform float u_glow;
uniform float u_detail;
out vec4 o;

vec3 shade(vec2 z) {
  vec2 dz = vec2(1.0, 0.0);
  float trap = 1e10;
  float m2 = dot(z, z);
  float n = 0.0;
  bool escaped = false;
  for (int i = 0; i < 4096; i++) {
    if (i >= u_iter) break;
    dz = 2.0 * vec2(z.x * dz.x - z.y * dz.y, z.x * dz.y + z.y * dz.x);
    z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + u_c;
    m2 = dot(z, z);
    trap = min(trap, m2);
    n += 1.0;
    if (m2 > 4096.0) { escaped = true; break; }
  }

  if (escaped) {
    float sn = max(1.0, n - log2(log2(m2)) + 4.0);
    float d = 0.5 * sqrt(m2 / max(dot(dz, dz), 1e-30)) * log(m2);
    float dpx = d / u_px * u_aa;                     // distance to the set in final device px
    float dv = d / (u_px * min(u_res.x, u_res.y));   // ... as a fraction of the view
    float k = mix(150.0, 85.0, u_glow) * (1.0 - 0.25 * u_pulse);
    float tone = exp(-dv * k);
    float wash = exp(-dv * 7.0);
    vec3 field = ramp(0.36 + 0.5 * pp(u_hue + 0.14 * log2(sn)));
    vec3 col = mix(u_bg, field, clamp(0.035 * wash + 0.4 * tone * tone, 0.0, 1.0));
    // contour lines of log2(distance): one per octave, ~1 device px wide
    float x = log2(max(dv, 1e-9)) * 1.25 + 0.6 * u_pulse;
    float w = 1.25 * u_aa / max(dpx * 0.6931, 1e-3); // AA width: one rendered px
    float line = 1.0 - smoothstep(0.0, w, abs(fract(x + 0.5) - 0.5));
    float iso = line * smoothstep(3.0, 14.0, dpx) * (0.22 + 0.38 * u_detail) * (0.35 + 0.65 * wash);
    col = mix(col, ramp(0.78), iso);
    float edge = exp(-dpx * 0.8 / sqrt(u_aa));        // crisp filaments, ~1.5 device px
    vec3 ink = mix(ramp(0.8), u_s3, 0.25 + 0.35 * u_pulse);
    col = mix(col, ink, clamp(edge, 0.0, 1.0));
    return col;
  }

  // Not escaped within the budget. A huge derivative means the orbit is chaotic: the point sits on
  // (or a hair from) the Julia set, typically a slow escape the iteration budget cut short. Draw
  // it as filament instead of interior, which removes the isolated dark specks in the bands.
  float dz2 = dot(dz, dz);
  if (dz2 > 1e14 || isinf(dz2)) {
    return mix(ramp(0.8), u_s3, 0.25 + 0.35 * u_pulse);
  }
  // interior: the background with a faint, clamped orbit-trap texture
  float tr = sqrt(trap);
  float g = clamp(exp(-tr * 4.0), 0.0, 1.0);
  return mix(u_bg, ramp(0.3 + 0.35 * pp(u_hue + tr * 0.6)), 0.06 + 0.12 * g);
}
// sample offsets (px): 1 tap = centre; 2 taps = a diagonal pair; 4 taps = a rotated 2×2 grid
vec2 tapOffset(int i, int n) {
  if (n == 1) return vec2(0.0);
  if (n == 2) return i == 0 ? vec2(-0.25, 0.25) : vec2(0.25, -0.25);
  if (i == 0) return vec2(-0.125, -0.375);
  if (i == 1) return vec2(0.375, -0.125);
  if (i == 2) return vec2(0.125, 0.375);
  return vec2(-0.375, 0.125);
}
void main() {
  vec2 frag = gl_FragCoord.xy;
  vec3 acc = vec3(0.0);
  for (int i = 0; i < 4; i++) {
    if (i >= u_taps) break;
    vec2 p = (frag + tapOffset(i, u_taps) - u_origin) * u_px;
    // GL y (and so p.y) points up, like the imaginary axis: the image is in math orientation.
    // A clockwise turn of the drawing on screen = a counter-clockwise turn of the sample offset.
    p = vec2(u_rot.x * p.x - u_rot.y * p.y, u_rot.y * p.x + u_rot.x * p.y);
    vec2 z = u_center + p;
    acc += shade(z);
  }
  o = vec4(acc / float(u_taps), 1.0);
}

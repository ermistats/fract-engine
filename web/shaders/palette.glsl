// The four stops of a palette: the same ramp as Palette.rgb in palettes.ts and ramp in raster.rs.
uniform vec3 u_s0, u_s1, u_s2, u_s3;
uniform vec3 u_bg;
float pp(float t) { float u = mod(t, 2.0); return u > 1.0 ? 2.0 - u : u; }
vec3 ramp(float t) {
  float u = clamp(t, 0.0, 1.0) * 3.0;
  float i = min(2.0, floor(u));
  float k = u - i;
  k = k * k * (3.0 - 2.0 * k);
  vec3 a = i < 0.5 ? u_s0 : (i < 1.5 ? u_s1 : u_s2);
  vec3 b = i < 0.5 ? u_s1 : (i < 1.5 ? u_s2 : u_s3);
  return mix(a, b, k);
}

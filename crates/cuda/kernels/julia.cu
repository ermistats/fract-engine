// Julia sets at any depth: one thread follows a pixel's samples through the reference orbit and colours
// them. The arithmetic is that of perturb.rs and raster.rs in fract-core.
//
//   nvcc -ptx -O3 -arch=sm_60 -o julia.ptx julia.cu        for the GPU
//   c++ -x c++ julia.cu                                    for the CPU, to test the same source there

#ifdef __CUDACC__
#define FN static __device__ __forceinline__
#else
#include <math.h>
#include <stddef.h>
#define FN static inline
struct double2 { double x, y; };
struct double3 { double x, y, z; };
struct float3 { float x, y, z; };
#endif

// Mirrored by Params in lib.rs.
struct Params {
    double px;              // complex units per pixel
    double cos_turn, sin_turn;
    int width, height, taps, max_iter;
    int main_steps, main_levels;
    int crit_steps, crit_levels;
    int accelerate, periodic, plain, reserved;
    float hue, pulse, glow, detail;
    float bg[3];
    float stops[12];
};

// A reference orbit z[0 … steps]. Blocks of 2^j linear steps are (a, r): d <- a d while |d| < r. Those of
// level j start at first[j].
struct Orbit {
    const double2 *z;
    const double3 *blocks;
    const int *first;
    int steps, levels;
};

FN float unit(float v) { return v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v; }
FN float ease(float t) { t = unit(t); return t * t * (3.0f - 2.0f * t); }
FN float fold(float t) { float u = t - 2.0f * floorf(t * 0.5f); return u > 1.0f ? 2.0f - u : u; }
FN float3 mix(float3 a, float3 b, float k) {
    float3 o;
    o.x = a.x + (b.x - a.x) * k;
    o.y = a.y + (b.y - a.y) * k;
    o.z = a.z + (b.z - a.z) * k;
    return o;
}
FN float3 rgb(const float *v) { float3 o; o.x = v[0]; o.y = v[1]; o.z = v[2]; return o; }
FN float3 ramp(const Params *p, float t) {
    float u = unit(t) * 3.0f;
    int i = (int)u;
    if (i > 2) i = 2;
    return mix(rgb(p->stops + 3 * i), rgb(p->stops + 3 * i + 3), ease(u - (float)i));
}
FN float3 ink(const Params *p) { return mix(ramp(p, 0.8f), rgb(p->stops + 9), 0.25f + 0.35f * p->pulse); }

// The orbit of centre + (dx, dy), and its colour.
FN float3 sample(const Params *p, Orbit on, const Orbit crit, double dx, double dy) {
    const double BAILOUT = 65536.0;
    int m = 0, n = 0;
    double ddr = 1.0, ddi = 0.0;
    double zr = on.z[0].x + dx, zi = on.z[0].y + dy;
    double m2 = zr * zr + zi * zi, trap = m2;
    bool escaped = false, interior = false;
    while (n < p->max_iter) {
        int skip = -1;
        if (p->accelerate && m < on.steps) {
            // the longest block that starts here and still covers this offset; |dx| + |dy| bounds its
            // length without the underflow of a square
            const double ad = fabs(dx) + fabs(dy);
            int j = 0;
            if (m == 0) j = on.levels - 1;
            else while (j + 1 < on.levels && !((m >> j) & 1)) j++;
            for (; j >= 0; j--) {
                const int k = m >> j;
                if (k < on.first[j + 1] - on.first[j] && ad < on.blocks[on.first[j] + k].z && n + (1 << j) <= p->max_iter) { skip = j; break; }
            }
        }
        if (skip >= 0) {
            const double3 a = on.blocks[on.first[skip] + (m >> skip)];
            double t = a.x * dx - a.y * dy;
            dy = a.x * dy + a.y * dx;
            dx = t;
            t = a.x * ddr - a.y * ddi;
            ddi = a.x * ddi + a.y * ddr;
            ddr = t;
            m += 1 << skip;
            n += 1 << skip;
        } else {
            const double tr = 2.0 * on.z[m].x + dx, ti = 2.0 * on.z[m].y + dy;
            double t = tr * dx - ti * dy;
            dy = tr * dy + ti * dx;
            dx = t;
            t = 2.0 * (zr * ddr - zi * ddi);
            ddi = 2.0 * (zr * ddi + zi * ddr);
            ddr = t;
            m++;
            n++;
        }
        zr = on.z[m].x + dx;
        zi = on.z[m].y + dy;
        m2 = zr * zr + zi * zi;
        if (m2 < trap) trap = m2;
        if (m2 > BAILOUT) { escaped = true; break; }
        if (skip >= 0) continue;
        if (ddr * ddr + ddi * ddi < 1e-60) { interior = true; break; }
        // closer to 0 than its own offset, or at the end: go on along the critical orbit
        if (m2 < dx * dx + dy * dy || m == on.steps) { dx = zr; dy = zi; on = crit; m = 0; }
    }

    const float3 bg = rgb(p->bg);
    const double ad = hypot(ddr, ddi);
    if (escaped) {
        const float res = (float)(p->width < p->height ? p->width : p->height);
        const float dpx = (float)(0.5 * sqrt(m2) * log(m2) / ad / p->px), dv = dpx / res;
        const float tone = expf(-dv * (150.0f - 65.0f * p->glow) * (1.0f - 0.25f * p->pulse)), wash = expf(-dv * 7.0f);
        float turn = (float)n - log2f(log2f((float)m2)) + 4.0f;
        if (turn < 1.0f) turn = 1.0f;
        const float field = p->periodic ? 0.5f : fold(p->hue + 0.14f * log2f(turn));
        float3 col = mix(bg, ramp(p, 0.36f + 0.5f * field), unit(0.035f * wash + 0.4f * tone * tone));
        if (!p->plain) {
            const float x = log2f(dv > 1e-9f ? dv : 1e-9f) * 1.25f + 0.6f * p->pulse + 0.5f;
            const float w = dpx * 0.6931472f;
            const float line = 1.0f - ease(fabsf(x - floorf(x) - 0.5f) / (1.25f / (w > 1e-3f ? w : 1e-3f)));
            col = mix(col, ramp(p, 0.78f), line * ease((dpx - 3.0f) / 11.0f) * (0.22f + 0.38f * p->detail) * (0.35f + 0.65f * wash));
        }
        return mix(col, ink(p), unit(expf(-dpx * 0.8f)));
    }
    // not escaped: on the set when the derivative says chaotic, else interior
    if (!interior && ad >= 1.0 && log(ad) > -2.0 * log(p->px)) return ink(p);
    const float t = (float)sqrt(trap);
    return mix(bg, ramp(p, 0.3f + 0.35f * fold(p->hue + t * 0.6f)), 0.06f + 0.12f * expf(-t * 4.0f));
}

FN unsigned char byte(float v) { return (unsigned char)(unit(v) * 255.0f + 0.5f); }

FN void pixel(const Params *p, const Orbit on, const Orbit crit, int x, int y, unsigned char *out) {
    // a rotated grid: 1, 2 or 4 samples as on the CPU, n × n beyond
    const int side = p->taps > 4 ? (int)(sqrtf((float)p->taps) + 0.5f) : 0;
    const int count = side ? side * side : p->taps;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int k = 0; k < count; k++) {
        double tx = 0.0, ty = 0.0;
        if (side) {
            tx = (k % side + 0.5) / side - 0.5;
            ty = (k / side + 0.5) / side - 0.5;
        } else if (count == 2) {
            tx = ty = k ? 0.25 : -0.25;
        } else if (count == 4) {
            tx = k == 0 ? -0.125 : k == 1 ? 0.375 : k == 2 ? 0.125 : -0.375;
            ty = k == 0 ? 0.375 : k == 1 ? 0.125 : k == 2 ? -0.375 : -0.125;
        }
        const double a = (x + 0.5 + tx - 0.5 * p->width) * p->px, e = (0.5 * p->height - (y + 0.5 + ty)) * p->px;
        const float3 c = sample(p, on, crit, p->cos_turn * a - p->sin_turn * e, p->sin_turn * a + p->cos_turn * e);
        r += c.x;
        g += c.y;
        b += c.z;
    }
    out[0] = byte(r / count);
    out[1] = byte(g / count);
    out[2] = byte(b / count);
}

FN Orbit orbit(const double2 *z, const double3 *blocks, const int *first, int steps, int levels) {
    Orbit o;
    o.z = z;
    o.blocks = blocks;
    o.first = first;
    o.steps = steps;
    o.levels = levels;
    return o;
}

#define ARGUMENTS                                                                                                       \
    const Params p, int row, int count, const double2 *main_z, const double3 *main_blocks, const int *main_first,       \
        const double2 *crit_z, const double3 *crit_blocks, const int *crit_first, unsigned char *out

// `count` pixels from the start of a row, three bytes each.
#ifdef __CUDACC__
extern "C" __global__ void julia(ARGUMENTS) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    pixel(&p, orbit(main_z, main_blocks, main_first, p.main_steps, p.main_levels), orbit(crit_z, crit_blocks, crit_first, p.crit_steps, p.crit_levels),
          i % p.width, row + i / p.width, out + 3 * (size_t)i);
}
#else
extern "C" void julia_on_cpu(ARGUMENTS) {
    for (int i = 0; i < count; i++) {
        pixel(&p, orbit(main_z, main_blocks, main_first, p.main_steps, p.main_levels), orbit(crit_z, crit_blocks, crit_first, p.crit_steps, p.crit_levels),
              i % p.width, row + i / p.width, out + 3 * (size_t)i);
    }
}
#endif

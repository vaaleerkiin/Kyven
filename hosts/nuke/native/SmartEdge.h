// CPU implementation of kyven.refine.temporal_edge in Nuke pixel coordinates.
// All buffers belong to one render. No global mutable state or external runtime.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace kyven_edge {
using std::max;
using std::min;
inline float unit(float x) {
    return std::clamp(x, 0.f, 1.f);
}
inline float sq(float x) {
    return x * x;
}
inline float fourth(float x) {
    return sq(sq(x));
}
inline float sixth(float x) {
    return sq(x) * fourth(x);
}

// The fourth lane can carry a weight through the separable Gaussian passes.
struct alignas(16) V {
    float x = 0, y = 0, z = 0, w = 0;
    V operator+(V b) const { return {x + b.x, y + b.y, z + b.z, w + b.w}; }
    V operator-(V b) const { return {x - b.x, y - b.y, z - b.z, w - b.w}; }
    V operator*(float t) const { return {x * t, y * t, z * t, w * t}; }
    V rgb() const { return {x, y, z, 0}; }
    float dot(V b) const { return x * b.x + y * b.y + z * b.z; }
    float norm2() const { return dot(*this); }
    float mean() const { return (x + y + z) / 3.f; }
    V positive() const { return {max(0.f, x), max(0.f, y), max(0.f, z)}; }
};
inline V mix(V a, V b, float t) {
    return a + (b - a) * t;
}
inline V chroma(V v) {
    V positive = v.positive();
    return positive * (1.f / (.004f + positive.x + positive.y + positive.z));
}

template <class T> struct Image {
    int w = 0, h = 0;
    std::vector<T> data;
    Image() = default;
    Image(int width, int height, T init = {}) : w(width), h(height) {
        if (w <= 0 || h <= 0 || size_t(w) * h > size_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("Invalid image bounds");
        data.assign(size_t(w) * h, init);
    }
    int size() const { return int(data.size()); }
    T &operator[](int i) { return data[i]; }
    const T &operator[](int i) const { return data[i]; }
    V point(int i) const { return {float(i % w), float(i / w)}; }
    T safe(int x, int y) const { return x < 0 || y < 0 || x >= w || y >= h ? T{} : data[y * w + x]; }
    T sample(V p) const {
        if (!(p.x > -1 && p.y > -1 && p.x < w && p.y < h))
            return {};
        int x = int(std::floor(p.x)), y = int(std::floor(p.y));
        // Match OpenCV remap's fractional coordinates.
        float a = std::nearbyint((p.x - x) * 32) / 32, b = std::nearbyint((p.y - y) * 32) / 32;
        return (safe(x, y) * (1 - a) + safe(x + 1, y) * a) * (1 - b) +
               (safe(x, y + 1) * (1 - a) + safe(x + 1, y + 1) * a) * b;
    }
};
using Pixels = Image<V>;
using Scalars = Image<float>;
using Index = Image<int>;
struct Settings {
    int extend, band;
    float threshold, strength, protect, guidance, refine, lock;
};
struct Cancelled {};
struct Stop {
    std::function<bool()> requested;
    void check() const {
        if (requested())
            throw Cancelled{};
    }
};

inline int reflect(int x, int n) {
    if (n == 1)
        return 0;
    while (x < 0 || x >= n)
        x = x < 0 ? -x : 2 * n - 2 - x;
    return x;
}

// Accumulate rows rather than columns to keep each tap a contiguous SIMD loop.
template <class T> Image<T> blur(const Image<T> &src, float sigma, const Stop &stop) {
    const int w = src.w, h = src.h, r = int(std::nearbyint(8 * sigma + 1)) / 2;
    std::vector<float> kernel(r + 1);
    float sum = 0;
    for (int k = 0; k <= r; ++k) {
        kernel[k] = std::exp(-.5f * sq(k / sigma));
        sum += kernel[k] * (k ? 2 : 1);
    }
    for (float &v : kernel)
        v /= sum;
    Image<T> tmp(w, h), dst(w, h);
    std::vector<T> row(w + 2 * r);
    for (int y = 0; y < h; ++y) {
        if (!(y % 64))
            stop.check();
        const T *in = &src[y * w];
        std::copy_n(in, w, row.data() + r);
        for (int k = 1; k <= r; ++k) {
            row[r - k] = in[reflect(-k, w)];
            row[r + w - 1 + k] = in[reflect(w - 1 + k, w)];
        }
        T *to = &tmp[y * w];
        const T *center = row.data() + r;
        for (int x = 0; x < w; ++x)
            to[x] = center[x] * kernel[0];
        for (int k = 1; k <= r; ++k)
            for (int x = 0; x < w; ++x)
                to[x] = to[x] + (center[x + k] + center[x - k]) * kernel[k];
    }
    for (int y = 0; y < h; ++y) {
        if (!(y % 64))
            stop.check();
        T *to = &dst[y * w];
        for (int x = 0; x < w; ++x)
            to[x] = tmp[y * w + x] * kernel[0];
        for (int k = 1; k <= r; ++k) {
            const T *a = &tmp[reflect(y - k, h) * w], *b = &tmp[reflect(y + k, h) * w];
            for (int x = 0; x < w; ++x)
                to[x] = to[x] + (a[x] + b[x]) * kernel[k];
        }
    }
    return dst;
}

// Exact nearest support, including its coordinates. Find nearest y per column,
// then the lower envelope of squared-distance parabolas along each row.
template <class Seed> Index nearest(int w, int h, Seed seed, const Stop &stop) {
    Index out(w, h, -1);
    for (int y = 0; y < h; ++y) {
        if (!(y % 32))
            stop.check();
        for (int i = y * w; i < (y + 1) * w; ++i)
            out[i] = seed(i) ? i : (y ? out[i - w] : -1);
    }
    for (int y = h - 2; y >= 0; --y) {
        if (!(y % 32))
            stop.check();
        for (int i = y * w; i < (y + 1) * w; ++i)
            if (out[i + w] >= 0 && (out[i] < 0 || out[i + w] - i <= i - out[i]))
                out[i] = out[i + w];
    }
    std::vector<int> col(w), idx(w);
    std::vector<double> cut(w), base(w);
    for (int y = 0; y < h; ++y) {
        if (!(y % 128))
            stop.check();
        int n = 0;
        for (int x = 0; x < w; ++x) {
            int p = out[y * w + x];
            if (p < 0)
                continue;
            const double dy = double(p / w - y), value = dy * dy + double(x) * x;
            double begin = 0;
            while (n) {
                begin = (value - base[n - 1]) / (2 * (x - col[n - 1]));
                if (begin > cut[n - 1])
                    break;
                --n;
            }
            cut[n] = n ? begin : -1e30;
            base[n] = value;
            col[n] = x;
            idx[n] = p;
            ++n;
        }
        if (!n)
            continue;
        int j = 0;
        for (int x = 0; x < w; ++x) {
            while (j + 1 < n && cut[j + 1] < x)
                ++j;
            out[y * w + x] = idx[j];
        }
    }
    return out;
}

inline Scalars depthMap(const Scalars &alpha, float threshold, const Stop &stop) {
    const int w = alpha.w, h = alpha.h;
    Scalars d(w, h);
    for (int i = 0; i < d.size(); ++i)
        d[i] = alpha[i] >= threshold ? 1e6f : 0;
    // 5x5 Euclidean chamfer, with the same axial, diagonal and knight costs
    // as the reference solver.
    for (int s : {1, -1}) {
        for (int y = s == 1 ? 0 : h - 1; y >= 0 && y < h; y += s) {
            if (!(y % 32))
                stop.check();
            for (int x = s == 1 ? 0 : w - 1; x >= 0 && x < w; x += s) {
                int i = y * w + x;
                if (!d[i])
                    continue;
                auto test = [&](int dx, int dy, float cost) {
                    int u = x - s * dx, v = y - s * dy;
                    if (u >= 0 && u < w && v >= 0 && v < h)
                        d[i] = min(d[i], d[v * w + u] + cost);
                };
                test(1, 0, 1);
                test(0, 1, 1);
                for (int sign : {-1, 1}) {
                    test(sign, 1, 1.4f);
                    test(2 * sign, 1, 2.1969f);
                    test(sign, 2, 2.1969f);
                }
            }
        }
    }
    return d;
}

inline float covered(const Scalars &a, int i, int radius) {
    float m = 1;
    const int x = i % a.w, y = i / a.w;
    for (int v = max(0, y - radius); v <= min(a.h - 1, y + radius); ++v)
        for (int u = max(0, x - radius); u <= min(a.w - 1, x + radius); ++u)
            m = min(m, a[v * a.w + u]);
    return m;
}

struct Frame {
    Pixels rgb, vectors; // forward xy, backward zw. Bottom-left origin.
    Scalars alpha, depth;
    Index anchor;
    V displacement(int i, int direction) const {
        V v = vectors[i];
        return direction > 0 ? V{v.x, v.y} : V{v.z, v.w};
    }
    bool valid(int i) const {
        V v = vectors[i];
        return v.x != 0 || v.y != 0 || v.z != 0 || v.w != 0;
    }
    float validity(V p) const { return valid(int(p.y) * alpha.w + int(p.x)) ? 1.f : 0.f; }
    float distance2(int i) const {
        return anchor[i] < 0 ? 1e20f : (alpha.point(i) - alpha.point(anchor[i])).norm2();
    }
};

// A guide pixel is protected if its colour and its local movement are
// consistent with the foreground. An unreliable guide falls back to alpha.
struct Edge {
    int i;
    V sum{};
    float weight = 0, support = 0, detail = 0, repair = 1, protectedLine = 0, recovered = 0;
};
struct Result {
    Pixels color;
    Scalars matte, repair, motion;
    std::vector<Edge> edges;
    Result(int w, int h) : color(w, h), matte(w, h), repair(w, h), motion(w, h) {}
};

inline void geometry(Frame &f, const Settings &cfg, const Stop &stop) {
    auto &a = f.alpha;
    f.depth = depthMap(a, cfg.threshold, stop);
    const bool deep = cfg.band && *std::max_element(f.depth.data.begin(), f.depth.data.end()) >= 5;
    f.anchor = nearest(
        a.w, a.h,
        [&](int i) { return a[i] >= .98f && (deep ? f.depth[i] >= 5 : covered(a, i, 1) >= .98f); },
        stop);
    if (f.anchor[0] < 0)
        f.anchor = nearest(a.w, a.h, [&](int i) { return a[i] >= .98f; }, stop);
}

inline V gradient(const Scalars &field, int i) {
    int x = i % field.w, y = i / field.w;
    auto p = [&](int dx, int dy) {
        return field[reflect(y + dy, field.h) * field.w + reflect(x + dx, field.w)];
    };
    V n = {p(1, -1) + 2 * p(1, 0) + p(1, 1) - p(-1, -1) - 2 * p(-1, 0) - p(-1, 1),
           p(-1, 1) + 2 * p(0, 1) + p(1, 1) - p(-1, -1) - 2 * p(0, -1) - p(1, -1)};
    return n * (1 / max(1e-5f, std::sqrt(n.norm2())));
}

// Compare *raw* motion to both sides of the boundary, before repairing the
// vectors. A uniform pan or a missing direction is not segmentation evidence.
inline float membership(const Frame &f, int i, int inside, int outside) {
    if (f.vectors.size() == 0 || !f.valid(i) || !f.valid(inside) || !f.valid(outside))
        return 0;
    float sum = 0, scale = 0;
    for (int dir : {-1, 1}) {
        V fg = f.displacement(inside, dir), bg = f.displacement(outside, dir);
        V v = f.displacement(i, dir), delta = fg - bg;
        float magnitude = delta.norm2();
        float w = magnitude / (magnitude + 4);
        float fraction = unit((v - bg).dot(delta) / max(1e-6f, magnitude));
        float off = (v - mix(bg, fg, fraction)).norm2();
        w /= 1 + off / (1 + .08f * magnitude);
        sum += w * (2 * fraction - 1);
        scale += w;
    }
    return sum / max(1.f, scale);
}

// A narrow stripe crossing the silhouette (a collar, seam or highlight)
// disappears in an isotropic average. Follow short profiles into the
// interior and require connected colour support, not just one matching pixel.
inline float continuation(const Frame &f, int i, float texture) {
    float a = f.alpha[i];
    if (a < .55f)
        return 0;
    V p = f.alpha.point(i), raw = f.rgb[i];
    if (raw.mean() < .045f)
        return 0;
    float scale = .0001f + .06f * raw.norm2();
    float best = 0;
    float span = std::clamp(13.f - f.depth[i] * .72f, 6.f, 13.f);
    static constexpr V directions[] = {{1, 0},        {.966f, .259f},  {.866f, .5f},  {.707f, .707f},
                                       {.5f, .866f},  {.259f, .966f},  {0, 1},        {-.259f, .966f},
                                       {-.5f, .866f}, {-.707f, .707f}, {-.866f, .5f}, {-.966f, .259f}};
    for (V base : directions) {
        for (float dy : {0.f, .13f}) {
            V axis = base + V{-base.y, base.x} * dy;
            for (float sign : {-1.f, 1.f}) {
                V step = axis * sign;
                V end = p + step * span;
                float support = unit((f.depth.sample(end) - 7) * .5f);
                if (support <= 0)
                    continue;
                float cost = 0;
                for (float t : {.25f, .5f, .75f, 1.f}) {
                    V q = p + step * (t * span);
                    if (f.alpha.sample(q) < .96f) {
                        cost = 100;
                        break;
                    }
                    V d = f.rgb.sample(q) - raw;
                    cost += d.norm2() / scale;
                }
                if (cost > 24)
                    continue;
                V cross = V{-step.y, step.x} * 5;
                float sides = max(f.rgb.sample(end + cross).mean(), f.rgb.sample(end - cross).mean());
                float stripe = unit((f.rgb.sample(end).mean() - 1.4f * sides - .025f) / .08f);
                float confidence = max(texture, stripe);
                best = max(best, support * confidence / (1 + sq(cost * .22f)));
                if (best >= .83f)
                    return unit((a - .55f) / .4f);
            }
        }
    }
    return unit((best - .08f) * 1.35f) * unit((a - .55f) / .4f);
}

// Fit C = k * F + b * B in linear light. Solving in the plane
// perpendicular to F lets lighting vary independently of the mix.
// Regularize the inverse near zero coverage and similar chromaticities.
inline float recover(V raw, V seed, V bg, float a, float stable, V &colour) {
    float f2 = seed.norm2(), b2 = bg.norm2();
    if (a < .12f || f2 < .002f || b2 < .008f)
        return 0;
    V axis = bg - seed * (bg.dot(seed) / f2);
    float separation = axis.norm2();
    float chromatic = unit((separation / b2 - .012f) / .05f);
    float weight = stable * chromatic * unit((a - .12f) / .46f) * unit((seed.mean() - .035f) / .08f);
    if (weight <= 0)
        return 0;
    // On a smooth, measured backing retain specular highlights and
    // shadows from the current frame. The colour-line fit alone would
    // flatten both to the same diffuse foreground colour.
    V direct = (raw - bg * (1 - a)) * (1 / max(.2f, a));
    V shine = raw - bg;
    float hi = unit(max({shine.x, shine.y, shine.z}) / .07f) * unit((raw.mean() - seed.mean()) / .12f);
    float contrast = unit((seed.mean() - .07f) / .10f);
    float directWeight = stable * chromatic * contrast * unit((a - .16f) / .4f);
    float diff = (direct - seed).norm2() / (.01f + f2);
    float agreement = (chroma(direct) - chroma(seed)).norm2();
    float dark = unit((seed.mean() - direct.mean()) / (.01f + seed.mean()));
    float reliable = max(hi, max(.9f * dark, 1 / (1 + sq(diff) + agreement * 18)));
    directWeight *= reliable;
    float b = unit((raw.dot(axis) + .002f * (1 - a)) / (separation + .002f));
    b = min(b, 1.f - .72f * a);
    float coverage = 1 - b;
    V unmix = (raw - bg * b) * (1 / max(.2f, coverage));
    float noise = (unmix.positive() - unmix).norm2();
    float dx = (unmix - seed).norm2() / (.002f + f2);
    float chromaError = (chroma(unmix) - chroma(seed)).norm2();
    weight *= unit((coverage - .12f) / .38f) / (1 + noise * 1000 + sq(dx) + chromaError * 30);
    colour = mix(colour, unmix, weight);
    V clamped = mix(seed * .24f, direct, unit(direct.mean() / (.008f + seed.mean() * .30f)));
    colour = mix(colour, clamped.positive(), directWeight);
    return max(weight, directWeight);
}

inline void spatial(Frame &f, Result &dst, const Settings &cfg, const Stop &stop) {
    const auto &a = f.alpha;
    int w = a.w, h = a.h;
    const auto &rgb = f.rgb;
    dst.matte = a;
    for (int i = 0; i < a.size(); ++i) {
        if (!(i % 32768))
            stop.check();
        dst.color[i] = a[i] > 0 ? rgb[i] : V{};
        if (a[i] > 0 && f.depth[i] <= cfg.band)
            dst.edges.push_back(Edge{i});
    }
    if (dst.edges.empty() || f.anchor[0] < 0)
        return;
    Pixels spread(w, h);
    for (int i = 0; i < a.size(); ++i)
        spread[i] = rgb[f.anchor[i]];
    auto estimate = blur(spread, 1.65f, stop);
    spread = Pixels{};
    Pixels outer, background;
    Scalars slope;
    Index exterior;
    if (cfg.band || cfg.refine > 0 || cfg.protect > 0 || (cfg.guidance > 0 && f.vectors.size())) {
        Pixels weighted(w, h), outside(w, h);
        for (int i = 0; i < a.size(); ++i) {
            if (!(i % 32768))
                stop.check();
            float weight = sixth(min(f.depth[i] / 9, 1.f));
            float bias = .12f / (.035f + max(0.f, rgb[i].mean()));
            weight *= bias * std::sqrt(bias);
            weighted[i] = rgb[i] * weight;
            weighted[i].w = weight;
            if (a[i] < .015f) {
                outside[i] = rgb[i];
                outside[i].w = 1;
            }
        }
        if (cfg.band)
            for (float sigma : {8.f, 4.f}) {
                Pixels avg = blur(weighted, sigma, stop);
                for (auto &e : dst.edges) {
                    int i = e.i;
                    V q = avg[i];
                    estimate[i] = mix(estimate[i], q.rgb() * (1 / max(1e-8f, q.w)), unit(q.w / .0003f));
                }
            }
        weighted = Pixels{};
        background = blur(outside, 8.f, stop);
        outside = Pixels{};
        outer = blur(rgb, .8f, stop);
        slope = blur(f.depth, 1.5f, stop);
        exterior = nearest(w, h, [&](int i) { return a[i] < .05f; }, stop);
    }
    // Lighting recovery and alpha refinement may visit many samples per
    // pixel. Poll by work done, even for sparse or fragmented mattes.
    size_t processed = 0;
    for (auto &e : dst.edges) {
        if (!(processed++ % 256))
            stop.check();
        int i = e.i;
        V raw = rgb[i], seed = estimate[i], variation = raw - seed;
        float v = a[i], depth = f.depth[i];
        if (f.distance2(i) > 36 * 36) {
            dst.color[i] = f.distance2(i) <= 64 * 64 ? mix(rgb[f.anchor[i]], raw, fourth(v)) : raw;
            continue;
        }
        float keep = sixth(v) * (.35f + .65f * unit((v - .83f) / .15f));
        V p = a.point(i);
        V normal = slope.size() ? gradient(slope, i) : V{};
        float trust = 1;
        V rise{};
        if (cfg.band) {
            float t = unit((depth - 1) / 4), d = max(0.f, depth - 1) / max(1, cfg.band - 1);
            float scale = (.001f + .095f * seed.norm2()) * (variation.mean() < 0 ? 5 : 1);
            float diff = variation.norm2() / scale;
            float solid = unit((covered(a, i, 3) - .55f) / .3f);
            float dark = -variation.mean() /
                         (.01f + (std::abs(seed.x) + std::abs(seed.y) + std::abs(seed.z)) / 3);
            float safe = max(t * t * (3 - 2 * t), unit(dark * 4) * solid);
            V q = outer.sample(p - normal * float(min(4, cfg.band)));
            rise = (q - seed - variation.positive()).positive();
            float risk = rise.norm2() / (.00065f + .06f * seed.norm2());
            V above = variation.positive();
            float match = above.dot(rise) / std::sqrt(above.norm2() * rise.norm2() + 1e-13f);
            trust = 1 - unit(1.5f * match) * risk / (1 + risk);
            keep = max(sq(fourth(d)), safe * fourth(v) * trust / (1 + diff * diff));
            V bg = background[i];
            float backing = bg.mean() / max(1e-6f, bg.w);
            e.detail = unit((raw.mean() - 1.5f * backing - .035f) / .15f) * unit(bg.w / .02f) * solid *
                       fourth(v);
        }
        dst.color[i] = mix(seed, raw, keep);
        if (exterior.size() && exterior[i] >= 0) {
            const int j = exterior[i];
            V dir = p - a.point(j);
            dir = dir * (1 / max(1.f, std::sqrt(dir.norm2())));
            if (normal.norm2() < .5f)
                normal = dir;
            auto at = [&](V u) {
                return std::clamp(int(u.y + .5f), 0, h - 1) * w + std::clamp(int(u.x + .5f), 0, w - 1);
            };
            int inner = at(a.point(f.anchor[i]) + normal * 4.f);
            if (a[inner] < .98f)
                inner = f.anchor[i];
            int outerPixel = at(a.point(j) - dir * 3.f);
            float flow = membership(f, i, inner, outerPixel) * cfg.guidance;
            // Fit a foreground/background line locally. Only use the estimate
            // when the colours separate and the sample is close to that line.
            V bg = background[i];
            V backing = bg.w > .005f ? bg.rgb() * (1 / bg.w) : outer[outerPixel];
            V line = backing - seed;
            float len = line.norm2();
            float fraction = unit(variation.dot(line) / max(len, 1e-7f));
            float error = (raw - mix(seed, backing, fraction)).norm2();
            float fit = len / (len + .001f) / (1 + error / (.00045f + .05f * len));
            float spill = unit(fraction * fit * 4);
            // Reject bright ramps even where the exterior contains two materials.
            float rim = unit((1 - trust) *
                             unit(variation.positive().mean() / (.001f + .08f * std::abs(seed.mean()))));
            float contamination = max(spill, rim);
            // Illumination changes within the object. Preserve local contrast
            // when chromaticity agrees with the subject and rejects the backing.
            V color = chroma(raw), fg = chroma(seed), outsideColor = chroma(backing);
            float dc = (color - fg).norm2(), db = (color - outsideColor).norm2();
            float separation = (fg - outsideColor).norm2();
            float distinct = unit((separation - .006f) / .019f);
            float sameColor = unit((.32f - dc / (db + .0001f)) / .25f) * distinct;
            float light = unit((seed.mean() - .045f) / .05f);
            float belongs = sameColor * light;
            // On textured or very bright backings a single matching pixel is
            // not enough. Keep the opaque-side test local to avoid dots.
            float solid = unit((covered(a, i, 2) - .35f) / .55f);
            float excess = variation.positive().norm2() / (.001f + .42f * seed.norm2());
            float confidence = unit((v - .60f) / .36f + .13f * flow);
            float clean = confidence * max((1 - contamination) * solid / (1 + sq(excess)), belongs);
            clean *= max(light, unit((depth - 1) / 3));
            // A moving fold or strand can be darker than the local estimate.
            // Protect it on the subject side, but never lock a bright rim to
            // the subject merely because its vector followed the subject.
            float subject = unit((flow - .12f) / .55f) * unit((v - .58f) / .36f);
            float texture = (1 - contamination) / (1 + sq(excess));
            clean = max(clean, subject * max(texture, belongs));
            // A foreground vector can spill into the backing. Suppress the
            // green lock signal on colour outliers before displaying it.
            float reliable = max(belongs, unit((texture - .18f) / .62f));
            dst.motion[i] = flow > 0 ? flow * reliable : flow;
            e.repair = 1 - cfg.protect * clean;
            if (cfg.protect > 0 && cfg.band > 0) {
                // A single exterior sample may accidentally agree with the
                // average on a striped or textured backing. Check the spread
                // of several exterior samples before trusting that estimate.
                float variance = 0, count = 0;
                for (int dy : {-6, -3, 0, 3, 6})
                    for (int dx : {-6, -3, 0, 3, 6}) {
                        int k = at(a.point(outerPixel) + V{float(dx), float(dy)});
                        if (a[k] > .015f)
                            continue;
                        variance += (outer[k] - backing).norm2();
                        count += 1;
                    }
                float contrast = variance / (max(1.f, count) * (.00025f + .005f * backing.norm2()));
                float stability = unit(count / 6) * unit(1.5f / (1 + sq(contrast)));
                if (stability > .001f) {
                    e.protectedLine =
                        continuation(f, i, max(belongs, texture)) * cfg.protect * stability;
                    e.recovered = recover(raw, seed, backing, v,
                                          stability * unit(bg.w * 30) * cfg.protect, dst.color[i]);
                }
            }
            if (cfg.refine > 0 && v < .999f) {
                float target = 1 - fraction;
                float agree = unit(.5f + flow * (target - .5f));
                float amount = fit * agree * unit(std::abs(flow) * 2);
                // A dip in alpha can split a thin moving feature. Require a
                // nearby opaque sample of the same colour, plus moving support.
                float match = 0;
                // A narrow hole surrounded by the subject is different from a
                // silhouette. Its nearest low-alpha pixel can still be foreground.
                float enclosed = 0;
                if (f.vectors.size() && f.valid(i)) {
                    for (V axis : {V{1, 0}, V{0, 1}, V{.707f, .707f}, V{.707f, -.707f}}) {
                        float a0 = 0, a1 = 0;
                        for (int r = 2; r <= 10; r += 2) {
                            a0 = max(a0, a[at(p + axis * float(r))]);
                            a1 = max(a1, a[at(p - axis * float(r))]);
                        }
                        enclosed = max(enclosed, unit((min(a0, a1) - max(.80f, v + .15f)) * 5));
                    }
                    for (int dy = -8; dy <= 8; dy += 2)
                        for (int dx = -8; dx <= 8; dx += 2) {
                            int k = at(p + V{float(dx), float(dy)});
                            if (f.depth[k] < 3 || !f.valid(k))
                                continue;
                            float similarity = (chroma(rgb[k]) - color).norm2();
                            float dist = (rgb[k] - raw).norm2() / (.001f + raw.norm2());
                            float moving = 0;
                            for (int sign : {-1, 1}) {
                                V innerMotion = f.displacement(k, sign);
                                float diff = (innerMotion - f.displacement(i, sign)).norm2();
                                float contrast =
                                    (innerMotion - f.displacement(outerPixel, sign)).norm2();
                                float signal =
                                    max(unit(contrast / 9), enclosed * unit(innerMotion.norm2() / 16));
                                moving = max(moving, signal / (1 + diff / 5));
                            }
                            match =
                                max(match, max(moving, unit(flow)) / (1 + similarity * 210 + dist * 3));
                        }
                }
                // A bright backing wedged between two dark foreground surfaces
                // must not be mistaken for a gap in a moving highlight.
                float consistent =
                    unit((seed.mean() - .16f * raw.mean()) / (.01f + .24f * std::abs(raw.mean())));
                float fill = unit(match * 2.35f) * enclosed * unit((raw.mean() - .065f) * 10) *
                             unit((v - .015f) / .055f) * cfg.guidance * consistent;
                float delta = (1 - v) * fill + (target - v) * amount * (1 - fill);
                dst.matte[i] = unit(v + cfg.refine * delta);
                e.repair *= 1 - cfg.protect * fill * cfg.refine * unit((.65f - v) * 3) *
                                    unit((1 - fraction) * 4);
            }
        }
    }
    // Soften the decision, not the plate. The original, fully protected
    // interior never enters the replaceable set.
    for (auto &e : dst.edges)
        dst.repair[e.i] = e.repair;
    auto smooth = blur(dst.repair, .7f, stop);
    // Feather the confidence of a stripe across adjacent scanlines so that
    // a small change of angle cannot toggle a whole row of the feature.
    Scalars lines;
    if (cfg.protect > 0 && cfg.band > 0) {
        Scalars support(w, h);
        for (auto &e : dst.edges)
            support[e.i] = e.protectedLine;
        lines = blur(support, .85f, stop);
    }
    for (auto &e : dst.edges) {
        e.repair = max(e.repair, smooth[e.i]);
        if (lines.size())
            e.repair *= 1 - unit(.22f * e.protectedLine + .98f * lines[e.i]);
        if (f.depth[e.i] > cfg.band - 2 && cfg.band > 2)
            e.repair *= unit((cfg.band - f.depth[e.i]) / 2);
    }
    if (cfg.refine > 0) {
        Scalars delta(w, h);
        for (auto &e : dst.edges)
            delta[e.i] = dst.matte[e.i] - a[e.i];
        auto soft = blur(delta, 1.15f, stop);
        for (auto &e : dst.edges) {
            int i = e.i;
            if (f.vectors.size() && f.valid(i) && a[i] < .999f)
                dst.matte[i] = unit(a[i] + (.60f * delta[i] + .40f * soft[i]) * unit(a[i] * 15));
        }
    }
}

inline void extend(Result &dst, int size, const Stop &stop) {
    auto &a = dst.matte;
    if (size <= 0)
        return;
    float threshold = min(.02f, *std::max_element(a.data.begin(), a.data.end()));
    if (threshold <= 0)
        return;
    auto indices = nearest(a.w, a.h, [&](int i) { return a[i] >= threshold; }, stop);
    for (int i = 0; i < a.size(); ++i) {
        if (!(i % 32768))
            stop.check();
        if (a[i] > 0 || indices[i] < 0)
            continue;
        int j = indices[i];
        V p = a.point(j), normal = p - a.point(i);
        float dist = normal.norm2();
        if (dist > size * size)
            continue;
        V q = p + normal * min(1.f, 10 / std::sqrt(dist));
        float trust = unit((a.sample(q) - .08f) * 2) * unit(a.sample((q + p) * .5f) * 5);
        dst.color[i] = mix(dst.color[j], dst.color.sample(q), trust);
    }
}

// Correct a displacement using a local average of the reliable opaque motion.
// Compute the average only once at each distinct inward anchor.
inline Pixels repair(const Frame &a, const Frame &b, int dir, const Stop &stop) {
    const int w = a.alpha.w, h = a.alpha.h;
    Pixels result(w, h), support(w, h);
    for (int i = 0; i < result.size(); ++i) {
        if (!(i % 32768))
            stop.check();
        V v = a.displacement(i, dir);
        result[i] = v;
        if (a.anchor[i] != i || !a.valid(i))
            continue;
        V q = result.point(i) + v;
        V back = b.vectors.sample(q);
        V reverse = dir > 0 ? V{back.z, back.w} : V{back.x, back.y};
        float weight = sq(b.alpha.sample(q)) / (1 + (v + reverse).norm2() * .25f);
        support[i] = v * weight;
        support[i].w = weight;
    }
    if (a.anchor[0] < 0)
        return result;
    auto clean = blur(support, 2.5f, stop);
    for (int i = 0; i < result.size(); ++i) {
        if (!(i % 32768))
            stop.check();
        int j = a.anchor[i];
        if (i == j || a.distance2(i) >= 1600 || !a.valid(i))
            continue;
        V v = clean[j];
        V local = v.w > .025f ? v.rgb() * (1 / v.w) : a.displacement(j, dir);
        V raw = result[i];
        result[i] = mix(local, raw, .8f / (1 + (raw - local).norm2() / 9));
    }
    return result;
}

struct Path {
    V at;
    float weight = 1;
};
struct Tracks {
    Path direct, inner;
};

inline void advance(Result &result, const Frame &center, const Frame &src, const Frame &dst, int dir,
                    int step, std::vector<Tracks> &tracks, const Settings &cfg, const Stop &stop) {
    auto forward = repair(src, dst, dir, stop);
    auto backward = repair(dst, src, -dir, stop);
    if (step == 1) {
        tracks.resize(result.edges.size());
        for (size_t k = 0; k < tracks.size(); ++k) {
            int i = result.edges[k].i;
            tracks[k].direct.at = src.alpha.point(i);
            if (src.distance2(i) <= 576)
                tracks[k].inner.at = src.alpha.point(src.anchor[i]);
            else
                tracks[k].inner.weight = 0;
        }
    }
    float decay = std::pow(.72f, float(step - 1));
    for (size_t k = 0; k < tracks.size(); ++k) {
        if (!(k % 16384))
            stop.check();
        Edge &e = result.edges[k];
        int i = e.i;
        V seed = result.color[i];
        for (int inner : {0, 1}) {
            Path &path = inner ? tracks[k].inner : tracks[k].direct;
            if (path.weight < 1e-5f)
                continue;
            V p = path.at, shift = forward.sample(p), q = p + shift;
            if (!(q.x >= 0 && q.y >= 0 && q.x <= forward.w - 1 && q.y <= forward.h - 1) ||
                !src.validity(p) || !dst.validity(q)) {
                path.weight = 0;
                continue;
            }
            float cycle = (shift + backward.sample(q)).norm2() / (2.25f + .0016f * shift.norm2());
            path.weight *= cycle < 4 ? std::exp(-cycle) : 0;
            path.at = q;
            float a = dst.alpha.sample(q);
            float weight = path.weight * unit((a - .98f) / .018f) * decay;
            path.weight *= unit(a * 8);
            float depth = dst.depth.sample(q);
            if (cfg.band)
                weight *= unit((depth - 1) / 4);
            if (weight <= 0)
                continue;
            V candidate = dst.rgb.sample(q);
            float delta = (candidate - seed).norm2() / (.0025f + .18f * seed.norm2());
            if (cfg.band && depth < cfg.band) {
                // Inward anchors on a blurred silhouette can themselves be contaminated.
                float excess = (candidate - seed).positive().norm2() / (.00065f + .06f * seed.norm2());
                weight /= 1 + excess * unit(1 - depth / cfg.band);
            }
            if (inner)
                weight *= .42f;
            else {
                // Only a match to the original texture can justify restoring
                // it. A match to the spatial repair can confirm a dark coat
                // while the actual source pixel is a bright background gap.
                V observed = center.rgb[i];
                float same = (candidate - observed).norm2() / (.001f + .12f * observed.norm2());
                e.support = max(e.support, weight * std::exp(-same));
            }
            if (inner || tracks[k].inner.weight > 0)
                weight /= 1 + delta;
            e.sum = e.sum + candidate * weight;
            e.weight += weight;
        }
    }
}

inline void finish(Result &dst, const Frame &center, const Settings &cfg, float edgeMix,
                   const Stop &stop) {
    size_t processed = 0;
    for (const Edge &e : dst.edges) {
        if (!(processed++ % 8192))
            stop.check();
        int i = e.i;
        V seed = dst.color[i], raw = center.rgb[i];
        float strength = cfg.strength / (.65f + e.weight);
        if (cfg.band)
            strength *= 1 - sq(center.depth[i] / cfg.band);
        else
            strength *= 1 - sq(unit((center.alpha[i] - .82f) / (cfg.threshold - .82f)));
        if (!center.vectors.size() || !center.valid(i))
            strength = 0;
        V temporal = seed + (e.sum - seed * e.weight) * (strength * (1 - e.recovered));
        float restored = e.detail * unit(e.support * 2) * cfg.strength * cfg.protect;
        // A user may deliberately trust a clear motion boundary even on
        // colours that the spill test would replace. Apply this last so
        // neither smoothing nor a temporal donor can override the lock.
        float lock = cfg.lock * unit((dst.motion[i] - .12f) / .43f);
        float change = edgeMix * e.repair * (1 - restored) * (1 - lock);
        if (lock > 0)
            dst.matte[i] = center.alpha[i] + (dst.matte[i] - center.alpha[i]) * (1 - lock);
        dst.color[i] = mix(raw, temporal, change);
        dst.repair[i] = change;
    }
    extend(dst, cfg.extend, stop);
}
} // namespace kyven_edge

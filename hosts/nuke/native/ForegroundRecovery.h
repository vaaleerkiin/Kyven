// Single-frame colour reconstruction. The caller retains the original alpha plane.
#pragma once
#include "SmartEdge.h"
#include <initializer_list>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace kyven_fg {
using namespace kyven_edge;

struct Options {
    int depth = 7;
    int extend = 16;
    float threshold = .94f;
    float despill = 1.f;
    float amount = 1.f;
};

inline float smooth(float x) {
    x = unit(x);
    return x * x * (3 - 2 * x);
}
inline V root(V a) {
    a = a.positive();
    return {std::sqrt(a.x), std::sqrt(a.y), std::sqrt(a.z)};
}
inline V squared(V a) { return {sq(a.x), sq(a.y), sq(a.z)}; }
inline V difference(V a) {
    const float l = a.mean();
    return {a.x - l, a.y - l, a.z - l};
}
inline float spill(V c, V fg, V bg) {
    const V b = difference(bg - fg), v = difference(c - fg);
    const float mag = b.norm2(), tilt = max(v.dot(b), 0.f);
    return smooth((tilt / std::sqrt(mag + .00018f) - .005f) / .037f) * smooth(mag / .001f);
}

// Select spans that contain an edge. A horizontal pass only needs rows within
// the vertical kernel of those spans. No truncation of the kernel at the matte.
class Filter {
    static constexpr int block = 16;
    static constexpr int maxRadius = 60;
    int w, h, n;
    std::vector<unsigned char> used;
    Pixels tmp;
    std::vector<V> row;
    // Keep RGBA lanes together on x64. No AVX or external runtime required.
#if defined(_M_X64) || defined(__SSE2__)
    static __m128 load(const V &v) { return _mm_load_ps(&v.x); }
    static void store(V &v, __m128 value) { _mm_store_ps(&v.x, value); }
#endif
    static void horizontal(V &dst, const V *src, const float *k, int r) {
#if defined(_M_X64) || defined(__SSE2__)
        __m128 total = _mm_mul_ps(load(*src), _mm_set1_ps(k[0]));
        for (int j = 1; j <= r; ++j) {
            const auto pair = _mm_add_ps(load(src[-j]), load(src[j]));
            total = _mm_add_ps(total, _mm_mul_ps(pair, _mm_set1_ps(k[j])));
        }
        store(dst, total);
#else
        V total = src[0] * k[0];
        for (int j = 1; j <= r; ++j)
            total = total + (src[-j] + src[j]) * k[j];
        dst = total;
#endif
    }
    static void accumulate(V *out, const V *a, const V *c, float k, int count) {
#if defined(_M_X64) || defined(__SSE2__)
        const auto scale = _mm_set1_ps(k);
        for (int x = 0; x < count; ++x) {
            const auto pair = _mm_add_ps(load(a[x]), load(c[x]));
            store(out[x], _mm_add_ps(load(out[x]), _mm_mul_ps(pair, scale)));
        }
#else
        for (int x = 0; x < count; ++x)
            out[x] = out[x] + (a[x] + c[x]) * k;
#endif
    }

  public:
    Filter(int w, int h, const std::vector<int> &sites)
        : w(w), h(h), n((w + block - 1) / block), used(n * h), tmp(w, h), row(w + 2 * maxRadius) {
        for (int i : sites)
            used[(i / w) * n + (i % w) / block] = 1;
    }
    void apply(const Pixels &src, Pixels &dst, float sigma, int r, const Stop &stop,
               bool mirror = false) {
        if (r > maxRadius)
            throw std::invalid_argument("Gaussian kernel too large");
        float k[maxRadius + 1] = {};
        float sum = 0;
        for (int j = 0; j <= r; ++j) {
            k[j] = std::exp(-.5f * sq(j / sigma));
            sum += k[j] * (j ? 2 : 1);
        }
        for (int j = 0; j <= r; ++j)
            k[j] /= sum;
        std::vector<int> until(n, -1);
        for (int y = 0; y < h; ++y) {
            if (!(y % 16))
                stop.check();
            for (int q = y ? y + r : 0; q <= min(h - 1, y + r); ++q)
                for (int b = 0; b < n; ++b)
                    if (used[q * n + b])
                        until[b] = q + r;
            const V *in = &src[y * w];
            std::copy_n(in, w, row.data() + r);
            for (int j = 1; j <= r; ++j) {
                row[r - j] = in[mirror ? reflect(-j, w) : 0];
                row[r + w - 1 + j] = in[mirror ? reflect(w - 1 + j, w) : w - 1];
            }
            const V *mid = row.data() + r;
            V *out = &tmp[y * w];
            for (int b = 0; b < n; ++b) {
                if (until[b] < y)
                    continue;
                for (int x = b * block; x < min(w, (b + 1) * block); ++x)
                    horizontal(out[x], mid + x, k, r);
            }
        }
        for (int y = 0; y < h; ++y) {
            if (!(y % 16))
                stop.check();
            V *out = &dst[y * w];
            for (int b = 0; b < n;) {
                if (!used[y * n + b]) {
                    ++b;
                    continue;
                }
                int left = b * block;
                while (b < n && used[y * n + b])
                    ++b;
                int right = min(w, b * block);
                for (int x = left; x < right; ++x)
                    out[x] = tmp[y * w + x] * k[0];
                for (int j = 1; j <= r; ++j) {
                    const V *a = &tmp[(mirror ? reflect(y - j, h) : max(0, y - j)) * w];
                    const V *c = &tmp[(mirror ? reflect(y + j, h) : min(h - 1, y + j)) * w];
                    accumulate(out + left, a + left, c + left, k[j], right - left);
                }
            }
        }
    }
};

// The fourth lane carries sample mass, never replacement coverage.
template <class Weight>
Pixels estimate(const Pixels &rgb, Weight weight, std::initializer_list<float> sigmas,
                const std::vector<int> &sites, Filter &filter, const Stop &stop) {
    Pixels packed(rgb.w, rgb.h), filtered(rgb.w, rgb.h), result(rgb.w, rgb.h);
    for (int i = 0; i < rgb.size(); ++i) {
        if (!(i % 32768))
            stop.check();
        const float mass = weight(i);
        packed[i] = root(rgb[i]) * mass;
        packed[i].w = mass;
    }
    bool first = true;
    for (float sigma : sigmas) {
        filter.apply(packed, filtered, sigma, int(std::nearbyint(8 * sigma + 1)) / 2, stop);
        for (int i : sites) {
            const V p = filtered[i];
            const V local = p.rgb() * (1 / max(p.w, 1.e-8f));
            if (first)
                result[i] = p.w > 1.e-6f ? local : root(rgb[i]);
            else
                result[i] = mix(result[i], local, smooth((p.w - .002f) / .045f));
        }
        first = false;
    }
    return result;
}

inline float deviation(V d, V scale) {
    return (sq(d.x / scale.x) + sq(d.y / scale.y) + sq(d.z / scale.z)) / 3;
}
inline V solve(V src, float a, V fore, V back, V deep, float despill, float &exact) {
    const V ref = squared(fore), bg = squared(back);
    const float beta = 1 - a;
    const V err = src - bg * beta - ref * a;
    const V scale = V{.002f, .002f, .002f} + ref * .115f + bg * (.005f * beta);
    const float ratio = deviation(err, scale);
    const V diff = squared(bg - ref), r2 = squared(ref);
    const float contrast =
        (diff.x / (.0005f + r2.x) + diff.y / (.0005f + r2.y) + diff.z / (.0005f + r2.z)) / 3;
    // Regularized inverse of I = a F + (1-a) B. Dark edges need a stronger
    // prior when a small error in the backing could turn the result negative.
    const float dark = .5f + .5f * std::exp(-14 * ref.mean());
    const float lambda = .025f + .95f * sq(beta) + std::pow(.108f * dark * ratio, 1.55f) +
                         min(4.f, .021f * contrast);
    const V inverse = (ref + err * (a / (a * a + lambda))).positive();
    exact = smooth((a - .82f) / .17f) / (1 + .28f * std::pow(deviation(src - ref, scale), 1.7f));
    const V col = root(mix(inverse, src, exact));
    return squared(
        (col - difference(col - deep) * (.86f * despill * spill(col, deep, back))).positive());
}

// Alpha is immutable. Output is straight linear RGB, and the unprocessed
// opaque core and distant background retain even signed and over-range values.
inline void recover(Pixels &rgb, const Scalars &alpha, const Options &opt, const Stop &stop,
                    Scalars *edgeWeight = nullptr) {
    if (opt.amount <= 0)
        return;
    const int w = rgb.w, h = rgb.h;
    const Scalars depth = depthMap(alpha, opt.threshold, stop);
    if (*std::max_element(depth.data.begin(), depth.data.end()) < 3)
        return;
    Scalars outside(w, h);
    for (int i = 0; i < alpha.size(); ++i)
        outside[i] = alpha[i] < .5f ? 1.f : 0.f;
    outside = depthMap(outside, .5f, stop);
    std::vector<int> sites;
    for (int i = 0; i < alpha.size(); ++i)
        if (depth[i] < opt.depth + 3 && outside[i] < opt.extend + 14)
            sites.push_back(i);
    if (sites.empty())
        return;
    Filter filter(w, h, sites);
    auto back = estimate(
        rgb, [&](int i) { return sq(smooth((.07f - alpha[i]) / .06f)); }, {12, 5, 2.2f}, sites,
        filter, stop);
    auto deep = estimate(
        rgb, [&](int i) { return smooth((depth[i] - 7) / 5); }, {15, 6}, sites, filter, stop);
    auto fore = estimate(
        rgb,
        [&](int i) {
            const float mass = sq(smooth((depth[i] - 4) / 4.5f));
            if (mass <= 0 || depth[i] >= opt.depth + 3)
                return mass;
            const float dirt =
                spill(root(rgb[i]), deep[i], back[i]) * (1 - smooth((depth[i] - opt.depth) / 3));
            return mass * (1 - .995f * opt.despill * dirt);
        },
        {15, 8, 4, 2, 1.1f}, sites, filter, stop);
    Pixels color = rgb;
    Scalars exact(w, h);
    size_t counter = 0;
    for (int i : sites) {
        if (!(counter++ % 8192))
            stop.check();
        color[i] = solve(rgb[i], unit(alpha[i]), fore[i], back[i], deep[i], opt.despill, exact[i]);
    }
    // Reuse a dead guide plane for the final 5x5 filter.
    filter.apply(color, fore, .9f, 2, stop, true);
    for (int i : sites) {
        if ((!opt.depth && depth[i] > 0) || (!opt.extend && alpha[i] <= 0))
            continue;
        const float protect =
            max(smooth((depth[i] - opt.depth + 2) / 5), smooth((outside[i] - opt.extend) / 14));
        const V c = mix(color[i], fore[i], .67f * (1 - exact[i]));
        if (edgeWeight)
            (*edgeWeight)[i] = 1 - protect;
        rgb[i] = mix(rgb[i], c, opt.amount * (1 - protect));
    }
}
} // namespace kyven_fg

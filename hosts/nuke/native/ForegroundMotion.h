// Sparse, non-recursive transport of spatially recovered colours. The alpha
// values below are evidence for correspondences, never an output matte.
#pragma once
#include "ForegroundRecovery.h"

namespace kyven_fg {
struct Target {
    int x, y;
    float alpha, edge;
    V reference;
    V sum{}; // Weighted RGB delta, with total confidence in lane four.
};
struct Track {
    V at;
    float confidence;
};
inline bool usable(V d) {
    return std::isfinite(d.x) && std::isfinite(d.y) && (d.x != 0 || d.y != 0);
}

// A failed step ends this direction. Each step samples the new frame's
// opposite field, including at the first and last frame of an input range.
template <class Motion> bool warp(Track &path, const Motion &src, const Motion &dst, int dir) {
    if (path.confidence <= 0)
        return false;
    const V d = src.flow(path.at, dir);
    const V q = path.at + d;
    if (usable(d)) {
        const V reverse = dst.flow(q, -dir);
        const float cycle = (d + reverse).norm2() / (2.25f + .0016f * d.norm2());
        if (usable(reverse) && cycle < 4) {
            path.confidence *= std::exp(-cycle);
            path.at = q;
            return true;
        }
    }
    path.confidence = 0;
    return false;
}

inline void accept(Target &target, Track &path, V sample, int step) {
    const float da = std::abs(sample.w - target.alpha);
    // Keep silhouettes and disocclusions out of the tracks, even if the
    // motion vectors alone close the cycle.
    if (!(da < .55f) || !std::isfinite(sample.norm2())) {
        path.confidence = 0;
        return;
    }
    path.confidence *= 1 - smooth(da / .55f);
    const V delta = sample.rgb() - target.reference;
    // Robust colour weight limits double contours where skin crosses clothing.
    const V ref = root(target.reference);
    const float mismatch = (root(sample) - ref).norm2() / (.0015f + .045f * ref.norm2());
    const float agree = 1 - smooth((mismatch - .25f) / 3.75f);
    if (!(agree > 0)) {
        path.confidence = 0;
        return;
    }
    path.confidence *= agree;
    const float weight = path.confidence * (step == 1 ? 1.f : .55f);
    target.sum = target.sum + delta * weight;
    target.sum.w += weight;
}
} // namespace kyven_fg

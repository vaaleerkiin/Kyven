// Native NDK operator with optional bidirectional stabilization. Nuke owns scheduling and caching.
#include "DDImage/PlanarIop.h"
#include "DDImage/Knobs.h"
#include "DDImage/Format.h"
#include "ForegroundMotion.h"
#include <memory>
#include <array>

namespace {
using namespace DD::Image;
namespace fg = kyven_fg;
using fg::V;
const char *const inputModes[] = {"Unpremult", "Premult", nullptr};
const char *const outputs[] = {"Straight RGBA", "Premult RGBA", "RGB Difference", nullptr};
constexpr std::array<Channel, 4> rgba = {Chan_Red, Chan_Green, Chan_Blue, Chan_Alpha};

class KyvenForegroundRecovery final : public PlanarIop {
    int mode = 0, output = 0, extend = 16, depth = 7;
    float threshold = .94f, despill = 1, amount = 1;

    int extension() const { return std::clamp(extend, 0, 96); }
    V straight(V p) const {
        if (!mode)
            return p.rgb();
        return p.w > 1.e-7f ? p.rgb() * (1.f / p.w) : V{};
    }
    bool useVectors = true, smart = false;
    int radius = 1, vectorOffset = 1, previous = 0, next = 0;
    float strength = .65f;
    ChannelSet motion;
    std::array<Channel, 4> uv{};

    bool enabled() const { return useVectors && radius > 0 && strength > 0 && amount > 0; }
    int steps() const {
        return enabled() && node_input(1, OUTPUT_OP) ? std::clamp(radius, 0, 2) : 0;
    }
    static int index(int dt) { return dt < 0 ? -2 * dt - 1 : 2 * dt; }
    static int offset(int n) { return n % 2 ? -(n + 1) / 2 : n / 2; }
    // Use the layout frozen during validation, never query the live node
    // under the planar render lock.
    Iop *sourceAt(int dt) const { return input(index(dt)); }
    Iop *motionAt(int dt) const { return input(vectorOffset + index(dt)); }
    bool sameFormat(Iop *op) const {
        return format().w() == op->format().w() && format().h() == op->format().h() &&
               std::abs(format().pixel_aspect() - op->format().pixel_aspect()) < 1.e-6;
    }
    void validateMotion(bool forReal) {
        const int range = steps();
        if (!range)
            return;
        vectorOffset = 1 + 2 * range;
        Iop *src = sourceAt(0);
        Iop *pass = motionAt(0);
        if (!pass || aborted())
            return;
        pass->validate(forReal);
        const char *names[] = {"smartvector_f01_v01.p_u", "smartvector_f01_v01.p_v",
                               "smartvector_f01_v01.n_u", "smartvector_f01_v01.n_v"};
        smart = true;
        for (int i = 0; i < 4; ++i) {
            uv[i] = findChannel(names[i]);
            if (uv[i] == Chan_Black || !pass->channels().contains(uv[i]))
                smart = false;
        }
        if (!smart)
            uv = {Chan_U, Chan_V, Chan_Backward_U, Chan_Backward_V};
        motion = Mask_None;
        for (auto c : uv)
            motion += c;
        if (!pass->channels().contains(motion) || !sameFormat(pass)) {
            error("Connect matching WAFT Smart Vectors or forward/backward motion, or disable Use "
                  "Vectors");
            return;
        }
        for (int dir : {-1, 1}) {
            for (int step = 1; step <= range; ++step) {
                if (aborted())
                    return;
                const int dt = dir * step;
                const double t = outputContext().frame() + dt;
                if (t < src->first_frame() || t > src->last_frame())
                    break;
                if (pass->first_frame() < pass->last_frame() &&
                    (t < pass->first_frame() || t > pass->last_frame()))
                    break;
                auto *a = sourceAt(dt);
                auto *b = motionAt(dt);
                if (!a || !b)
                    break;
                a->validate(forReal);
                b->validate(forReal);
                if (!sameFormat(a) || !sameFormat(b) || !a->channels().contains(Mask_RGBA) ||
                    !b->channels().contains(motion))
                    break;
                ++(dir < 0 ? previous : next);
            }
        }
    }

    struct Plane {
        Box box;
        ImagePlane pixels;
        int in[4]{};
        float sign;
        Plane(Iop *op, const ChannelSet &mask, const std::array<Channel, 4> &names,
              const fg::Stop &stop, bool smart = false)
            : box(op->info()), pixels(box, true, mask), sign(smart ? -1.f : 1.f) {
            stop.check();
            op->fetchPlane(pixels);
            stop.check();
            if (!pixels.readable())
                throw std::runtime_error("Cannot read input plane");
            for (int k = 0; k < 4; ++k) {
                in[k] = pixels.chanNo(names[k]);
                if (in[k] < 0)
                    throw std::runtime_error("Missing input channel");
            }
        }
        V get(int x, int y) const {
            if (x < box.x() || x >= box.r() || y < box.y() || y >= box.t())
                return {};
            return {pixels.at(x, y, in[0]), pixels.at(x, y, in[1]), pixels.at(x, y, in[2]),
                    pixels.at(x, y, in[3])};
        }
        V flow(V p, int dir) const {
            if (!(p.x >= box.x() && p.x <= box.r() - 1 && p.y >= box.y() && p.y <= box.t() - 1))
                return {};
            const int x = int(std::floor(p.x)), y = int(std::floor(p.y));
            const int u = std::min(x + 1, box.r() - 1), v = std::min(y + 1, box.t() - 1);
            auto vec = [&](int i, int j) {
                const V c = get(i, j);
                // Nuke coordinates, Y up. For WAFT, -p is forward and -n backward.
                return (dir > 0 ? V{c.x, c.y} : V{c.z, c.w}) * sign;
            };
            const float dx = p.x - x, dy = p.y - y;
            if (dx == 0 && dy == 0)
                return vec(x, y);
            // Do not leak a non-zero displacement across the cropped WAFT ROI.
            if (!fg::usable(vec(dx < .5f ? x : u, dy < .5f ? y : v)))
                return {};
            return fg::mix(fg::mix(vec(x, y), vec(u, y), dx), fg::mix(vec(x, v), vec(u, v), dx),
                           dy);
        }
    };
    struct Tile {
        Box core;
        int x0, y0;
        fg::Pixels rgb;
        fg::Scalars alpha, edge;
        int index(int x, int y) const { return (y - y0) * rgb.w + x - x0; }
    };
    template <class Emit>
    void reconstruct(const Plane &source, const Box &bounds, const fg::Options &opt,
                     const fg::Stop &stop, bool collect, Emit emit) const {
        int x0 = bounds.r(), x1 = bounds.x(), y0 = bounds.t(), y1 = bounds.y();
        for (int y = source.box.y(); y < source.box.t(); ++y) {
            if (!(y % 32))
                stop.check();
            for (int x = source.box.x(); x < source.box.r(); ++x) {
                if (source.pixels.at(x, y, source.in[3]) >= .5f) {
                    x0 = std::min(x0, x);
                    x1 = std::max(x1, x + 1);
                    y0 = std::min(y0, y);
                    y1 = std::max(y1, y + 1);
                }
            }
        }
        if (x1 <= x0 || y1 <= y0)
            return;
        // Two Gaussian supports, final filter and distance fields. The overlap
        // also supplies the bilinear footprint next to a tile boundary.
        constexpr int tile = 1024, guard = 160;
        const int border = opt.extend + 14;
        x0 = std::max(bounds.x(), x0 - border);
        y0 = std::max(bounds.y(), y0 - border);
        x1 = std::min(bounds.r(), x1 + border);
        y1 = std::min(bounds.t(), y1 + border);
        for (int by = y0; by < y1; by += tile)
            for (int bx = x0; bx < x1; bx += tile) {
                const int right = std::min(x1, bx + tile), top = std::min(y1, by + tile);
                const int left = std::max(bounds.x(), bx - guard),
                          bottom = std::max(bounds.y(), by - guard);
                const int w = std::min(bounds.r(), right + guard) - left,
                          h = std::min(bounds.t(), top + guard) - bottom;
                Tile t{Box(bx, by, right, top), left, bottom, {}, fg::Scalars(w, h), {}};
                bool inside = false, outside = false;
                for (int y = 0; y < h; ++y) {
                    if (!(y % 64))
                        stop.check();
                    for (int x = 0; x < w; ++x) {
                        const float a = source.get(left + x, bottom + y).w;
                        t.alpha[y * w + x] = a;
                        inside |= a >= opt.threshold;
                        outside |= a < opt.threshold;
                    }
                }
                if (!inside || !outside)
                    continue;
                t.rgb = fg::Pixels(w, h);
                if (collect)
                    t.edge = fg::Scalars(w, h);
                for (int y = 0; y < h; ++y) {
                    if (!(y % 64))
                        stop.check();
                    for (int x = 0; x < w; ++x)
                        t.rgb[y * w + x] = straight(source.get(left + x, bottom + y));
                }
                fg::recover(t.rgb, t.alpha, opt, stop, collect ? &t.edge : nullptr);
                emit(t);
            }
    }

    void collectNeighbors(std::vector<fg::Target> &targets, const fg::Options &opt,
                          const fg::Stop &stop) const {
        if (targets.empty())
            return;
        const Plane center(motionAt(0), motion, uv, stop, smart);
        for (int dir : {-1, 1}) {
            const int count = dir < 0 ? previous : next;
            if (!count)
                continue;
            std::vector<fg::Track> paths;
            paths.reserve(targets.size());
            for (const auto &site : targets)
                paths.push_back({V{float(site.x), float(site.y)}, 1.f});
            std::unique_ptr<Plane> last;
            for (int step = 1; step <= count; ++step) {
                const int dt = dir * step;
                auto dest = std::make_unique<Plane>(motionAt(dt), motion, uv, stop, smart);
                bool any = false;
                for (size_t k = 0; k < paths.size(); ++k) {
                    if (!(k % 8192))
                        stop.check();
                    any |= fg::warp(paths[k], last ? *last : center, *dest, dir);
                }
                if (!any)
                    break;
                last = std::move(dest);
                // Reconstruct from the neighbouring Source, never from this
                // node's output. Memory is independent of temporal radius.
                const Plane source(sourceAt(dt), Mask_RGBA, rgba, stop);
                Box bounds = source.box;
                expand(bounds);
                std::vector<unsigned char> seen(paths.size());
                reconstruct(source, bounds, opt, stop, true, [&](const Tile &tile) {
                    for (size_t k = 0; k < paths.size(); ++k) {
                        if (!(k % 8192))
                            stop.check();
                        auto &path = paths[k];
                        const V q = path.at;
                        if (path.confidence <= 0 || q.x < tile.core.x() || q.x >= tile.core.r() ||
                            q.y < tile.core.y() || q.y >= tile.core.t())
                            continue;
                        const V local{q.x - tile.x0, q.y - tile.y0};
                        if (local.x > tile.rgb.w - 1 || local.y > tile.rgb.h - 1)
                            continue;
                        const float a = tile.alpha.sample(local);
                        if (a < opt.threshold && tile.edge.sample(local) < .25f)
                            continue;
                        V sample = tile.rgb.sample(local);
                        sample.w = fg::unit(a);
                        fg::accept(targets[k], path, sample, step);
                        seen[k] = 1;
                    }
                });
                for (size_t k = 0; k < paths.size(); ++k)
                    if (!seen[k])
                        paths[k].confidence = 0;
            }
        }
    }

    void expand(Box &bounds) const {
        if (amount > 0 && extension() > 0) {
            Box extra = bounds;
            extra.pad(extension() + 14);
            if (extra.intersects(format())) {
                extra.intersect(format());
                bounds.merge(extra);
            }
        }
    }

    void evaluate(ImagePlane &out) {
        const fg::Stop stop{[this]() { return aborted() || cancelled(); }};
        stop.check();
        const fg::Options opt{std::clamp(depth, 0, 24), extension(),
                              std::clamp(threshold, .8f, 1.f), fg::unit(despill), fg::unit(amount)};
        auto *src = sourceAt(0);
        if (!src || !src->channels().contains(Mask_RGBA))
            throw std::runtime_error("Connect RGB with your matte in rgba.alpha");
        const Plane source(src, Mask_RGBA, rgba, stop);
        int dest[4];
        for (int i = 0; i < 4; ++i)
            dest[i] = out.chanNo(rgba[i]);
        out.makeWritable();
        const Box bounds = out.bounds();
        auto put = [&](int x, int y, V p, V color) {
            if (output == 1) {
                if (mode &&
                    (opt.amount == 0 || (p.w > 1.e-7f && (color - straight(p)).norm2() == 0)))
                    color = p.rgb();
                else
                    color = color * p.w;
            } else if (output == 2) {
                const V d = color - straight(p);
                color = {std::abs(d.x), std::abs(d.y), std::abs(d.z)};
            }
            const float channels[] = {color.x, color.y, color.z, p.w};
            for (int c = 0; c < 4; ++c)
                if (dest[c] >= 0)
                    out.writableAt(x, y, dest[c]) = channels[c];
        };
        for (int y = bounds.y(); y < bounds.t(); ++y) {
            if (!(y % 32))
                stop.check();
            for (int x = bounds.x(); x < bounds.r(); ++x) {
                const V p = source.get(x, y);
                put(x, y, p, straight(p));
            }
        }
        if (opt.amount <= 0)
            return;
        const bool temporal = previous > 0 || next > 0;
        // Compare unblended colours. Apply the user's Mix once, after tracking.
        fg::Options solve = opt;
        if (temporal)
            solve.amount = 1;
        std::vector<fg::Target> targets;
        reconstruct(source, bounds, solve, stop, temporal, [&](const Tile &tile) {
            for (int y = tile.core.y(); y < tile.core.t(); ++y) {
                if (!(y % 32))
                    stop.check();
                for (int x = tile.core.x(); x < tile.core.r(); ++x) {
                    const int i = tile.index(x, y);
                    const V p = source.get(x, y), c = tile.rgb[i];
                    if (temporal && tile.edge[i] > 0) {
                        targets.push_back({x, y, fg::unit(p.w), tile.edge[i], c});
                    } else
                        put(x, y, p, c);
                }
            }
        });
        collectNeighbors(targets, solve, stop);
        for (const auto &target : targets) {
            const V p = source.get(target.x, target.y);
            const float weight = fg::unit(strength) * target.edge / (1 + target.sum.w);
            const V stable = target.reference + target.sum.rgb() * weight;
            put(target.x, target.y, p,
                opt.amount == 1 ? stable : fg::mix(straight(p), stable, opt.amount));
        }
    }

  public:
    explicit KyvenForegroundRecovery(Node *node) : PlanarIop(node) {}
    const char *Class() const override { return "KyvenForegroundRecovery"; }
    const char *node_help() const override {
        return "Reconstruct edge RGB from a linear plate and its existing matte. Copy alpha into "
               "the plate first. Optional WAFT vectors stabilize RGB only. Source alpha passes "
               "through unchanged.";
    }
    int minimum_inputs() const override { return 2; }
    int maximum_inputs() const override { return 2; }
    int optional_input() const override { return 1; }
    const char *input_label(int i, char *) const override { return i ? "Vectors" : "Source"; }
    float uses_input(int n) const override { return n == 0 || enabled() ? 1.f : 0.f; }
    int split_input(int n) const override { return n == 1 && !enabled() ? 0 : 1 + 2 * steps(); }
    const OutputContext &inputContext(int, int m, OutputContext &scratch) const override {
        scratch = outputContext();
        scratch.setFrame(scratch.frame() + offset(m));
        return scratch;
    }
    bool firstEngineRendersWholeRequest() const override { return true; }
    bool renderFullPlanes() const override { return true; }
    void knobs(Knob_Callback f) override {
        Enumeration_knob(f, &mode, inputModes, "input_mode", "Input");
        Tooltip(f, "Unpremult expects the full original plate with a copied alpha. Premult cannot "
                   "recover backing colours at zero opacity.");
        Enumeration_knob(f, &output, outputs, "output_mode", "Output");
        Tooltip(f, "Straight keeps extended RGB. Premult is ready for Merge. Difference shows "
                   "absolute straight RGB changes. Alpha is always the input matte.");
        Divider(f, "Foreground");
        Int_knob(f, &depth, IRange(0, 24), "inner_band", "Inner Band (px)");
        Tooltip(f, "Clean contamination inside the opaque edge. Zero protects every pixel at or "
                   "above the core threshold.");
        Float_knob(f, &threshold, IRange(.8, 1), "core_threshold", "Core Threshold");
        Tooltip(f, "Alpha used to find the interior. This never thresholds the output matte.");
        Int_knob(f, &extend, IRange(0, 96), "extend_size", "Extend Size (px)");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Continue colour past the half-alpha contour, then fade into the original RGB. "
                   "Zero leaves fully transparent pixels unchanged.");
        Float_knob(f, &despill, IRange(0, 1), "spill_suppression", "Spill Suppression");
        Tooltip(f, "Reject edge samples tinted by the surrounding background.");
        Float_knob(f, &amount, IRange(0, 1), "mix", "Mix");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Blend recovered RGB with the original. Input and output premultiplication "
                   "still apply at zero.");
        Divider(f, "Temporal Stabilization");
        Bool_knob(f, &useVectors, "use_vectors", "Use Vectors");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Connect WAFT Smart Vectors or Motion Vectors to stabilize recovered RGB. Turn "
                   "off to skip the Vectors branch entirely.");
        Int_knob(f, &radius, IRange(0, 2), "temporal_radius", "Temporal Radius");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Frames to each side. Zero uses the current frame alone.");
        Float_knob(f, &strength, IRange(0, 1), "temporal_strength", "Temporal Strength");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Blend motion-compensated edge colour. Zero skips the Vectors branch. Alpha "
                   "always passes through.");
    }
    void _validate(bool forReal) override {
        previous = next = 0;
        vectorOffset = 1;
        copy_info();
        set_out_channels(Mask_RGBA);
        if (!node_input(0))
            return;
        if (!input(0)->channels().contains(Mask_RGBA)) {
            if (forReal)
                error("Connect Source RGBA with your matte in rgba.alpha");
            return;
        }
        expand(info_);
        info_.black_outside(false);
        if (forReal && enabled())
            validateMotion(forReal);
    }
    void getRequests(const Box &, const ChannelSet &channels, int count,
                     RequestOutput &req) const override {
        for (int dt = -previous; dt <= next; ++dt) {
            if (auto *src = sourceAt(dt))
                req.request(src, src->info(),
                            dt == 0 ? channels + Mask_RGBA : ChannelSet(Mask_RGBA), count);
            if (previous || next) {
                auto *m = motionAt(dt);
                req.request(m, m->info(), motion, count);
            }
        }
    }
    void renderStripe(ImagePlane &out) override {
        try {
            evaluate(out);
        } catch (const fg::Cancelled &) {
        } catch (const std::exception &e) {
            error("Foreground Recovery: %s", e.what());
        }
    }
};
Op *build(Node *node) { return new KyvenForegroundRecovery(node); }
const Op::Description description("KyvenForegroundRecovery", build);
} // namespace

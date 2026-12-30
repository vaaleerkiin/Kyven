// Nuke resolves the adjacent input contexts and owns the planar render cache.
#include "DDImage/PlanarIop.h"
#include "DDImage/Knobs.h"
#include "DDImage/Format.h"
#include "SmartEdge.h"
#include <array>
#include <memory>

namespace {
using namespace DD::Image;
namespace ke = kyven_edge;
using ke::V;
const char *const inputModes[] = {"Unpremult", "Premult", nullptr};
const char *const outputs[] = {"Straight RGBA", "Premult RGBA", "Alpha", "Source + Alpha",
                               "Repair Mask",   "Motion Guide", nullptr};

class KyvenSmartEdgeExtend final : public PlanarIop {
    int mode = 0, output = 0, extend = 16, radius = 2, band = 12;
    float strength = .85f, threshold = .98f, edgeMix = 1.f, protect = 1.f, guidance = .85f, refine = 0;
    float motionLock = 0;
    bool useVectors = true;
    int previous = 0, next = 0, vectorOffset = 1;
    bool vectors = false, smart = false;
    ChannelSet motion;
    std::array<Channel, 4> uv{};

    bool temporal() const {
        return useVectors && (output == 0 || output == 1 || output == 4) && edgeMix > 0 &&
               strength > 0 && radius > 0;
    }
    bool needsMotion() const {
        if (!useVectors || output == 3)
            return false;
        if (output == 2 || edgeMix <= 0)
            return guidance > 0 && (refine > 0 || output == 5);
        return guidance > 0 || temporal();
    }
    bool connected() const { return node_input(1, OUTPUT_OP) != nullptr; }
    int steps() const { return temporal() && connected() ? std::clamp(radius, 0, 4) : 0; }
    static int index(int dt) { return dt < 0 ? -2 * dt - 1 : 2 * dt; }
    static int offset(int n) { return n % 2 ? -(n + 1) / 2 : n / 2; }
    // The split layout is fixed during validation. Never consult the live
    // node or recalculate the input mapping while Nuke holds its plane lock.
    Iop *sourceAt(int dt) const { return input(index(dt)); }
    Iop *motionAt(int dt) const { return input(vectorOffset + index(dt)); }
    bool present(int dt) const { return dt >= -previous && dt <= next; }
    bool sameFormat(Iop *op) const {
        return format().w() == op->format().w() && format().h() == op->format().h() &&
               std::abs(format().pixel_aspect() - op->format().pixel_aspect()) < 1.e-6;
    }
    static Box overlap(const Box &a, const Box &b) {
        int x = std::max(a.x(), b.x()), y = std::max(a.y(), b.y());
        return Box(x, y, std::max(x, std::min(a.r(), b.r())), std::max(y, std::min(a.t(), b.t())));
    }
    struct Plane {
        Box box;
        ImagePlane pixels;
        int ch[4];
        Plane(Iop *op, const Box &region, const ChannelSet &mask, const std::array<Channel, 4> &names)
            : box(overlap(op->info(), region)), pixels(box, true, mask) {
            if (box.w() <= 0 || box.h() <= 0)
                return;
            if (op->aborted())
                throw ke::Cancelled{};
            op->fetchPlane(pixels);
            if (!pixels.readable() || op->aborted())
                throw ke::Cancelled{};
            for (int i = 0; i < 4; ++i) {
                ch[i] = pixels.chanNo(names[i]);
                if (ch[i] < 0)
                    throw std::runtime_error("Missing input plane");
            }
        }
        V get(int x, int y) const {
            if (x < box.x() || x >= box.r() || y < box.y() || y >= box.t())
                return {};
            return {pixels.at(x, y, ch[0]), pixels.at(x, y, ch[1]), pixels.at(x, y, ch[2]),
                    pixels.at(x, y, ch[3])};
        }
    };
    static constexpr std::array<Channel, 4> rgba = {Chan_Red, Chan_Green, Chan_Blue, Chan_Alpha};
    V straight(V p) const {
        if (mode && p.w > 0 && p.w < 1)
            return p.rgb() * (1.f / p.w);
        return p.rgb();
    }
    ke::Frame load(int dt, const Box &roi, const Plane *source, const ke::Settings &cfg,
                   const ke::Stop &stop) {
        int w = roi.w(), h = roi.h();
        ke::Frame f;
        f.rgb = ke::Pixels(w, h);
        f.alpha = ke::Scalars(w, h);
        if (vectors)
            f.vectors = ke::Pixels(w, h);
        {
            std::unique_ptr<Plane> adjacent;
            if (!source) {
                adjacent = std::make_unique<Plane>(sourceAt(dt), roi, Mask_RGBA, rgba);
                source = adjacent.get();
            }
            for (int y = 0; y < h; ++y) {
                if (!(y % 128))
                    stop.check();
                for (int x = 0; x < w; ++x) {
                    V v = source->get(x + roi.x(), y + roi.y());
                    f.rgb[y * w + x] = straight(v);
                    f.alpha[y * w + x] = ke::unit(v.w);
                }
            }
        }
        if (vectors) {
            stop.check();
            Plane pass(motionAt(dt), roi, motion, uv);
            for (int y = 0; y < h; ++y) {
                if (!(y % 128))
                    stop.check();
                for (int x = 0; x < w; ++x) {
                    V v = pass.get(x + roi.x(), y + roi.y());
                    if (std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
                        std::isfinite(v.w))
                        f.vectors[y * w + x] = smart ? v * (-1.f) : v;
                }
            }
        }
        ke::geometry(f, cfg, stop);
        return f;
    }

    void evaluate(ImagePlane &out) {
        const ke::Stop stop{[this]() { return aborted() || cancelled(); }};
        stop.check();
        ke::Settings cfg{
            std::clamp(extend, 0, 256), std::clamp(band, 0, 24), std::clamp(threshold, .9f, 1.f),
            ke::unit(strength),         ke::unit(protect),       ke::unit(guidance),
            ke::unit(refine),           ke::unit(motionLock)};
        if (!sourceAt(0) || !sourceAt(0)->channels().contains(Mask_RGBA))
            throw std::runtime_error("Connect a Source with RGBA");
        Plane source(sourceAt(0), info_, Mask_RGBA, rgba);
        int x0 = info_.r(), y0 = info_.t(), x1 = info_.x(), y1 = info_.y();
        if (output != 3 && (output != 2 || (cfg.refine > 0 && vectors))) {
            for (int y = source.box.y(); y < source.box.t(); ++y) {
                if (!(y % 128))
                    stop.check();
                for (int x = source.box.x(); x < source.box.r(); ++x) {
                    if (source.pixels.at(x, y, source.ch[3]) < .005f)
                        continue;
                    x0 = std::min(x0, x);
                    y0 = std::min(y0, y);
                    x1 = std::max(x1, x + 1);
                    y1 = std::max(y1, y + 1);
                }
            }
        }
        int pad = std::max({64, cfg.extend + 16, (vectorOffset / 2) * 40});
        Box roi = overlap(info_, Box(x0 - pad, y0 - pad, x1 + pad, y1 + pad));
        std::unique_ptr<ke::Result> result;
        if (x1 > x0 && y1 > y0) {
            ke::Frame center = load(0, roi, &source, cfg, stop);
            result = std::make_unique<ke::Result>(roi.w(), roi.h());
            stop.check();
            ke::spatial(center, *result, cfg, stop);
            if (!result->edges.empty() && output != 2 && output != 5) {
                for (int dir : {-1, 1}) {
                    ke::Frame last;
                    std::vector<ke::Tracks> paths;
                    for (int step = 1; present(dir * step); ++step) {
                        stop.check();
                        auto neighbor = load(dir * step, roi, nullptr, cfg, stop);
                        ke::advance(*result, center, step == 1 ? center : last, neighbor, dir, step,
                                    paths, cfg, stop);
                        last = std::move(neighbor);
                    }
                }
            }
            ke::finish(*result, center, cfg, ke::unit(edgeMix), stop);
        }
        int ch[4];
        for (int i = 0; i < 4; ++i)
            ch[i] = out.chanNo(rgba[i]);
        out.makeWritable();
        const auto &box = out.bounds();
        for (int y = box.y(); y < box.t(); ++y) {
            if (!(y % 64))
                stop.check();
            for (int x = box.x(); x < box.r(); ++x) {
                V s = source.get(x, y);
                float alpha = s.w, mask = 0, guide = 0;
                V color = (alpha > 0 || output == 3) ? straight(s) : V{};
                if (result && x >= roi.x() && x < roi.r() && y >= roi.y() && y < roi.t()) {
                    int i = (y - roi.y()) * roi.w() + x - roi.x();
                    color = result->color[i];
                    mask = result->repair[i];
                    guide = result->motion[i];
                    if (cfg.refine > 0 && alpha > 0 && alpha < 1)
                        alpha = result->matte[i];
                }
                if (output == 1)
                    color = color * ke::unit(alpha);
                else if (output == 2)
                    color = {alpha, alpha, alpha};
                else if (output == 4)
                    color = {mask, mask, mask};
                else if (output == 5)
                    color = {std::max(-guide, 0.f), std::max(guide, 0.f), 0};
                const float v[] = {color.x, color.y, color.z, alpha};
                for (int c = 0; c < 4; ++c)
                    if (ch[c] >= 0)
                        out.writableAt(x, y, ch[c]) = v[c];
            }
        }
    }

  public:
    explicit KyvenSmartEdgeExtend(Node *n) : PlanarIop(n) {}
    const char *Class() const override { return "KyvenSmartEdgeExtend"; }
    const char *node_help() const override {
        return "Live edge colour recovery. Connect Source RGBA and optional WAFT Smart Vectors or "
               "motion.";
    }
    int minimum_inputs() const override { return 2; }
    int maximum_inputs() const override { return 2; }
    int optional_input() const override { return 1; }
    const char *input_label(int n, char *) const override { return n ? "Vectors" : "Source"; }
    float uses_input(int n) const override { return n == 0 || needsMotion() ? 1.f : 0.f; }
    int split_input(int n) const override { return n == 1 && !needsMotion() ? 0 : 1 + 2 * steps(); }
    bool firstEngineRendersWholeRequest() const override { return true; }
    const OutputContext &inputContext(int, int m, OutputContext &scratch) const override {
        scratch = outputContext();
        scratch.setFrame(scratch.frame() + offset(m));
        return scratch;
    }
    bool renderFullPlanes() const override { return true; }
    void knobs(Knob_Callback f) override {
        Enumeration_knob(f, &mode, inputModes, "edge_input_mode", "Input Mode");
        Tooltip(f, "Source contains straight RGB and alpha by default. Choose Premult for a "
                   "premultiplied plate.");
        Enumeration_knob(f, &output, outputs, "output_mode", "Output");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Repair Mask shows the area allowed to change. Motion Guide shows object support in "
                   "green and background in red.");
        Divider(f, "Edges");
        Int_knob(f, &extend, IRange(0, 256), "extend_size", "Extend Size (px)");
        Int_knob(f, &band, IRange(0, 24), "inner_band", "Inner Band (px)");
        Tooltip(f,
                "Maximum depth for cleaning opaque pixels. Zero protects all pixels at Preserve Core.");
        Float_knob(f, &threshold, IRange(.9, 1), "preserve_core", "Preserve Core");
        Float_knob(f, &protect, IRange(0, 1), "detail_protect", "Protect Detail");
        Tooltip(f, "Keep original texture and features where the edge agrees with the foreground.");
        Float_knob(f, &edgeMix, IRange(0, 1), "edge_mix", "Edge Mix");
        SetFlags(f, Knob::EARLY_STORE);
        Divider(f, "Motion");
        Bool_knob(f, &useVectors, "use_vectors", "Use Vectors");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Turn off for spatial recovery without loading the Vectors input. "
                   "Applies to Viewer and Write. Turn on for WAFT and temporal samples.");
        Int_knob(f, &radius, IRange(0, 4), "temporal_radius", "Temporal Radius");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Number of neighbouring frames per side. Zero skips temporal sampling.");
        Float_knob(f, &strength, IRange(0, 1), "temporal_strength", "Temporal Strength");
        SetFlags(f, Knob::EARLY_STORE);
        Float_knob(f, &guidance, IRange(0, 1), "motion_guide", "WAFT Edge Guide");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Use motion separation across the edge to protect foreground detail. Zero ignores "
                   "this evidence.");
        Float_knob(f, &motionLock, IRange(0, 1), "motion_lock", "Lock Foreground");
        Tooltip(f, "At 1, keep original RGB and alpha where Motion Guide green reaches 0.55. "
                   "Feathers down to 0.12. Reduce if the original rim returns.");
        Float_knob(f, &refine, IRange(0, 1), "alpha_refine", "Refine Alpha");
        SetFlags(f, Knob::EARLY_STORE);
        Tooltip(f, "Zero passes Source alpha untouched. Raise to adjust partial coverage using colour "
                   "and motion evidence.");
    }
    void _validate(bool forReal) override {
        copy_info();
        info_.channels(Mask_RGBA);
        info_.merge(format());
        info_.black_outside(false);
        // Even a single-channel sample can trigger a full RGBA plane.
        // Advertising raw alpha here makes Nuke under-request Source.
        set_out_channels(Mask_RGBA);
        previous = next = 0;
        vectorOffset = 1;
        vectors = false;
        if (!node_input(0))
            return;
        auto src = sourceAt(0);
        if (!src->channels().contains(Mask_RGBA)) {
            if (forReal)
                error("Connect Source RGBA with your matte in alpha");
            return;
        }
        if (!forReal || !needsMotion() || !connected())
            return;
        const int range = steps();
        vectorOffset = 1 + 2 * range;
        auto pass = motionAt(0);
        if (!pass || aborted())
            return;
        pass->validate(forReal);
        const char *names[] = {"smartvector_f01_v01.p_u", "smartvector_f01_v01.p_v",
                               "smartvector_f01_v01.n_u", "smartvector_f01_v01.n_v"};
        smart = true;
        for (int k = 0; k < 4; ++k) {
            uv[k] = findChannel(names[k]);
            if (uv[k] == Chan_Black || !pass->channels().contains(uv[k]))
                smart = false;
        }
        if (!smart)
            uv = {Chan_U, Chan_V, Chan_Backward_U, Chan_Backward_V};
        motion = Mask_None;
        for (auto c : uv)
            motion += c;
        if (!pass->channels().contains(motion) || !sameFormat(pass)) {
            if (forReal)
                error("Vectors needs WAFT Smart Vectors or forward/backward in Source format");
            return;
        }
        vectors = true;
        for (int dir : {-1, 1}) {
            for (int i = 1; i <= range; ++i) {
                if (aborted())
                    return;
                double time = outputContext().frame() + dir * i;
                if (time < src->first_frame() || time > src->last_frame())
                    break;
                if (pass->first_frame() < pass->last_frame() &&
                    (time < pass->first_frame() || time > pass->last_frame()))
                    break;
                auto a = sourceAt(i * dir), b = motionAt(i * dir);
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
    void getRequests(const Box &, const ChannelSet &, int count, RequestOutput &req) const override {
        for (int dt = -previous; dt <= next; ++dt) {
            auto a = sourceAt(dt);
            req.request(a, info_, Mask_RGBA, count);
            if (vectors) {
                req.request(motionAt(dt), info_, motion, count);
            }
        }
    }
    void renderStripe(ImagePlane &plane) override {
        try {
            evaluate(plane);
        } catch (const ke::Cancelled &) {
        } catch (const std::exception &e) {
            error("Smart Edge Extend: %s", e.what());
        }
    }
};
Op *build(Node *node) {
    return new KyvenSmartEdgeExtend(node);
}
const Op::Description description("KyvenSmartEdgeExtend", build);
} // namespace

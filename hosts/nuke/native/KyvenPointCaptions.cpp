#include "DDImage/NoIop.h"
#include "DDImage/Knobs.h"
#include "DDImage/ViewerContext.h"
#include "DDImage/gl.h"

#include <algorithm>
#include <string>

using namespace DD::Image;

namespace {
constexpr int maxPoints = 32;

// Exposed on the tracker Group via a Link_Knob. This is purely a drawing
// callback: it never registers a pick target, animation path or mouse handler.
class CaptionKnob final : public Knob {
public:
    CaptionKnob(Knob_Closure* cb, const char* name) : Knob(cb, name, "") {}
    const char* Class() const override { return "KyvenCaptionKnob"; }
    bool build_handle(ViewerContext* ctx) override { return ctx->viewer_mode() == VIEWER_2D; }
    void draw_handle(ViewerContext* ctx) override {
        if (ctx->event() != DRAW_LINES && ctx->event() != DRAW_SHADOW)
            return;
        auto* helper = op();
        const int count = std::clamp(helper->knob("count")->get<int>(), 0, maxPoints);
        const double gap = 4.0 / std::max(.001f, ctx->zoom());
        glColor(ctx->fg_color());
        for (int row = 0; row < count; ++row) {
            Knob* anchor = helper->knob(("anchor" + std::to_string(row)).c_str());
            double position[2] = {};
            Hash hash;
            anchor->store(DoublePtr, position, hash, anchor->uiContext());
            const std::string text = "Point " + std::to_string(row + 1);
            gl_text(text.c_str(), position[0] + gap, position[1] + gap);
        }
    }
};

class KyvenPointCaptions final : public NoIop {
    int count_ = 0;
    double anchors_[maxPoints][2] = {};
    std::string names_[maxPoints];
public:
    explicit KyvenPointCaptions(Node* node) : NoIop(node) {
        for (int i = 0; i < maxPoints; ++i)
            names_[i] = "anchor" + std::to_string(i);
    }
    const char* Class() const override { return "KyvenPointCaptions"; }
    const char* node_help() const override { return "Draw point names in the 2D Viewer."; }
    void knobs(Knob_Callback cb) override {
        CustomKnob0(CaptionKnob, cb, "captions");
        SetFlags(cb, Knob::HANDLES_ANYWAY);
        Int_knob(cb, &count_, "count");
        for (int i = 0; i < maxPoints; ++i) {
            XY_knob(cb, anchors_[i], names_[i].c_str());
            SetFlags(cb, Knob::INVISIBLE | Knob::NEVER_DRAW_HANDLES);
        }
    }
};
Op* build(Node* node) { return new KyvenPointCaptions(node); }
const Op::Description description("KyvenPointCaptions", build);
}

"""Native Nuke FBA foreground recovery, for non-commercial tests only."""
from typing import Any

from . import config
from .project_color import configure_ocio, project_rgb

TITLE = "FBA Edge Extend - NON-COMMERCIAL TEST"
NOTICE = "NON-COMMERCIAL TEST - Commercial use prohibited"
MODEL = "FBA-NON-COMMERCIAL-TEST.cat"


def configure_color(nuke: Any, group: Any) -> None:
    pair = project_rgb(nuke)
    configure_ocio(group.node("WorkingToLinear709"), pair)
    configure_ocio(group.node("Linear709ToWorking"), pair, inverse=True)


def create() -> Any:
    import nuke

    path = config.models_dir() / "fba-non-commercial-test" / MODEL
    if not path.is_file():
        raise RuntimeError(f"{NOTICE}\nMissing {path}. See docs/FBA_EDGE_TEST.md for local setup.")
    sources = nuke.selectedNodes()
    group = nuke.nodes.Group(name="FBAEdgeExtend_NON_COMMERCIAL_TEST",
                             label=NOTICE, tile_color=0x9E461AFF)
    try:
        group.addKnob(nuke.Tab_Knob("fba_test", TITLE))
        group.addKnob(nuke.Text_Knob("usage_notice", "", f'<font color="#ffac70"><b>{NOTICE}</b></font>'))
        group.addKnob(nuke.Text_Knob("input_help", "", "RGB: original plate     Alpha: supplied matte (rgba.alpha)"))
        mode = nuke.Enumeration_Knob("output_mode", "Output", ["Premult RGBA", "Straight RGBA"])
        mode.setTooltip("Straight RGBA includes recovered RGB just outside the matte for filtering and transforms.")
        group.addKnob(mode)
        kind = nuke.String_Knob("kyven_kind")
        kind.setValue("fba_edge_test")
        kind.setVisible(False)
        group.addKnob(kind)
        with group:
            plate = nuke.nodes.Input(name="RGB", number=0)
            matte = nuke.nodes.Input(name="Alpha", number=1)
            bridge = nuke.nodes.OCIOColorSpace(name="WorkingToLinear709", inputs=[plate], disable=True)
            encode = nuke.nodes.Colorspace(inputs=[bridge], colorspace_in="RGB", colorspace_out="sRGB")
            model_input = nuke.nodes.Copy(inputs=[encode, matte], from0="rgba.alpha", to0="rgba.alpha")
            prediction = nuke.nodes.Inference(name="FBA_NON_COMMERCIAL_TEST", inputs=[model_input],
                                               modelFile=path.as_posix(), tileSize="1024",
                                               tileOverlap=128, halfPrecision=False)
            decode = nuke.nodes.Colorspace(inputs=[prediction], colorspace_in="sRGB", colorspace_out="RGB")
            working = nuke.nodes.OCIOColorSpace(name="Linear709ToWorking", inputs=[decode], disable=True)
            core = nuke.nodes.Keymix(name="RestoreOriginalCore", inputs=[working, plate, prediction],
                                     channels="rgb")
            straight = nuke.nodes.Copy(name="RestoreInputAlpha", inputs=[core, matte],
                                       from0="rgba.alpha", to0="rgba.alpha")
            premult = nuke.nodes.Premult(inputs=[straight], channels="rgb")
            output = nuke.nodes.Switch(inputs=[premult, straight])
            output["which"].setExpression("parent.output_mode")
            tagged = nuke.nodes.ModifyMetaData(inputs=[output])
            tagged["metadata"].fromScript('{set exr/kyvenUsage "' + NOTICE + '"}')
            nuke.nodes.Output(inputs=[tagged])
        configure_color(nuke, group)
        if len(sources) == 1:
            group.setInput(0, sources[0])
        if nuke.GUI:
            group.showControlPanel()
        return group
    except Exception:
        nuke.delete(group)
        raise

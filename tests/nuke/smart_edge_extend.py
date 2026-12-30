"""Nuke -t integration test using a dedicated Kyven process and temporary cache."""

import socket
import sys
import tempfile
from pathlib import Path

import nuke

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "hosts/nuke"), str(root / "src")]
from kyven_nuke import edge_node, runtime


def check(node, control):
    node[control].execute()
    message = node["kyven_status"].value()
    print(message, flush=True)
    assert message.startswith("Ready |"), message
    assert not node["kyven_busy"].value()


with tempfile.TemporaryDirectory(dir=root / ".runtime", ignore_cleanup_errors=True) as temp:
    folder = Path(temp)
    nuke.root()["first_frame"].setValue(1)
    nuke.root()["last_frame"].setValue(2)
    nuke.frame(2)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        runtime.PORT = probe.getsockname()[1]
    runtime.LEGACY_PORTS = ()
    runtime.config.runtime_dir = lambda: folder / "runtime"
    bg = nuke.nodes.Constant(format=nuke.addFormat("137 91 1 EdgeTest").name())
    bg["color"].setValue([0.1, 0.6, 0.3, 1])
    mask = nuke.nodes.Expression(inputs=[bg], channel0="rgba.alpha", expr0="clamp((92-x)/12,0,1)")
    plate = nuke.nodes.Expression(
        inputs=[mask],
        channel0="rgba.red",
        expr0="2*a+.1*(1-a)",
        channel1="rgba.green",
        expr1=".08*a+.6*(1-a)",
        channel2="rgba.blue",
        expr2=".04*a+.3*(1-a)",
    )
    group = edge_node.create_cached()
    group.setInput(0, plate)
    group["cache_root"].setValue(folder.as_posix())
    group["extend_size"].setValue(8)
    nuke.frame(2)
    try:
        check(group, "process_frame")
        assert "spatial" in group["kyven_status"].value()
        assert group.node("CleanPlate") is None
        assert group.node("Source")["number"].value() == 0
        assert group.node("Alpha") is None
        assert group.node("Vectors")["number"].value() == 1
        assert group.maxInputs() == 2
        assert group["edge_input_mode"].value() == "Unpremult"
        assert group.node("StraightSource")["disable"].value()
        assert not group.knob("ai_assist")
        mv = nuke.nodes.AddChannels(inputs=[bg], channels="motion")
        vec = nuke.nodes.Expression(
            inputs=[mv], channel0="forward.u", expr0="1", channel1="backward.u", expr1="-1"
        )
        group.setInput(1, vec)
        group["range_mode"].setValue("Custom")
        group["range_first"].setValue(1)
        group["range_last"].setValue(2)
        check(group, "process_range")
        assert "vectors" in group["kyven_status"].value()
        nuke.frame(2)
        check(group, "process_frame")
        assert "vectors" in group["kyven_status"].value()
        from kyven_nuke import input_cache

        state = input_cache._state(group, 2)
        assert len(state["edge_inputs"]) == 2
        group["edge_input_mode"].setValue("Premult")
        assert input_cache._state(group, 2) != state
        group.setInput(0, nuke.nodes.Premult(inputs=[plate], channels="rgb"))
        assert not group.node("StraightSource")["disable"].value()
        check(group, "process_frame")
        group["output_mode"].setValue("Source + Alpha")
        assert abs(group.sample("red", 86.5, 40.5) - plate.sample("red", 86.5, 40.5)) < 1e-6
        assert group.sample("alpha", 94.5, 40.5) == 0
        group.setInput(0, plate)
        group["edge_input_mode"].setValue("Unpremult")
        check(group, "process_frame")
    finally:
        runtime.stop_server()
    name = group.name()
    script = (folder / "test.nk").as_posix()
    nuke.scriptSaveAs(script)
    nuke.scriptClear()
    nuke.scriptOpen(script)
    group = nuke.toNode(name)
    group["load_cache"].execute()
    assert group.node("EdgeRead")["last"].value() == 2
    nuke.frame(2)
    for mode in ("Straight RGBA", "Premult RGBA", "Alpha", "Source + Alpha"):
        group["output_mode"].setValue(mode)
        path = (folder / (mode + ".exr")).as_posix()
        writer = nuke.nodes.Write(inputs=[group], file=path, channels="rgba", file_type="exr")
        writer["datatype"].setValue("32 bit float")
        writer["raw"].setValue(True)
        nuke.execute(writer, 2, 2)
        read = nuke.nodes.Read(file=path, raw=True)
        assert (read.width(), read.height()) == (137, 91)
        for x in range(137):
            alpha = read.sample("alpha", x + 0.5, 40.5)
            assert abs(alpha - group.input(0).sample("alpha", x + 0.5, 40.5)) < 1e-6
        edge = read.sample("red", 86.5, 40.5)
        pad = read.sample("red", 94.5, 40.5)
        print(mode, edge, pad)
        if mode == "Straight RGBA":
            assert abs(read.sample("red", 20.5, 40.5) - 2) < 1e-6
            assert abs(edge - 2) < 0.001 and abs(pad - 2) < 0.001
            assert read.sample("red", 101.5, 40.5) == 0
        elif mode == "Premult RGBA":
            assert abs(edge - 2 * read.sample("alpha", 86.5, 40.5)) < 0.001 and pad == 0
        elif mode == "Alpha":
            assert edge == read.sample("alpha", 86.5, 40.5)
        else:
            assert edge == group.input(0).sample("red", 86.5, 40.5)
    group["output_mode"].setValue("Straight RGBA")
    group["edge_mix"].setValue(0)
    assert abs(group.sample("red", 86.5, 40.5) - edge) < 1e-6
    nuke.scriptClear()
    print("SMART_EDGE_EXTEND_PASSED")

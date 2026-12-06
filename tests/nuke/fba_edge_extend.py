"""Test the local NON-COMMERCIAL TEST weights in a native render and a saved script."""
import sys
import tempfile
from pathlib import Path

import nuke

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "hosts/nuke"), str(root / "src")]
from kyven_nuke import fba_edge_node

with tempfile.TemporaryDirectory(dir=root / ".runtime", ignore_cleanup_errors=True) as folder:
    directory = Path(folder)
    fmt = nuke.addFormat("137 91 1 FBA_Test")
    plate = nuke.nodes.Constant()
    plate["format"].setValue(fmt.name())
    plate["color"].setValue([.8, .75, .7, 1])
    mask = nuke.nodes.Expression(inputs=[plate], channel0="rgba.alpha", expr0="clamp((92-x)/12,0,1)")
    plate_rgb = nuke.nodes.Expression(inputs=[mask], channel0="rgba.red", expr0="2*a + .8*(1-a)",
                                      channel1="rgba.green", expr1=".08*a + .75*(1-a)",
                                      channel2="rgba.blue", expr2=".04*a + .7*(1-a)")
    group = fba_edge_node.create()
    group.setInput(0, plate_rgb)
    group.setInput(1, mask)
    assert group.node("RGB")["number"].value() == 0
    assert group.node("Alpha")["number"].value() == 1
    group.node("FBA_NON_COMMERCIAL_TEST")["useGPUIfAvailable"].setValue(False)
    name = group.name()
    script = (directory / "FBA-NON-COMMERCIAL-TEST.nk").as_posix()
    nuke.scriptSaveAs(script)
    nuke.scriptClear()
    nuke.scriptOpen(script)
    group = nuke.toNode(name)
    assert "NON-COMMERCIAL TEST" in group["label"].value()
    assert group.metadata("exr/kyvenUsage") == fba_edge_node.NOTICE, group.metadata()
    results = []
    for mode in (0, 1):
        group["output_mode"].setValue(mode)
        path = (directory / f"FBA-NON-COMMERCIAL-TEST-{mode}.exr").as_posix()
        write = nuke.nodes.Write(inputs=[group], file=path, channels="rgba", file_type="exr")
        write["datatype"].setValue("32 bit float")
        write["raw"].setValue(True)
        write["metadata"].setValue("all metadata")
        nuke.execute(write, 1, 1)
        read = nuke.nodes.Read(file=path, raw=True)
        assert read.metadata("exr/kyvenUsage") == fba_edge_node.NOTICE
        assert (read.width(), read.height()) == (137, 91), (read.format(), group.input(0).format())
        for x in range(0, 137):
            alpha = read.sample("alpha", x+.5, 40.5)
            assert abs(alpha - group.input(1).sample("alpha", x+.5, 40.5)) < 1e-6
        assert abs(read.sample("red", 20.5, 40.5) - 2) < 1e-5
        results.append(read)
    premult, straight = results
    for x in (82.5, 85.5, 89.5, 94.5):
        for ch in ("red", "green", "blue"):
            assert abs(premult.sample(ch, x, 40.5) -
                       straight.sample(ch, x, 40.5) * straight.sample("alpha", x, 40.5)) < 1e-5
    assert abs(straight.sample("green", 85.5, 40.5) -
               group.input(0).sample("green", 85.5, 40.5)) > .01
    assert straight.sample("red", 94.5, 40.5) > .01
    nuke.scriptClear()
    print("FBA NON-COMMERCIAL TEST passed")

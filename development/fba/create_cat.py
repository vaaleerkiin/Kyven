"""Run with NukeX -t after exporting the local NON-COMMERCIAL TEST model."""
from pathlib import Path
from shutil import copyfile

import nuke

root = Path(__file__).resolve().parents[2]
directory = root / "models/fba-non-commercial-test"
directory.mkdir(parents=True, exist_ok=True)
file = directory / "FBA-NON-COMMERCIAL-TEST.cat"
node = nuke.nodes.CatFileCreator()
node["torchScriptFile"].setValue((root / ".runtime/fba/FBA-NON-COMMERCIAL-TEST.pt").as_posix())
node["catFile"].setValue(file.with_suffix(".building.cat").as_posix())
node["channelsIn"].setValue("rgba.red, rgba.green, rgba.blue, rgba.alpha")
node["channelsOut"].setValue("rgba.red, rgba.green, rgba.blue, rgba.alpha")
node["modelId"].setValue("FBA Edge Extend - NON-COMMERCIAL TEST - commercial use prohibited")
nuke.execute(node, 1, 1)
copyfile(root / ".runtime/fba/FBA-NON-COMMERCIAL-TEST.source-license.txt", directory / "FBA-source-LICENSE.txt")
copyfile(root / "docs/FBA_EDGE_TEST.md", directory / "NON-COMMERCIAL-TEST.md")
file.with_suffix(".building.cat").replace(file)

"""Cache contract checks executed by licensed Nuke in terminal mode."""
import os
import sys
import unittest
from pathlib import Path

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import tracking_maps_node as maps
from kyven_nuke import tracking_node as tracking


class TrackingCacheTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(nuke.GUI)
        nuke.scriptClear()
        self.folder = Path(os.environ["KYVEN_TRACKING_TEST"]) / self._testMethodName
        self.folder.mkdir()
        self.source = nuke.nodes.Constant()

    def tracker(self, factory=tracking.create_point_tracker):
        node = factory()
        node.setInput(0, self.source)
        node["range_mode"].setValue("Custom")
        for knob, value in (("first", 2), ("last", 3), ("reference", 2)):
            node[knob].setValue(value)
        return node

    def configure(self, node):
        node["cache_root"].setValue(self.folder.as_posix())
        node["track_name"].setValue("Shot A")

    def test_new_nodes_have_blank_folder(self):
        for factory in (tracking.create_point_tracker, tracking.create_planar_tracker,
                        maps.create_stmap_node, maps.create_track_to_map):
            with self.subTest(factory=factory.__name__):
                node = factory()
                self.assertEqual((node.knob("cache_root") or node["map_cache"]).value(), "")

    def test_blank_folder_actions_preserve_state(self):
        for factory in (tracking.create_point_tracker, tracking.create_planar_tracker):
            node = self.tracker(factory)
            for action in ("cache", "refresh", "load", "new_version"):
                with self.subTest(factory=factory.__name__, action=action):
                    with self.assertRaisesRegex(ValueError, "Choose a Cache Folder"):
                        tracking.invoke(node, action)
                    self.assertEqual(node["cache_version"].value(), "v001")
                    self.assertEqual(node["solution"].value(), "")
                    self.assertIn("Cache Folder", node["status"].value())
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_map_bake_requires_explicit_folder(self):
        node = maps.create_track_to_map()
        with self.assertRaisesRegex(ValueError, "Cache Folder"):
            maps._cache_folder(node, "mesh")

    def test_invalid_namespace_is_rejected(self):
        node = self.tracker()
        for knob, value in (("cache_root", "  "), ("track_name", ".."),
                            ("track_name", "shot/other"), ("cache_version", "../v001"),
                            ("cache_version", ""), ("cache_version", "v:2")):
            with self.subTest(knob=knob, value=value):
                self.configure(node)
                node["cache_version"].setValue("v001")
                node[knob].setValue(value)
                with self.assertRaises(ValueError):
                    tracking.cache_frames(node)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_cache_reuses_frames_and_repairs_missing_frame(self):
        node = self.tracker()
        self.configure(node)
        nuke.frame(7)
        writer = node.node("KyvenTrackSourceWrite")
        original = writer["file"].value()
        tracking.cache_frames(node)
        files = sorted((self.folder / "Shot A" / "v001").rglob("source/*.tif"))
        self.assertEqual([p.name for p in files], ["000002.tif", "000003.tif"])
        times = [p.stat().st_mtime_ns for p in files]
        tracking.cache_frames(node)
        self.assertEqual(times, [p.stat().st_mtime_ns for p in files])
        files[1].unlink()
        tracking.cache_frames(node)
        self.assertEqual(files[0].stat().st_mtime_ns, times[0])
        self.assertGreater(files[1].stat().st_size, 0)
        self.assertEqual(writer["file"].value(), original)
        self.assertEqual(nuke.frame(), 7)

    def test_new_version_skips_existing_directories(self):
        node = self.tracker()
        self.configure(node)
        prior = tracking._cache_path(node)
        prior.mkdir(parents=True)
        marker = prior / "existing.txt"
        marker.write_text("original")
        (prior.parent / "v002").mkdir()
        tracking.invoke(node, "new_version")
        self.assertEqual(tracking._cache_path(node), prior.parent / "v003")
        self.assertEqual(marker.read_text(), "original")

    def test_old_folder_and_blank_folder_survive_reload(self):
        saved = self.tracker()
        self.configure(saved)
        blank = self.tracker(tracking.create_planar_tracker)
        names = saved.name(), blank.name()
        script = self.folder / "layout.nk"
        nuke.scriptSaveAs(script.as_posix(), overwrite=True)
        nuke.scriptClear()
        nuke.scriptOpen(script.as_posix())
        saved, blank = map(nuke.toNode, names)
        for node in (saved, blank):
            tracking.upgrade_tracking_ui(node)
        self.assertEqual(tracking._cache_path(saved), self.folder / "Shot A" / "v001")
        self.assertEqual(blank["cache_root"].value(), "")


suite = unittest.defaultTestLoader.loadTestsFromTestCase(TrackingCacheTests)
if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
    raise RuntimeError("Terminal cache scenario failed")
print("KYVEN_TRACKING_CACHE_PASSED")

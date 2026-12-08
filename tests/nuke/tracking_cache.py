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

    def test_separate_inverse_bakes_append_to_the_version_root(self):
        node = maps.create_stmap_node()
        node["map_cache"].setValue(self.folder.as_posix())
        node["track_name"].setValue("Shot A")
        node["range_mode"].setValue("Custom")
        fmt = nuke.addFormat("64 48 0 0 64 48 1 KyvenInverseCacheTest")
        plate = nuke.nodes.Constant(format=fmt.name())
        uv = nuke.nodes.Expression(inputs=[plate], channel0="rgba.red", expr0="(x+0.5)/width",
                                   channel1="rgba.green", expr1="(y+0.5)/height",
                                   channel3="rgba.alpha", expr3="1")
        node.setInput(1, uv)
        root = self.folder / "Shot A" / "v001"
        for frame in (2, 1):
            for name in ("first", "last", "reference"):
                node[name].setValue(frame)
            read = maps.bake_inverse(node)
            self.assertEqual(Path(read["file"].value()), root / "inverse.%04d.exr")
        self.assertEqual([read[key].value() for key in ("first", "last")], [1, 2])
        self.assertEqual({p.name for p in root.iterdir()}, {"_kyven_work", "inverse.0001.exr", "inverse.0002.exr"})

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

    def test_live_occlusion_uses_alpha_and_updates_after_edit(self):
        for factory in (tracking.create_point_tracker, tracking.create_planar_tracker):
            node = self.tracker(factory)
            self.configure(node)
            node["track_name"].setValue(node.name())
            matte = nuke.nodes.Constant()
            matte["color"].setValue([1, 1, 1, 0])
            node.setInput(1, matte)
            for alpha in (0, 1):
                matte["color"].setValue(alpha, 3)
                tracking.cache_frames(node)
                path, = tracking._cache_path(node).rglob("occlusion/000002.tif")
                read = nuke.nodes.Read(file=path.as_posix(), raw=True)
                self.assertAlmostEqual(nuke.sample(read, "red", 20, 20), alpha)
                nuke.delete(read)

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

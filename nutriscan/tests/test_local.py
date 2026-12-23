"""Exercise local mode selection, artifact verification and archive contents offline."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from build_local import build
from fetch_models import Resource, prepare, resources


class LocalTest(unittest.TestCase):
    def test_profiles(self):
        cpu = list(resources(False))
        full = list(resources(True))
        self.assertEqual(
            {s.name for s in cpu},
            {"models/r_mask/config.json", "models/r_mask/best.pt", "joint_items/densities.json"},
        )
        self.assertLess(sum(s.size for s in cpu), 95_000_000)
        self.assertTrue(set(cpu).issubset(full))
        self.assertEqual(len({s.path for s in full}), len(full))
        self.assertEqual(
            {s.name for s in full if s.name.endswith(".pt")},
            {"models/r_mask/best.pt", "selected_weights/q_items_epoch_05.pt",
             "selected_weights/q_mask_epoch_13.pt"},
        )
        self.assertEqual(sum(s.name.endswith(".safetensors") for s in full), 4)

    def test_local_files_are_checked_before_use(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.pt"
            r = Resource("test", "tag", path.parent, path.name, 2, hashlib.sha256(b"ok").hexdigest())
            with patch("fetch_models.resources", return_value=[r]), patch("fetch_models.fetch") as net:
                with self.assertRaises(FileNotFoundError):
                    prepare(False, offline=True)
                path.write_bytes(b"ok")
                prepare(False)
                path.write_bytes(b"no")
                with self.assertRaises(ValueError):
                    prepare(False)
                self.assertEqual(path.read_bytes(), b"no")
                net.assert_not_called()

    def test_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local.zip"
            build(path)
            with ZipFile(path) as z:
                self.assertIsNone(z.testzip())
                entries = {n.removeprefix("NutriScan-Local/") for n in z.namelist()}
                self.assertEqual(len(entries), len(z.namelist()))
                self.assertTrue({
                    "README.txt", "start.py", "start-windows.bat", "start.command",
                    "nutriscan/weights_manifest.json", "nutriscan/static/index.html",
                    "docs/assets/meal-export.js", "docs/assets/mark.svg",
                    "cafe_study/holdout_results/demo_matched.csv",
                    "NutriScan_VLM/ingredient_qwen35/source_manifest.json",
                }.issubset(entries))
                for item in entries:
                    self.assertFalse(item.startswith(("/", ".")))
                    self.assertNotIn("..", Path(item).parts)
                    self.assertFalse(item.endswith((".pt", ".pth", ".onnx", ".safetensors")))
                tracked = APP.parent / "docs/files/NutriScan-Local.zip"
                if tracked.is_file():
                    with ZipFile(tracked) as old:
                        self.assertEqual(old.namelist(), z.namelist())
                        for name in z.namelist():
                            self.assertEqual(old.getinfo(name).CRC, z.getinfo(name).CRC, name)


if __name__ == "__main__":
    unittest.main()

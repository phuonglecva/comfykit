import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from scripts.character_sheet import (
    CORE, VIEWS, WORKFLOW, collect, digest, main, make_graph, select_views, write_json,
)


class CharacterSheetTests(unittest.TestCase):
    def test_presets_and_subset(self):
        self.assertEqual(len(select_views("core", None)), 12)
        self.assertEqual(len(select_views("full", None)), 18)
        self.assertEqual(select_views("core", ["front"]), ("front",))
        with self.assertRaises(ValueError):
            select_views("core", ["front", "front"])

    def test_graphs_use_same_original_and_stable_seeds(self):
        template = json.loads(WORKFLOW.read_text())
        original = json.dumps(template)
        args = argparse.Namespace(seed=42, steps=25, cfg=1, resolution=512,
                                  width=512, height=768, unet=None, clip=None, vae=None)
        front = make_graph(template, "source.png", "front", args, "test")
        side = make_graph(template, "source.png", "profile_left", args, "test")
        self.assertEqual(json.dumps(template), original)
        self.assertEqual(front["470"]["inputs"]["image"], "source.png")
        self.assertEqual(side["470"]["inputs"]["image"], "source.png")
        self.assertNotIn("475", side)
        self.assertEqual(side["459:458"]["inputs"]["seed"], 42 + list(VIEWS).index("profile_left"))
        self.assertIn("90-degree", side["459:474"]["inputs"]["prompt"])
        self.assertEqual(side["459:456"]["inputs"]["width"], 512)

    def test_dry_run_does_not_contact_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out / "original.png"
            Image.new("RGB", (32, 32)).save(source)
            with patch("scripts.character_sheet.ComfyClient") as client:
                self.assertEqual(main(["--image", str(source), "--output-dir", str(out),
                                       "--views", "front", "profile_left", "--dry-run"]), 0)
                client.return_value.preflight.assert_not_called()
                client.return_value.upload.assert_not_called()
                client.return_value.submit.assert_not_called()
            self.assertTrue((out / "dry_run/profile_left.json").is_file())
            self.assertFalse((out / "run.json").exists())

    def test_collect_skips_corrupt_image_and_writes_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            source = out / "source.png"
            Image.new("RGB", (32, 32)).save(source)
            shot = out / "views/front"
            shot.mkdir(parents=True)
            image = shot / "reference.png"
            Image.new("RGB", (32, 64)).save(image)
            write_json(shot / "result.json", {"prompt_id": "id", "sha256": digest(image)})
            config = {"name": "Linh An", "source_sha256": digest(source), "width": 32, "height": 64}
            self.assertIn("front", collect(out, source, config))
            self.assertTrue((out / "character_sheet.png").is_file())
            self.assertTrue(json.loads((out / "character.json").read_text())["identity_review_required"])
            image.write_bytes(b"bad")
            self.assertNotIn("front", collect(out, source, config))


if __name__ == "__main__":
    unittest.main()

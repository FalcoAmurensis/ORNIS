"""Native world asset import against temporary original sheets."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from Atlas.tools import import_world_assets as world


def fixture(path, mode):
    image = Image.new("RGBA", (128, 128))
    for i, box in enumerate(world.cells(image)):
        x, y, _, _ = box
        pen = ImageDraw.Draw(image)
        if mode == "tile":
            pen.rectangle(box, fill=(110 + i * 22, 80 + i * 7, 48, 255))
            pen.rectangle((x + 15, y + 6, x + 24, y + 30), fill=(70, 63, 32, 255))
        else:
            # Distinct foliage, but a constant stem shape offset separately
            # in each source panel to exercise the ground registration.
            x += 18 + i * 3
            pen.rectangle((x + 5, y + 12, x + 11, y + 55), fill="#5e4945")
            pen.rectangle(
                (x - 4, y + 4, x + 22, y + 19 + i * 2), fill=(76, 146 - i * 16, 73, 255)
            )
    image.save(path)


class WorldAssetTests(unittest.TestCase):
    def test_spec_and_visibility(self):
        catalog = world.read_catalog(world.SPEC)
        self.assertEqual(len(catalog), 49)
        self.assertEqual(
            sum(item["category"] == world.TILES for item in catalog.values()), 10
        )
        self.assertEqual(
            catalog["floating_petals"]["visibility"],
            dict.fromkeys(world.SEASONS, "hidden") | {"spring": "optional"},
        )
        self.assertEqual(catalog["object_snow"]["visibility"]["summer"], "hidden")
        self.assertEqual(catalog["hanging_nest"]["visibility"]["winter"], "hidden")
        self.assertEqual(catalog["cone"]["size"], [8, 8])

    def test_checkerboard_removed_and_snow_preserved(self):
        bg = np.full((40, 40, 4), 255, dtype="uint8")
        yy, xx = np.indices((40, 40))
        bg[(yy // 5 + xx // 5) % 2 == 0, :3] = 208
        im = Image.fromarray(bg)
        p = ImageDraw.Draw(im)
        p.rectangle((10, 10, 29, 29), fill="#595c64")
        p.rectangle((12, 12, 27, 27), fill="#ffffff")
        result = world.unmatte(im)
        self.assertEqual(result.getbbox(), (10, 10, 30, 30))
        self.assertEqual(result.getpixel((20, 20)), (255, 255, 255, 255))

    def test_bloom_companion_keeps_published_full_stage_and_root(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            src.mkdir()
            fixture(src / "cherry_tree.png", "tree")
            out = root / "export"
            first = world.run(src, out, partial=True)
            baseline = (
                (out / "atlas.png").read_bytes(),
                (out / "manifest.json").read_bytes(),
            )
            additional = root / "variation-source"
            additional.mkdir()
            fixture(additional / "cherry-bloom.png", "tree")
            result = world.run(src, out, partial=True, selects=["cherry_tree"])
            self.assertEqual(result, first)
            self.assertEqual(
                baseline,
                (
                    (out / "atlas.png").read_bytes(),
                    (out / "manifest.json").read_bytes(),
                ),
            )
            with (
                Image.open(out / "cherry-bloom.png") as sheet,
                Image.open(out / "sprites/cherry_tree.png") as original,
            ):
                w, h = result["assets"]["cherry_tree"]["size"]
                stages = [sheet.crop(b) for b in world.cells(sheet)]
                self.assertEqual(
                    stages[2].tobytes(), original.crop((0, 0, w, h)).tobytes()
                )
                self.assertEqual(
                    len({s.getchannel("A").getbbox()[3] for s in stages}), 1
                )
                self.assertEqual(sheet.size, (2 * w, 2 * h))

    def test_ground_anchors_hidden_and_deterministic_atlas(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            src.mkdir()
            out = root / "export"
            fixture(src / "short_grass.png", "tile")
            fixture(src / "broadleaf_tree.png", "tree")
            fixture(src / "floating_petals.png", "tree")
            initial = world.run(src, out, partial=True)
            files = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
            rerun = world.run(src, out, selects=["broadleaf_tree"], partial=True)
            self.assertEqual(initial, rerun)
            for f, data in files.items():
                self.assertEqual(f.read_bytes(), data)
            self.assertEqual(initial["assets"]["short_grass"]["anchor"], [0, 0])
            self.assertEqual(
                initial["assets"]["broadleaf_tree"]["sourceSha256"],
                hashlib.sha256((src / "broadleaf_tree.png").read_bytes()).hexdigest(),
            )
            with Image.open(out / "atlas.png") as atlas:
                for key, meta in initial["assets"].items():
                    w, h = meta["size"]
                    trunks = []
                    with Image.open(out / meta["sheet"]) as sheet:
                        for season, box in zip(world.SEASONS, world.cells(sheet)):
                            frame = sheet.crop(box)
                            x, y, rw, rh = meta["frames"][season]
                            self.assertEqual((rw, rh), (w, h))
                            self.assertEqual(
                                frame.tobytes(),
                                atlas.crop((x, y, x + w, y + h)).tobytes(),
                            )
                            alpha = np.asarray(frame)[:, :, 3]
                            self.assertFalse(((alpha != 255) & (alpha != 0)).any())
                            if meta["visibility"][season] == "hidden":
                                self.assertFalse(alpha.any())
                            elif key == "short_grass":
                                self.assertTrue((alpha == 255).all())
                            elif key == "broadleaf_tree":
                                row = np.flatnonzero((alpha > 0).any(axis=1))[-1]
                                trunks.append(
                                    (row, int(np.median(np.flatnonzero(alpha[row]))))
                                )
                        if trunks:
                            self.assertEqual(len(set(trunks)), 1)
            with self.assertRaisesRegex(ValueError, "Missing masters"):
                world.run(src, out)

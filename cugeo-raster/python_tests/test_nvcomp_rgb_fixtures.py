# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from osgeo import gdal


ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/nvcomp_rgb"
GENERATOR = ROOT / "scripts/generate_nvcomp_rgb_fixtures.py"


class RgbFixtureTests(unittest.TestCase):
    def run_check(self, directory):
        return subprocess.run(
            [sys.executable, str(GENERATOR), "--output", str(directory), "--check"],
            capture_output=True, text=True,
        )

    def test_checked_in_set_and_gdal_selections(self):
        manifest = json.loads((DATA / "SOURCE_MANIFEST.json").read_text())
        before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in DATA.iterdir() if path.is_file()}
        result = self.run_check(DATA)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(before, {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in DATA.iterdir() if path.is_file()})
        self.assertTrue(manifest["files"])
        self.assertEqual(manifest["files"], {name: before[name] for name in manifest["files"]})
        non_rgb = manifest["fixtures"]["gap_non_rgb"]["actual_ifd_tags"][0]
        self.assertEqual(non_rgb["262"], [8])
        self.assertEqual(non_rgb["277"], [3])
        self.assertEqual(non_rgb["284"], [1])
        self.assertEqual(non_rgb["317"], [2])
        self.assertNotIn("338", non_rgb)
        orientation = (DATA / manifest["fixtures"]["orientation2_rgb_p2"]["artifact"]).read_bytes()
        self.assertEqual(struct.unpack_from("<I", orientation, 4)[0] % 2, 0)
        gdal.UseExceptions()
        for name, fixture in manifest["fixtures"].items():
            if fixture.get("classification") != "positive":
                continue
            dataset = gdal.Open(str(DATA / fixture["artifact"]))
            for image in fixture["images"]:
                bands = [dataset.GetRasterBand(i) for i in (1, 2, 3)]
                if image["index"]:
                    bands = [band.GetOverview(image["index"] - 1) for band in bands]
                for label, selection in image["selections"].items():
                    if "raw" not in selection:
                        continue
                    raw = np.stack([band.ReadAsArray(*selection["window"]) for band in bands], axis=-1).tobytes()
                    with self.subTest(fixture=name, image=image["index"], window=label):
                        self.assertEqual(raw, (DATA / selection["raw"]).read_bytes())

    def test_corrupt_adler_fails_gdal(self):
        gdal.UseExceptions()
        manifest = json.loads((DATA / "SOURCE_MANIFEST.json").read_text())
        fixture = next(value for value in manifest["fixtures"].values()
                       if value.get("native_request_status") == 4)
        gdal.ErrorReset()
        dataset = gdal.Open(str(DATA / fixture["artifact"]))
        with self.assertRaises(RuntimeError):
            dataset.GetRasterBand(1).ReadAsArray(*fixture["window"])
        self.assertEqual({"category": gdal.GetLastErrorType(), "code": gdal.GetLastErrorNo()},
                         fixture["gdal_failure"])

    def test_gdal_reencoding_preserves_the_frozen_semantic_oracle(self):
        gdal.UseExceptions()
        with tempfile.TemporaryDirectory() as temporary:
            copied = pathlib.Path(temporary) / "nvcomp_rgb"
            shutil.copytree(DATA, copied)
            path = copied / "deflate_rgb_p2.tif"
            original = path.read_bytes()
            source = gdal.Open(str(path))
            replacement = copied / "reencoded.tif"
            created = gdal.GetDriverByName("GTiff").CreateCopy(str(replacement), source, options=[
                "COMPRESS=DEFLATE", "PREDICTOR=2", "PHOTOMETRIC=RGB", "INTERLEAVE=PIXEL",
                "ENDIANNESS=LITTLE", "BIGTIFF=NO", "TILED=YES", "BLOCKXSIZE=16",
                "BLOCKYSIZE=32", "ZLEVEL=1", "NUM_THREADS=1",
            ])
            created = None
            source = None
            replacement.replace(path)
            self.assertNotEqual(original, path.read_bytes())
            spec = importlib.util.spec_from_file_location("rgb_fixture_generator", GENERATOR)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            manifest_path = copied / "SOURCE_MANIFEST.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["fixtures"]["deflate_rgb_p2"]["actual_ifd_tags"] = module.ifds(path)
            manifest_path.write_text(json.dumps(manifest))
            stale_hash = self.run_check(copied)
            self.assertNotEqual(stale_hash.returncode, 0)
            self.assertIn("artifact hash differs", stale_hash.stderr)
            manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest))
            result = self.run_check(copied)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_comparison_rejects_pixel_hash_window_missing_and_empty(self):
        def change_pixel(directory):
            dataset = gdal.Open(str(directory / "deflate_rgb_p2.tif"), gdal.GA_Update)
            band = dataset.GetRasterBand(1)
            value = band.ReadAsArray(5, 3, 1, 1)
            band.WriteArray(value ^ np.uint8(1), 5, 3)
            dataset = None

        def change_unselected_sparse_pixel(directory):
            dataset = gdal.Open(str(directory / "deflate_rgb_p2_sparse.tif"), gdal.GA_Update)
            band = dataset.GetRasterBand(1)
            value = band.ReadAsArray(40, 40, 1, 1)
            band.WriteArray(value ^ np.uint8(1), 40, 40)
            dataset = None

        def edit_manifest(directory, change):
            path = directory / "SOURCE_MANIFEST.json"
            value = json.loads(path.read_text())
            change(value)
            path.write_text(json.dumps(value))

        def unknown_field_type(directory):
            path = directory / "gap_c1.tif"
            data = bytearray(path.read_bytes())
            ifd = struct.unpack_from("<I", data, 4)[0]
            struct.pack_into("<H", data, ifd + 2 + 2, 65000)
            path.write_bytes(data)

        controls = {
            "one changed sample": change_pixel,
            "unselected sparse sample": change_unselected_sparse_pixel,
            "missing artifact": lambda directory: (directory / "deflate_rgb_p1.tif").unlink(),
            "changed hash": lambda directory: edit_manifest(directory, lambda value:
                value["files"].__setitem__("deflate_rgb_p1.tif", "0" * 64)),
            "missing hash": lambda directory: edit_manifest(directory, lambda value:
                value["files"].pop("gap_c1.tif")),
            "missing raw": lambda directory: (directory / "deflate_rgb_p2_i0_odd.u8").unlink(),
            "changed window": lambda directory: edit_manifest(directory, lambda value:
                value["fixtures"]["deflate_rgb_p2"]["images"][0]["selections"]["odd"]["window"].__setitem__(0, 6)),
            "dropped fixture": lambda directory: edit_manifest(directory, lambda value:
                value["fixtures"].pop("gap_c1")),
            "dropped selection": lambda directory: edit_manifest(directory, lambda value:
                value["fixtures"]["deflate_rgb_p2"]["images"][0]["selections"].pop("odd")),
            "empty set": lambda directory: edit_manifest(directory, lambda value: value["fixtures"].clear()),
            "extra artifact": lambda directory: (directory / "extra.tif").write_bytes(b"extra"),
            "unknown TIFF field type": unknown_field_type,
            "adler artifact": lambda directory: (directory / "deflate_rgb_p2.tif").write_bytes(
                (directory / "deflate_rgb_p2_corrupt_adler.tif").read_bytes()),
        }
        for label, mutate in controls.items():
            with self.subTest(control=label), tempfile.TemporaryDirectory() as temporary:
                copied = pathlib.Path(temporary) / "nvcomp_rgb"
                shutil.copytree(DATA, copied)
                mutate(copied)
                result = self.run_check(copied)
                self.assertNotEqual(result.returncode, 0)
                if label == "one changed sample":
                    self.assertIn("pixel oracle differs", result.stderr)
                if label == "unselected sparse sample":
                    self.assertIn("sparse pixel oracle differs", result.stderr)
                if label == "unknown TIFF field type":
                    self.assertIn("unknown TIFF field type", result.stderr)


if __name__ == "__main__":
    unittest.main()

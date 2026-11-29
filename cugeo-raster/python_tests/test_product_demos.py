# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/product"
SCHEMA = json.loads((DEMO / "product-scorecard-v1.schema.json").read_text())


def load_scorecard_module():
    spec = importlib.util.spec_from_file_location("product_scorecard", DEMO / "_scorecard.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_tiff_demo_module():
    spec = importlib.util.spec_from_file_location("product_tiff_read", DEMO / "tiff_read.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    with mock.patch.object(sys, "path", [str(DEMO), *sys.path]):
        spec.loader.exec_module(module)
    return module


def load_sentinel_demo_module():
    spec = importlib.util.spec_from_file_location(
        "product_sentinel_affine", DEMO / "sentinel2_jp2_affine.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    with mock.patch.object(sys, "path", [str(DEMO), *sys.path]):
        spec.loader.exec_module(module)
    return module


class ProductDemoTest(unittest.TestCase):
    def test_real_native_capabilities_validate_and_unknown_keys_fail_closed(self):
        import jsonschema
        from cugeo.raster.diagnostics import capabilities
        scorecard = load_scorecard_module()
        card = scorecard.new_scorecard("tiff-read", support="supported", route="native")
        card["identity"]["native_capabilities"] = capabilities()
        self.assertIs(type(card["identity"]["native_capabilities"]["native_geolocation_cuda"]), bool)
        self.assertEqual(card["identity"]["native_capabilities"]["native_geolocation_cuda"],
                         card["identity"]["native_capabilities"]["cuda"])
        jsonschema.validate(card, SCHEMA)
        native = card["identity"]["native_capabilities"]
        physical = native["sentinel2_physical"]
        malformed = [None, False, [], {}, {**physical, "unknown_capability": True}]
        for field in ("explicit_optional_preparation", "core_cuda", "qualified"):
            malformed.append({key: value for key, value in physical.items() if key != field})
            malformed.extend({**physical, field: value} for value in (None, 0, "true"))
        for value in malformed:
            with self.subTest(sentinel2_physical=value):
                native["sentinel2_physical"] = value
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(card, SCHEMA)
        native["sentinel2_physical"] = physical
        jsonschema.validate(card, SCHEMA)
        card["identity"]["native_capabilities"]["unknown_capability"] = True
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(card, SCHEMA)

    def test_shared_scorecard_shape_covers_every_workflow(self):
        scorecard = load_scorecard_module()
        workflows = ("sentinel2-jp2-affine", "tiff-read", "rpc-dem-cupy")
        required = set(SCHEMA["required"])
        for workflow in workflows:
            card = scorecard.new_scorecard(
                workflow, support="experimental", route="test-route"
            )
            self.assertEqual(set(card), required)
            self.assertEqual(card["execution"]["fallback"], "none")
            self.assertIn("decoded_pixel_host_round_trip", card["execution"])
            self.assertEqual(
                set(card["timings_ns"]),
                set(SCHEMA["$defs"]["timings"]["required"]),
            )
            self.assertEqual(
                set(card["transfers_bytes"]),
                set(SCHEMA["$defs"]["transfers"]["required"]),
            )
            self.assertEqual(
                set(card["memory_bytes"]),
                set(SCHEMA["$defs"]["memory"]["required"]),
            )
            self.assertIsNone(card["memory_bytes"]["total_peak_host"])
            self.assertIsNone(card["memory_bytes"]["total_peak_device"])
            self.assertIn("cargo_lock_sha256", card["identity"]["build"])
            self.assertIn("worktree_dirty", card["identity"]["build"])
            json.dumps(card, allow_nan=False)

    def test_schema_closes_every_declared_object(self):
        def visit(value):
            if isinstance(value, dict):
                if value.get("type") == "object" and "properties" in value:
                    self.assertIs(value.get("additionalProperties"), False)
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(SCHEMA)

    def test_input_identity_and_file_output_are_deterministic(self):
        scorecard = load_scorecard_module()
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            source = root / "input.bin"
            output = root / "card.json"
            source.write_bytes(b"cugeo-raster")
            identity = scorecard.input_identity(source)
            self.assertEqual(identity["bytes"], 12)
            self.assertEqual(len(identity["sha256"]), 64)
            self.assertEqual(
                set(identity["profile"]),
                set(SCHEMA["$defs"]["inputProfile"]["required"]),
            )
            card = scorecard.new_scorecard(
                "tiff-read", support="supported", route="native-tiff-portable"
            )
            with mock.patch("sys.stdout", new=io.StringIO()) as stdout:
                scorecard.emit(card, str(output))
            self.assertEqual(json.loads(stdout.getvalue()), card)
            self.assertTrue(output.read_bytes().endswith(b"\n"))
            self.assertEqual(json.loads(output.read_text()), card)

    def test_nonfinite_nodata_is_typed_and_strict_json_safe(self):
        scorecard = load_scorecard_module()
        for value, kind in (
            (float("nan"), "nan"),
            ("NaN", "nan"),
            (float("inf"), "positive-infinity"),
            (float("-inf"), "negative-infinity"),
        ):
            self.assertEqual(scorecard.json_safe_nodata(value), {"kind": kind})
        card = scorecard.new_scorecard(
            "tiff-read", support="supported", route="native-tiff-portable"
        )
        identity = scorecard.input_identity(__file__, format_hint="classic-tiff")
        identity["profile"]["nodata"] = scorecard.json_safe_nodata(float("nan"))
        card["identity"]["inputs"] = [identity]
        for status in ("completed", "unavailable", "failed"):
            card["status"] = status
            with mock.patch("sys.stdout", new=io.StringIO()) as stdout:
                scorecard.emit(card, None)
            self.assertEqual(
                json.loads(stdout.getvalue())["identity"]["inputs"][0]["profile"]["nodata"],
                {"kind": "nan"},
            )
        try:
            import jsonschema
        except ImportError:
            pass
        else:
            jsonschema.validate(card, SCHEMA)

    def test_all_scripts_are_relocatable_cli_programs(self):
        for name in ("tiff_read.py", "sentinel2_jp2_affine.py", "rpc_dem_cupy.py"):
            result = subprocess.run(
                [sys.executable, str(DEMO / name), "--help"],
                cwd="/tmp",
                env={"PYTHONPATH": str(ROOT)},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--scorecard", result.stdout)

    def test_pending_product_routes_emit_unavailable_without_fallback(self):
        fixture = ROOT / "tests/data/sentinel2_bgr_10m_1001x1001.tif"
        commands = (
            [sys.executable, str(DEMO / "sentinel2_jp2_affine.py"), str(fixture)],
            [
                sys.executable,
                str(DEMO / "rpc_dem_cupy.py"),
                str(fixture),
                str(fixture),
                "--terrain-vertical-reference",
                "wgs84_ellipsoid",
                "--shape",
                "2",
                "2",
                "--transform",
                "0",
                "1",
                "0",
                "0",
                "0",
                "1",
                "--crs",
                "32631",
            ],
        )
        for command in commands:
            result = subprocess.run(
                command,
                cwd="/tmp",
                env=os.environ | {"PYTHONPATH": str(ROOT)},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            card = json.loads(result.stdout)
            self.assertEqual(card["status"], "unavailable")
            self.assertEqual(card["support"], "unavailable")
            self.assertEqual(card["execution"]["fallback"], "none")
            self.assertGreater(card["timings_ns"]["total"], 0)
            self.assertEqual(
                card["timings_ns"]["setup"], card["timings_ns"]["total"]
            )

    def test_numpy_tiff_demo_accepts_single_band_caller_output(self):
        import cugeo.raster

        try:
            cugeo.raster.diagnostics.capabilities()
        except ImportError as error:
            self.skipTest(f"native library is not built: {error}")
        fixture = ROOT / "tests/data/f1/tiff-classic-le-strip-u8-c1-none.tif"
        result = subprocess.run(
            [sys.executable, str(DEMO / "tiff_read.py"), str(fixture)],
            cwd="/tmp",
            env=os.environ | {"PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        card = json.loads(result.stdout)
        self.assertEqual(len(card["output"]["shape"]), 2)
        self.assertEqual(card["output"]["dtype"], "uint8")
        self.assertEqual(card["identity"]["inputs"][0]["profile"]["bands"], 1)
        self.assertGreaterEqual(
            card["timings_ns"]["total"], card["timings_ns"]["cold_execution"]
        )
        self.assertEqual(
            card["timings_ns"]["setup"],
            card["timings_ns"]["total"]
            - card["timings_ns"]["cold_execution"],
        )
        memory = card["memory_bytes"]
        self.assertIsNone(memory["total_peak_host"])
        self.assertIsNone(memory["total_peak_device"])
        self.assertIsNotNone(memory["planned_payload_arena_high_water"])
        self.assertIsNotNone(memory["retained_plan_requested"])
        self.assertIsInstance(memory["accounting"]["requested_bytes_exact"], bool)

    def test_completed_sentinel_demo_keeps_wait_unknown_and_setup_residual(self):
        demo = load_sentinel_demo_module()

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        runtime = types.SimpleNamespace(
            getDevice=lambda: 0,
            getDeviceProperties=lambda _: {"name": b"test-gpu", "uuid": "test"},
            driverGetVersion=lambda: 13010,
            runtimeGetVersion=lambda: 13010,
        )
        cupy = types.SimpleNamespace(
            __version__="test",
            cuda=types.SimpleNamespace(
                Stream=lambda **_: Stream(),
                runtime=runtime,
            ),
            empty=lambda shape, dtype: np.empty(shape, dtype=dtype),
        )
        info = types.SimpleNamespace(
            width=4,
            height=2,
            bands=1,
            dtype=types.SimpleNamespace(value="uint16"),
            storage_layout=types.SimpleNamespace(value="bip"),
            compression="jpeg2000",
            tiled=True,
            block_width=4,
            block_height=2,
            overview_count=0,
        )
        receipt = types.SimpleNamespace(
            storage_read_bytes=32,
            host_to_device_bytes=32,
            device_to_host_bytes=0,
            device_to_device_bytes=16,
            retained_host_bytes=32,
            intermediate_device_capacity_bytes=16,
            pinned_scratch_capacity_bytes=None,
            device_scratch_high_water_bytes=None,
            decoded_pixel_host_round_trip_bytes=0,
            wait_count=1,
        )
        dataset = mock.MagicMock()
        dataset.__enter__.return_value = dataset
        dataset.metadata.images = (info,)
        dataset.metadata.container = "jp2"
        dataset.nodata = None
        dataset.crs = None
        dataset.transform = None
        dataset.read.return_value = (None, receipt)
        emitted = []
        with tempfile.TemporaryDirectory() as directory:
            source = pathlib.Path(directory) / "source.jp2"
            source.write_bytes(b"synthetic-jp2")
            args = types.SimpleNamespace(source=str(source), scale=1.0, scorecard=None)
            with (
                mock.patch.object(demo, "arguments", return_value=args),
                mock.patch.object(
                    demo.cugeo.raster.diagnostics,
                    "capabilities",
                    return_value={"nvjpeg2k": True},
                ),
                mock.patch.object(demo.cugeo.raster, "open", return_value=dataset),
                mock.patch.object(demo, "_current_cuda_context", return_value=7),
                mock.patch.object(demo.dataclasses, "asdict", return_value={}),
                mock.patch.object(
                    demo, "emit", side_effect=lambda card, _: emitted.append(card)
                ),
                mock.patch.object(
                    demo.time,
                    "perf_counter_ns",
                    side_effect=(100, 200, 500, 700),
                ),
                mock.patch.dict(sys.modules, {"cupy": cupy}),
            ):
                status = demo.main()
                self.assertEqual(status, 0, emitted)
        card = emitted[0]
        self.assertEqual(card["status"], "completed")
        self.assertEqual(card["support"], "experimental")
        self.assertTrue(
            any("composed-affine evidence is limited to L1C" in item for item in card["limitations"])
        )
        self.assertEqual(card["timings_ns"]["cold_execution"], 300)
        self.assertIsNone(card["timings_ns"]["synchronization"])
        self.assertEqual(card["timings_ns"]["total"], 600)
        self.assertEqual(card["timings_ns"]["setup"], 300)

    def test_nvtiff_profile_uses_public_lowlevel_metadata_contract(self):
        demo = load_tiff_demo_module()
        source_info = {
            "bigtiff": False,
            "epsg": 32631,
            "transform": [100, 10, 0, 200, 0, -10],
            "nodata": "NaN",
        }
        info = {
            "width": 11,
            "height": 7,
            "bands": 3,
            "dtype": "uint16",
            "planar_configuration": "contiguous",
            "compression": 8,
            "compression_name": "deflate",
            "tiled": False,
            "tile_width": None,
            "tile_height": None,
            "rows_per_strip": 4,
            "sub_ifd_count": 2,
        }
        profile = demo._lowlevel_tiff_profile(source_info, info, (1, 2, 3, 4))
        self.assertEqual(profile["format"], "classic-tiff")
        self.assertEqual(profile["compression"], "deflate")
        self.assertEqual(profile["block_width"], 11)
        self.assertEqual(profile["block_height"], 4)
        self.assertEqual(profile["overviews"], 2)
        self.assertEqual(profile["crs"], "EPSG:32631")
        self.assertEqual(profile["transform"], [100.0, 10.0, 0.0, 200.0, 0.0, -10.0])
        self.assertEqual(profile["nodata"], {"kind": "nan"})
        self.assertEqual(profile["window"], [1, 2, 3, 4])
        source_info["bigtiff"] = True
        self.assertEqual(
            demo._lowlevel_tiff_profile(source_info, info, (1, 2, 3, 4))["format"],
            "bigtiff",
        )

    def test_emitted_cards_validate_against_json_schema_when_available(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed")
        scorecard = load_scorecard_module()
        for workflow in ("sentinel2-jp2-affine", "tiff-read", "rpc-dem-cupy"):
            card = scorecard.new_scorecard(
                workflow, support="unavailable", route="test-route"
            )
            jsonschema.validate(card, SCHEMA)

    def test_distribution_contract_tracks_demo_bundle(self):
        manifest = (ROOT / "MANIFEST.in").read_text()
        production = (ROOT / "config/production-build.txt").read_text()
        self.assertIn("recursive-include examples/product *.py *.json", manifest)
        self.assertIn("examples/product", production)
        self.assertIn("docs/product-demos.md", production)
        wheel_test = (ROOT / "tools/test-wheel.sh").read_text()
        self.assertIn('tar -xzf "$sdist" -C "$source_dir"', wheel_test)
        self.assertNotIn('cp -R "$repo_dir/examples/product"', wheel_test)

    def test_scripts_do_not_swallow_process_control_exceptions(self):
        for path in DEMO.glob("*.py"):
            self.assertNotIn("except BaseException", path.read_text(), path.name)


if __name__ == "__main__":
    unittest.main()

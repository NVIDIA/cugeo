# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import pathlib
import tempfile
import unittest
import zipfile


ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools/rmm_wheel_qualification.py"
SPEC = importlib.util.spec_from_file_location("rmm_wheel_qualification", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


class RmmWheelQualificationTests(unittest.TestCase):
    def make_wheel(self, root: pathlib.Path, extra_shared_object: bool = False):
        rmm = root / "rmm"
        (rmm / "librmm/lib64").mkdir(parents=True)
        (rmm / "rapids_logger/lib64").mkdir(parents=True)
        (rmm / "librmm/lib64/librmm.so").write_bytes(b"rmm")
        (rmm / "rapids_logger/lib64/librapids_logger.so").write_bytes(b"logger")
        built = root / "libcugeo_raster.so"
        built.write_bytes(b"cugeo-raster")
        tag = TOOL.normalized_platform_tag()
        wheel = root / f"cugeo-raster-0.1.0-cp312-cp312-{tag}.whl"
        members = {
            "cugeo/raster/libcugeo_raster.so": b"cugeo-raster",
            "cugeo/raster/librmm.so": b"rmm",
            "cugeo/raster/librapids_logger.so": b"logger",
            "cugeo-raster-0.1.0.dist-info/WHEEL": (
                f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp312-cp312-{tag}\n"
            ).encode(),
        }
        if extra_shared_object:
            members["cugeo/raster/libforeign.so.9"] = b"foreign"
        with zipfile.ZipFile(wheel, "w") as archive:
            for name, value in members.items():
                archive.writestr(name, value)
        return wheel, rmm, built

    def test_archive_requires_exact_platform_inventory_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            wheel, rmm, built = self.make_wheel(root)
            report = TOOL.inspect_wheel(wheel, rmm, built)
            self.assertEqual(report["platform_tag"], TOOL.normalized_platform_tag())
            self.assertEqual(
                set(report["shared_objects"]), TOOL.EXPECTED_SHARED_OBJECTS
            )
            (rmm / "librmm/lib64/librmm.so").write_bytes(b"changed")
            with self.assertRaisesRegex(TOOL.QualificationError, "byte-for-byte"):
                TOOL.inspect_wheel(wheel, rmm, built)

    def test_archive_rejects_extra_shared_object_and_any_tag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            wheel, rmm, built = self.make_wheel(root, extra_shared_object=True)
            with self.assertRaisesRegex(TOOL.QualificationError, "inventory differs"):
                TOOL.inspect_wheel(wheel, rmm, built)
            any_wheel = root / "cugeo-raster-0.1.0-py3-none-any.whl"
            any_wheel.touch()
            with self.assertRaisesRegex(TOOL.QualificationError, "platform tag"):
                TOOL.wheel_filename_tags(any_wheel)

    def test_build_environment_enables_only_rmm(self):
        previous = os.environ.copy()
        try:
            for name in TOOL.OPTIONAL_BUILD_SWITCHES:
                os.environ[name] = "1"
            os.environ["CARGO_TARGET_DIR"] = "/must/not/leak"
            environment = TOOL.qualification_environment(pathlib.Path("/rmm"))
        finally:
            os.environ.clear()
            os.environ.update(previous)
        self.assertEqual(environment["CUGEO_RASTER_BUILD_RMM"], "1")
        self.assertEqual(environment["RMM_ROOT"], "/rmm")
        self.assertNotIn("CARGO_TARGET_DIR", environment)
        for name in TOOL.OPTIONAL_BUILD_SWITCHES:
            if name != "CUGEO_RASTER_BUILD_RMM":
                self.assertNotIn(name, environment)

    def test_ldd_requires_both_dependencies_from_installed_wheel(self):
        with tempfile.TemporaryDirectory() as directory:
            install = pathlib.Path(directory)
            package = install / "cugeo" / "raster"
            package.mkdir(parents=True)
            rmm = package / "librmm.so"
            logger = package / "librapids_logger.so"
            rmm.touch()
            logger.touch()
            transcript = (
                f"librmm.so => {rmm} (0x1)\nlibrapids_logger.so => {logger} (0x2)\n"
            )
            resolutions = TOOL.parse_ldd_resolutions(transcript, install)
            self.assertEqual(pathlib.Path(resolutions["librmm.so"]), rmm)
            with self.assertRaisesRegex(TOOL.QualificationError, "outside"):
                TOOL.parse_ldd_resolutions(
                    transcript.replace(str(logger), "/foreign/librapids_logger.so"),
                    install,
                )
            with self.assertRaisesRegex(TOOL.QualificationError, "unresolved"):
                TOOL.parse_ldd_resolutions("librmm.so => not found\n", install)


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public ctypes layouts are checked independently of product feature selection."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CtypesMirrors(unittest.TestCase):
    def test_owned_extension_mirrors_fail_closed_in_every_package_profile(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory in ("config", "include", "cugeo", "extensions", "tests/abi"):
                shutil.copytree(ROOT / directory, root / directory,
                                ignore=shutil.ignore_patterns("__pycache__"))
            mirror = root / "extensions/sentinel2/python/_surface_geometry.py"
            original = mirror.read_text()
            declaration = "class _Options(ct.Structure):\n"
            self.assertEqual(original.count(declaration), 1)
            bindings = json.loads((root / "tests/abi/mirrors.json").read_text())
            count = sum(len(value["ctypes"]) for value in bindings.values())
            for profile in (None, "all", "none"):
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                           CUGEO_RASTER_LIBRARY=str(root / "missing-raster.so"),
                           CUGEO_PROJ_LIBRARY=str(root / "missing-proj.so"))
                env.pop("CUGEO_RASTER_BUILD_EXTENSIONS", None)
                if profile is not None:
                    env["CUGEO_RASTER_BUILD_EXTENSIONS"] = profile
                controls = (
                    ("baseline", original, 0),
                    ("missing", original.replace(declaration, "class _MissingOptions(ct.Structure):\n"), 1),
                    ("layout", original.replace(declaration, declaration + "    _pack_ = 1\n"), 1),
                    ("restored", original, 0),
                )
                for control, source, expected in controls:
                    with self.subTest(profile=profile, control=control):
                        mirror.write_text(source)
                        result = subprocess.run([
                            sys.executable, str(ROOT / "tests/abi/inspect_header.py"), "mirror-check",
                            str(root / "include/cugeo/raster/raster.h"),
                        ], env=env, capture_output=True, text=True)
                        output = result.stdout + result.stderr
                        self.assertEqual(result.returncode, expected, output)
                        if expected == 0:
                            self.assertIn(f"ctypes layouts passed: {count} mirrors", output)
                        else:
                            self.assertIn("_Options", output)
                            if control == "layout":
                                self.assertIn("C layout", output)


if __name__ == "__main__":
    unittest.main()

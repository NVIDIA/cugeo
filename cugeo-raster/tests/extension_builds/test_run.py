# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controls for the reused wheel staging campaign."""

import io
from pathlib import Path
import tarfile
from unittest.mock import patch
from tests.extension_builds import run
import json
import os
import subprocess
import sys
import tempfile
import unittest
import venv

from setuptools import Distribution
from setuptools.command.build_py import build_py

from tests.extension_builds.run import Campaign, CONTRACT, ROOT, Rejected


IMPORT_PROBE = """
import ctypes
import json
from pathlib import Path
import sys
from python_tests.product_origin import assert_raster_python_origin
import cugeo.raster as raster
from cugeo.raster.io import sentinel2
from cugeo.raster.io import sentinel2 as _catalog
from cugeo.raster.extensions.sentinel2 import surface_reflectance
from cugeo.raster.io import _chips
from scripts import dtype_model
assert_raster_python_origin()
assert ctypes.sizeof(_catalog._AssetDescriptorV1) > 0
assert Path('tests/data/jpeg2000/geojp2_u8_c1.jp2').is_file()
assert Path('tests/jpeg2000_failure_boundary.cpp').is_file()
assert Path('include/cugeo/raster/raster.h').is_file()
assert Path('../cugeo-geometry/tools/gpu_run').is_file()
assert 'cupy' not in sys.modules
assert not any(name in Path('/proc/self/maps').read_text() for name in
               ('libcuda.so', 'libcugeo_raster.so', 'libcugeo_proj.so'))
print(json.dumps({module.__name__: module.__file__ for module in
                 (raster, sentinel2, _catalog, surface_reflectance, _chips, dtype_model)}))
"""


class StagingControls(unittest.TestCase):
    def test_installed_python_owns_mirrors_while_support_keeps_native_fixture_paths(self):
        for selection in ("none", "all"):
            with self.subTest(selection=selection):
                self.check_installed_python(selection)

    def check_installed_python(self, selection):
        with tempfile.TemporaryDirectory() as directory:
            campaign = object.__new__(Campaign)
            campaign.work = Path(directory)
            prefix = campaign.work / f"python-{selection}"
            venv.EnvBuilder().create(prefix)
            python = prefix / "bin/python"
            site = next((prefix / "lib").glob("python*/site-packages"))
            references = [path for path in sys.path if Path(path).is_dir()
                          and (path.endswith(("site-packages", "dist-packages")) or any(Path(path).glob("*.dist-info")))]
            (site / "references.pth").write_text("\n".join(references) + "\n")
            mapping = dict(item.split("@") for item in CONTRACT["package.python"].split(";"))
            distribution = Distribution({"packages": list(mapping), "include_package_data": False,
                                         "package_dir": {name: str(ROOT / source) for name, source in mapping.items()}})
            distribution.script_name = str(ROOT / "setup.py")
            builder = build_py(distribution)
            builder.build_lib = str(site)
            builder.ensure_finalized()
            builder.run()
            support, env = campaign.python_test_environment(prefix, python, site,
                dict(os.environ, PYTHON=sys.executable, PYTHONPATH=str(ROOT), LD_LIBRARY_PATH="/caller/runtime"))
            self.assertEqual(env["PYTHON"], str(python))
            self.assertEqual(env["CUGEO_RASTER_LIBRARY"], str(site / "cugeo/raster/libcugeo_raster.so"))
            self.assertEqual(env["CUGEO_PROJ_LIBRARY"], str(site / "cugeo/proj/libcugeo_proj.so"))
            self.assertEqual(env["LD_LIBRARY_PATH"].split(":"),
                             [str(site / "cugeo/raster"), str(site / "cugeo/proj"), "/caller/runtime"])
            self.assertFalse((support / "cugeo").exists())
            self.assertEqual((support / "tools/test-jpeg2000-masks-cuda.sh").read_bytes(),
                             (ROOT / "tools/test-jpeg2000-masks-cuda.sh").read_bytes())
            mirror = site / "cugeo/raster/io/sentinel2.py"
            source = mirror.read_bytes()
            for state in ("baseline", "missing-mirror", "wrong-origin", "missing-origin",
                          "wrong-reader-origin", "missing-reader-origin", "restored"):
                with self.subTest(state=state):
                    mirror.write_bytes(source)
                    chosen = env.copy()
                    if state == "missing-mirror":
                        mirror.unlink()
                    if state == "wrong-origin":
                        chosen["CUGEO_RASTER_TEST_PYTHON_ROOT"] = str(ROOT)
                    if state == "missing-origin":
                        chosen.pop("CUGEO_RASTER_TEST_PYTHON_ROOT", None)
                    if state == "wrong-reader-origin":
                        chosen["EXPECTED_READER_ROOT"] = str(ROOT)
                    if state == "missing-reader-origin":
                        chosen.pop("EXPECTED_READER_ROOT", None)
                    for isolated in (False, True):
                        with self.subTest(isolated=isolated):
                            options = ["-I"] if isolated else []
                            program = (f"import sys; sys.path.insert(0, {str(support)!r})\n" if isolated else "") + IMPORT_PROBE
                            if state in ("wrong-reader-origin", "missing-reader-origin"):
                                program += ("\nfrom python_tests.test_jpeg2000_iterator_budget import runtime_guard\n"
                                            "runtime_guard()\n")
                            result = subprocess.run([env["PYTHON"], *options, "-c", program], cwd=support, env=chosen,
                                                    capture_output=True, text=True)
                            self.assertEqual(result.returncode, int(state not in ("baseline", "restored")),
                                             result.stdout + result.stderr)
                            if result.returncode == 0:
                                origins = json.loads(result.stdout)
                                for name, origin in origins.items():
                                    expected = ROOT if name.startswith("scripts.") else site
                                    self.assertTrue(Path(origin).resolve().is_relative_to(expected), origins)
                                self.assertTrue(Path(origins["cugeo.raster.io._chips"]).resolve().is_relative_to(
                                    Path(chosen["EXPECTED_READER_ROOT"]).resolve()), origins)
                            elif state == "missing-mirror":
                                self.assertIn("cugeo.raster.io.sentinel2", result.stderr)
                            elif state == "wrong-origin":
                                self.assertIn("foreign Raster Python module", result.stderr)
                            elif state == "missing-origin":
                                self.assertIn("installed Python origin root is required", result.stderr)
                            else:
                                self.assertIn("wrong ordinary Python source", result.stderr)
            mirror.write_bytes(source)

    def test_poison_requires_real_staging_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            campaign = object.__new__(Campaign)
            campaign.poisoned_staging = []
            with self.assertRaises(Rejected):
                campaign.poison_staging(source)
            (source / "build").mkdir()
            (source / "build/lib-file").write_bytes(b"not a directory")
            with self.assertRaises(Rejected):
                campaign.poison_staging(source)
            for name in ("lib", "lib.platform"):
                (source / "build" / name).mkdir()
            campaign.poison_staging(source)
            [record] = campaign.poisoned_staging
            self.assertEqual(record["directories"], 2)
            self.assertEqual(record["file_count"], 6)
            self.assertEqual(len(record["files"]), 6)
            for relative in record["files"]:
                self.assertTrue((source / relative).read_bytes())


class ArchiveControls(unittest.TestCase):
    files = {
        "extensions/sentinel2/physical/native/lib.rs": b"native source",
        "extensions/sentinel2/physical/native/Cargo.toml.in": b"native build template",
        "extensions/sentinel2/physical/native/math/ERFA-LICENSE": b"ERFA notice",
        "extensions/sentinel2/physical/LICENSE": b"module license",
        "extensions/sentinel2/physical/NOTICE": b"module attribution",
        "extensions/sentinel2/physical/README.md": b"component instructions",
        "include/cugeo/raster/detail/terrain_ray.cuh": b"shared terrain header",
        "tools/build-sentinel2-physical.py": b"artifact build owner",
    }

    def archive(self, root, *, omitted=None, changed=None):
        path = root / "source.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name, content in self.files.items():
                if name == omitted:
                    continue
                payload = content if name != changed else b"different input"
                member = tarfile.TarInfo("package/" + name)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
        return path

    def test_build_inputs_survive_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in self.files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            with patch.multiple(run, ROOT=root, CONTRACT={"package.source": "extensions;include;tools/build-sentinel2-physical.py"}):
                self.assertGreater(run.validate_archive(self.archive(root)), 0)
                for name in self.files:
                    with self.subTest(omitted=name), self.assertRaises(Rejected):
                        run.validate_archive(self.archive(root, omitted=name))
                self.assertGreater(run.validate_archive(self.archive(root)), 0)

    def test_changed_build_inputs_are_rejected_and_restored(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in self.files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            with patch.multiple(run, ROOT=root, CONTRACT={"package.source": "extensions;include;tools/build-sentinel2-physical.py"}):
                for name in self.files:
                    with self.subTest(changed=name), self.assertRaises(Rejected):
                        run.validate_archive(self.archive(root, changed=name))
                self.assertGreater(run.validate_archive(self.archive(root)), 0)


if __name__ == "__main__":
    unittest.main()

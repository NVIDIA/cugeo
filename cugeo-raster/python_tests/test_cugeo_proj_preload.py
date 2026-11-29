# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Projection preloads stay local in the host RPC-grid path (merge tier).

The default host build checks NEEDED resolution without
LD_LIBRARY_PATH. With pyproj installed, both import orders compare transforms
to a pyproj-only process and check normal shutdown.
"""

import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import unittest

from cugeo.raster._ffi import library

ROOT = pathlib.Path(__file__).resolve().parents[1]

_CHILD = """
import pathlib
from cugeo.raster import diagnostics
diagnostics.capabilities()
for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
    fields = line.split(maxsplit=5)
    if len(fields) == 6 and pathlib.Path(fields[5]).name.startswith("libcugeo_proj"):
        print(fields[5])
"""

_PYPROJ_TRANSFORM = """
from pyproj import Transformer
result = Transformer.from_crs(32619, 4326, always_xy=True).transform(300000, 4700000)
"""

_RPC_GRID = """
import cugeo.raster
from python_tests.test_rpc import identity_rpc_values
with cugeo.raster.lowlevel.RpcModel.from_geotiff(identity_rpc_values()) as model:
    grid = cugeo.raster.plan_rpc_grid(model, source_shape=(100, 100))
assert grid.crs.to_epsg() == 32632
"""

_LOCAL_SYMBOLS = """
import ctypes
try:
    ctypes.CDLL(None).proj_context_create
except AttributeError:
    pass
else:
    raise AssertionError("raster exposed PROJ symbols globally")
"""


def _needed(path: pathlib.Path) -> set[str]:
    readelf = shutil.which("readelf")
    if readelf is None:
        raise unittest.SkipTest("readelf is not on PATH")
    output = subprocess.run(
        [readelf, "-d", str(path)], check=True, capture_output=True, text=True
    ).stdout
    return {
        line.split("[", 1)[1].split("]", 1)[0]
        for line in output.splitlines()
        if "(NEEDED)" in line
    }


class CugeoProjPreloadTest(unittest.TestCase):
    def setUp(self):
        from cugeo.proj import native_library_path
        self.raster = raster = library._library_path()
        self.proj = native_library_path().resolve()
        environment = dict(os.environ)
        environment.pop("LD_LIBRARY_PATH", None)
        environment["CUGEO_RASTER_LIBRARY"] = str(raster)
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(ROOT), environment.get("PYTHONPATH")))
        )
        self.environment = environment

    def run_child(self, source):
        completed = subprocess.run(
            [sys.executable, "-c", source],
            check=False,
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout

    def test_preloaded_cugeo_proj_satisfies_needed_entry(self):
        self.assertIn("libcugeo_proj.so", _needed(self.raster))
        output = self.run_child(_CHILD)
        mapped = {pathlib.Path(line).resolve() for line in output.splitlines()}
        self.assertEqual(mapped, {self.proj})

    def test_rpc_grid_keeps_projection_symbols_local(self):
        self.run_child(_RPC_GRID + _LOCAL_SYMBOLS)

    def test_unloadable_optional_nvcomp_leaves_host_runtime_usable(self):
        self.run_child("""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from osgeo import gdal
import cugeo.raster
from cugeo.raster import diagnostics

os.environ.pop('CUGEO_RASTER_NVCOMP_LIBRARY', None)
with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / 'lib64').mkdir()
    (root / 'lib64' / 'libnvcomp.so.6').touch()
    package = SimpleNamespace(submodule_search_locations=[str(root)])
    with patch('cugeo.raster._ffi.library.importlib.util.find_spec', return_value=package):
        assert diagnostics.capabilities()['cugeo_proj']
        path = root / 'image.tif'
        expected = np.array([[1, 4, 9], [16, 25, 36]], dtype=np.uint16)
        image = gdal.GetDriverByName('GTiff').Create(str(path), 3, 2, 1, gdal.GDT_UInt16)
        image.GetRasterBand(1).WriteArray(expected)
        image = None
        with cugeo.raster.open(path) as source:
            actual = source.read(out=np.empty((1, 2, 3), dtype=np.uint16))
        np.testing.assert_array_equal(actual[0], expected)
""")

    def test_pyproj_transform_and_shutdown_in_both_import_orders(self):
        if importlib.util.find_spec("pyproj") is None:
            self.skipTest("pyproj is not installed")
        emit = "\nimport json\nprint(json.dumps(result))\n"
        expected = json.loads(self.run_child(_PYPROJ_TRANSFORM + emit))
        raster = _RPC_GRID
        for order in ("raster-first", "pyproj-first"):
            with self.subTest(order=order):
                source = (
                    raster + _PYPROJ_TRANSFORM
                    if order == "raster-first"
                    else _PYPROJ_TRANSFORM + raster + _PYPROJ_TRANSFORM
                )
                actual = json.loads(self.run_child(source + emit))
                for value, reference in zip(actual, expected, strict=True):
                    self.assertAlmostEqual(value, reference, delta=1e-10)


if __name__ == "__main__":
    unittest.main()

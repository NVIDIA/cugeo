# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand retained ordinary TIFF source/window ownership against GDAL bytes."""
from cugeo.raster.windows import Window as RasterWindow
from cugeo.raster.enums import Resampling as RasterResampling

import ctypes as ct
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from cugeo.raster import io, _read_geometry, CugeoRasterError
from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared

CORPUS = Path(__file__).resolve().parents[1] / "tests/data/tiff_cuda_masks"


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_MASKS_CUDA") == "1",
                     "on-demand CUDA mask source suite")
class TiffSourceCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("requested CUDA suite has no device")
        manifest = json.loads((CORPUS / "oracles.json").read_text())
        if manifest["producer"] != "GDAL 3.8.4":
            raise RuntimeError("unexpected TIFF source oracle")
        cls.cases = manifest["cases"]

    def _execute(self, prepared, expected, stream, release, *, failed_close=False, close_prepared=True):
        cp = self.cp
        bands, height, width = expected.shape
        s = prepared._receipt.scratch
        scratch = (cp.empty((s.height, s.width, s.bands), dtype="uint16").transpose(2, 0, 1)
                   if s.extent_bytes else None)
        backing = cp.full((height, width + 2, bands), 197, dtype="uint16")
        destination = backing[:, 1:-1].transpose(2, 0, 1)
        status = cp.full(height * width, 197, dtype="uint8")
        execution = prepared.enqueue(scratch, destination, status)
        completed = False
        try:
            if failed_close:
                boundary = ct.CDLL(os.environ["CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY"])
                boundary.cugeo_test_nvtiff_close_failure.argtypes = [ct.c_uint]
                boundary.cugeo_test_nvtiff_close_failure.restype = None
                boundary.cugeo_test_nvtiff_close_failure(1)
                try:
                    with self.assertRaises(CugeoRasterError) as caught:
                        execution.close()
                    self.assertEqual(caught.exception.code, 6)
                    self.assertTrue(execution._handle)
                finally:
                    boundary.cugeo_test_nvtiff_close_failure(0)
            release()
            if close_prepared:
                prepared.close()
            execution.wait()
            np.testing.assert_array_equal(cp.asnumpy(destination), expected)
            np.testing.assert_array_equal(cp.asnumpy(backing[:, (0, -1)]), 197)
            completed = True
        finally:
            execution.close()
            if close_prepared or not completed:
                prepared.close()

    def test_replacement_unlink_refresh_and_cached_source_release(self):
        for original, replacement in (("internal_uncompressed_c3", "replacement_c3"),
                                      ("external_shared_strip_none", "external_replacement_shared_strip_none")):
            with self.subTest(source=original):
                self._check_replacement(original, replacement)

    def _check_replacement(self, source_name, replacement_name):
        cp = self.cp
        original, replacement = (self.cases[name] for name in (source_name, replacement_name))
        def pixels(case):
            return np.stack([np.frombuffer(bytes.fromhex(p), dtype="<u2").reshape(case["shape"][1:])
                             for p in case["pixels_hex"]])
        old, new = pixels(original), pixels(replacement)
        masks = np.stack([np.frombuffer(bytes.fromhex(p), dtype="uint8").reshape(original["shape"][1:])
                          for p in original["band_masks_hex"]])
        self.assertFalse(np.array_equal(old, new))
        for cache_bytes in (0, 8192):
            for replace in (False, True):
                with self.subTest(cache=cache_bytes, replace=replace), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "source.tif"
                    shutil.copyfile(CORPUS / (source_name + ".tif"), path)
                    sidecar = Path(str(path) + ".msk")
                    fixture_sidecar = CORPUS / (source_name + ".tif.msk")
                    if fixture_sidecar.exists():
                        shutil.copyfile(fixture_sidecar, sidecar)
                    with io.open(path, cache_bytes=cache_bytes) as reader, cp.cuda.Stream(non_blocking=True) as stream:
                        # Resolve explicit source validity independently of pixel values.
                        actual_masks = np.empty_like(masks)
                        reader.read_masks(out=actual_masks)
                        np.testing.assert_array_equal(actual_masks, masks)
                        path.unlink()
                        if sidecar.exists():
                            sidecar.unlink()
                        fresh = None
                        if replace:
                            shutil.copyfile(CORPUS / (replacement_name + ".tif"), path)
                            replacement_sidecar = CORPUS / (replacement_name + ".tif.msk")
                            if replacement_sidecar.exists():
                                shutil.copyfile(replacement_sidecar, sidecar)
                            fresh = reader._source.reopen()
                        try:
                            geometry = _read_geometry.request(RasterWindow(0, 0, old.shape[2], old.shape[1]),
                                reader.metadata.images[0], None, boundless=False, fill_value=None)
                            prepared = _TiffWindowPrepared(reader._source, geometry, RasterResampling.nearest, stream)
                            reader.read_masks(out=actual_masks)
                            np.testing.assert_array_equal(actual_masks, masks)
                            reader.close()
                            self._execute(prepared, old, stream, lambda: None, failed_close=replace, close_prepared=False)
                            self._execute(prepared, old, stream, lambda: None)
                            if fresh is not None:
                                prepared = _TiffWindowPrepared(fresh, geometry, RasterResampling.nearest, stream)
                                path.unlink()
                                if sidecar.exists():
                                    sidecar.unlink()
                                self._execute(prepared, new, stream, fresh.close)
                        finally:
                            if fresh is not None:
                                fresh.close()

    def test_outside_retains_source_without_decoder_through_execution(self):
        cp = self.cp
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "outside.tif"
            shutil.copyfile(CORPUS / "internal_uncompressed_c3.tif", path)
            reader = io.open(path)
            identity = path.stat()
            def source_is_open():
                for fd in Path("/proc/self/fd").iterdir():
                    try:
                        value = fd.stat()
                    except FileNotFoundError:
                        continue
                    if (value.st_dev, value.st_ino) == (identity.st_dev, identity.st_ino):
                        return True
                return False
            with cp.cuda.Stream(non_blocking=True) as stream:
                geometry = _read_geometry.request(RasterWindow(1000, 1000, 5, 3), reader.metadata.images[0],
                    None, boundless=True, fill_value=None)
                prepared = _TiffWindowPrepared(reader._source, geometry, RasterResampling.nearest, stream)
                self.assertFalse(prepared._receipt.decode_required)
                self.assertEqual(prepared._receipt.scratch.extent_bytes, 0)
                reader.close()
                path.unlink()
                self.assertTrue(source_is_open())
                def release():
                    prepared.close()
                    # Source lifetime covers the independent returned execution,
                    # including the array contract's wholly outside row.
                    self.assertTrue(source_is_open())
                self._execute(prepared, np.zeros((3, 3, 5), dtype="uint16"), stream, release)
                self.assertFalse(source_is_open())


if __name__ == "__main__":
    unittest.main()

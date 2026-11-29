# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand source-pixel qualification for the independent JP2 mask corpus.

Run with CUGEO_RASTER_RUN_JPEG2000_MASK_PIXELS_GPU=1 through gpu_run. This
checks stored samples and retained decode owners, not CUDA mask execution.
"""

import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from cugeo.raster.windows import Window
from cugeo.raster.cuda import Jpeg2000Pool
from cugeo.raster.io.jpeg2000 import Jpeg2000Source, _current_cuda_context

CORPUS = Path(__file__).resolve().parents[1] / "tests/data/jpeg2000_masks"


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JPEG2000_MASK_PIXELS_GPU") == "1",
                     "JP2 mask source-pixel GPU qualification is opt-in")
class Jpeg2000MaskSourcePixelsGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        cp.cuda.Device(0).use()
        cp.cuda.runtime.free(0)
        cls.context = _current_cuda_context()
        cls.facts = json.loads((CORPUS / "oracles.json").read_text())
        cls.evidence = []

    @classmethod
    def tearDownClass(cls):
        Jpeg2000Pool.shutdown_default()
        if destination := os.environ.get("CUGEO_RASTER_JP2_MASK_PIXELS_EVIDENCE"):
            properties = cls.cp.cuda.runtime.getDeviceProperties(0)
            libraries = {}
            for line in Path("/proc/self/maps").read_text().splitlines():
                name = line.split()[-1]
                if name.startswith("/") and any(part in name for part in ("libnvjpeg2k.so", "libcudart.so", "libcuda.so", "libcugeo_raster.so")):
                    libraries[name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
            result = {"device": properties["name"].decode(), "driver": cls.cp.cuda.runtime.driverGetVersion(),
                      "runtime": cls.cp.cuda.runtime.runtimeGetVersion(), "cupy": cls.cp.__version__,
                      "numpy": np.__version__, "libraries": libraries, "cases": cls.evidence}
            Path(destination).write_text(json.dumps(result, indent=2) + "\n")

    def decode_and_compare(self, fact, *, resolution=None, window=None, stream):
        cp = self.cp
        bands, height, width = fact["shape"] if resolution is None else resolution["shape"]
        dtype = np.dtype(fact["dtype"])
        if resolution is None:
            reference = np.fromfile(CORPUS / fact["pixels"]["path"], dtype=dtype).reshape(height, width, bands).transpose(2, 0, 1)
        else:
            reference = np.fromfile(CORPUS / resolution["pixels"]["path"], dtype=dtype).reshape(bands, height, width)
        if window is not None:
            x, y, width, height = map(int, window.flatten())
            reference = reference[:, y:y + height, x:x + width]
        with stream:
            backing = cp.empty((height, width + 3, bands), dtype=dtype)
            cp.cuda.runtime.memsetAsync(backing.data.ptr, 0xA5, backing.nbytes, stream.ptr)
            output = backing[:, :width, :].transpose(2, 0, 1)
            source = Jpeg2000Source(CORPUS / fact["path"])
            try:
                execution = source.read_device_into(
                    output, context=self.context, stream=stream,
                    max_compressed_bytes=1 << 20,
                    discard_levels=0 if resolution is None else resolution["discard_levels"],
                    window=window,
                    wait_for_slot=True,
                )
            finally:
                source.close()
            self.assertIsNotNone(execution)
            with execution:
                self.assertIs(execution.destination, output)
                execution.wait()
                receipt = execution.explain()
                self.assertFalse(receipt["fallback"])
            np.testing.assert_array_equal(output.get(stream=stream), reference)
            # jpeg2000-prepared-lifecycle.md: pitched output writes addressed samples.
            padding = backing[:, width:, :].get(stream=stream)
            self.assertTrue(np.all(padding == (0xA5 if dtype.itemsize == 1 else 0xA5A5)))
            self.evidence.append({"source": fact["path"], "source_sha256": hashlib.sha256((CORPUS / fact["path"]).read_bytes()).hexdigest(),
                                  "compared_samples": reference.size, "receipt": receipt})

    def test_native_stored_samples_survive_source_close_on_explicit_stream(self):
        compared = 0
        with self.cp.cuda.Stream(non_blocking=True) as stream:
            for name, fact in self.facts.items():
                if name == "alpha":
                    continue
                with self.subTest(source=name):
                    self.decode_and_compare(fact, stream=stream)
                    compared += int(np.prod(fact["shape"]))
        self.assertGreater(compared, 0)

    def test_selected_resolution_preserves_independent_codec_samples(self):
        compared = 0
        with self.cp.cuda.Stream(non_blocking=True) as stream:
            for name, fact in self.facts.items():
                for resolution in fact["resolutions"]:
                    with self.subTest(source=name, discard=resolution["discard_levels"]):
                        self.decode_and_compare(fact, resolution=resolution, stream=stream)
                        compared += int(np.prod(resolution["shape"]))
        self.assertGreater(compared, 0)

    def test_native_stored_nodata_samples_remain_unfilled_on_default_stream(self):
        self.decode_and_compare(self.facts["native_nodata"], stream=self.cp.cuda.Stream.null)

    def test_native_roi_preserves_original_samples_with_row_padding(self):
        with self.cp.cuda.Stream(non_blocking=True) as stream:
            for name in ("native_nodata", "allvalid_u16"):
                with self.subTest(source=name):
                    self.decode_and_compare(self.facts[name], window=Window(1, 2, 7, 5), stream=stream)

    def test_host_mask_refusal_does_not_initialize_cuda_or_import_cupy(self):
        script = '''
import ctypes as ct
import sys
import numpy as np
import cugeo.raster as raster
from cugeo.raster.io._jpeg2000_masks import mask_source
driver = ct.CDLL("libcuda.so.1")
driver.cuCtxGetCurrent.argtypes = [ct.POINTER(ct.c_void_p)]
driver.cuCtxGetCurrent.restype = ct.c_int
current = ct.c_void_p()
CUDA_ERROR_NOT_INITIALIZED = 3
assert driver.cuCtxGetCurrent(ct.byref(current)) == CUDA_ERROR_NOT_INITIALIZED
assert "cupy" not in sys.modules
with raster.open(sys.argv[1]) as reader:
    assert mask_source(reader._require_open(), 0).mask_flags == 8
    for dataset in (False, True):
        shape = (reader.height, reader.width) if dataset else (reader.count, reader.height, reader.width)
        output = np.full(shape, 173, dtype="uint8")
        try:
            (reader.dataset_mask if dataset else reader.read_masks)(out=output)
        except raster.UnsupportedError as error:
            assert error.code == 2
        else:
            raise AssertionError("host JPEG2000 mask request was accepted")
        assert np.all(output == 173)
assert "cupy" not in sys.modules
assert driver.cuCtxGetCurrent(ct.byref(current)) == CUDA_ERROR_NOT_INITIALIZED
'''
        subprocess.run([sys.executable, "-c", script, str(CORPUS / self.facts["native_nodata"]["path"])], check=True)


if __name__ == "__main__":
    unittest.main()

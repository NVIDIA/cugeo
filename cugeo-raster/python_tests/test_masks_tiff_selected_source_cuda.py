# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand retained selected TIFF SDK sources against independent GDAL bytes."""
from cugeo.raster.windows import Window as RasterWindow
from cugeo.raster.enums import Resampling as RasterResampling

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from cugeo.raster import io, CugeoRasterError
from cugeo.raster.io import _masks_cuda as bridge

CORPUS = Path(__file__).resolve().parents[1] / "tests/data/tiff_cuda_masks"


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_MASKS_CUDA") == "1",
                     "on-demand CUDA TIFF selected-source qualification")
class TiffSelectedSourceCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        cls.cp = cp
        if not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError("requested TIFF suite has no CUDA device")
        cp.empty(1)
        oracle = json.loads((CORPUS / "oracles.json").read_text())
        if oracle["producer"] != "GDAL 3.8.4":
            raise RuntimeError("unexpected independent TIFF oracle")
        cls.cases = oracle["cases"]

    def expected(self, row, key):
        dtype = "uint8" if key == "band_masks_hex" else row["dtype"]
        return np.stack([np.frombuffer(bytes.fromhex(v), dtype).reshape(row["shape"][1:])
                         for v in row[key]])

    def test_destination_conversion_selection_fill_and_retained_source(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        cp = self.cp
        for name in ("all_valid", "binding_c1_deflate", "grayalpha_uint16_deflate", "rgba_uint8_lzw"):
            row = self.cases[name]
            pixels, masks = self.expected(row, "pixels_hex"), self.expected(row, "band_masks_hex")
            selected = (pixels.shape[0], 1, pixels.shape[0])
            ys = (2 * np.arange(7) + 1) * pixels.shape[1] // 14
            xs = (2 * np.arange(11) + 1) * pixels.shape[2] // 22
            raw = pixels[np.asarray(selected) - 1][:, ys[:, None], xs[None, :]]
            valid = masks[np.asarray(selected) - 1][:, ys[:, None], xs[None, :]]
            for dtype in TYPES:
                for fill in (None, 300.5):
                    expected = np.array([converted(float(v), dtype) for v in raw.ravel()],
                                        dtype=dtype).reshape(raw.shape)
                    if fill is not None:
                        expected[valid == 0] = converted(fill, dtype)
                    with self.subTest(source=name, dtype=dtype, fill=fill), cp.cuda.Stream(non_blocking=True) as stream:
                        with stream:
                            backing = cp.full((3, 9, 25), 93, dtype=dtype)
                            output = backing[:, 1:-1, 1:23:2]
                            reader = io.open(CORPUS / (name + ".tif"))
                            result, receipt = reader.read(selected, out=output, out_dtype="float16",
                                fill_value=fill, stream=stream, return_receipt=True)
                            self.assertIs(result, output)
                            allocated = reader.read(selected, out_shape=expected.shape, out_dtype=dtype,
                                fill_value=fill, stream=stream)
                            reader.close()
                            consumed = allocated.copy()
                        stream.synchronize()
                        np.testing.assert_array_equal(cp.asnumpy(output), expected, strict=True)
                        np.testing.assert_array_equal(cp.asnumpy(consumed), expected, strict=True)
                        canary = cp.asnumpy(backing)
                        canary[:, 1:-1, 1:23:2] = 93
                        np.testing.assert_array_equal(canary, 93)
                        self.assertEqual(receipt.output_bytes, expected.nbytes)
                        self.assertIn(receipt.device_to_host_bytes, (None, 0))

    def test_bilinear_converts_source_typed_samples(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES
        from scripts.generate_read_sampling_reference import PATH

        cases = [case for case in json.loads(PATH.read_text())["cases"]
                 if case["dtype"] == "uint16" and case["method"] == "bilinear"
                 and case.get("profile", "uncompressed_strips") == "uncompressed_strips"
                 and case["id"].startswith("bilinear/") and case["output"] is not None]
        self.assertTrue(cases)
        for case in cases[:3]:
            source_expected = np.asarray(case["expected"], dtype="uint16")
            for dtype in TYPES:
                expected = np.array([converted(float(v), dtype) for v in source_expected.ravel()],
                                    dtype=dtype).reshape(source_expected.shape)
                with self.subTest(case=case["id"], dtype=dtype), self.cp.cuda.Stream(non_blocking=True) as stream:
                    with stream, io.open(PATH.parent / case["source_file"]) as reader:
                        output = (self.cp.empty((*expected.shape[1:], expected.shape[0]), dtype=dtype).transpose(2, 0, 1)
                                  if dtype == "uint16" else self.cp.empty(expected.shape, dtype=dtype))
                        actual, receipt = reader.read(out=output,
                            window=RasterWindow(*map(float, case["window"])),
                            resampling=RasterResampling.bilinear, stream=stream, return_receipt=True)
                        self.assertIs(actual, output)
                    np.testing.assert_array_equal(self.cp.asnumpy(output), expected, strict=True)
                    self.assertEqual(receipt.output_bytes, expected.nbytes)

    def test_bilinear_conversion_charges_retained_native_records(self):
        import ctypes as ct
        import gc
        import weakref
        from unittest.mock import patch
        from scripts.generate_read_sampling_reference import PATH
        from cugeo.raster.io import _pixels_cuda

        cp = self.cp
        cases = json.loads(PATH.read_text())["cases"]
        selected = [next(case for case in cases if case["id"] == "bilinear/fractional_up/uint16")]
        selected.append(dict(id="bilinear/c1_deflate", source_file=CORPUS / "binding_c1_deflate.tif",
            window=(1, 2, 4, 3), expected=self.expected(
                self.cases["binding_c1_deflate"], "pixels_hex")[:, 2:5, 1:5].tolist()))
        finish = _pixels_cuda.finish_read
        for case in selected:
            expected = np.asarray(case["expected"], dtype="uint16").astype("float64")
            for stream in (cp.cuda.Stream.null, cp.cuda.Stream(non_blocking=True)):
                quotes, retained, drained = [], [], []
                def observe(raw, sampled, output, **options):
                    resource, = raw.resources
                    cost = resource.prepared.record_cost()
                    native = sum(int(getattr(cost, field)) for field in (
                        "prepared_bytes", "sampling_plan_bytes", "execution_bytes"))
                    device = output.data.mem.size + sampled.data.mem.size + sum(
                        bridge._backing_bytes(owner, bridge._descriptor(owner, writable=False)[0])
                        for owner in resource.allocations)
                    common = bridge.finish_host_bytes(sampled, None, None, output,
                        indexes=options["indexes"], retained_device_bytes=device,
                        memory_budget_bytes=ct.c_size_t(-1).value)
                    quotes.append((native, common, device))
                    retained.extend(weakref.ref(owner) for owner in (
                        resource, resource.prepared, raw.execution, sampled))
                    try:
                        return finish(raw, sampled, output, **options)
                    except CugeoRasterError as error:
                        if error.code == 8:
                            drained.append(raw.execution.explain()["device_completion"])
                        raise
                with self.subTest(case=case["id"], stream=stream.ptr), stream, \
                     io.open(PATH.parent / case["source_file"]) as reader, \
                     patch.object(_pixels_cuda, "finish_read", observe):
                    bands, height, width = expected.shape
                    backing = cp.full((bands, height + 2, width * 2 + 3), 93, dtype="float64")
                    output = backing[:, 1:-1, 1:1 + 2 * width:2]
                    options = dict(out=output, window=RasterWindow(*map(float, case["window"])),
                        resampling=RasterResampling.bilinear, stream=stream, return_receipt=True)
                    actual, receipt = reader.read(**options)
                    self.assertIs(actual, output)
                    np.testing.assert_array_equal(cp.asnumpy(actual), expected, strict=True)
                    native, common, device = quotes[-1]
                    self.assertGreater(native, 0)
                    exact = native + common + device
                    with self.subTest(check="retained records"):
                        self.assertEqual(receipt.retained_host_bytes, native + common)
                    with self.subTest(check="boundary budget"):
                        backing.fill(93)
                        with self.assertRaises(CugeoRasterError) as caught:
                            reader.read(**options, memory_budget_bytes=exact - 1)
                        self.assertEqual(caught.exception.code, 8)
                        np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                        self.assertEqual(drained[-1], "complete")
                    actual, receipt = reader.read(**options, memory_budget_bytes=exact)
                    self.assertIs(actual, output)
                    np.testing.assert_array_equal(cp.asnumpy(actual), expected, strict=True)
                    canary = cp.asnumpy(backing)
                    canary[:, 1:-1, 1:1 + 2 * width:2] = 93
                    np.testing.assert_array_equal(canary, 93)
                    gc.collect()
                    self.assertTrue(all(owner() is None for owner in retained))

    def test_native_conversion_keeps_decode_without_sampling(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        for name in ("all_valid", "binding_c1_deflate"):
            pixels = self.expected(self.cases[name], "pixels_hex")
            for dtype in TYPES:
                expected = np.array([converted(float(v), dtype) for v in pixels.ravel()],
                                    dtype=dtype).reshape(pixels.shape)
                with self.subTest(source=name, dtype=dtype), self.cp.cuda.Stream(non_blocking=True) as stream:
                    with stream, io.open(CORPUS / (name + ".tif")) as reader:
                        actual, receipt = reader.read(out_dtype=dtype, stream=stream, return_receipt=True)
                    np.testing.assert_array_equal(self.cp.asnumpy(actual), expected, strict=True)
                    self.assertFalse(receipt.resampling_executed)
                    self.assertEqual(receipt.output_bytes, expected.nbytes)

    def test_boundless_conversion_fills_only_coverage(self):
        from scripts.dtype_model import converted
        from scripts.generate_read_conversion import TYPES

        name = "grayalpha_uint16_deflate"
        pixels = self.expected(self.cases[name], "pixels_hex")
        bands, height, width = pixels.shape
        for dtype in TYPES:
            expected = np.full((bands, height + 2, width + 2), converted(300.5, dtype), dtype=dtype)
            expected[:, 1:-1, 1:-1] = np.array([converted(float(v), dtype) for v in pixels.ravel()], dtype=dtype).reshape(pixels.shape)
            with self.subTest(dtype=dtype), self.cp.cuda.Stream(non_blocking=True) as stream:
                with stream, io.open(CORPUS / (name + ".tif")) as reader:
                    output = self.cp.full(expected.shape, 93, dtype=dtype)
                    self.assertIs(reader.read(out=output, window=RasterWindow(-1, -1, width + 2, height + 2),
                        boundless=True, fill_value=300.5, stream=stream), output)
                np.testing.assert_array_equal(self.cp.asnumpy(output), expected, strict=True)

    def test_identity_bip_reads_need_no_private_device_arrays(self):
        from cugeo.raster.io._mask_views_cuda import _ArrayView
        cp = self.cp
        def unavailable(size):
            raise MemoryError("caller allocator has no private workspace capacity")
        for name in ("all_valid", "binding_c1_deflate", "external_per_band_strip_none",
                     "grayalpha_uint16_deflate", "rgba_uint8_lzw"):
            row = self.cases[name]
            wanted = self.expected(row, "pixels_hex")
            bands, height, width = wanted.shape
            selections = (None, 1, [1]) if bands == 1 else (None, list(range(1, bands + 1)))
            for indexes in selections:
                for stream in (None, 0, 1, 2, cp.cuda.Stream(non_blocking=True)):
                    with self.subTest(source=name, indexes=indexes, stream=stream), \
                         cp.cuda.Stream(non_blocking=True) as producer, io.open(CORPUS / (name + '.tif')) as reader:
                        with producer:
                            backing = cp.full((height, width + 2, bands), 93, dtype=wanted.dtype)
                            output = backing[:, 1:-1].transpose(2, 0, 1)
                            if isinstance(indexes, int):
                                output = output[0]
                            published = _ArrayView(output, {**output.__cuda_array_interface__, 'stream': producer.ptr})
                        with cp.cuda.using_allocator(unavailable):
                            actual, receipt = reader.read(indexes, out=published, stream=stream,
                                boundless=True, return_receipt=True)
                        self.assertIs(actual, published)
                        expected = np.full(backing.shape, 93, dtype=wanted.dtype)
                        expected[:, 1:-1] = wanted.transpose(1, 2, 0)
                        np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                        self.assertEqual(receipt.intermediate_device_capacity_bytes, 0)
                        self.assertEqual(receipt.intermediate_device_allocation_count, 0)
                        self.assertFalse(receipt.resampling_executed)
                        self.assertEqual(receipt.decode_window, (0, 0, width, height))
                        self.assertFalse(receipt.fallback)
                        if indexes is None and stream is None:
                            from cugeo.raster import _read_geometry
                            request = _read_geometry.request(RasterWindow(0, 0, width, height),
                                reader.metadata.images[0], None, boundless=False, fill_value=None)
                            with bridge._MaskPlan(reader._source._source, 0, request,
                                    indexes=tuple(range(1, bands + 1)), memory_budget_bytes=1 << 24) as plan, \
                                 bridge.prepare_tiff_source(reader._source, stream=producer) as prepared:
                                cost = prepared.record_cost()
                                host = (int(plan.info().retained_host_bytes) + int(cost.prepared_bytes)
                                        + int(cost.sampling_plan_bytes) + int(cost.execution_bytes))
                            self.assertEqual(receipt.retained_host_bytes, host)
                            exact = backing.data.mem.size + host
                            with producer:
                                backing.fill(93)
                            with self.assertRaises(CugeoRasterError) as caught:
                                reader.read(out=published, stream=producer, memory_budget_bytes=exact - 1)
                            self.assertEqual(caught.exception.code, 8)
                            np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                            actual, exact_receipt = reader.read(out=published, stream=producer,
                                memory_budget_bytes=exact, return_receipt=True)
                            self.assertIs(actual, published)
                            self.assertEqual(exact_receipt.retained_host_bytes, host)
                            np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                        with producer:
                            backing.fill(93)
                        with cp.cuda.using_allocator(unavailable), self.assertRaises(MemoryError):
                            reader.read(indexes, out=published, stream=stream, fill_value=7)
                        np.testing.assert_array_equal(cp.asnumpy(backing), 93)

    def test_identity_read_retains_the_original_open_source(self):
        cp = self.cp
        name = 'external_shared_strip_none'
        row = self.cases[name]
        wanted = self.expected(row, 'pixels_hex')
        bands, height, width = wanted.shape
        for stream in (0, 1, 2, cp.cuda.Stream(non_blocking=True)):
            with self.subTest(stream=stream), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'image.tif'
                shutil.copyfile(CORPUS / (name + '.tif'), path)
                shutil.copyfile(CORPUS / (name + '.tif.msk'), str(path) + '.msk')
                reader = io.open(path)
                path.unlink()
                Path(str(path) + '.msk').unlink()
                replacement = 'external_replacement_shared_strip_none'
                shutil.copyfile(CORPUS / (replacement + '.tif'), path)
                with cp.cuda.ExternalStream(getattr(stream, 'ptr', stream)):
                    backing = cp.full((height, width + 2, bands), 93, dtype=wanted.dtype)
                    output = backing[:, 1:-1].transpose(2, 0, 1)
                    self.assertIs(reader.read(out=output, stream=stream), output)
                reader.close()
                expected = np.full(backing.shape, 93, dtype=wanted.dtype)
                expected[:, 1:-1] = wanted.transpose(1, 2, 0)
                np.testing.assert_array_equal(cp.asnumpy(backing), expected)

    def check_decode(self, prepared, expected, *, release=lambda: None):
        cp = self.cp
        bands, height, width = expected.shape
        windows = [None]
        if min(width, height) > 2:
            windows.append(RasterWindow(1, 1, width - 2, height - 2))
        for window in windows:
            if window is None:
                wanted = expected
            else:
                wanted = expected[:, 1:-1, 1:-1]
            h, w = wanted.shape[1:]
            backing = cp.full((h, w + 2, bands), 93, dtype=expected.dtype)
            output = backing[:, 1:-1].transpose(2, 0, 1)
            execution = prepared.decode_into(output, window=window)
            try:
                release()
                execution.wait()
                np.testing.assert_array_equal(cp.asnumpy(output), wanted)
                np.testing.assert_array_equal(cp.asnumpy(backing[:, (0, -1)]), 93)
            finally:
                execution.close()

    def test_public_full_source_profiles_and_nearest_probe_arrays(self):
        cp = self.cp
        for name, row in self.cases.items():
            with io.open(CORPUS / (name + ".tif")) as reader:
                probes = [row, *row["nearest_probes"]]
                for probe in probes:
                    size = row["shape"][1:] if probe is row else probe["shape"]
                    window = None if probe is row else RasterWindow(*probe["window"])
                    for method, key in (("read", "pixels_hex"),
                                        ("read_masks", "band_masks_hex"),
                                        ("dataset_mask", "dataset_mask_hex")):
                        with self.subTest(source=name, method=method, window=window):
                            dataset = method == "dataset_mask"
                            dtype = row["dtype"] if method == "read" else "uint8"
                            shape = tuple(size) if dataset else (row["shape"][0], *size)
                            request = {} if probe is row else dict(window=window, out_shape=shape)
                            if name == "internal_deflate_c3":
                                backing = cp.full(tuple(2 * n for n in shape), 93, dtype=dtype)
                                output = backing[tuple(slice(None, None, 2) for _ in shape)]
                                request.pop("out_shape", None)
                                with self.assertRaises(CugeoRasterError) as caught:
                                    getattr(reader, method)(out=output, **request)
                                self.assertEqual(caught.exception.code, 2)
                                np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                                continue
                            expected = (np.frombuffer(bytes.fromhex(probe[key]), dtype).reshape(size)
                                if dataset else np.stack([np.frombuffer(bytes.fromhex(v), dtype).reshape(size)
                                                         for v in probe[key]]))
                            observed, receipt = getattr(reader, method)(return_receipt=True, **request)
                            np.testing.assert_array_equal(cp.asnumpy(observed), expected)

    def test_public_order_repeats_strides_streams_identity_and_aggregate_budget(self):
        cp = self.cp
        names = ("all_valid", "grayalpha_uint16_deflate", "rgba_uint8_lzw",
                 "internal_uncompressed_c3", "external_shared_strip_none",
                 "external_per_band_planar_tile_none", "external_per_band_tile_deflate")
        for name in names:
            row = self.cases[name]
            pixels = self.expected(row, "pixels_hex")
            masks = self.expected(row, "band_masks_hex")
            bands, height, width = row["shape"]
            for indexes in (bands, [bands], [bands, 1, bands]):
                selected = [indexes - 1] if isinstance(indexes, int) else [v - 1 for v in indexes]
                shape = (height, width) if isinstance(indexes, int) else (len(selected), height, width)
                for stream in (None, 0, 1, 2, cp.cuda.Stream(non_blocking=True)):
                    with self.subTest(source=name, indexes=indexes, stream=stream), \
                         cp.cuda.Stream(non_blocking=True) as producer, io.open(CORPUS / (name + ".tif")) as reader:
                        for method, want in (("read", pixels[selected]), ("read_masks", masks[selected])):
                            backing = cp.full(tuple(2 * n for n in shape), 93, dtype=want.dtype)
                            output = backing[tuple(slice(None, None, 2) for _ in shape)]
                            returned, receipt = getattr(reader, method)(indexes, out=output,
                                stream=stream, return_receipt=True)
                            self.assertIs(returned, output)
                            expected = np.full(backing.shape, 93, dtype=want.dtype)
                            expected[tuple(slice(None, None, 2) for _ in shape)] = want.reshape(shape)
                            np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                            if method == "read":
                                backing.fill(93)
                                returned, _ = reader.read(out=output, indexes=indexes, stream=stream,
                                                               return_receipt=True)
                                self.assertIs(returned, output)
                                np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                            # The array contract charges complete distinct retained backings
                            # and known native records before caller output writes.
                            exact = (backing.data.mem.size + receipt.retained_host_bytes
                                + receipt.intermediate_device_capacity_bytes
                                + receipt.pinned_scratch_capacity_bytes)
                            backing.fill(93)
                            with self.assertRaises(CugeoRasterError) as caught:
                                getattr(reader, method)(indexes, out=output, stream=stream,
                                    memory_budget_bytes=exact - 1, return_receipt=True)
                            self.assertEqual(caught.exception.code, 8)
                            np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                            returned, checked = getattr(reader, method)(indexes, out=output, stream=stream,
                                memory_budget_bytes=exact, return_receipt=True)
                            self.assertIs(returned, output)
                            self.assertEqual(checked.retained_host_bytes, receipt.retained_host_bytes)
                            np.testing.assert_array_equal(cp.asnumpy(backing), expected)

    def test_public_fill_padding_and_window_none_against_separate_pinned_reference(self):
        import subprocess
        reference = os.environ.get("CUGEO_RASTERIO_FILL_PYTHON")
        if not reference:
            raise RuntimeError("TIFF public fill qualification needs pinned Rasterio 1.4.4")
        program = """import json,sys,numpy as np,rasterio
from rasterio.windows import Window
assert (rasterio.__version__,rasterio.__gdal_version__)==('1.4.4','3.8.4')
with rasterio.open(sys.argv[1]) as ds:
 rows=[]
 for window,boundless in ((None,False),(None,True),
     (Window(-2,-1,ds.width+4,ds.height+2),True),
     (Window(ds.width+2,0,3,4),True)):
  for fill in (None,7):
   value=ds.read(window=window,boundless=boundless,fill_value=fill,masked=False)
   rows.append(dict(window=None if window is None else list(window.flatten()),
       boundless=boundless,fill=fill,shape=value.shape,dtype=str(value.dtype),
       data=np.ascontiguousarray(value).tobytes().hex()))
 print(json.dumps(rows))"""
        cp = self.cp
        paths = [CORPUS / (name + ".tif") for name in
            ("all_valid", "internal_uncompressed_c3", "external_shared_strip_none",
             "external_per_band_tile_lzw", "grayalpha_uint16_deflate", "rgba_uint8_none")]
        paths.extend(CORPUS.parent / "dataset_masks" / (name + ".tif")
                     for name in ("nodata", "nan_nodata", "undeclared_nan", "alpha_nodata"))
        for path in paths:
            rows = json.loads(subprocess.check_output(["uv", "run", "--no-project", "--python",
                reference, "python", "-c", program, str(path)], text=True))
            with io.open(path) as reader:
                for row in rows:
                    with self.subTest(source=path.name, window=row["window"],
                                      boundless=row["boundless"], fill=row["fill"]):
                        expected = np.frombuffer(bytes.fromhex(row["data"]), row["dtype"]).reshape(row["shape"])
                        for indexes in (None, reader.count, [reader.count, 1, reader.count]):
                            selected = (list(range(reader.count)) if indexes is None else
                                [indexes-1] if isinstance(indexes,int) else [i-1 for i in indexes])
                            want = expected[selected]
                            if isinstance(indexes,int):
                                want = want[0]
                            output, _ = reader.read(indexes, window=None if row["window"] is None
                                else RasterWindow(*row["window"]), boundless=row["boundless"],
                                fill_value=row["fill"], return_receipt=True)
                            np.testing.assert_array_equal(cp.asnumpy(output).view("uint8"),
                                                          want.copy().view("uint8"))

    def test_public_overview_native_masks_and_source_pixels(self):
        root = CORPUS.parent / "dataset_masks"
        oracle = json.loads((root / "oracles.json").read_text())
        cp = self.cp
        for name in ("all_valid", "nodata", "nan_nodata", "undeclared_nan", "alpha_nodata",
                     "alpha_u8", "alpha_u16", "internal_uncompressed", "per_band_sidecar",
                     "shared_sidecar", "internal_overview"):
            row = oracle[name]
            with io.open(root / (name + ".tif")) as reader:
                observed = [(0, row)]
                overviews = [image for image in reader.metadata.images if image.role == "overview"]
                observed.extend((image.index, item) for image, item in zip(overviews, row["overviews"]))
                for image, source in observed:
                    size = source["shape"][-2:]
                    pixels = np.stack([np.frombuffer(bytes.fromhex(v), row["dtype"]).reshape(size)
                                       for v in source["pixels_hex"]])
                    masks = np.asarray(source["band_masks"], dtype="uint8")
                    with self.subTest(source=name, image=image):
                        if name == "internal_overview":
                            for method in ("read", "read_masks", "dataset_mask"):
                                shape = tuple(size) if method == "dataset_mask" else pixels.shape
                                dtype = pixels.dtype if method == "read" else "uint8"
                                output = cp.full(shape, 93, dtype=dtype)
                                with self.assertRaises(CugeoRasterError) as caught:
                                    getattr(reader, method)(out=output, image=image)
                                self.assertEqual(caught.exception.code, 2)
                                np.testing.assert_array_equal(cp.asnumpy(output), 93)
                            continue
                        actual = reader.read(image=image)
                        cp.cuda.get_current_stream().synchronize()
                        np.testing.assert_array_equal(cp.asnumpy(actual).view("uint8"), pixels.view("uint8"))
                        actual = reader.read_masks(image=image)
                        cp.cuda.get_current_stream().synchronize()
                        np.testing.assert_array_equal(cp.asnumpy(actual), masks)
                        for method in ("read", "read_masks", "dataset_mask"):
                            if method == "dataset_mask" and image != 0:
                                continue
                            actual, receipt = getattr(reader, method)(image=image, return_receipt=True)
                            expected = pixels if method == "read" else masks if method == "read_masks" else np.asarray(row["dataset_mask"], dtype="uint8")
                            np.testing.assert_array_equal(cp.asnumpy(actual), expected)
                            self.assertEqual(receipt.requested_window, (0, 0, size[1], size[0]))
                            self.assertEqual(receipt.destination_to_source, (0, 1, 0, 0, 0, 1))
                            self.assertEqual(receipt.sampling_destination_to_source, (0, 1, 0, 0, 0, 1))
                            self.assertEqual(receipt.source_resolution_shape, tuple(size))
                            self.assertEqual(receipt.executed_sampling, "nearest")
                            self.assertEqual(receipt.resampling_executed, image != 0 or method != "read")
                            if method == "read":
                                self.assertEqual(receipt.decode_window, (0, 0, size[1], size[0]))
                                self.assertEqual(receipt.decoded_bytes, pixels.nbytes)

    def test_public_receipts_preserve_pixel_roi_and_independent_mask_bytes(self):
        cp = self.cp
        for name in ("external_shared_strip_none", "external_shared_strip_lzw"):
            row = self.cases[name]
            pixels = self.expected(row, "pixels_hex")
            masks = self.expected(row, "band_masks_hex")
            _, height, width = pixels.shape
            selected = [2, 0, 2]
            wanted = np.where(masks[selected] == 0, 7, pixels[selected])
            for supplied in (False, True):
                with self.subTest(source=name, supplied=supplied), io.open(CORPUS / (name + ".tif")) as reader:
                    backing = cp.full((height, width + 2, 3), 93, dtype=pixels.dtype)
                    out = backing[:, 1:-1].transpose(2, 0, 1) if supplied else None
                    actual, receipt = reader.read([3, 1, 3], out=out, fill_value=7, return_receipt=True)
                    if supplied:
                        self.assertIs(actual, out)
                        full = np.full(backing.shape, 93, dtype=pixels.dtype)
                        full[:, 1:-1] = wanted.transpose(1, 2, 0)
                        np.testing.assert_array_equal(cp.asnumpy(backing), full)
                    np.testing.assert_array_equal(cp.asnumpy(actual), wanted)
                    self.assertEqual(receipt.decode_window, (0, 0, width, height))
                    self.assertEqual(receipt.source_resolution_shape, (height, width))
                    self.assertEqual(receipt.sampling_destination_to_source, (0, 1, 0, 0, 0, 1))
                    self.assertEqual(receipt.executed_sampling, "nearest")
                    self.assertTrue(receipt.resampling_executed)
                    if name.endswith("_none"):
                        self.assertEqual(receipt.decoded_bytes, pixels.nbytes + height * width)
                    else:
                        self.assertIsNone(receipt.decoded_bytes)
            with io.open(CORPUS / (name + ".tif")) as reader:
                for method in ("read", "read_masks", "dataset_mask"):
                    with self.subTest(source=name, empty=method):
                        actual, receipt = getattr(reader, method)(window=RasterWindow(0, 0, 0, 3),
                            return_receipt=True)
                        self.assertEqual(actual.shape[-2:], (3, 0))
                        self.assertIsNone(receipt.decode_window)
                        self.assertIsNone(receipt.executed_sampling)
                        self.assertFalse(receipt.resampling_executed)
                        self.assertFalse(receipt.synchronized)
                        self.assertEqual(receipt.decoder_partitions_effective, 0)
                        self.assertEqual(receipt.decoded_bytes, 0)
                        self.assertEqual(receipt.requested_window, (0, 0, 0, 3))

    def test_public_native_close_failure_retains_actual_outer_route_and_retries(self):
        import ctypes as ct
        import gc
        import weakref
        from unittest.mock import patch
        from cugeo.raster.io import _reader_cuda, _tiff_pixels_cuda
        cp = self.cp
        faults = ct.CDLL(os.environ["CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY"])
        faults.cugeo_test_nvtiff_close_failure.argtypes = [ct.c_uint]
        for name in ("internal_uncompressed_c3", "external_shared_strip_none",
                     "external_per_band_tile_deflate"):
            row = self.cases[name]
            for method in ("read", "read_masks", "dataset_mask"):
                for retry_read in (False, True):
                    with self.subTest(source=name, method=method, retry_read=retry_read), \
                         cp.cuda.Stream(non_blocking=True) as stream, \
                         io.open(CORPUS / (name + ".tif")) as reader:
                        if method == "dataset_mask":
                            expected = np.frombuffer(bytes.fromhex(row["dataset_mask_hex"]), "uint8").reshape(row["shape"][1:])
                        else:
                            expected = self.expected(row, "pixels_hex" if method == "read" else "band_masks_hex")[[2, 0, 2]]
                        backing = cp.full(tuple(2 * n for n in expected.shape), 93, dtype=expected.dtype)
                        output = backing[tuple(slice(None, None, 2) for _ in expected.shape)]
                        reference = weakref.ref(backing)
                        def read():
                            options = dict(out=output, stream=stream, return_receipt=True)
                            return (reader.dataset_mask(**options) if method == "dataset_mask" else
                                    getattr(reader, method)([3, 1, 3], **options))
                        observe = _reader_cuda._wait_and_close
                        def fail_close(route):
                            faults.cugeo_test_nvtiff_close_failure(1)
                            try:
                                return observe(route)
                            finally:
                                faults.cugeo_test_nvtiff_close_failure(0)
                        try:
                            with patch.object(_reader_cuda, "_wait_and_close", fail_close), \
                                 patch.object(_tiff_pixels_cuda, "_wait_and_close", fail_close):
                                with self.assertRaises(CugeoRasterError) as caught:
                                    read()
                            self.assertEqual(caught.exception.code, 6)
                            context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
                            self.assertGreater(len(reader._tiff_mask_failed_routes), 0)
                            if not retry_read:
                                del output, backing
                                gc.collect()
                                self.assertIsNotNone(reference())
                            faults.cugeo_test_nvtiff_close_failure(1)
                            with self.assertRaises(CugeoRasterError) as repeated:
                                reader.close()
                            self.assertEqual(repeated.exception.code, 6)
                            self.assertFalse(reader.closed)
                            faults.cugeo_test_nvtiff_close_failure(0)
                            if retry_read:
                                returned, _ = read()
                                self.assertIs(returned, output)
                                np.testing.assert_array_equal(cp.asnumpy(returned), expected)
                            else:
                                retained = reference()
                                np.testing.assert_array_equal(cp.asnumpy(retained)[tuple(slice(None, None, 2) for _ in expected.shape)], expected)
                                del retained
                                reader.close()
                                gc.collect()
                                self.assertIsNone(reference())
                            self.assertFalse(reader._tiff_mask_failed_routes)
                            self.assertEqual(bridge.cuda_driver.current_context(bridge.cuda_driver.driver), context)
                        finally:
                            faults.cugeo_test_nvtiff_close_failure(0)
                            reader.close()

    def test_public_selected_overview_and_base_mask_fallback(self):
        cp = self.cp
        for name, row in self.cases.items():
            if not row["overviews"]:
                continue
            with io.open(CORPUS / (name + ".tif")) as reader:
                overviews = [image for image in reader.metadata.images if image.role == "overview"]
                self.assertEqual(len(overviews), len(row["overviews"]))
                for image, expected in zip(overviews, row["overviews"]):
                    for method, key in (("read", "pixels_hex"),
                                        ("read_masks", "band_masks_hex"),
                                        ("dataset_mask", "dataset_mask_hex")):
                        dtype = row["dtype"] if method == "read" else "uint8"
                        size = expected["shape"][1:]
                        want = (np.frombuffer(bytes.fromhex(expected[key]), dtype).reshape(size)
                            if method == "dataset_mask" else np.stack([
                                np.frombuffer(bytes.fromhex(value), dtype).reshape(size)
                                for value in expected[key]]))
                        with self.subTest(source=name, image=image.index, method=method):
                            actual, receipt = getattr(reader, method)(image=image.index, return_receipt=True)
                            np.testing.assert_array_equal(cp.asnumpy(actual), want)
                            self.assertEqual(receipt.image_index, image.index)
                    height, width = size
                    if min(size) > 1:
                        pixels = np.stack([np.frombuffer(bytes.fromhex(value), row["dtype"]).reshape(size)
                                           for value in expected["pixels_hex"]])
                        want = pixels[:, 1:, 1:].repeat(2, axis=1).repeat(2, axis=2)
                        for supplied in (False, True):
                            with self.subTest(source=name, image=image.index, cropped=supplied):
                                backing = cp.full((want.shape[1], want.shape[2] + 2, want.shape[0]),
                                                  93, dtype=pixels.dtype)
                                out = backing[:, 1:-1].transpose(2, 0, 1)
                                options = dict(out=out) if supplied else dict(out_shape=want.shape)
                                actual, receipt = reader.read(image=image.index,
                                    window=RasterWindow(1, 1, width - 1, height - 1),
                                    return_receipt=True, **options)
                                np.testing.assert_array_equal(cp.asnumpy(actual), want)
                                if supplied:
                                    self.assertIs(actual, out)
                                    whole = np.full(backing.shape, 93, dtype=pixels.dtype)
                                    whole[:, 1:-1] = want.transpose(1, 2, 0)
                                    np.testing.assert_array_equal(cp.asnumpy(backing), whole)
                                self.assertEqual(receipt.source_resolution_shape, tuple(size))
                                self.assertEqual(receipt.decode_window, (1, 1, width - 1, height - 1))
                                self.assertEqual(receipt.sampling_destination_to_source, (1, .5, 0, 1, 0, .5))
                                self.assertEqual(receipt.decoded_bytes, pixels[:, 1:, 1:].nbytes)

    def test_public_partial_storage_failure_preserves_caller_and_retries(self):
        import ctypes as ct
        cp = self.cp
        observer = ct.CDLL(os.environ["CUGEO_RASTER_MASK_WAIT_OBSERVER"])
        observer.cugeo_test_mask_storage_begin.argtypes = [ct.c_uint]
        name = "external_per_band_tile_none"
        row = self.cases[name]
        for method in ("read", "read_masks", "dataset_mask"):
            with self.subTest(method=method), cp.cuda.Stream(non_blocking=True) as stream, \
                 io.open(CORPUS / (name + ".tif")) as reader:
                if method == "read":
                    expected = self.expected(row, "pixels_hex")[[2, 0, 2]].copy()
                    masks = self.expected(row, "band_masks_hex")[[2, 0, 2]]
                    expected[masks == 0] = 7
                elif method == "read_masks":
                    expected = self.expected(row, "band_masks_hex")[[2, 0, 2]]
                else:
                    expected = np.frombuffer(bytes.fromhex(row["dataset_mask_hex"]), "uint8").reshape(row["shape"][1:])
                backing = cp.full(tuple(2 * n for n in expected.shape), 93, dtype=expected.dtype)
                output = backing[tuple(slice(None, None, 2) for _ in expected.shape)]
                def read():
                    options = dict(out=output, stream=stream, return_receipt=True)
                    return (reader.read([3, 1, 3], fill_value=7, **options) if method == "read" else
                        reader.read_masks([3, 1, 3], **options) if method == "read_masks" else
                        reader.dataset_mask(**options))
                try:
                    observer.cugeo_test_mask_storage_begin(2)
                    with self.assertRaises(CugeoRasterError) as caught:
                        read()
                    self.assertEqual(caught.exception.code, 6)
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                    observer.cugeo_test_mask_storage_begin(0)
                    returned, _ = read()
                    self.assertIs(returned, output)
                    wanted = np.full(backing.shape, 93, dtype=expected.dtype)
                    wanted[tuple(slice(None, None, 2) for _ in expected.shape)] = expected
                    np.testing.assert_array_equal(cp.asnumpy(backing), wanted)
                finally:
                    observer.cugeo_test_mask_storage_begin(0)

    def test_public_outside_record_budget_and_actual_zero_io(self):
        cp = self.cp
        for name in ("all_valid", "internal_uncompressed_c3", "external_shared_strip_lzw"):
            row = self.cases[name]
            for method in ("read", "read_masks", "dataset_mask"):
                with self.subTest(source=name, method=method), io.open(CORPUS / (name + ".tif")) as reader:
                    shape = (5, 7) if method == "dataset_mask" else (3, 5, 7)
                    dtype = row["dtype"] if method == "read" else "uint8"
                    backing = cp.full(tuple(2 * n for n in shape), 93, dtype=dtype)
                    output = backing[tuple(slice(None, None, 2) for _ in shape)]
                    def read(budget):
                        options = dict(out=output, window=RasterWindow(row["shape"][2]+2, 0, 7, 5),
                            boundless=True, memory_budget_bytes=budget, return_receipt=True)
                        return reader.dataset_mask(**options) if method == "dataset_mask" else getattr(reader, method)([3, 1, 3], **options)
                    _, receipt = read(1 << 24)
                    exact = (backing.data.mem.size + receipt.retained_host_bytes
                        + receipt.intermediate_device_capacity_bytes + receipt.pinned_scratch_capacity_bytes)
                    backing.fill(93)
                    with self.assertRaises(CugeoRasterError) as caught:
                        read(exact-1)
                    self.assertEqual(caught.exception.code, 8)
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                    returned, receipt = read(exact)
                    self.assertIs(returned, output)
                    expected = np.full(backing.shape, 93, dtype=dtype)
                    expected[tuple(slice(None, None, 2) for _ in shape)] = 0
                    np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                    self.assertEqual(receipt.codec, "none")
                    self.assertEqual(receipt.storage, "none")
                    self.assertIsNone(receipt.decode_window)
                    self.assertFalse(receipt.resampling_executed)
                    self.assertEqual(receipt.decoder_partitions_effective, 0)
                    self.assertEqual(receipt.source_resolution_shape, tuple(row["shape"][1:]))
                    self.assertEqual((receipt.storage_read_bytes, receipt.decoded_bytes,
                        receipt.host_to_device_bytes, receipt.device_to_host_bytes), (0, 0, 0, 0))

    def test_public_host_receipt_matches_actual_native_stage_and_control_quotes(self):
        import ctypes as ct
        from unittest.mock import patch
        from cugeo.raster import _core
        from cugeo.raster._operations.codec_handles import NvTiffPrepared
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared
        cp = self.cp
        for name in ("all_valid", "grayalpha_uint16_deflate", "external_per_band_tile_none",
                     "internal_uncompressed_c3"):
            row = self.cases[name]
            selected = [row["shape"][0], 1, row["shape"][0]]
            positions = [i-1 for i in selected]
            for method in ("read", "read_masks", "dataset_mask"):
                plans, costs, records, controls = {}, [], [], {}
                original_info = bridge._MaskPlan.info
                def plan_info(owner):
                    result = original_info(owner)
                    plans[owner._handle.value] = int(result.retained_host_bytes)
                    return result
                def quote(function):
                    def call(*args, **kwargs):
                        result = function(*args, **kwargs)
                        costs.append({field: int(getattr(result, field)) for field in (
                            "prepared_identity", "prepared_bytes", "sampling_plan_identity",
                            "sampling_plan_bytes", "execution_bytes")})
                        return result
                    return call
                def submitted(function, storage=False):
                    def call(*args, **kwargs):
                        result = function(*args, **kwargs)
                        facts, error = bridge._MaskCudaReceipt(), _core._error()
                        facts.abi_size = ct.sizeof(facts)
                        _core._check(bridge._library().cugeo_raster_mask_cuda_get_receipt(
                            result._handle, ct.byref(facts), ct.byref(error)), error)
                        payload = int(facts.retained_host_bytes)
                        if storage:
                            payload -= int(original_info(args[0]).retained_host_bytes)
                            for key in ("device_resource", "pinned_resource"):
                                resource = kwargs[key]
                                value = ct.c_size_t()
                                _core._check(bridge._library().cugeo_raster_mask_storage_resource_host_bytes(
                                    resource.info().record_capacity, ct.byref(value), ct.byref(error)), error)
                                controls[resource._handle.value] = value.value
                        records.append(payload)
                        return result
                    return call
                with self.subTest(source=name, method=method), io.open(CORPUS / (name + ".tif")) as reader, \
                     patch.object(bridge._MaskPlan, "info", plan_info), \
                     patch.object(_TiffWindowPrepared, "record_cost", quote(_TiffWindowPrepared.record_cost)), \
                     patch.object(NvTiffPrepared, "record_cost", quote(NvTiffPrepared.record_cost)), \
                     patch.object(bridge, "sample", submitted(bridge.sample)), \
                     patch.object(bridge, "finish_pixels", submitted(bridge.finish_pixels)), \
                     patch.object(bridge, "any_valid", submitted(bridge.any_valid)), \
                     patch.object(bridge._MaskPlan, "enqueue_storage", submitted(bridge._MaskPlan.enqueue_storage, True)):
                    if method == "read":
                        actual, receipt = reader.read(selected, fill_value=7, return_receipt=True)
                        expected = self.expected(row, "pixels_hex")[positions].copy()
                        expected[self.expected(row, "band_masks_hex")[positions] == 0] = 7
                    elif method == "read_masks":
                        actual, receipt = reader.read_masks(selected, return_receipt=True)
                        expected = self.expected(row, "band_masks_hex")[positions]
                    else:
                        actual, receipt = reader.dataset_mask(return_receipt=True)
                        expected = np.frombuffer(bytes.fromhex(row["dataset_mask_hex"]), "uint8").reshape(row["shape"][1:])
                    np.testing.assert_array_equal(cp.asnumpy(actual), expected)
                    shared = {}
                    for cost in costs:
                        for kind in ("prepared", "sampling_plan"):
                            if cost[kind + "_identity"]:
                                shared[kind, cost[kind + "_identity"]] = cost[kind + "_bytes"]
                    # The mask/array contracts charge each actual native stage and
                    # distinct shared plan/control body once, not a per-view quota.
                    expected_host = (sum(plans.values()) + sum(records) + sum(controls.values())
                        + sum(shared.values()) + sum(cost["execution_bytes"] for cost in costs))
                    self.assertEqual(receipt.retained_host_bytes, expected_host)

    def test_allocating_budget_same_plan_failures_empty_and_close_retry(self):
        import ctypes as ct
        import gc
        import weakref
        from unittest.mock import patch
        from cugeo.raster.io import _reader_cuda, _tiff_pixels_cuda
        cp = self.cp
        created, consumed, outputs = [], [], []
        prepare, compose = _tiff_pixels_cuda.prepare_allocating, _tiff_pixels_cuda._compose
        def preparing(*args, **kwargs):
            plan = prepare(*args, **kwargs)
            created.append(plan)
            return plan
        def composing(*args, **kwargs):
            consumed.append(kwargs["plan"])
            outputs.append(weakref.ref(args[4]))
            return compose(*args, **kwargs)
        faults = ct.CDLL(os.environ["CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY"])
        faults.cugeo_test_nvtiff_close_failure.argtypes = [ct.c_uint]
        name = "all_valid"
        expected = self.expected(self.cases[name], "pixels_hex")
        with io.open(CORPUS / (name + ".tif")) as reader, \
             patch.object(_tiff_pixels_cuda, "prepare_allocating", preparing), \
             patch.object(_tiff_pixels_cuda, "_compose", composing):
            pool = cp.get_default_memory_pool()
            for policy in (False, True):
                options = dict(policy=io.ReadPolicy(memory_budget_bytes=1 << 20)) if policy else dict(memory_budget_bytes=1 << 20)
                before = pool.total_bytes()
                with self.assertRaises(CugeoRasterError) as caught:
                    reader.read(out_shape=(3, 1024, 1024), **options)
                self.assertEqual(caught.exception.code, 8)
                self.assertEqual(pool.total_bytes(), before)
            def failed_allocator(_):
                raise MemoryError("injected caller allocator failure")
            with cp.cuda.using_allocator(failed_allocator), self.assertRaises(MemoryError):
                reader.read()
            self.assertFalse(created[-1]._handle)
            with self.assertRaises(TypeError):
                reader.read(stream="invalid-stream")
            self.assertFalse(created[-1]._handle)
            with self.assertRaises(CugeoRasterError) as caught:
                reader.read(context=1)
            self.assertEqual(caught.exception.code, 5)
            self.assertFalse(created[-1]._handle)
            for indexes, positions in ((1, [0]), ([1], [0]), ([3, 1, 3], [2, 0, 2])):
                actual, _ = reader.read(indexes, return_receipt=True)
                self.assertIs(consumed[-1], created[-1])
                self.assertFalse(created[-1]._handle)
                want = expected[positions]
                np.testing.assert_array_equal(cp.asnumpy(actual), want[0] if isinstance(indexes, int) else want)
            empty, receipt = reader.read(window=RasterWindow(0, 0, 0, 0), return_receipt=True)
            self.assertEqual(empty.shape, (3, 0, 0))
            self.assertEqual(receipt.output_bytes, 0)
            self.assertFalse(created[-1]._handle)
            observe = _reader_cuda._wait_and_close
            def failed_close(route):
                faults.cugeo_test_nvtiff_close_failure(1)
                try:
                    return observe(route)
                finally:
                    faults.cugeo_test_nvtiff_close_failure(0)
            try:
                with patch.object(_reader_cuda, "_wait_and_close", failed_close), \
                     self.assertRaises(CugeoRasterError) as caught:
                    reader.read(return_receipt=True)
                self.assertEqual(caught.exception.code, 6)
                del caught
                self.assertIs(consumed[-1], created[-1])
                self.assertTrue(created[-1]._handle)
                gc.collect()
                self.assertIsNotNone(outputs[-1]())
                np.testing.assert_array_equal(cp.asnumpy(outputs[-1]()), expected)
                reader.close()
                self.assertFalse(created[-1]._handle)
                gc.collect()
                self.assertIsNone(outputs[-1]())
            finally:
                faults.cugeo_test_nvtiff_close_failure(0)
                reader.close()

    def test_missing_cupy_keeps_foreign_generation_and_refuses_private_buffers(self):
        import sys
        from unittest.mock import patch
        from cugeo.raster.io._mask_views_cuda import _ArrayView
        cp = self.cp
        for name in ("all_valid", "external_shared_strip_none"):
            row = self.cases[name]
            with self.subTest(source=name), io.open(CORPUS / (name + ".tif")) as reader:
                pixels = cp.full(row["shape"], 93, dtype=row["dtype"])
                masks = cp.full(row["shape"], 93, dtype="uint8")
                pixel_view = _ArrayView(pixels, pixels.__cuda_array_interface__)
                mask_view = _ArrayView(masks, masks.__cuda_array_interface__)
                with patch.dict(sys.modules, {"cupy": None}):
                    for call in (reader.read, reader.read_masks):
                        with self.assertRaises(CugeoRasterError) as caught:
                            call(stream=0)
                        self.assertEqual(caught.exception.code, 2)
                    with self.assertRaises(CugeoRasterError) as caught:
                        reader.read(out=pixel_view, stream=0)
                    self.assertEqual(caught.exception.code, 2)
                    if name == "all_valid":
                        returned, _ = reader.read_masks(out=mask_view, stream=0, return_receipt=True)
                        self.assertIs(returned, mask_view)
                    else:
                        with self.assertRaises(CugeoRasterError) as caught:
                            reader.read_masks(out=mask_view, stream=0)
                        self.assertEqual(caught.exception.code, 2)
                np.testing.assert_array_equal(cp.asnumpy(pixels), 93)
                np.testing.assert_array_equal(cp.asnumpy(masks), self.expected(row, "band_masks_hex")
                    if name == "all_valid" else np.full(row["shape"], 93, dtype="uint8"))

    def test_public_nodata_nan_absence_crops_resize_order_and_bounded_fill(self):
        from fractions import Fraction
        import subprocess
        reference = os.environ.get("CUGEO_RASTERIO_FILL_PYTHON")
        if not reference:
            raise RuntimeError("ordinary nodata fill requires pinned Rasterio 1.4.4")
        program = """import json,sys,numpy as np,rasterio
from rasterio.windows import Window
assert (rasterio.__version__,rasterio.__gdal_version__)==('1.4.4','3.8.4')
with rasterio.open(sys.argv[1]) as ds:
 rows=[]
 for window in (Window(.25,0,ds.width-.5,ds.height),Window(-.5,0,ds.width,ds.height)):
  data=ds.read(window=window,out_shape=(ds.count,3,7),fill_value=7,masked=False)
  rows.append(np.ascontiguousarray(data).tobytes().hex())
 print(json.dumps(rows))"""
        root = CORPUS.parent / "dataset_masks"
        oracle = json.loads((root / "oracles.json").read_text())
        cp = self.cp
        for name in ("nodata", "nan_nodata", "undeclared_nan", "alpha_nodata"):
            row = oracle[name]
            pixels = self.expected(row, "pixels_hex")
            validity = np.asarray(row["band_masks"], dtype="uint8")
            dataset = np.asarray(row["dataset_mask"], dtype="uint8")
            bands, height, width = pixels.shape
            filled = json.loads(subprocess.check_output(["uv", "run", "--no-project", "--python",
                reference, "python", "-c", program, str(root / (name + ".tif"))], text=True))
            windows = ((Fraction(1,4), Fraction(0), Fraction(width)-Fraction(1,2), Fraction(height)),
                       (Fraction(-1,2), Fraction(0), Fraction(width), Fraction(height)))
            for index, window in enumerate(windows):
                left, top, w, h = window
                right, bottom = min(width,left+w), min(height,top+h)
                left, top = max(Fraction(0),left), max(Fraction(0),top)
                xs = [int((left + Fraction(2*c+1,14)*(right-left)) // 1) for c in range(7)]
                ys = [int((top + Fraction(2*r+1,6)*(bottom-top)) // 1) for r in range(3)]
                raw = pixels[:, np.asarray(ys)[:,None], np.asarray(xs)[None,:]]
                masks = validity[:, np.asarray(ys)[:,None], np.asarray(xs)[None,:]]
                combined = dataset[np.asarray(ys)[:,None],np.asarray(xs)[None,:]]
                fill = np.frombuffer(bytes.fromhex(filled[index]), row["dtype"]).reshape(bands,3,7)
                request = RasterWindow(*(float(v) for v in window))
                with io.open(root / (name + ".tif")) as reader:
                    for indexes in (bands, [bands], [bands,1,bands]):
                        selected = [indexes-1] if isinstance(indexes,int) else [v-1 for v in indexes]
                        shape = (3,7) if isinstance(indexes,int) else (len(selected),3,7)
                        for method in ("read", "read_masks"):
                            for explicit in ((False,True) if method != "read_masks" else (False,)):
                                with self.subTest(source=name, window=request, indexes=indexes,
                                                  method=method, fill=explicit):
                                    want = (masks if method == "read_masks" else fill if explicit else raw)[selected].reshape(shape)
                                    backing = cp.full(tuple(2*n for n in shape),93,dtype=want.dtype)
                                    output = backing[tuple(slice(None,None,2) for _ in shape)]
                                    options = dict(window=request, return_receipt=True)
                                    if explicit:
                                        options["fill_value"] = 7
                                    returned, _ = getattr(reader, method)(indexes, out=output, **options)
                                    self.assertIs(returned,output)
                                    expected = np.full(backing.shape,93,dtype=want.dtype)
                                    expected[tuple(slice(None,None,2) for _ in shape)] = want
                                    np.testing.assert_array_equal(cp.asnumpy(backing).view("uint8"), expected.view("uint8"))
                    backing = cp.full((6,14),93,dtype="uint8")
                    output = backing[::2,::2]
                    returned, _ = reader.dataset_mask(out=output,window=request,return_receipt=True)
                    self.assertIs(returned,output)
                    expected = np.full((6,14),93,dtype="uint8")
                    expected[::2,::2] = combined
                    np.testing.assert_array_equal(cp.asnumpy(backing),expected)

    def test_future_private_backings_fit_foreign_parent_and_actual_growth_stops(self):
        from unittest.mock import patch
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared
        cp = self.cp
        name = "external_shared_strip_none"
        path = CORPUS / (name + ".tif")
        row = self.cases[name]
        pixels = self.expected(row, "pixels_hex")
        masks = self.expected(row, "band_masks_hex")
        self.assertTrue(all(flag & 2 for flag in row["mask_flags"]))
        # Pinned GDAL source bytes and exact integer half-center nearest mapping
        # define the resized oracle independently of the native geometry owner.
        ys = (2 * np.arange(128) + 1) * pixels.shape[1] // 256
        xs = (2 * np.arange(128) + 1) * pixels.shape[2] // 256
        pixels = pixels[:, ys[:, None], xs[None, :]]
        masks = masks[:, ys[:, None], xs[None, :]]
        class Foreign:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = owner.__cuda_array_interface__
        for method in ("read", "read_masks", "dataset_mask"):
            expected = pixels if method == "read" else masks[0] if method == "dataset_mask" else masks
            bands = 1 if method == "dataset_mask" else len(expected)
            pool = cp.cuda.MemoryPool()
            with self.subTest(method=method), cp.cuda.Stream(non_blocking=True) as stream, \
                 cp.cuda.using_allocator(pool.malloc):
                reserve = cp.empty(1 << 20, dtype="uint8")
                del reserve
                backing = cp.full((128, 130, bands), 93, dtype=expected.dtype)
                view = backing[:, 1:-1].transpose(2, 0, 1)
                output = Foreign(view[0] if method == "dataset_mask" else view)
                parent = bridge._backing(output, bridge._descriptor(output, writable=True)[0])
                self.assertEqual(parent.capacity, 1 << 20)
                original_empty = cp.empty
                observed = []
                def empty(*args, **kwargs):
                    array = original_empty(*args, **kwargs)
                    observed.append((int(array.data.mem.ptr), int(array.data.mem.size)))
                    return array
                with io.open(path) as reader, patch.object(cp, "empty", new=empty):
                    read = getattr(reader, method)
                    returned, receipt = read(out=output, stream=stream, return_receipt=True)
                    self.assertIs(returned, output)
                    self.assertTrue(observed)
                    for base, capacity in observed:
                        self.assertLessEqual(parent.base, base)
                        self.assertGreaterEqual(parent.end, base + capacity)
                    exact = parent.capacity + receipt.retained_host_bytes + receipt.pinned_scratch_capacity_bytes
                    canary = np.full(backing.shape, 93, dtype=expected.dtype)
                    canary[:, 1:-1] = (expected[None] if method == "dataset_mask" else expected).transpose(1, 2, 0)
                    np.testing.assert_array_equal(cp.asnumpy(backing), canary)
                    submissions = []
                    def wrap(function):
                        def call(*args, **kwargs):
                            submissions.append(1)
                            return function(*args, **kwargs)
                        return call
                    with patch.object(bridge._MaskPlan, "enqueue_storage", new=wrap(bridge._MaskPlan.enqueue_storage)), \
                         patch.object(_TiffWindowPrepared, "enqueue", new=wrap(_TiffWindowPrepared.enqueue)):
                        backing.fill(93)
                        with self.assertRaises(CugeoRasterError) as caught:
                            read(out=output, stream=stream, memory_budget_bytes=exact - 1)
                        self.assertEqual(caught.exception.code, 8)
                        self.assertEqual(submissions, [])
                        np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                        returned, checked = read(out=output, stream=stream,
                            memory_budget_bytes=exact, return_receipt=True)
                        self.assertIs(returned, output)
                        np.testing.assert_array_equal(cp.asnumpy(backing), canary)
                        self.assertEqual(checked.retained_host_bytes, receipt.retained_host_bytes)
                        self.assertEqual(checked.intermediate_device_capacity_bytes, 0)
                        self.assertEqual(checked.intermediate_device_allocation_count, 0)
                        for exhausted in (False, True):
                            allocations = []
                            submissions.clear()
                            backing.fill(93)
                            def allocator(size):
                                allocations.append(size)
                                if exhausted:
                                    raise MemoryError("injected intermediate allocator exhaustion")
                                memory = cp.cuda.Memory(2 << 20)
                                self.assertTrue(memory.ptr >= parent.end or memory.ptr + memory.size <= parent.base)
                                return cp.cuda.MemoryPointer(memory, 0)
                            with cp.cuda.using_allocator(allocator), self.assertRaises(
                                    MemoryError if exhausted else CugeoRasterError) as caught:
                                read(out=output, stream=stream, memory_budget_bytes=exact)
                            if exhausted:
                                self.assertIs(type(caught.exception), MemoryError)
                            else:
                                self.assertEqual(caught.exception.code, 8)
                            self.assertEqual(len(allocations), 1)
                            self.assertEqual(submissions, [])
                            np.testing.assert_array_equal(cp.asnumpy(backing), 93)

    def test_foreign_output_contains_private_pool_regions_without_double_charge(self):
        cp = self.cp
        class Foreign:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = owner.__cuda_array_interface__
        name = "external_shared_strip_none"
        row = self.cases[name]
        for method in ("read", "read_masks", "dataset_mask"):
            with self.subTest(method=method), cp.cuda.Stream(non_blocking=True) as stream:
                expected = (np.frombuffer(bytes.fromhex(row["dataset_mask_hex"]), "uint8").reshape(row["shape"][1:])
                    if method == "dataset_mask" else self.expected(row,
                        "pixels_hex" if method == "read" else "band_masks_hex"))
                pool = cp.cuda.MemoryPool()
                with cp.cuda.using_allocator(pool.malloc):
                    reserve = cp.empty(1 << 20, dtype="uint8")
                    del reserve
                    backing = cp.full(tuple(2 * n for n in expected.shape), 93, dtype=expected.dtype)
                    output = backing[tuple(slice(None, None, 2) for _ in expected.shape)]
                    foreign = Foreign(output)
                    descriptor = bridge._descriptor(foreign, writable=True)[0]
                    region = bridge._backing(foreign, descriptor)
                    with io.open(CORPUS / (name + ".tif")) as reader:
                        read = getattr(reader, method)
                        returned, receipt = read(out=foreign, stream=stream, return_receipt=True)
                        self.assertIs(returned, foreign)
                        exact = region.capacity + receipt.retained_host_bytes + receipt.pinned_scratch_capacity_bytes
                        backing.fill(93)
                        with self.assertRaises(CugeoRasterError) as caught:
                            read(out=foreign, stream=stream, memory_budget_bytes=exact - 1)
                        self.assertEqual(caught.exception.code, 8)
                        np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                        returned, receipt = read(out=foreign, stream=stream,
                            memory_budget_bytes=exact, return_receipt=True)
                        self.assertIs(returned, foreign)
                want = np.full(backing.shape, 93, dtype=expected.dtype)
                want[tuple(slice(None, None, 2) for _ in expected.shape)] = expected
                np.testing.assert_array_equal(cp.asnumpy(backing), want)
                self.assertEqual(receipt.intermediate_device_capacity_bytes, 0)
                self.assertEqual(receipt.intermediate_device_allocation_count, 0)
                self.assertEqual(receipt.device_to_host_bytes, None if method == "read" else 0)

    def test_public_real_sdk_failure_after_decode_drains_before_retry(self):
        import ctypes as ct
        cp = self.cp
        library = os.environ.get("CUGEO_RASTER_MASK_NVTIFF_FAILURE_LIBRARY")
        if not library:
            raise RuntimeError("SDK failure qualification requires the real nvTIFF decode interposer")
        fault = ct.CDLL(library)
        fault.cugeo_test_mask_nvtiff_failure.argtypes = [ct.c_uint]
        fault.cugeo_test_mask_nvtiff_decoded_before_failure.restype = ct.c_uint
        for name in ("all_valid", "grayalpha_uint16_deflate", "external_shared_strip_lzw"):
            row = self.cases[name]
            for method in ("read", "read_masks", "dataset_mask"):
                if name == "all_valid" and method != "read":
                    continue
                with self.subTest(source=name, method=method), cp.cuda.Stream(non_blocking=True) as stream, \
                     io.open(CORPUS / (name + ".tif")) as reader:
                    if method == "dataset_mask":
                        expected = np.frombuffer(bytes.fromhex(row["dataset_mask_hex"]),"uint8").reshape(row["shape"][1:])
                    else:
                        expected = self.expected(row,"pixels_hex" if method == "read" else "band_masks_hex")
                    for destination_dtype in ((expected.dtype, np.dtype("float64")) if method == "read" else (expected.dtype,)):
                        backing = cp.full(tuple(2*n for n in expected.shape),93,dtype=destination_dtype)
                        output = backing[tuple(slice(None,None,2) for _ in expected.shape)]
                        def read():
                            return getattr(reader,method)(out=output,stream=stream,return_receipt=True)
                        try:
                            fault.cugeo_test_mask_nvtiff_failure(1)
                            with self.assertRaises(CugeoRasterError) as caught:
                                read()
                            self.assertEqual(caught.exception.code,4)
                            self.assertGreater(fault.cugeo_test_mask_nvtiff_decoded_before_failure(),0)
                            np.testing.assert_array_equal(cp.asnumpy(backing),93)
                            fault.cugeo_test_mask_nvtiff_failure(0)
                            returned, _ = read()
                            self.assertIs(returned,output)
                            want = np.full(backing.shape,93,dtype=destination_dtype)
                            want[tuple(slice(None,None,2) for _ in expected.shape)] = expected
                            np.testing.assert_array_equal(cp.asnumpy(backing),want)
                        finally:
                            fault.cugeo_test_mask_nvtiff_failure(0)

    def test_selected_native_pixels_and_independent_byte_codecs(self):
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            for name, row in self.cases.items():
                with self.subTest(source=name), io.open(CORPUS / (name + ".tif")) as reader:
                    prepared = bridge.prepare_tiff_source(reader._source, stream=stream)
                    try:
                        self.check_decode(prepared, self.expected(row, "pixels_hex"))
                    finally:
                        prepared.close()
                    if row["source_family"] != "external":
                        continue
                    if row["storage"]["bands"] > 1 and row["storage"]["interleave"] == "BAND":
                        # The native NONE block assembly has its own independent
                        # coverage for separate-plane storage; SDK admission refuses.
                        with self.assertRaises(CugeoRasterError) as caught:
                            bridge.prepare_tiff_source(reader._source, mask_band=0, stream=stream)
                        self.assertEqual(caught.exception.code, 2)
                        continue
                    prepared = bridge.prepare_tiff_source(reader._source, mask_band=0, stream=stream)
                    try:
                        bands = prepared._image_info["bands"]
                        self.check_decode(prepared, self.expected(row, "band_masks_hex")[:bands])
                    finally:
                        prepared.close()

    def test_default_stream_sources_survive_replacement_unlink_and_reader_close(self):
        cp = self.cp
        for value in (0, 1, 2):
            for replace in (False, True):
                with self.subTest(stream=value, replace=replace), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "source.tif"
                    name = "external_shared_strip_none"
                    row = self.cases[name]
                    shutil.copyfile(CORPUS / (name + ".tif"), path)
                    shutil.copyfile(CORPUS / (name + ".tif.msk"), str(path) + ".msk")
                    with cp.cuda.ExternalStream(value):
                        reader = io.open(path)
                        if replace:
                            path.unlink()
                            Path(str(path) + ".msk").unlink()
                            replacement = "external_replacement_shared_strip_none"
                            shutil.copyfile(CORPUS / (replacement + ".tif"), path)
                            shutil.copyfile(CORPUS / (replacement + ".tif.msk"), str(path) + ".msk")
                        pixel = bridge.prepare_tiff_source(reader._source, stream=value)
                        mask = bridge.prepare_tiff_source(reader._source, mask_band=0, stream=value)
                        reader.close()
                        path.unlink()
                        Path(str(path) + ".msk").unlink()
                        try:
                            self.check_decode(pixel, self.expected(row, "pixels_hex"))
                            self.check_decode(mask, self.expected(row, "band_masks_hex")[:1])
                        finally:
                            pixel.close()
                            mask.close()

    def test_native_nearest_sampling_keeps_each_original_band(self):
        from cugeo.raster import _read_geometry
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        comparisons = 0
        with stream:
            for name, row in self.cases.items():
                for probe in row["nearest_probes"]:
                    with self.subTest(source=name, window=probe["window"]), io.open(CORPUS / (name + ".tif")) as reader:
                        shape = probe["shape"]
                        expected = np.stack([np.frombuffer(bytes.fromhex(v), row["dtype"]).reshape(shape)
                                             for v in probe["pixels_hex"]])
                        request = _read_geometry.request(RasterWindow(*probe["window"]), reader.metadata.images[0],
                            shape, boundless=False, fill_value=None)
                        prepared = _TiffWindowPrepared(reader._source, request, RasterResampling.nearest, stream)
                        scratch = prepared._receipt.scratch
                        decoded = cp.empty((scratch.height, scratch.width, scratch.bands), dtype=row["dtype"]).transpose(2, 0, 1)
                        backing = cp.full((shape[0], shape[1] + 2, row["shape"][0]), 93, dtype=row["dtype"])
                        output = backing[:, 1:-1].transpose(2, 0, 1)
                        status = cp.empty(shape[0] * shape[1], dtype="uint8")
                        execution = prepared.enqueue(decoded, output, status)
                        prepared.close()
                        reader.close()
                        try:
                            execution.wait()
                            np.testing.assert_array_equal(cp.asnumpy(output), expected)
                            np.testing.assert_array_equal(cp.asnumpy(backing[:, (0, -1)]), 93)
                            self.assertEqual(execution.explain()["decoded_bytes"], int(scratch.extent_bytes))
                            comparisons += 1
                        finally:
                            execution.close()
        self.assertGreater(comparisons, 0)

    def test_ordinary_native_windows_default_streams_and_retained_resources(self):
        from cugeo.raster import _read_geometry
        from cugeo.raster.cuda import MemoryResource
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared
        cp = self.cp
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        streams = (0, 1, 2, cp.cuda.Stream(non_blocking=True))
        for stream in streams:
            value = getattr(stream, "ptr", stream)
            for use_resources in (False, True):
                with self.subTest(stream=value, resources=use_resources), cp.cuda.ExternalStream(value):
                    device = pinned = None
                    if use_resources:
                        device = MemoryResource.cuda_async_pool(cuda_context=context,
                            device_ordinal=0, capacity_bytes=64 << 20, record_capacity=128)
                        pinned = MemoryResource.cuda_async_pool(cuda_context=context,
                            device_ordinal=0, capacity_bytes=4 << 20, record_capacity=128,
                            residency="pinned-host")
                    try:
                        row = self.cases["all_valid"]
                        probe = row["nearest_probes"][1]
                        for outside in (False, True):
                            reader = io.open(CORPUS / "all_valid.tif")
                            info = reader.metadata.images[0]
                            shape = (2, 3) if outside else tuple(probe["shape"])
                            window = (RasterWindow(info.width + 5, info.height + 5, 3, 2)
                                      if outside else RasterWindow(*probe["window"]))
                            expected = (np.zeros((info.bands, *shape), dtype=row["dtype"])
                                if outside else np.stack([np.frombuffer(bytes.fromhex(v), row["dtype"])
                                    .reshape(shape) for v in probe["pixels_hex"]]))
                            request = _read_geometry.request(window, info, shape,
                                boundless=outside, fill_value=None)
                            before = None if device is None else device.info().allocation_requests
                            prepared = _TiffWindowPrepared(reader._source, request,
                                RasterResampling.nearest, stream, ordinary_read=True,
                                device_resource=device, pinned_resource=pinned)
                            reader.close()
                            scratch = prepared._receipt.scratch
                            decoded = (cp.empty((scratch.height, scratch.width, scratch.bands),
                                dtype=row["dtype"]).transpose(2, 0, 1) if scratch.extent_bytes else None)
                            backing = cp.full((shape[0], shape[1] + 2, info.bands), 93, dtype=row["dtype"])
                            output = backing[:, 1:-1].transpose(2, 0, 1)
                            status = cp.empty(shape[0] * shape[1], dtype="uint8")
                            execution = prepared.enqueue(decoded, output, status)
                            prepared.close()
                            try:
                                execution.wait()
                                np.testing.assert_array_equal(cp.asnumpy(output), expected)
                                np.testing.assert_array_equal(cp.asnumpy(backing[:, (0, -1)]), 93)
                                facts = execution.explain()
                                self.assertEqual(facts["decoded_bytes"], int(scratch.extent_bytes))
                                self.assertEqual(facts["decode_required"], not outside)
                            finally:
                                execution.close()
                            if device is not None:
                                after = device.info().allocation_requests
                                if outside:
                                    self.assertEqual(after, before,
                                        "outside sampling must acquire no decoder or SDK storage")
                                else:
                                    self.assertGreater(after, before)
                                    self.assertGreater(pinned.info().allocation_requests, 0)
                    finally:
                        if pinned is not None:
                            pinned.close()
                        if device is not None:
                            device.close()

    def test_advanced_default_streams_and_ordinary_method_admission(self):
        from cugeo.raster import _read_geometry
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared
        cp = self.cp
        with io.open(CORPUS / "all_valid.tif") as reader:
            info = reader.metadata.images[0]
            request = _read_geometry.request(RasterWindow(0, 0, info.width, info.height), info, None,
                boundless=False, fill_value=None)
            for stream in (0, 1, 2):
                with self.subTest(stream=stream), cp.cuda.ExternalStream(stream):
                    prepared = _TiffWindowPrepared(reader._source, request, RasterResampling.nearest, stream)
                    try:
                        scratch = prepared._receipt.scratch
                        decoded = cp.empty((scratch.height, scratch.width, scratch.bands), dtype=info.dtype.value).transpose(2, 0, 1)
                        output = cp.empty((info.height, info.width, info.bands), dtype=info.dtype.value).transpose(2, 0, 1)
                        status = cp.empty(info.height * info.width, dtype=cp.uint8)
                        execution = prepared.enqueue(decoded, output, status)
                        try:
                            execution.wait()
                        finally:
                            execution.close()
                        np.testing.assert_array_equal(cp.asnumpy(output), self.expected(self.cases["all_valid"], "pixels_hex"))
                    finally:
                        prepared.close()
            with self.assertRaises(CugeoRasterError) as caught:
                _TiffWindowPrepared(reader._source, request, RasterResampling.bilinear,
                    cp.cuda.Stream(non_blocking=True), ordinary_read=True)
            self.assertEqual(caught.exception.code, 2)

    def test_window_resource_exhaustion_preserves_output_and_invalid_controls(self):
        import ctypes as ct
        from cugeo.raster import _read_geometry, _core
        from cugeo.raster.cuda import MemoryResource
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared, _receipt
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=1, record_capacity=128)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=4 << 20, record_capacity=128, residency="pinned-host")
        try:
            with stream, io.open(CORPUS / "all_valid.tif") as reader:
                info = reader.metadata.images[0]
                request = _read_geometry.request(RasterWindow(0, 0, info.width, info.height),
                    info, None, boundless=False, fill_value=None)
                prepared = _TiffWindowPrepared(reader._source, request, RasterResampling.nearest,
                    stream, ordinary_read=True, device_resource=device, pinned_resource=pinned)
                scratch = prepared._receipt.scratch
                decoded = cp.empty((scratch.height, scratch.width, scratch.bands),
                    dtype=info.dtype).transpose(2, 0, 1)
                backing = cp.full((info.height, info.width + 2, info.bands), 93, dtype=info.dtype)
                output = backing[:, 1:-1].transpose(2, 0, 1)
                status = cp.full(info.width * info.height, 93, dtype="uint8")
                try:
                    with self.assertRaises(CugeoRasterError) as caught:
                        prepared.enqueue(decoded, output, status)
                    self.assertEqual(caught.exception.code, 8)
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                    np.testing.assert_array_equal(cp.asnumpy(status), 93)
                finally:
                    prepared.close()
                for flag, resource in ((2, None), (0, device._handle)):
                    handle, receipt, error = ct.c_void_p(1), _receipt(), _core._error()
                    code = _core._lib().cugeo_raster_nvtiff_window_prepare(reader._source._source,
                        0, ct.byref(request), 1, stream.ptr, flag, resource, None,
                        ct.byref(handle), ct.byref(receipt), ct.byref(error))
                    self.assertEqual(code, 1)
                    self.assertFalse(handle.value)
                for outside in (False, True):
                    invalid_request = (_read_geometry.request(
                        RasterWindow(info.width + 5, info.height + 5, 3, 2), info, None,
                        boundless=True, fill_value=None) if outside else request)
                    with self.subTest(outside=outside), self.assertRaises(CugeoRasterError) as caught:
                        _TiffWindowPrepared(reader._source, invalid_request, RasterResampling.nearest,
                            stream, ordinary_read=True, device_resource=pinned, pinned_resource=device)
                    self.assertEqual(caught.exception.code, 1)
        finally:
            pinned.close()
            device.close()

    def test_native_record_quotes_need_no_current_context_or_codec_submission(self):
        import ctypes as ct
        from cugeo.raster import _read_geometry
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        driver = bridge.cuda_driver.driver()
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        observer = ct.CDLL(os.environ["CUGEO_RASTER_MASK_WAIT_OBSERVER"])
        observer.cugeo_test_mask_all_wait_count.restype = ct.c_uint64
        observer.cugeo_test_mask_event_record_count.restype = ct.c_uint64
        with io.open(CORPUS / "all_valid.tif") as reader:
            info = reader.metadata.images[0]
            source = bridge.prepare_tiff_source(reader._source, stream=stream)
            request = _read_geometry.request(RasterWindow(0,0,info.width,info.height), info,
                None, boundless=False, fill_value=None)
            outside = _read_geometry.request(RasterWindow(info.width+2,info.height+2,3,2), info,
                None, boundless=True, fill_value=None)
            sampled = _TiffWindowPrepared(reader._source, request, RasterResampling.nearest,
                stream, ordinary_read=True)
            empty = _TiffWindowPrepared(reader._source, outside, RasterResampling.nearest,
                stream, ordinary_read=True)
            reader.close()
            try:
                snapshots = [bytes(owner.record_cost()) for owner in (source,sampled,empty)]
                observer.cugeo_test_mask_wait_begin()
                self.assertEqual(driver.cuCtxSetCurrent(None),0)
                try:
                    quotes = [owner.record_cost() for owner in (source,sampled,empty)]
                    self.assertEqual([bytes(quote) for quote in quotes],snapshots)
                    self.assertEqual(observer.cugeo_test_mask_event_record_count(),0)
                    self.assertEqual(observer.cugeo_test_mask_all_wait_count(),0)
                finally:
                    self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(context)),0)
                for quote in quotes:
                    self.assertGreater(quote.prepared_identity,0)
                    self.assertGreater(quote.prepared_bytes,0)
                    self.assertGreater(quote.execution_bytes,0)
                self.assertEqual(quotes[0].sampling_plan_identity,0)
                self.assertEqual(quotes[0].sampling_plan_bytes,0)
                self.assertGreater(quotes[1].sampling_plan_identity,0)
                self.assertGreater(quotes[1].sampling_plan_bytes,0)
                self.assertGreater(quotes[2].sampling_plan_identity,0)
                self.assertGreater(quotes[2].sampling_plan_bytes,0)
                self.assertGreater(quotes[1].execution_bytes,quotes[2].execution_bytes)
            finally:
                empty.close()
                sampled.close()
                source.close()

    def test_byte_source_failed_close_retains_output_resources_until_retry(self):
        import ctypes as ct
        import gc
        import weakref
        from cugeo.raster.cuda import MemoryResource
        cp = self.cp
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        faults = ct.CDLL(os.environ["CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY"])
        faults.cugeo_test_nvtiff_close_failure.argtypes = [ct.c_uint]
        stream = cp.cuda.Stream(non_blocking=True)
        device = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=64 << 20, record_capacity=128)
        pinned = MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
            capacity_bytes=4 << 20, record_capacity=128, residency="pinned-host")
        execution = prepared = None
        try:
            with stream, tempfile.TemporaryDirectory() as directory:
                name = "external_shared_strip_lzw"
                row = self.cases[name]
                path = Path(directory) / "retained.tif"
                shutil.copyfile(CORPUS / (name + ".tif"), path)
                shutil.copyfile(CORPUS / (name + ".tif.msk"), str(path) + ".msk")
                reader = io.open(path)
                prepared = bridge.prepare_tiff_source(reader._source, mask_band=0,
                    stream=stream, device_resource=device, pinned_resource=pinned)
                expected = self.expected(row,"band_masks_hex")[:1]
                output = cp.empty(expected.shape,dtype="uint8")
                retained = weakref.ref(output)
                reader.close()
                path.unlink()
                Path(str(path)+".msk").unlink()
                execution = prepared.decode_into(output)
                prepared.close()
                faults.cugeo_test_nvtiff_close_failure(1)
                with self.assertRaises(CugeoRasterError) as caught:
                    execution.close()
                self.assertEqual(caught.exception.code,6)
                del output
                gc.collect()
                self.assertIsNotNone(retained())
                np.testing.assert_array_equal(cp.asnumpy(retained()),expected)
                for resource in (device,pinned):
                    with self.assertRaises(CugeoRasterError) as caught:
                        resource.close()
                    self.assertEqual(caught.exception.code,3)
                faults.cugeo_test_nvtiff_close_failure(0)
                execution.close()
                execution = None
                gc.collect()
                self.assertIsNone(retained())
        finally:
            faults.cugeo_test_nvtiff_close_failure(0)
            if execution is not None:
                execution.close()
            if prepared is not None:
                prepared.close()
            pinned.close()
            device.close()

    def test_selected_overview_and_source_domain_nodata(self):
        from cugeo.raster import _read_geometry
        from cugeo.raster.io._tiff_sampling import _TiffWindowPrepared
        cp = self.cp
        root = CORPUS.parent / "dataset_masks"
        oracle = json.loads((root / "oracles.json").read_text())
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            for name in ("nodata", "nan_nodata", "undeclared_nan", "alpha_nodata", "internal_overview"):
                row = oracle[name]
                with self.subTest(source=name), io.open(root / (name + ".tif")) as reader:
                    sources = [(0, self.expected(row, "pixels_hex"))]
                    overviews = [image for image in reader.metadata.images if image.role == "overview"]
                    self.assertEqual(len(overviews), len(row["overviews"]))
                    for image, observed in zip(overviews, row["overviews"]):
                        shape = observed["shape"]
                        expected = np.stack([np.frombuffer(bytes.fromhex(v), row["dtype"]).reshape(shape)
                                             for v in observed["pixels_hex"]])
                        sources.append((image.index, expected))
                    for index, expected in sources:
                        prepared = bridge.prepare_tiff_source(reader._source, image=index, stream=stream)
                        try:
                            self.check_decode(prepared, expected)
                        finally:
                            prepared.close()
                        bands, height, width = expected.shape
                        info = next(image for image in reader.metadata.images if image.index == index)
                        request = _read_geometry.request(RasterWindow(0, 0, width, height), info, None,
                            boundless=False, fill_value=None)
                        prepared = _TiffWindowPrepared(reader._source, request,
                            RasterResampling.nearest, stream, image=index, ordinary_read=True)
                        decoded = cp.empty((height, width, bands), dtype=expected.dtype).transpose(2, 0, 1)
                        output = cp.empty((height, width, bands), dtype=expected.dtype).transpose(2, 0, 1)
                        status = cp.empty(height * width, dtype="uint8")
                        execution = prepared.enqueue(decoded, output, status)
                        prepared.close()
                        try:
                            execution.wait()
                            np.testing.assert_array_equal(cp.asnumpy(output), expected)
                            self.assertEqual(execution.explain()["decoded_bytes"], expected.nbytes)
                        finally:
                            execution.close()

    def test_semantic_source_errors_are_distinct_from_mask_profile_refusals(self):
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        with stream, io.open(CORPUS / "all_valid.tif") as reader:
            for kwargs in ({"image": 1 << 32}, {"mask_band": 500}):
                with self.subTest(kwargs=kwargs), self.assertRaises(CugeoRasterError) as caught:
                    bridge.prepare_tiff_source(reader._source, stream=stream, **kwargs)
                self.assertEqual(caught.exception.code, 1)
            with self.assertRaises(CugeoRasterError) as caught:
                bridge.prepare_tiff_source(reader._source, mask_band=0, stream=stream)
            self.assertEqual(caught.exception.code, 2)
            for kwargs in ({"image": -1}, {"image": 1 << 64}, {"mask_band": -1}, {"mask_band": 1 << 64}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    bridge.prepare_tiff_source(reader._source, stream=stream, **kwargs)

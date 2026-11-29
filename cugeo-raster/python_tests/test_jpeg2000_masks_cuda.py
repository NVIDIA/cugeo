# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real codec/native projection/common mask boundary qualification.

GDAL 3.8.4 fixtures supply original samples and masks independently. This
suite does not establish ordinary reader pixel/fill composition.
"""
from cugeo.raster.windows import Window as RasterWindow
from cugeo.raster.enums import Resampling as RasterResampling

from fractions import Fraction
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import unittest

import numpy as np
from cugeo.raster import CugeoRasterError, io
from cugeo.raster.io.sentinel2 import Sentinel2Product
from cugeo.raster.io._jpeg2000_masks import coverage_spec, sample_spec

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests/data/jpeg2000_masks"
FACTS = json.loads((CORPUS / "oracles.json").read_text())


def reference(fact, discard):
    row = fact if not discard else next(r for r in fact["resolutions"] if r["discard_levels"] == discard)
    arrays = []
    for key, dtype in (("pixels", fact["dtype"]), ("masks", "uint8")):
        record = row[key]
        raw = (CORPUS / record["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise AssertionError("independent reference hash mismatch")
        shape = row["shape"]
        values = np.frombuffer(raw, dtype=dtype)
        arrays.append(values.reshape(shape) if discard or key == "masks" else
                      values.reshape(shape[1], shape[2], shape[0]).transpose(2, 0, 1))
    return arrays


def sample_reference(fact, masks, window, boundless, shape, discard, padding=0):
    _, height, width = fact["shape"]
    x, y, w, h = map(Fraction, window.flatten())
    right, bottom = x + w, y + h
    if not boundless:
        x, right = max(0, min(width, x)), max(0, min(width, right))
        y, bottom = max(0, min(height, y)), max(0, min(height, bottom))
    result = np.full((masks.shape[0], *shape), padding, dtype=masks.dtype)
    for row in range(shape[0]):
        sy = y + Fraction(2 * row + 1, 2 * shape[0]) * (bottom - y)
        for col in range(shape[1]):
            sx = x + Fraction(2 * col + 1, 2 * shape[1]) * (right - x)
            if 0 <= sx < width and 0 <= sy < height:
                result[:, row, col] = masks[:, int(sy / (1 << discard)), int(sx / (1 << discard))]
    return result


def open_source(fact):
    if "product" not in fact:
        return io.jpeg2000.Jpeg2000Source(CORPUS / fact["path"])
    product = Sentinel2Product(CORPUS / fact["product"])
    reader = product.open_band("B02", resolution_metres=10)
    product.close()
    return reader._require_open(), reader


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand real JPEG2000 masks")
class Jpeg2000MasksCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, bridge, geometry
        import cupy as cp
        from cugeo.raster.io import _masks_cuda as bridge
        from cugeo.raster import _read_geometry as geometry
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("requested JPEG2000 CUDA suite has no device")
        cp.empty(1)

    def assert_code(self, code, function):
        with self.assertRaises(CugeoRasterError) as caught:
            function()
        self.assertEqual(caught.exception.code, code)

    def test_real_source_native_selected_windows_and_padded_common_boundary(self):
        rows, pixel_count, mask_count = [], 0, 0
        for name, discard in [("allvalid_u8", 0), ("native_nodata", 0), ("raw_u8", 0),
                              ("raw_u8_c1", 0), ("raw_u8_c4", 0), ("raw_u8_c4", 1),
                              ("allvalid_u16", 1), ("native_nodata_u16", 1),
                              ("safe_absent", 0), ("safe_zero", 0), ("safe_finite", 0),
                              ("geojp2_nodata", 0), ("geojp2_mask", 0)]:
            fact = FACTS[name]
            pixels, masks = reference(fact, discard)
            bands, height, width = fact["shape"]
            windows = [(RasterWindow(0, 0, width, height), False, (height, width)),
                       (RasterWindow(-.25, 1.25, width - .5, height - 1.5), False, (7, 11)),
                       (RasterWindow(-2, -1, width + 4, height + 2), True, (height + 2, width + 4))]
            for explicit in (False, True):
                stream = cp.cuda.Stream(non_blocking=True) if explicit else cp.cuda.get_current_stream()
                with stream:
                    context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
                    for window, boundless, shape in windows:
                        with self.subTest(source=name, discard=discard, window=window, explicit=explicit):
                            opened = open_source(fact)
                            source, reader = opened if isinstance(opened, tuple) else (opened, None)
                            info = source.info
                            request = geometry.request(window, info, shape, boundless=boundless, fill_value=None)
                            specs = [sample_spec(source, request, band, discard_levels=discard) for band in range(bands)]
                            grid = specs[0].grid
                            roi = grid.source_window
                            prepared = source.prepare_device(context=context, stream=stream, max_compressed_bytes=1 << 24)
                            decoded = cp.empty((roi.height, roi.width, bands), dtype=fact["dtype"]).transpose(2, 0, 1)
                            decode = prepared.read_device_into(decoded, discard_levels=discard,
                                window=RasterWindow(roi.x, roi.y, roi.width, roi.height), stream=stream, wait_for_slot=True)
                            self.assertIsNotNone(decode)
                            wanted = sample_reference(fact, masks, window, boundless, shape, discard)
                            selection = list(range(bands - 1, -1, -1)) + [0]
                            backing = cp.full((len(selection), shape[0] * 2, shape[1] * 2), 93, dtype="uint8")
                            output = backing[:, ::2, ::2]
                            executions = [bridge.sample(specs[band], None if specs[band].source.kind == 0 else decoded,
                                output[index], stream=stream, context=context, memory_budget_bytes=1 << 26,
                                owners=(prepared, decode, source)) for index, band in enumerate(selection)]
                            combined = cp.empty(shape, dtype="uint8")
                            joined = bridge.any_valid(output, combined, stream=stream, context=context,
                                memory_budget_bytes=1 << 26, owners=tuple(executions))
                            if reader:
                                reader.close()
                            else:
                                source.close()
                            prepared.close()
                            joined.wait()
                            np.testing.assert_array_equal(cp.asnumpy(combined), np.any(wanted[selection], axis=0).astype("uint8") * 255)
                            want_backing = np.full(backing.shape, 93, dtype="uint8")
                            want_backing[:, ::2, ::2] = wanted[selection]
                            np.testing.assert_array_equal(cp.asnumpy(backing), want_backing)
                            np.testing.assert_array_equal(cp.asnumpy(decoded), pixels[:, roi.y:roi.y + roi.height, roi.x:roi.x + roi.width])
                            rows.append({"source": name, "discard": discard, "explicit_stream": explicit,
                                         "decoder": decode.explain(), "mask": executions[0].explain(), "combine": joined.explain()})
                            pixel_count += decoded.size
                            mask_count += output.size + combined.size
                            joined.close()
                            for execution in executions:
                                execution.close()
                            decode.close()
        self.assertTrue(rows)
        if path := os.environ.get("CUGEO_RASTER_JP2_MASK_PYTHON_EVIDENCE"):
            Path(path).write_text(json.dumps({"cases": rows, "pixel_samples": pixel_count,
                                            "mask_samples": mask_count}, indent=2, default=str) + "\n")

    def test_public_masks_selection_rank_identity_and_nearest_pixel_pairs(self):
        for name in ("allvalid_u8", "native_nodata", "raw_u8_c1", "raw_u8_c4",
                     "safe_absent", "safe_zero", "safe_finite"):
            fact = FACTS[name]
            pixels, masks = reference(fact, 0)
            if "product" in fact:
                product = Sentinel2Product(CORPUS / fact["product"])
                reader = product.open_band("B02", resolution_metres=10)
                product.close()
            else:
                reader = io.open(CORPUS / fact["path"])
            with self.subTest(source=name), reader:
                for indexes, selection in ((1, [0]), ([1], [0]),
                                            ([fact["shape"][0], 1, fact["shape"][0]], [fact["shape"][0] - 1, 0, fact["shape"][0] - 1])):
                    want = masks[selection]
                    if isinstance(indexes, int):
                        want = want[0]
                    allocated, receipt = reader.read_masks(indexes, overview_policy="base", return_receipt=True)
                    self.assertIsInstance(allocated, cp.ndarray)
                    self.assertEqual(allocated.shape, want.shape)
                    np.testing.assert_array_equal(cp.asnumpy(allocated), want)
                    # The receipt contract preserves unknown vendor transfers.
                    if receipt.codec == "none":
                        self.assertEqual(receipt.device_to_host_bytes, 0)
                    else:
                        self.assertIsNone(receipt.device_to_host_bytes)
                    self.assertEqual(receipt.decoded_pixel_host_round_trip_bytes, 0)
                    backing = cp.full(tuple(2 * n for n in want.shape), 93, dtype="uint8")
                    output = backing[tuple(slice(None, None, 2) for _ in want.shape)]
                    self.assertIs(reader.read_masks(indexes, out=output, overview_policy="base"), output)
                    cp.cuda.get_current_stream().synchronize()
                    expected = np.full(backing.shape, 93, dtype="uint8")
                    expected[tuple(slice(None, None, 2) for _ in want.shape)] = want
                    np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                combined = reader.dataset_mask(overview_policy="base")
                cp.cuda.get_current_stream().synchronize()
                np.testing.assert_array_equal(cp.asnumpy(combined), np.any(masks, axis=0).astype("uint8") * 255)
                ordinary = reader.read(overview_policy="base", backend="nvjpeg2k")
                cp.cuda.get_current_stream().synchronize()
                np.testing.assert_array_equal(cp.asnumpy(ordinary), pixels)

    def test_public_recognized_gml_pixels_masks_and_early_reader_close(self):
        for name, fact in FACTS.items():
            if "gml_validity_profile" not in fact or fact["mask_refusal"]:
                continue
            pixels, masks = reference(fact, 0)
            for explicit in (False, True):
                stream = cp.cuda.Stream(non_blocking=True) if explicit else cp.cuda.get_current_stream()
                with self.subTest(source=name, explicit=explicit), stream:
                    reader = io.open(CORPUS / fact["path"])
                    original = reader.read(backend="nvjpeg2k", overview_policy="base")
                    all_masks = reader.read_masks(overview_policy="base")
                    selected = reader.read_masks([3, 1, 3], overview_policy="base")
                    scalar = reader.read_masks(2, overview_policy="base")
                    combined = reader.dataset_mask(overview_policy="base")
                    reader.close()
                    stream.synchronize()
                    np.testing.assert_array_equal(cp.asnumpy(original), pixels)
                    np.testing.assert_array_equal(cp.asnumpy(all_masks), masks)
                    np.testing.assert_array_equal(cp.asnumpy(selected), masks[[2, 0, 2]])
                    np.testing.assert_array_equal(cp.asnumpy(scalar), masks[1])
                    np.testing.assert_array_equal(cp.asnumpy(combined), np.any(masks, axis=0).astype("uint8") * 255)

    def test_public_uninspected_gml_masks_refuse_before_output_mutation(self):
        for name, fact in FACTS.items():
            if "gml_validity_profile" not in fact or not fact["mask_refusal"]:
                continue
            with self.subTest(source=name), io.open(CORPUS / fact["path"]) as reader:
                output = cp.full(tuple(fact["shape"]), 93, dtype="uint8")
                self.assert_code(2, lambda: reader.read_masks(out=output))
                self.assert_code(2, lambda: reader.dataset_mask(out=output[0]))
                np.testing.assert_array_equal(cp.asnumpy(output), 93)
                original = reader.read(backend="nvjpeg2k", overview_policy="base")
                cp.cuda.get_current_stream().synchronize()
                np.testing.assert_array_equal(cp.asnumpy(original), reference(fact, 0)[0])

    def test_native_geometric_coverage_does_not_admit_source_validity(self):
        rows = []
        for name in ("native_nodata_u16", "gml_grid", "gml_nil", "gml_alpha", "gml_unknown"):
            fact = FACTS[name]
            for discard in ((0, 1) if name == "native_nodata_u16" else (0,)):
                pixels, _ = reference(fact, discard)
                _, height, width = fact["shape"]
                shape = (17, 23)
                for window, boundless in ((RasterWindow(0, 0, width, height), False),
                                          (RasterWindow(1.25, .25, width - 2.5, height - .5), False),
                                          (RasterWindow(-2.25, -.25, width + .5, height + .5), False),
                                          (RasterWindow(-2, -1, width + 4, height + 2), True),
                                          (RasterWindow(width + 2, height + 1, 3, 2), True)):
                    for explicit in (False, True):
                        stream = cp.cuda.Stream(non_blocking=True) if explicit else cp.cuda.get_current_stream()
                        with self.subTest(source=name, discard=discard, window=window, boundless=boundless, explicit=explicit), stream:
                            with io.jpeg2000.Jpeg2000Source(CORPUS / fact["path"]) as source:
                                request = geometry.request(window, source.info, shape, boundless=boundless, fill_value=None)
                                if fact.get("mask_refusal"):
                                    self.assert_code(2, lambda: sample_spec(source, request, 0, discard_levels=discard))
                                spec = coverage_spec(source, request, discard_levels=discard)
                                self.assertEqual(spec.source.mask_flags, 0)
                                backing = cp.full((2 * shape[0], 2 * shape[1]), 93, dtype="uint8")
                                output = backing[::2, ::2]
                                job = bridge.sample(spec, None, output, stream=stream,
                                                    context=bridge.cuda_driver.current_context(bridge.cuda_driver.driver),
                                                    memory_budget_bytes=1 << 20, owners=(source,))
                            job.wait()
                            job.close()
                            coverage = np.full((1, *pixels.shape[-2:]), 255, dtype="uint8")
                            want = sample_reference(fact, coverage, window, boundless, shape, discard)[0]
                            expected = np.full(backing.shape, 93, dtype="uint8")
                            expected[::2, ::2] = want
                            np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                            with io.open(CORPUS / fact["path"]) as reader:
                                original = reader.read(window=window, boundless=boundless,
                                    out_shape=(fact["shape"][0], *shape), discard_levels=discard,
                                    backend="nvjpeg2k", **({"fill_value": 7} if boundless else {}))
                            stream.synchronize()
                            np.testing.assert_array_equal(cp.asnumpy(original),
                                sample_reference(fact, pixels, window, boundless, shape, discard, padding=7))
                            rows.append({"source": name, "discard": discard,
                                         "window": list(window.flatten()), "boundless": boundless,
                                         "explicit_stream": explicit, "shape": shape,
                                         "pixel_samples": original.size, "coverage_bytes": output.size})
        if path := os.environ.get("CUGEO_RASTER_JP2_COVERAGE_EVIDENCE"):
            Path(path).write_text(json.dumps({"cases": rows}, indent=2) + "\n")

    def test_completed_receipt_counts_actual_retained_mask_waits(self):
        observer = ct.CDLL(os.environ["CUGEO_RASTER_MASK_WAIT_OBSERVER"])
        observer.cugeo_test_mask_wait_count.restype = ct.c_uint64
        for dataset in (False, True):
            for supplied in (False, True):
                with self.subTest(dataset=dataset, supplied=supplied):
                    with io.open(CORPUS / FACTS["allvalid_u8"]["path"]) as reader:
                        method = reader.dataset_mask if dataset else reader.read_masks
                        shape = tuple(FACTS["allvalid_u8"]["shape"])
                        output = cp.empty(shape[1:] if dataset else shape, dtype="uint8") if supplied else None
                        observer.cugeo_test_mask_wait_begin()
                        actual, receipt = method(out=output, return_receipt=True, overview_policy="base")
                        # DatasetReadReceipt.wait_count reports actual host waits.
                        self.assertGreater(receipt.wait_count, 0)
                        self.assertEqual(receipt.wait_count, observer.cugeo_test_mask_wait_count())
                        if supplied:
                            self.assertIs(actual, output)
                        np.testing.assert_array_equal(cp.asnumpy(actual), 255)

    def test_supplied_cupy_publication_is_joined_before_output_write(self):
        import ctypes as ct
        from unittest.mock import patch
        producer = cp.cuda.Stream(non_blocking=True)
        consumer = cp.cuda.Stream(non_blocking=True)
        library = bridge._core._lib()
        record = library.cudaEventRecord
        record.argtypes = [ct.c_void_p, ct.c_void_p]
        record.restype = ct.c_int

        def reject_producer_record(event, stream):
            if stream.value == producer.ptr:
                return 1
            return record(event, stream)

        for dataset in (False, True):
            with self.subTest(dataset=dataset), io.open(CORPUS / "allvalid_u8.jp2") as reader, producer:
                output = cp.full((16, 32), 93, dtype="uint8")
                with patch.object(library, "cudaEventRecord", reject_producer_record):
                    operation = (lambda: reader.dataset_mask(out=output, stream=consumer)) if dataset else (
                        lambda: reader.read_masks(1, out=output, stream=consumer))
                    with self.assertRaises(CugeoRasterError) as caught:
                        operation()
                    self.assertIsNone(caught.exception.code)
                producer.synchronize()
                consumer.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(output), 93)

    def test_public_aggregate_host_budget_and_completed_receipt(self):
        from cugeo.raster.io._jpeg2000_masks import record_cost, record_payload_bytes

        # The compute budget includes known native source/lane/common records;
        # decoder scratch and opaque SDK controls retain their separate scope.
        for name in ("allvalid_u8", "native_nodata"):
            fact = FACTS[name]
            pixels, masks = reference(fact, 0)
            stream = cp.cuda.Stream(non_blocking=True)
            with stream, io.open(CORPUS / fact["path"]) as reader:
                source = reader._require_open()
                request = geometry.request(RasterWindow(0, 0, 32, 16), reader.metadata.images[0], (16, 32),
                                           boundless=False, fill_value=None)
                probe_output = cp.empty((16, 32), dtype="uint8")
                probe = bridge.sample(coverage_spec(source, request), None, probe_output,
                    stream=stream, context=bridge.cuda_driver.current_context(bridge.cuda_driver.driver),
                    memory_budget_bytes=1 << 20)
                try:
                    probe.wait()
                    primitive_host = probe.explain()["retained_host_bytes"]
                finally:
                    probe.close()
                self.assertGreater(primitive_host, 0)
                native_host = record_payload_bytes((record_cost(source),))
                if name == "native_nodata":
                    with source.prepare_device(context=bridge.cuda_driver.current_context(
                            bridge.cuda_driver.driver), stream=stream, max_compressed_bytes=1 << 28) as prepared:
                        native_host = record_payload_bytes((record_cost(source, prepared),))
                for indexes in (1, (1,), (3, 1, 3), (1, 2, 3), None):
                    dataset = indexes is None
                    shape = (16, 32) if dataset or indexes == 1 else (len(indexes), 16, 32)
                    backing_shape = (*shape[:-2], 32, 64)
                    backing = cp.full(backing_shape, 93, dtype="uint8")
                    output = backing[..., ::2, ::2]
                    descriptor, _ = bridge._descriptor(output, writable=True)
                    output_backing = bridge._backing_bytes(output, descriptor)
                    stages = masks.shape[0] + 1 if dataset else (1 if indexes == 1 else len(indexes))
                    intermediate_bytes = (masks.nbytes if dataset else 0) + (pixels.nbytes if name == "native_nodata" else 0)
                    required_host = native_host + stages * primitive_host
                    exact = output_backing + intermediate_bytes + required_host
                    operation = (lambda budget: reader.dataset_mask(out=output, stream=stream,
                        memory_budget_bytes=budget, return_receipt=True)) if dataset else (
                        lambda budget: reader.read_masks(indexes, out=output, stream=stream,
                        memory_budget_bytes=budget, return_receipt=True))
                    with self.subTest(source=name, indexes=indexes, budget="one-below"):
                        with self.assertRaises(CugeoRasterError) as caught:
                            operation(exact - 1)
                        self.assertEqual(caught.exception.code, 8)
                        self.assertFalse(getattr(caught.exception, "__notes__", ()))
                        stream.synchronize()
                        np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                    backing.fill(93)
                    with self.subTest(source=name, indexes=indexes, budget="exact"):
                        actual, receipt = operation(exact)
                        self.assertIs(actual, output)
                        expected = np.full(backing_shape, 93, dtype="uint8")
                        selected = masks[0] if indexes == 1 else (
                            np.any(masks != 0, axis=0).astype("uint8") * 255 if dataset else
                            masks[np.array(indexes) - 1])
                        expected[..., ::2, ::2] = selected
                        np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                        self.assertEqual(receipt.retained_host_bytes, required_host)

    def test_actual_intermediate_backings_are_admitted_before_writes(self):
        def enlarged_allocation(size):
            return cp.cuda.MemoryPointer(cp.cuda.Memory(size + 4096), 0)

        stream = cp.cuda.Stream(non_blocking=True)
        for name in ("allvalid_u8", "native_nodata"):
            with self.subTest(source=name), stream, io.open(CORPUS / FACTS[name]["path"]) as reader:
                backing = cp.full((32, 64), 93, dtype="uint8")
                output = backing[::2, ::2]
                # This admits logical intermediates and records but cannot retain
                # the larger allocations returned by the caller's allocator.
                budget = backing.nbytes + 8192
                with cp.cuda.using_allocator(enlarged_allocation):
                    self.assert_code(8, lambda: reader.dataset_mask(out=output, stream=stream,
                        memory_budget_bytes=budget))
                stream.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(backing), 93)

    def test_native_admission_accepts_current_allocator_backings(self):
        from cugeo.raster.io._jpeg2000_masks import admit_output
        for allocator in (cp.cuda.MemoryPool(), cp.cuda.MemoryAsyncPool()):
            for explicit in (False, True):
                stream = cp.cuda.Stream(non_blocking=True) if explicit else cp.cuda.get_current_stream()
                with self.subTest(allocator=type(allocator).__name__, explicit=explicit):
                    with cp.cuda.using_allocator(allocator.malloc), stream:
                        backing = cp.full((32, 64), 93, dtype="uint8")
                        output = backing[::2, ::2]
                        destination, _ = bridge._descriptor(output, writable=True)
                        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
                        options = bridge._options(context, stream.ptr, [(output, destination)], 1 << 20)
                        with io.jpeg2000.Jpeg2000Source(CORPUS / "allvalid_u8.jp2") as source:
                            request = geometry.request(RasterWindow(0, 0, 32, 16), source.info, (16, 32), boundless=False, fill_value=None)
                            admit_output(source, request, 1, False, 1 << 20, destination, options)
                            self.assert_code(1, lambda: admit_output(source, request, 1, 2, 1 << 20, destination, options))
                            destination.width -= 1
                            self.assert_code(1, lambda: admit_output(source, request, 1, False, 1 << 20, destination, options))
                            destination.width += 1
                            options.memory_budget_bytes = options.retained_device_bytes - 1
                            self.assert_code(8, lambda: admit_output(source, request, 1, False, 1 << 20, destination, options))
                            options.memory_budget_bytes = 1 << 20
                            options.context += 1
                            self.assert_code(5, lambda: admit_output(source, request, 1, False, 1 << 20, destination, options))
                        stream.synchronize()
                        np.testing.assert_array_equal(cp.asnumpy(backing), 93)

    def test_public_native_selected_fractional_clipped_and_boundless_pairs(self):
        fact = FACTS["native_nodata_u16"]
        bands, height, width = fact["shape"]
        shape = (31, 43)
        with io.open(CORPUS / fact["path"]) as reader:
            for discard in (0, 1):
                pixels, masks = reference(fact, discard)
                for window, boundless in ((RasterWindow(2.25, 1.25, width - 4.5, height - 2.5), False),
                                          (RasterWindow(-2.25, -.25, width + .5, height + .5), False),
                                          (RasterWindow(-2, -1, width + 4, height + 2), True)):
                    with self.subTest(discard=discard, window=window, boundless=boundless):
                        kwargs = dict(window=window, boundless=boundless, out_shape=(bands, *shape),
                                      discard_levels=discard, overview_policy="auto")
                        actual = reader.read(backend="nvjpeg2k", **kwargs, **({"fill_value": 7} if boundless else {}))
                        actual_masks = reader.read_masks(**kwargs)
                        cp.cuda.get_current_stream().synchronize()
                        np.testing.assert_array_equal(cp.asnumpy(actual), sample_reference(fact, pixels, window, boundless, shape, discard, padding=7))
                        np.testing.assert_array_equal(cp.asnumpy(actual_masks), sample_reference(fact, masks, window, boundless, shape, discard))

    def test_public_refusals_bounds_and_stream_retirement(self):
        import gc
        import weakref
        with io.open(CORPUS / "native_nodata.jp2") as reader:
            output = cp.full((16, 32), 93, dtype="uint8")
            self.assert_code(3, lambda: reader.read_masks(1, out=output, max_compressed_bytes=1))
            self.assert_code(8, lambda: reader.read_masks(1, out=output, memory_budget_bytes=output.nbytes - 1))
            self.assert_code(2, lambda: reader.read_masks(1, out=output, resampling=RasterResampling.bilinear))
            for bad in (cp.full((16, 32), 93, dtype="uint16"), cp.full((1, 16, 32), 93, dtype="uint8"), output[:, ::-1]):
                with self.assertRaises(ValueError):
                    reader.read_masks(1, out=bad)
                np.testing.assert_array_equal(cp.asnumpy(bad), 93)
            np.testing.assert_array_equal(cp.asnumpy(output), 93)
            outside, receipt = reader.read_masks(1, window=RasterWindow(-40, -40, 5, 5), boundless=True,
                max_compressed_bytes=1, overview_policy="base", return_receipt=True)
            np.testing.assert_array_equal(cp.asnumpy(outside), 0)
            self.assertEqual(receipt.storage_read_bytes, 0)
            empty, receipt = reader.read_masks(1, window=RasterWindow(0, 0, 0, 0), return_receipt=True)
            self.assertEqual(empty.shape, (0, 0))
            self.assertEqual(receipt.wait_count, 0)
        for explicit in (None, 0, cp.cuda.Stream(non_blocking=True)):
            producer = cp.cuda.Stream(non_blocking=True)
            consumer = cp.cuda.Stream(non_blocking=True)
            reader = io.open(CORPUS / "native_nodata.jp2")
            with producer:
                output = cp.empty((16, 32), dtype="uint8")
                returned = reader.read_masks(1, out=output, stream=explicit)
                self.assertIs(returned, output)
            selected = producer if explicit is None else explicit
            done = cp.cuda.Event()
            done.record(cp.cuda.ExternalStream(int(getattr(selected, "ptr", selected))))
            reader.close()
            with consumer:
                consumer.wait_event(done)
                observed = output.copy()
            consumer.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(observed), reference(FACTS["native_nodata"], 0)[1][0])
            retained = weakref.ref(output)
            del returned, output
            for job in reader._read_retirements:
                job.join()
            gc.collect()
            self.assertIsNone(retained())

    def test_partial_mask_submission_drains_existing_codec_and_pool(self):
        import contextlib
        import ctypes as ct
        import threading
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        path = os.environ.get("CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY")
        if not path:
            raise RuntimeError("requested mask suite requires the existing real failure-boundary preload")
        control = ct.CDLL(path)
        control.cugeo_test_affine_record_failure.argtypes = [ct.c_size_t, ct.c_uint]
        control.cugeo_test_affine_record_failure.restype = None
        control.cugeo_test_release_gather_gate.argtypes = []
        control.cugeo_test_release_gather_gate.restype = None
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        with contextlib.ExitStack() as owners:
            device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=128 << 20, record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context, device_resource=device,
                pinned_resource=pinned, decoder_lanes=1))
            reader = owners.enter_context(io.open(CORPUS / "native_nodata.jp2"))
            stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                output = cp.full((3, 16, 32), 93, dtype="uint8")
                reader.read_masks(out=output, stream=stream, jpeg2000_pool=pool, return_receipt=True)
                output.fill(93)
                control.cugeo_test_affine_record_failure(stream.ptr, 2)
                controller = threading.Thread(target=control.cugeo_test_release_gather_gate)
                controller.start()
                try:
                    self.assert_code(6, lambda: reader.read_masks(out=output, stream=stream, jpeg2000_pool=pool))
                finally:
                    control.cugeo_test_affine_record_failure(0, 0)
                    controller.join(20)
                self.assertFalse(controller.is_alive(), "partial failure lost its existing drain controller")
                self.assertEqual(pool.info().leased_states, 0)
                returned = reader.read_masks(out=output, stream=stream, jpeg2000_pool=pool, return_receipt=True)[0]
                self.assertIs(returned, output)
                np.testing.assert_array_equal(cp.asnumpy(output), reference(FACTS["native_nodata"], 0)[1])
            pool.trim()
            info = pool.info()
            self.assertEqual((info.device_resource.current_bytes, info.pinned_resource.current_bytes), (0, 0))

    def test_explicit_pool_pressure_and_early_public_owner_release(self):
        import contextlib
        import threading
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        with contextlib.ExitStack() as owners:
            device = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=128 << 20, record_capacity=128))
            pinned = owners.enter_context(MemoryResource.cuda_async_pool(cuda_context=context,
                device_ordinal=0, capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host"))
            pool = owners.enter_context(Jpeg2000Pool.create(context=context, device_resource=device,
                pinned_resource=pinned, decoder_lanes=1))
            alias = owners.enter_context(pool.clone())
            source = owners.enter_context(io.jpeg2000.Jpeg2000Source(CORPUS / "native_nodata.jp2"))
            stream = cp.cuda.Stream(non_blocking=True)
            held = []
            with stream:
                preparations = [owners.enter_context(source.prepare_device(context=context, stream=stream,
                    max_compressed_bytes=1 << 20, pool=pool)) for _ in range(3)]
                scratch = [cp.empty((16, 32, 3), dtype="uint8").transpose(2, 0, 1) for _ in range(3)]
                for prepared, output in zip(preparations[:2], scratch[:2]):
                    held.append(owners.enter_context(prepared.read_device_into(output, stream=stream)))
                self.assertEqual(pool.info().leased_states, 2)
                self.assertIsNone(preparations[2].read_device_into(scratch[2], stream=stream))
                reader = owners.enter_context(io.open(CORPUS / "native_nodata.jp2"))
                output = cp.empty((16, 32), dtype="uint8")
            entered, failures = threading.Event(), []
            def submit():
                try:
                    with bridge.cuda_driver.CudaContext(context, bridge.cuda_driver.driver):
                        entered.set()
                        reader.read_masks(1, out=output, stream=stream, context=context, jpeg2000_pool=pool)
                except BaseException as error:
                    failures.append(error)
            worker = threading.Thread(target=submit)
            worker.start()
            try:
                self.assertTrue(entered.wait(20))
                held[0].close()
                worker.join(20)
                self.assertFalse(worker.is_alive(), "mask admission did not resume after releasing a real pool claim")
                self.assertEqual(failures, [])
                pool.close()
                self.assert_code(3, device.close)
                self.assert_code(3, pinned.close)
                reader.close()
                for job in reader._read_retirements:
                    job.join()
                held[1].close()
                self.assertEqual(alias.info().leased_states, 0)
                np.testing.assert_array_equal(cp.asnumpy(output), reference(FACTS["native_nodata"], 0)[1][0])
            finally:
                for execution in held:
                    execution.close()
                worker.join(20)
            alias.trim()
            info = alias.info()
            self.assertEqual((info.device_resource.current_bytes, info.pinned_resource.current_bytes), (0, 0))

    def test_native_query_and_compute_failures_preserve_output(self):
        with io.jpeg2000.Jpeg2000Source(CORPUS / "allvalid_u8.jp2") as source:
            request = geometry.request(RasterWindow(0, 0, 32, 16), source.info, (3, 5), boundless=False, fill_value=None)
            self.assert_code(2, lambda: sample_spec(source, request, 0, interpolation=2))
            self.assert_code(1, lambda: sample_spec(source, request, 3))
            self.assert_code(2, lambda: sample_spec(source, request, 0, discard_levels=100))
            spec = sample_spec(source, request, 0)
            context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
            stream = cp.cuda.get_current_stream()
            backing = cp.full((6, 10), 93, dtype="uint8")
            output = backing[::2, ::2]
            self.assert_code(8, lambda: bridge.sample(spec, None, output, stream=stream, context=context, memory_budget_bytes=backing.nbytes - 1))
            bad = cp.full((3, 5), 93, dtype="uint16")
            self.assert_code(1, lambda: bridge.sample(spec, None, bad, stream=stream, context=context, memory_budget_bytes=1 << 20))
            self.assert_code(1, lambda: bridge.sample(spec, None, output[:, :4], stream=stream, context=context, memory_budget_bytes=1 << 20))
            with self.assertRaises(io.jpeg2000.Jpeg2000RejectedError) as caught:
                source.prepare_device(context=context, stream=stream, max_compressed_bytes=1)
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(caught.exception.receipt.first_rejection, io.jpeg2000.Jpeg2000RejectionReason.COMPRESSED_FILE_TOO_LARGE)
            np.testing.assert_array_equal(cp.asnumpy(backing), np.full((6, 10), 93, dtype="uint8"))
            np.testing.assert_array_equal(cp.asnumpy(bad), np.full((3, 5), 93, dtype="uint16"))


if __name__ == "__main__":
    unittest.main()

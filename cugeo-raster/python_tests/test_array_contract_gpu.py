# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CHW allocation/stream oracles; run with the README's GPU recipe."""

from cugeo.raster.windows import Window as _WindowValue

import gc
from functools import wraps
import os
from pathlib import Path
import unittest
import weakref

import numpy as np

import cugeo.raster as raster
from cugeo.raster._ffi.errors import ErrorCode


def _requires_backend(name):
    def decorate(test):
        @wraps(test)
        def checked(self):
            if not raster.diagnostics.capabilities()[name]:
                self.skipTest(f"{name} backend omitted")
            return test(self)
        return checked
    return decorate


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_ARRAY_CONTRACT_GPU") == "1", "requires admitted CUDA GPU build")
class ArrayContractGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp
        from osgeo import gdal
        cls.cp = cp
        if gdal.VersionInfo() != "3080400":
            raise RuntimeError("pixel oracle requires GDAL 3.8.4")
        cls.path = Path("tests/data/sentinel2_bgr_10m_1001x1001.tif")
        reference = gdal.Open(str(cls.path))
        cls.expected = reference.ReadAsArray()
        cls.expected_masks = np.stack([
            reference.GetRasterBand(index).GetMaskBand().ReadAsArray()
            for index in range(1, reference.RasterCount + 1)
        ])

    @_requires_backend("nvtiff")
    def test_current_default_explicit_stream_and_reader_closure(self):
        cp = self.cp
        for stream in (cp.cuda.Stream.null, cp.cuda.ExternalStream(1),
                       cp.cuda.Stream.ptds, cp.cuda.Stream(non_blocking=True)):
            with self.subTest(stream=stream.ptr), stream:
                with raster.open(self.path) as source:
                    output = source.read()
                    self.assertIsInstance(output, cp.ndarray)
                    self.assertEqual(output.shape, self.expected.shape)
                    self.assertEqual(output.device.id, cp.cuda.runtime.getDevice())
                    consumed = output + cp.uint16(1)
                    masks = source.read_masks()
                    dataset_mask = source.dataset_mask()
                np.testing.assert_array_equal(consumed.get(stream=stream), self.expected + np.uint16(1))
                np.testing.assert_array_equal(masks.get(stream=stream), self.expected_masks)
                np.testing.assert_array_equal(dataset_mask.get(stream=stream), self.expected_masks[0])
        stream = cp.cuda.Stream(non_blocking=True)
        with raster.open(self.path) as source:
            output = source.read(stream=stream)
        with stream:
            consumed = output + cp.uint16(2)
        np.testing.assert_array_equal(consumed.get(stream=stream), self.expected + np.uint16(2))

    @_requires_backend("nvtiff")
    def test_identity_padding_capability_and_complete_receipt(self):
        cp = self.cp
        channels, height, width = self.expected.shape
        with cp.cuda.Stream(non_blocking=True) as stream:
            backing = cp.full((height, width + 2, channels), 0xADAD, dtype=cp.uint16)
            output = backing[:, 1:-1, :].transpose(2, 0, 1)
            with raster.open(self.path) as source:
                self.assertIs(source.read(out=output), output)
                consumed = output.copy()
                planar = cp.empty(self.expected.shape, dtype=cp.uint16)
                self.assertIs(source.read(out=planar), planar)
                returned, receipt = source.read(out=output, return_receipt=True)
                self.assertIs(returned, output)
                self.assertTrue(receipt.synchronized)
                self.assertGreaterEqual(receipt.wait_count, 1)
                self.assertEqual(receipt.output_shape, output.shape)
                self.assertEqual(receipt.output_bytes, self.expected.nbytes)
                self.assertEqual(receipt.output_residency, "cuda-device")
                self.assertFalse(receipt.fallback)
            np.testing.assert_array_equal(consumed.get(), self.expected)
            np.testing.assert_array_equal(planar.get(), self.expected)
            np.testing.assert_array_equal(output.get(), self.expected)
            raw = backing.get()
            np.testing.assert_array_equal(raw[:, (0, -1), :], np.full((height, 2, channels), 0xADAD, dtype=np.uint16))

    @_requires_backend("nvtiff")
    def test_early_array_destruction_cross_stream_event_and_collection(self):
        cp = self.cp
        producer = cp.cuda.Stream(non_blocking=True)
        consumer = cp.cuda.Stream(non_blocking=True)
        with producer:
            with raster.open(self.path) as source:
                output = source.read()
                event = cp.cuda.Event()
                event.record(producer)
                with consumer:
                    consumer.wait_event(event)
                    consumed = output.copy()
                del output
                gc.collect()
                batch = source.read_many((raster.windows.Window(0, 0, 7, 5), raster.windows.Window(3, 2, 7, 5)))
                self.assertEqual(len(batch.outputs), 2)
                for image, (x, y) in zip(batch.outputs, ((0, 0), (3, 2))):
                    self.assertIsInstance(image, cp.ndarray)
                    np.testing.assert_array_equal(image.get(), self.expected[:, y:y + 5, x:x + 7])
        np.testing.assert_array_equal(consumed.get(stream=consumer), self.expected)
        producer.synchronize()
        gc.collect()

    def test_allocated_empty_windows_bypass_nonempty_decode(self):
        cp = self.cp
        for window, boundless, expected, resampling in (
            (raster.windows.Window(0, 0, 0, 2.5), False, (3, 0), raster.enums.Resampling.nearest),
            (raster.windows.Window(1001, 0, 4, 3), False, (3, 0), raster.enums.Resampling.nearest),
            (raster.windows.Window(-2, -1, 0, 3), True, (3, 0), raster.enums.Resampling.nearest),
            (raster.windows.Window(1001, 0, 4, 3), False, (3, 0), raster.enums.Resampling.bilinear),
        ):
            with self.subTest(window=window, boundless=boundless), raster.open(self.path) as source:
                output, receipt = source.read(1, window=window, boundless=boundless,
                                              resampling=resampling, return_receipt=True)
                self.assertIsInstance(output, cp.ndarray)
                self.assertEqual(output.shape, expected)
                self.assertEqual(output.dtype, self.expected.dtype)
                self.assertEqual(receipt.output_bytes, 0)
                self.assertEqual(receipt.storage_read_bytes, 0)
                self.assertEqual(receipt.decoded_bytes, 0)
                self.assertEqual(receipt.codec, "none")
                self.assertEqual(receipt.output_residency, "cuda-device")
                self.assertEqual(receipt.caller_output_bytes, 0)
                self.assertEqual(receipt.intermediate_device_capacity_bytes, 0)
                self.assertEqual(receipt.requested_window, window.flatten())
                self.assertIsNone(receipt.destination_to_source)
                self.assertIsNone(receipt.decode_window)

    def test_allocated_empty_shapes_and_types_match_pinned_reference(self):
        from python_tests.test_read_sampling import records, PATH

        compared = 0
        for case in records():
            if all(case["output_hw"]):
                continue
            with raster.open(PATH.parent / case["source_file"]) as source:
                for indexes in (None, 1):
                    with self.subTest(case=case["id"], indexes=indexes):
                        output, receipt = source.read(indexes,
                            window=raster.windows.Window(*map(float, case["window"])),
                            boundless=case["boundless"], return_receipt=True)
                        spatial = tuple(case["rasterio_default_hw"])
                        expected = spatial if indexes == 1 else (len(case["expected"]), *spatial)
                        self.assertEqual(output.shape, expected)
                        self.assertEqual(output.dtype, np.dtype(case["dtype"]))
                        self.assertEqual(output.size, 0)
                        self.assertEqual(receipt.output_bytes, 0)
                        self.assertEqual(receipt.decoded_bytes, 0)
                        self.assertEqual(receipt.codec, "none")
                        self.assertIsNone(receipt.decode_window)
                        self.assertIsNone(receipt.destination_to_source)
                        compared += 1
        self.assertGreater(compared, 0)

    @_requires_backend("nvjpeg2k")
    def test_jpeg2000_default_stream_roi_and_affine_match_gdal(self):
        from osgeo import gdal
        cp = self.cp
        path = Path("tests/data/jpeg2000/raw_u8_c4_tiled.j2k")
        oracle = gdal.Open(str(path))
        with cp.cuda.Stream.null:
            for size in ((8, 10), (4, 5)):
                with self.subTest(size=size), raster.open(path) as source:
                    full = oracle.ReadAsArray()
                    rows = 6 + ((np.arange(size[0]) + 0.5) * 8 / size[0]).astype(int)
                    columns = 5 + ((np.arange(size[1]) + 0.5) * 10 / size[1]).astype(int)
                    expected = full[:, rows[:, None], columns]
                    output = source.read(window=_WindowValue(5, 6, 10, 8),
                        out_shape=(4, *size), overview_policy="base")
                    consumed = output + cp.uint8(1)
                np.testing.assert_array_equal(consumed.get(), expected + np.uint8(1))

    @_requires_backend("nvtiff")
    def test_tiff_chips_use_default_current_and_explicit_streams(self):
        import tempfile
        from osgeo import gdal
        cp = self.cp
        expected = np.arange(64 * 96, dtype=np.uint16).reshape(64, 96)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chips.tif"
            image = gdal.GetDriverByName("GTiff").Create(str(path), 96, 64, 1,
                gdal.GDT_UInt16, options=["TILED=YES", "BLOCKXSIZE=32", "BLOCKYSIZE=32",
                    "COMPRESS=DEFLATE", "PREDICTOR=2"])
            image.GetRasterBand(1).WriteArray(expected)
            image = None
            for selected, explicit in ((cp.cuda.Stream.null, False),
                    (cp.cuda.Stream(non_blocking=True), False),
                    (cp.cuda.Stream(non_blocking=True), True)):
                with self.subTest(stream=selected.ptr, explicit=explicit), raster.open(path) as source:
                    with (cp.cuda.Stream.null if explicit else selected):
                        batches = source.iter_chips(16, batch_size=3,
                            stream=selected.ptr if explicit else None, memory_budget_bytes=32 << 20)
                        for batch in batches:
                            with selected:
                                consumed = batch.data + cp.uint16(1)
                            wanted = np.stack([expected[y:y+h, x:x+w] for x, y, w, h in map(_WindowValue.flatten, batch.windows)])[:, None]
                            np.testing.assert_array_equal(consumed.get(stream=selected), wanted + np.uint16(1))

    def test_composite_chw_storage_and_padded_identity(self):
        from cugeo.raster.cuda import CompositeCudaPrepared
        cp = self.cp
        first = np.fromfunction(lambda c, y, x: c * 100 + y * 10 + x,
            (3, 2, 5), dtype=int).astype(np.uint16)
        second = (np.uint16(300) - first).astype(np.uint16)
        expected = np.minimum(first, second)
        with cp.cuda.Stream(non_blocking=True) as stream:
            with raster.TemporalComposite((3, 2, 5), dtype=np.uint16,
                    reducer=raster.Reducer.minimum(fill=65535)) as plan:
                with CompositeCudaPrepared(plan) as prepared:
                    layout = prepared.state_layout()
                    state = cp.empty(layout["state_bytes"], dtype=cp.uint8)
                    scratch = cp.empty(layout["scratch_bytes"], dtype=cp.uint8) if layout["scratch_bytes"] else None
                    with prepared.begin(state, scratch=scratch, stream=stream) as session:
                        session.accumulate(cp.asarray(first), scene_id=1)
                        interleaved = cp.asarray(second.transpose(1, 2, 0).copy()).transpose(2, 0, 1)
                        session.accumulate(interleaved, scene_id=2)
                        backing = cp.full((2, 7, 3), 0xADAD, dtype=cp.uint16)
                        output = backing[:, 1:-1, :].transpose(2, 0, 1)
                        validity = cp.full(2, 0xFF, dtype=cp.uint8)
                        status = cp.empty((2, 5), dtype=cp.uint8)
                        count = cp.empty((2, 5), dtype=cp.uint64)
                        with session.finalize_into(output, validity, status, count) as execution:
                            result = execution.wait()
                            self.assertIs(result.data, output)
                        np.testing.assert_array_equal(output.get(), expected)
                        np.testing.assert_array_equal(backing[:, (0, -1), :].get(), 0xADAD)
                        np.testing.assert_array_equal(count.get(), 2)
                        np.testing.assert_array_equal(status.get(), 0)

    def test_single_band_copy_steps_in_both_directions(self):
        cp = self.cp
        for shape in ((4, 6), (1, 4, 6)):
            with cp.cuda.Stream(non_blocking=True) as stream:
                expected = np.arange(24, dtype=np.uint16).reshape(shape)
                with raster.cuda.CudaLayoutCopy((1, 4, 6), np.uint16) as plan:
                    for source_stepped in (False, True):
                        with self.subTest(shape=shape, source_stepped=source_stepped):
                            packed = cp.full(shape, 65535, dtype=cp.uint16)
                            backing = cp.full((*shape[:-1], 12), 65535, dtype=cp.uint16)
                            stepped = backing[..., ::2]
                            source, destination = (stepped, packed) if source_stepped else (packed, stepped)
                            source[...] = cp.asarray(expected)
                            with plan.enqueue(source, out=destination, stream=stream) as execution:
                                result = execution.wait()
                                self.assertIs(result.array, destination)
                                self.assertEqual(result.receipt.path, "cuda-generic-strided")
                                self.assertEqual((result.receipt.copy_bytes, result.receipt.layout_conversion_bytes,
                                                  result.receipt.device_to_device_copy_bytes), (expected.nbytes,) * 3)
                            np.testing.assert_array_equal(packed.get(stream=stream), expected)
                            raw = backing.get(stream=stream)
                            np.testing.assert_array_equal(raw[..., ::2], expected)
                            np.testing.assert_array_equal(raw[..., 1::2], 65535)

    @_requires_backend("nvtiff")
    def test_allocated_multiband_single_pixel_reads(self):
        import tempfile
        from osgeo import gdal
        cp = self.cp
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'single.tif'
            image = gdal.GetDriverByName('GTiff').Create(str(path), 1, 1, 3, gdal.GDT_UInt16)
            for c in range(3):
                image.GetRasterBand(c+1).WriteArray(np.array([[101+31*c]], dtype=np.uint16))
            image = None
            with cp.cuda.Stream(non_blocking=True) as stream:
                with raster.open(path) as source:
                    output = source.read()
                self.assertIs(type(output), cp.ndarray)
                np.testing.assert_array_equal(output.get(stream=stream), gdal.Open(str(path)).ReadAsArray())

    @_requires_backend("nvjpeg2k")
    def test_allocated_multiband_jpeg2000_single_pixel_read(self):
        from osgeo import gdal
        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            path = Path('tests/data/jpeg2000/raw_u8_c4_tiled.j2k')
            with raster.open(path) as source:
                output = source.read(window=_WindowValue(5, 6, 1, 1), overview_policy='base')
            self.assertIs(type(output), cp.ndarray)
            np.testing.assert_array_equal(output.get(stream=stream), gdal.Open(str(path)).ReadAsArray()[:, 6:7, 5:6])

    @_requires_backend("nvtiff")
    def test_singleton_channel_writer(self):
        import tempfile
        from osgeo import gdal
        cp = self.cp
        values = np.arange(24, dtype=np.uint16).reshape(1, 4, 6)+7
        profile = raster.RasterWriteProfile(driver='GTiff', width=6, height=4, count=1,
            dtype='uint16', colorinterp=('gray', ), compression='none')
        from python_tests.test_stream_arguments import Protocol
        with tempfile.TemporaryDirectory() as directory:
          for selected in (None, 0, 1, 2, Protocol((0, 2))):
            for bip in (False, True):
                with self.subTest(stream=selected, bip=bip), cp.cuda.Stream(non_blocking=True) as stream:
                    image = cp.asarray(values.transpose(1, 2, 0).copy()).transpose(2, 0, 1) if bip else cp.asarray(values)
                    path = Path(directory)/f'{bip}.tif'
                    with raster.open(path, "w", profile=profile) as writer:
                        writer.write(image, stream=selected)
                    np.testing.assert_array_equal(gdal.Open(str(path)).ReadAsArray(), values[0])

    def test_singleton_uncertainty_and_typed_packing(self):
        cp = self.cp
        for channels in (1, 3):
            shape = (channels, 2, 5)
            with cp.cuda.Stream(non_blocking=True) as stream:
                with raster.TemporalComposite(shape, dtype=np.float32,
                        reducer=raster.Reducer.variance(output='native', uncertainty=True)) as plan:
                    with raster.cuda.CompositeCudaPrepared(plan) as prepared:
                        layout = prepared.state_layout()
                        state = cp.empty(layout['state_bytes'], dtype=cp.uint8)
                        scratch = cp.empty(layout['scratch_bytes'], dtype=cp.uint8) if layout['scratch_bytes'] else None
                        with prepared.begin(state, scratch=scratch, stream=stream) as session:
                            for identifier in (1, 2):
                                image = cp.full((2, 5, channels), 4, dtype=cp.float32).transpose(2, 0, 1)
                                session.accumulate(image, scene_id=identifier)
                            output = cp.full((2, 5, channels), 123, dtype=cp.float32).transpose(2, 0, 1)
                            uncertainty = cp.empty((2, 5, channels), dtype=cp.float64).transpose(2, 0, 1)
                            validity, status, count = cp.full(2, 0xAD, dtype=cp.uint8), cp.full((2, 5), 0xAD, dtype=cp.uint8), cp.full((2, 5), 123, dtype=cp.uint64)
                            if channels > 1:
                                planar = cp.full(shape, 123, dtype=cp.float64)
                                with self.assertRaises(raster.UnsupportedError):
                                    session.finalize_into(output, validity, status, count, uncertainty=planar)
                                for actual, expected in ((planar, 123), (output, 123),
                                        (validity, 0xAD), (status, 0xAD), (count, 123)):
                                    np.testing.assert_array_equal(actual.get(stream=stream), expected)
                            with session.finalize_into(output, validity, status, count, uncertainty=uncertainty) as execution:
                                result = execution.wait()
                                self.assertIs(result.data, output)
                            np.testing.assert_array_equal(output.get(stream=stream), 0)
                            np.testing.assert_array_equal(uncertainty.get(stream=stream), 0)

    def test_malformed_uncertainty_preserves_outputs_and_session(self):
        cp = self.cp

        class Uncertainty:
            def __init__(self, owner, strides, offset=0):
                self.owner = owner
                self.__cuda_array_interface__ = {
                    **owner.__cuda_array_interface__,
                    'data': (owner.data.ptr + offset, False),
                    'typestr': '<f8', 'shape': (3, 2, 5), 'strides': strides,
                }

        with cp.cuda.Stream(non_blocking=True) as stream:
            with raster.TemporalComposite((3, 2, 5), dtype=np.float32,
                    reducer=raster.Reducer.variance(output='native', uncertainty=True)) as plan:
                with raster.cuda.CompositeCudaPrepared(plan) as prepared:
                    layout = prepared.state_layout()
                    state = cp.empty(layout['state_bytes'], dtype=cp.uint8)
                    scratch = cp.empty(layout['scratch_bytes'], dtype=cp.uint8) if layout['scratch_bytes'] else None
                    with prepared.begin(state, scratch=scratch, stream=stream) as session:
                        for identifier in (1, 2):
                            image = cp.full((2, 5, 3), 4, dtype=cp.float32).transpose(2, 0, 1)
                            session.accumulate(image, scene_id=identifier)
                        output = cp.full((2, 5, 3), 123, dtype=cp.float32).transpose(2, 0, 1)
                        validity = cp.full(2, 0xAD, dtype=cp.uint8)
                        status = cp.full((2, 5), 0xAD, dtype=cp.uint8)
                        count = cp.full((2, 5), 123, dtype=cp.uint64)
                        backing = cp.full(256, 0xAD, dtype=cp.uint8)
                        for strides, offset in (((8, 121, 24), 0), ((8, 120, 25), 0),
                                ((9, 120, 24), 0), ((8, 120, 24), 1)):
                            with self.subTest(strides=strides, offset=offset):
                                with self.assertRaises(raster.CugeoRasterError) as caught:
                                    session.finalize_into(output, validity, status, count,
                                        uncertainty=Uncertainty(backing, strides, offset))
                                for actual, expected in ((output, 123), (validity, 0xAD),
                                        (status, 0xAD), (count, 123), (backing, 0xAD)):
                                    np.testing.assert_array_equal(actual.get(stream=stream), expected)
                                self.assertEqual(caught.exception.code, ErrorCode.BUFFER_ERROR)
                        uncertainty = cp.empty((2, 5, 3), dtype=cp.float64).transpose(2, 0, 1)
                        with session.finalize_into(output, validity, status, count,
                                uncertainty=uncertainty) as execution:
                            self.assertIs(execution.wait().data, output)
                        for actual, expected in ((output, 0), (uncertainty, 0),
                                (validity, [0xFF, 0xAF]), (status, 0), (count, 2), (backing, 0xAD)):
                            np.testing.assert_array_equal(actual.get(stream=stream), expected)

    @_requires_backend("nvtiff")
    def test_reader_close_drains_retirement_after_early_array_drop(self):
        import threading
        from unittest import mock
        from cugeo.raster.io.nvtiff import NvTiffExecution

        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        wait, close = NvTiffExecution.wait, NvTiffExecution.close

        def delayed_wait(execution):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("retirement gate was not released")
            return wait(execution)

        def observed_close(execution):
            result = close(execution)
            closed.set()
            return result

        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            with mock.patch.object(NvTiffExecution, 'wait', delayed_wait), mock.patch.object(
                    NvTiffExecution, 'close', observed_close):
                reader = raster.open(self.path)
                output = reader.read()
                consumed = output.copy()
                owner = weakref.ref(output)
                del output
                gc.collect()
                self.assertTrue(entered.wait(10), 'retirement never reached its wait boundary')
                self.assertIsNotNone(owner())
                timer = threading.Timer(1, release.set)
                timer.start()
                try:
                    reader.close()
                    self.assertTrue(closed.is_set(), 'reader close left execution cleanup outstanding')
                    self.assertTrue(reader.closed)
                    reader.close()
                    np.testing.assert_array_equal(consumed.get(stream=stream), self.expected)
                finally:
                    release.set()
                    timer.cancel()
                    self.assertTrue(closed.wait(10), 'retirement cleanup did not finish')
                    reader.close()

    @_requires_backend("nvcomp")
    def test_allocating_tiff_batch_with_current_and_explicit_default_streams(self):
        import tempfile
        from osgeo import gdal
        cp = self.cp
        values = np.arange(32*64, dtype=np.uint16).reshape(32, 64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'batch.tif'
            image = gdal.GetDriverByName('GTiff').Create(str(path), 64, 32, 1, gdal.GDT_UInt16,
                options=['TILED=YES', 'BLOCKXSIZE=32', 'BLOCKYSIZE=32', 'COMPRESS=DEFLATE', 'PREDICTOR=2'])
            image.GetRasterBand(1).WriteArray(values)
            image = None
            for selected in (cp.cuda.Stream.null, cp.cuda.ExternalStream(1),
                             cp.cuda.Stream.ptds, cp.cuda.Stream(non_blocking=True)):
                for explicit in (False, True):
                    with self.subTest(stream=selected.ptr, explicit=explicit):
                        with (cp.cuda.Stream(non_blocking=True) if explicit else selected):
                            with raster.open(path) as source:
                                output = source.read_many((_WindowValue(0, 0, 7, 5),
                                    _WindowValue(9, 3, 7, 5)), backend='nvcomp',
                                    stream=selected if explicit else None)
                        with selected:
                            consumed = output.copy()
                            done = cp.cuda.Event()
                            done.record()
                        del output
                        done.synchronize()
                        np.testing.assert_array_equal(consumed.get(stream=selected),
                            np.stack((values[:5, :7], values[3:8, 9:16]))[:, None])

    @_requires_backend("nvtiff")
    def test_retirement_start_failure_drains_and_reader_recovers(self):
        import threading
        from unittest import mock
        from cugeo.raster.io.nvtiff import NvTiffExecution

        closed = threading.Event()
        close = NvTiffExecution.close

        def observed_close(execution):
            result = close(execution)
            closed.set()
            return result

        cp = self.cp
        custom = cp.cuda.Stream(non_blocking=True)
        for argument, stream in ((None, custom), (0, cp.cuda.Stream.null),
                (1, cp.cuda.ExternalStream(1)), (2, cp.cuda.Stream.ptds), (custom, custom)):
            with self.subTest(stream=stream.ptr, explicit=argument is not None), stream, raster.open(self.path) as reader:
                closed.clear()
                with mock.patch.object(NvTiffExecution, 'close', observed_close), mock.patch.object(
                        threading.Thread, 'start', side_effect=RuntimeError('controlled thread creation failure')):
                    with self.assertRaises(RuntimeError):
                        reader.read(stream=argument)
                    self.assertTrue(closed.is_set(), 'failed submission left execution cleanup outstanding')
                output, receipt = reader.read(stream=argument, return_receipt=True)
                np.testing.assert_array_equal(output.get(stream=stream), self.expected)
                self.assertTrue(receipt.synchronized)

    def test_sample_minimum_repeated_read_only_scene(self):
        cp = self.cp
        expected = np.fromfunction(lambda c, y, x:100*c+10*y+x, (3, 4, 6), dtype=int).astype(np.uint16)
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(expected.transpose(1, 2, 0).copy()).transpose(2, 0, 1)
            output = cp.empty((4, 6, 3), dtype=cp.uint16).transpose(2, 0, 1)
            status = cp.empty(24, dtype=cp.uint8)
            spec = raster.cuda.SampleMinimumSpec(6, 4, [raster.Affine.identity()]*4)
            with spec.prepare_cuda() as plan:
                with plan.enqueue([source]*4, output, status, stream=stream) as execution:
                    execution.wait()
            np.testing.assert_array_equal(output.get(stream=stream), expected)
            np.testing.assert_array_equal(status.get(stream=stream), 0)

    @unittest.skipUnless(os.environ.get('CUGEO_RASTER_NVTIFF_ORDER_TRACE'),
        'requires the README native nvTIFF ordering observer')
    @_requires_backend("nvtiff")
    def test_selected_stream_orders_both_sides_of_native_decode(self):
        import ctypes as ct
        cp = self.cp
        observer = ct.CDLL(os.environ['CUGEO_RASTER_NVTIFF_ORDER_TRACE'])
        observer.cugeo_test_nvtiff_order_begin.argtypes = [ct.c_size_t]
        observer.cugeo_test_nvtiff_order_end.restype = ct.c_int
        for selected in (cp.cuda.Stream.null, cp.cuda.ExternalStream(1),
                         cp.cuda.Stream.ptds, cp.cuda.Stream(non_blocking=True)):
            for explicit in (False, True):
                with self.subTest(stream=selected.ptr, explicit=explicit), (cp.cuda.Stream.null if explicit else selected):
                    observer.cugeo_test_nvtiff_order_begin(selected.ptr)
                    with raster.open(self.path) as source:
                        output = source.read(stream=selected if explicit else None)
                    with selected:
                        consumed = output + cp.uint16(1)
                    event = cp.cuda.Event()
                    event.record(selected)
                    ordered = observer.cugeo_test_nvtiff_order_end()
                    np.testing.assert_array_equal(consumed.get(stream=selected), self.expected+np.uint16(1))
                    self.assertTrue(ordered, 'selected-stream work must precede decode and follow decode completion')

    @unittest.skipUnless(os.environ.get('CUGEO_RASTER_NVTIFF_ORDER_TRACE'),
        'requires the README native nvTIFF ordering observer')
    @_requires_backend("nvtiff")
    def test_ordering_observer_rejects_a_removed_native_dependency(self):
        import ctypes as ct
        cp = self.cp
        observer = ct.CDLL(os.environ['CUGEO_RASTER_NVTIFF_ORDER_TRACE'])
        observer.cugeo_test_nvtiff_order_begin.argtypes = [ct.c_size_t]
        observer.cugeo_test_nvtiff_order_end.restype = ct.c_int
        with cp.cuda.Stream(non_blocking=True) as stream, raster.open(self.path) as source:
            height, width = self.expected.shape[-2:]
            output = cp.empty((height, width, 3), dtype=cp.uint16).transpose(2, 0, 1)
            source.read(out=output, stream=stream, return_receipt=True)
            observer.cugeo_test_nvtiff_order_begin(stream.ptr)
            observer.cugeo_test_nvtiff_order_omit_next_wait()
            source.read(out=output, stream=stream, return_receipt=True)
            end = cp.cuda.Event()
            end.record(stream)
            self.assertEqual(observer.cugeo_test_nvtiff_order_end(), 0)
            np.testing.assert_array_equal(output.get(stream=stream), self.expected)

    @_requires_backend("nvtiff")
    def test_nvtiff_prepared_inheritance_and_override_keep_source_alive(self):
        from python_tests.test_stream_arguments import Protocol
        cp = self.cp
        height, width = self.expected.shape[-2:]
        for chosen in (0, 1, 2):
            with self.subTest(stream=chosen):
                inherited = cp.cuda.Stream(non_blocking=True)
                selected = cp.cuda.ExternalStream(chosen)
                source = raster.lowlevel.RasterSource(self.path)
                prepared = source.prepare_nvtiff(stream=inherited)
                source.close()
                for override in (None, Protocol((0, chosen))):
                    stream = inherited if override is None else selected
                    with stream:
                        output = cp.empty((height, width, 3), dtype=cp.uint16).transpose(2, 0, 1)
                        execution = prepared.decode_into(output, stream=override)
                        consumed = output + cp.uint16(1)
                    execution.close()
                    np.testing.assert_array_equal(consumed.get(stream=stream), self.expected + np.uint16(1))
                prepared.close()
                source.close()

    def test_default_composition_publishes_and_closes_on_another_thread(self):
        import threading
        from cugeo.raster._ffi import cuda_driver
        from python_tests.test_stream_arguments import Protocol

        cp = self.cp
        cp.cuda.runtime.free(0)
        context = cuda_driver.current_context(cuda_driver.driver)
        expected = np.arange(6, dtype=np.uint16).reshape(1, 2, 3) + 11
        for token in (0, 1, 2):
            with self.subTest(stream=token), cp.cuda.ExternalStream(token):
                with raster.TemporalComposite(expected.shape, dtype=np.uint16,
                        reducer=raster.Reducer.first_valid(1, dtype=np.uint16)) as plan:
                    with raster.cuda.CompositeCudaPrepared(plan) as prepared:
                        layout = prepared.state_layout()
                        state = cp.empty(layout['state_bytes'], dtype=cp.uint8)
                        scratch = cp.empty(layout['scratch_bytes'], dtype=cp.uint8) if layout['scratch_bytes'] else None
                        with prepared.begin(state, scratch=scratch, stream=Protocol((0, token))) as session:
                            image = cp.asarray(expected)
                            session.accumulate(image, scene_id=4)
                            output = cp.empty(expected.shape, dtype=cp.uint16)
                            validity = cp.full(1, 0, dtype=cp.uint8)
                            status = cp.empty((2, 3), dtype=cp.uint8)
                            count = cp.empty((2, 3), dtype=cp.uint64)
                            execution = session.finalize_into(output, validity, status, count)
                            consumed = output.copy()
                            done = cp.cuda.Event()
                            done.record()
                            del image
                            failures = []
                            def close():
                                try:
                                    with cuda_driver.CudaContext(context, cuda_driver.driver):
                                        execution.close()
                                except BaseException as error:
                                    failures.append(error)
                            thread = threading.Thread(target=close)
                            thread.start()
                            thread.join()
                            self.assertEqual(failures, [])
                            done.synchronize()
                            np.testing.assert_array_equal(cp.asnumpy(consumed), expected)

    def test_native_atmosphere_disjoint_samples_with_overlapping_spans(self):
        from python_tests.extension_support import require_sentinel2
        require_sentinel2(self)
        from cugeo.raster.extensions.sentinel2.surface_reflectance import AtmosphericCoefficients, toa_to_surface
        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            backing = cp.full((4, 6, 2), 7, dtype=cp.float32)
            toa, output = backing[:, :, 0], backing[:, :, 1]
            output.fill(65535)
            coefficients = AtmosphericCoefficients('B02', cp.zeros((4, 6), dtype=cp.float64),
                cp.ones((4, 6), dtype=cp.float64), cp.zeros((4, 6), dtype=cp.float64), 'analytic identity atmosphere')
            self.assertIs(toa_to_surface(toa, coefficients, out=output, stream=stream), output)
            np.testing.assert_array_equal(backing.get(stream=stream), 7)

    def test_jpeg2000_comparator_packing_is_typed_capability(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source
        cp = self.cp
        path = 'tests/data/jpeg2000/geojp2_u16_c3.jp2'
        with cp.cuda.Stream(non_blocking=True) as stream, Jpeg2000Source(path) as source:
            shape = (source.info.components, source.info.height, source.info.width)
            planar = cp.empty(shape, dtype=cp.uint16)
            with self.assertRaises(raster.UnsupportedError):
                source.read_device_into_nvimagecodec(planar, stream=stream)
            with self.assertRaises(ValueError):
                source.read_device_into_nvimagecodec(planar[:, :, :-1], stream=stream)

    @_requires_backend("nvtiff")
    def test_allocating_tiff_collection_returns_completed_receipt(self):
        cp = self.cp
        selected = cp.cuda.Stream(non_blocking=True)
        for receipt_option in (False, True):
            with raster.open(self.path) as source:
                batch = source.read_many((_WindowValue(0, 0, 7, 5), _WindowValue(3, 2, 7, 5)), stream=selected,
                    return_receipt=receipt_option)
            self.assertIs(batch.receipt.completion, raster.io.ReadBatchCompletion.COMPLETE)
            self.assertEqual(batch.receipt.device_bytes, 2 * self.expected[:, :5, :7].nbytes)
            for actual, (x, y) in zip(batch.outputs, ((0, 0), (3, 2))):
                np.testing.assert_array_equal(actual.get(stream=selected), self.expected[:, y:y+5, x:x+7])

    @_requires_backend("nvjpeg2k")
    def test_singleton_batch_ignores_positive_unused_band_stride(self):
        from osgeo import gdal
        cp = self.cp
        class Output:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = {
                    **owner.__cuda_array_interface__,
                    'strides': (24, 101, 6, 1),
                }
        path = 'tests/data/jpeg2000/geojp2_u8_c1.jp2'
        with cp.cuda.Stream(non_blocking=True) as stream:
            backing = cp.full((2,1,4,6), 0xA5, dtype=cp.uint8)
            out = Output(backing)
            with raster.open(path) as source:
                self.assertIs(source.read_many((_WindowValue(0, 0, 6, 4),_WindowValue(5, 5, 6, 4)), out=out, stream=stream), out)
            oracle = gdal.Open(path).ReadAsArray()
            np.testing.assert_array_equal(backing.get(stream=stream),
                np.stack((oracle[:4,:6], oracle[5:9,5:11]))[:,None])

    @_requires_backend("nvtiff")
    def test_writer_mutations_join_producers_before_native_consumption(self):
        """On demand: native writer readiness, pixels and a missing-wait control."""
        import ctypes as ct
        import tempfile
        from unittest import mock
        from osgeo import gdal
        from cugeo.raster import _core
        from cugeo.raster.io._abi import _typed_library

        observer_path = os.environ.get('CUGEO_RASTER_NVTIFF_ORDER_TRACE')
        if not observer_path:
            self.skipTest('requires the native CUDA ordering observer')
        observer = ct.CDLL(observer_path)
        observer.cugeo_test_nvtiff_writer_begin.argtypes = [ct.c_size_t, ct.c_size_t]
        observer.cugeo_test_nvtiff_writer_begin.restype = None
        observer.cugeo_test_nvtiff_writer_consume.argtypes = [ct.c_size_t]
        observer.cugeo_test_nvtiff_writer_consume.restype = None
        observer.cugeo_test_nvtiff_order_omit_next_wait.argtypes = []
        observer.cugeo_test_nvtiff_order_omit_next_wait.restype = None
        observer.cugeo_test_nvtiff_order_end.argtypes = []
        observer.cugeo_test_nvtiff_order_end.restype = ct.c_int
        library = _typed_library()

        class ObservedLibrary:
            def __getattr__(self, name):
                # Handle-local ctypes lookups need the observation used by native SDK calls.
                if name in ('cudaEventRecord', 'cudaStreamWaitEvent', 'cudaEventDestroy'):
                    return getattr(observer, name)
                function = getattr(library, name)
                if name in ('cugeo_raster_writer_session_write',
                            'cugeo_raster_writer_session_write_mask'):
                    def consume(*args):
                        observer.cugeo_test_nvtiff_writer_consume(args[-2])
                        return function(*args)
                    return consume
                return function

        class Published:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = dict(owner.__cuda_array_interface__)

        cp = self.cp
        width, height = 19, 17
        values = ((np.arange(width*height).reshape(height, width)*7+3) % 251).astype(np.uint8)
        current = cp.cuda.Stream(non_blocking=True)
        selections = ((None, current), (current, current), (0, cp.cuda.Stream.null),
                      (1, cp.cuda.ExternalStream(1)), (2, cp.cuda.Stream.ptds))
        observed = ObservedLibrary()
        for mask in (False, True):
            expected = np.where(values % 3, 255, 0).astype(np.uint8) if mask else values
            for argument, selected in selections:
                for omit in (False, True):
                    with self.subTest(mask=mask, stream=selected.ptr, omitted_wait=omit):
                        producer = cp.cuda.Stream(non_blocking=True)
                        with producer:
                            source = cp.asarray(expected)
                            supplied = Published(source)
                        if omit:
                            # The missing-wait control must not race live source accesses.
                            producer.synchronize()
                        with tempfile.TemporaryDirectory() as directory:
                            path = Path(directory)/'ordered.tif'
                            with raster.open(path, 'w', driver='GTiff', width=width,
                                             height=height, count=1, dtype='uint8') as writer:
                                observer.cugeo_test_nvtiff_writer_begin(producer.ptr, selected.ptr)
                                if omit:
                                    observer.cugeo_test_nvtiff_order_omit_next_wait()
                                try:
                                    with mock.patch.object(_core, '_lib', return_value=observed):
                                        writer._library = observed
                                        with (selected if argument is None else cp.cuda.Stream(non_blocking=True)):
                                            if mask:
                                                writer.write_mask(supplied, stream=argument)
                                            else:
                                                writer.write(supplied, indexes=1, stream=argument)
                                finally:
                                    writer._library = library
                                    ordered = observer.cugeo_test_nvtiff_order_end()
                                self.assertEqual(ordered, int(not omit))
                                with producer:
                                    source.fill(0)
                                if mask:
                                    writer.write(np.full((height, width), 7, dtype=np.uint8), indexes=1)
                            dataset = gdal.Open(str(path))
                            band = dataset.GetRasterBand(1)
                            actual = (band.GetMaskBand() if mask else band).ReadAsArray()
                            np.testing.assert_array_equal(actual, expected)
                            dataset = None

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand registered file pixels against GDAL reads and rational footprints."""

from fractions import Fraction as F
from math import floor, ceil
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from affine import Affine
import numpy as np

import cugeo.raster as raster
from cugeo.raster.enums import Resampling
from cugeo.raster.geolocation import GeolocationGrid
from cugeo.raster.warp import reproject
from cugeo.raster._ffi.errors import CugeoRasterError
from python_tests.test_geolocation_gpu import _CudaFixture
from python_tests.test_file_source import assert_affine_crs_overlap


class _CudaView:
    def __init__(self, value):
        self.value = value

    @property
    def __cuda_array_interface__(self):
        return self.value.__cuda_array_interface__


def source_point(column, row):
    x = F(3, 4) + F(999, 4) * (F(column) + F(1, 2))
    qy = F(751, 4) + F(1251, 2) * (F(row) + F(1, 2))
    return x, qy / (1 + x / 1024)


def source_window(source_shape, destination, method):
    """Union of the input equation's nonzero contributors in a destination tile."""
    height, width = source_shape
    x, y, columns, rows = destination
    contributors = []
    for row in range(y, y + rows):
        for column in range(x, x + columns):
            s, t = source_point(column, row)
            if not (0 <= s < width and 0 <= t < height):
                continue
            if method == Resampling.nearest:
                contributors.append((floor(s), floor(t)))
            else:
                s, t = s-F(1, 2), t-F(1, 2)
                left, top = floor(s), floor(t)
                dx, dy = s-left, t-top
                contributors.extend((c, r)
                    for c, wx in ((left, 1-dx), (left+1, dx))
                    for r, wy in ((top, 1-dy), (top+1, dy))
                    if wx*wy and 0 <= c < width and 0 <= r < height)
    if not contributors:
        return None
    left, right = min(c for c, _ in contributors), max(c for c, _ in contributors)
    top, bottom = min(r for _, r in contributors), max(r for _, r in contributors)
    return [left, top, right-left+1, bottom-top+1]


def samples(values, shape, method, coordinates=None, nodata=None):
    """Inverse of X=s, Y=t*(1+s/1024), evaluated at exact destination centers."""
    height, width = shape
    result = np.full((values.shape[0], height, width), 233, values.dtype)
    status = np.ones(shape, np.uint8)
    for row in range(height):
        for column in range(width):
            if coordinates is None:
                x, y = source_point(column, row)
            else:
                x, y = coordinates[row * width + column]
            if not (0 <= x < values.shape[2] and 0 <= y < values.shape[1]):
                continue
            ix, iy = x.numerator // x.denominator, y.numerator // y.denominator
            status[row, column] = 0
            if method == Resampling.nearest:
                if nodata is not None and np.all(values[:, iy, ix] == nodata):
                    status[row, column] = 2
                    continue
                result[:, row, column] = values[:, iy, ix]
                continue
            xx, yy = x - F(1, 2), y - F(1, 2)
            left, top = xx.numerator // xx.denominator, yy.numerator // yy.denominator
            dx, dy = xx - left, yy - top
            contributors = [(c, r, wx * wy)
                for c, wx in ((left, 1-dx), (left+1, dx))
                for r, wy in ((top, 1-dy), (top+1, dy))
                if wx * wy and 0 <= c < values.shape[2] and 0 <= r < values.shape[1]
                and (nodata is None or not np.all(values[:, r, c] == nodata))]
            weight = sum(v for _, _, v in contributors)
            if not weight:
                status[row, column] = 2
                continue
            for band in range(values.shape[0]):
                value = sum(F(float(values[band, r, c])) * v for c, r, v in contributors) / weight
                result[band, row, column] = (float(value) if values.dtype.kind == 'f' else round(value))
    return result, status


@unittest.skipUnless(os.environ.get('CUGEO_RASTER_RUN_GEOLOCATION_GPU') == '1',
                     'SKIP on-demand registered file CUDA qualification')
class GeolocationFile(_CudaFixture, unittest.TestCase):
    def jpeg2000_fixture(self):
        import hashlib

        if not raster.diagnostics.capabilities()['nvjpeg2k']:
            self.skipTest('SKIP JPEG2000 registered file CUDA qualification requires nvjpeg2k')
        directory = self.evidence / 'jpeg2000'
        if not directory.exists():
            subprocess.run([os.environ['CUGEO_GDAL_REFERENCE_PYTHON'],
                str(Path(__file__).with_name('geolocation_file_reference.py')),
                '--jpeg2000', str(self.fixture), str(directory)], check=True)
        record = json.loads((directory / 'reference.json').read_text())
        path = directory / 'source.jp2'
        self.assertEqual(record['gdal'], '3.8.4')
        self.assertEqual(hashlib.sha256(self.fixture.read_bytes()).hexdigest(), record['source_sha256'])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record['jpeg2000_sha256'])
        expected_path = directory / 'expected.npy'
        self.assertEqual(hashlib.sha256(expected_path.read_bytes()).hexdigest(), record['expected_sha256'])
        values = np.load(expected_path)
        self.assertEqual(list(values.shape), record['shape'])
        return path, values

    def test_jpeg2000_band_registered_pixels_cap_and_reader_close(self):
        cp = self.cp
        path, values = self.jpeg2000_fixture()
        height, width = values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None] * (1 + s[None, :] / 1024)
        shape = (2, 3)
        transform = Affine(249.75, 0, .75, 0, 625.5, 187.75)
        retained = []
        for method, indexes in product((Resampling.nearest, Resampling.bilinear),
                                       ([1, 2, 3], [3, 1, 3], [2])):
            with self.subTest(method=method, indexes=indexes), cp.cuda.Stream(non_blocking=True) as stream, \
                 raster.open(path) as reader, GeolocationGrid(x, y,
                    source_shape=(height, width), crs=32631, offsets=(width, 0),
                    steps=(-width/2, height/2), convention='center') as grid:
                backing = cp.full((len(indexes), 4, 9), 197, values.dtype)
                out = backing[:, 1:-1, 1:7:2]
                options = dict(src_geoloc_array=grid, dst_crs=32631,
                    dst_transform=transform, src_nodata=0, dst_nodata=233,
                    resampling=method, preferred_shape=(1, 1), stream=stream,
                    return_status=True, return_receipt=True)
                band = raster.band(reader, indexes)
                # The file cap in docs/warp-contract.md includes the compressed
                # snapshot, even when output and every decoded ROI are small.
                with self.assertRaises(CugeoRasterError) as refused:
                    reproject(band, out, memory_budget_bytes=path.stat().st_size - 1, **options)
                self.assertEqual(refused.exception.code, 8)
                np.testing.assert_array_equal(cp.asnumpy(backing), np.full(backing.shape, 197, values.dtype))
                result = reproject(band, out, memory_budget_bytes=128 << 20, **options)
                expected, status = samples(values[np.array(indexes) - 1], shape, method, nodata=0)
                reader.close()
                grid.close()
                retained.append((result, backing, expected, status, method, indexes))
        for result, backing, expected, status, method, indexes in retained:
            guard = np.full(backing.shape, 197, values.dtype)
            guard[:, 1:-1, 1:7:2] = expected
            actual = cp.asnumpy(backing)
            if method == Resampling.bilinear:
                np.testing.assert_allclose(actual[:, 1:-1, 1:7:2], expected, rtol=0, atol=1)
                actual[:, 1:-1, 1:7:2] = expected
            np.testing.assert_array_equal(actual, guard)
            np.testing.assert_array_equal(cp.asnumpy(result.status), status)
            np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
            facts = result.receipt.file
            self.assertTrue(facts['complete'])
            self.assertEqual(facts['source_codec'], 'jpeg2000')
            self.assertLessEqual(facts['known_peak_bytes'], 128 << 20)
            self.assertGreater(facts['codec_known_peak_bytes'], 0)
            if indexes != [1, 2, 3]:
                self.assertGreater(facts['codec_device_copy_bytes'], 0)
            decoded = 0
            for wave in facts['waves']:
                window = source_window((height, width), wave['destination'], method)
                self.assertEqual(wave['source'], window)
                packed = 0 if window is None else window[2] * window[3] * len(indexes) * values.dtype.itemsize
                self.assertEqual(wave['decoded_bytes'], packed)
                decoded += packed
            self.assertEqual(facts['decoded_bytes'], decoded)

    def test_jpeg2000_many_registered_windows_and_affine_selections(self):
        cp = self.cp
        path, values = self.jpeg2000_fixture()
        height, width = values.shape[-2:]
        for registered, shape, tile in ((True, (16, 24), (1, 1)),
                                        (False, (9, 17), (5, 4))):
            dx, dy = F(width, shape[1] + 1), F(height, shape[0] + 1)
            coordinates = [(dx * (F(column) + F(1, 2)), dy * (F(row) + F(1, 2)))
                for row in range(shape[0]) for column in range(shape[1])]
            for method, indexes in product((Resampling.nearest, Resampling.bilinear),
                                           ([1, 2, 3], [3, 1, 3], [2])):
                with self.subTest(registered=registered, method=method, indexes=indexes), \
                     cp.cuda.Stream(non_blocking=True) as stream, raster.open(path) as reader, \
                     GeolocationGrid(np.array([[0., width], [0., width]]),
                        np.array([[0., 0.], [height, height]]), source_shape=(height, width),
                        crs=32631, offsets=(0, 0), steps=(width, height), convention='corner') as grid:
                    transform = Affine.scale(float(dx), float(dy))
                    if not registered:
                        transform = reader.transform * transform
                    backing = cp.full((len(indexes), shape[0] + 2, 2 * shape[1] + 3), 197, values.dtype)
                    out = backing[:, 1:-1, 1:2 * shape[1] + 1:2]
                    result = reproject(raster.band(reader, indexes), out,
                        src_geoloc_array=grid if registered else None, dst_crs=32631,
                        dst_transform=transform, src_nodata=0, dst_nodata=233,
                        resampling=method, memory_budget_bytes=128 << 20,
                        preferred_shape=tile, stream=stream, return_status=True, return_receipt=True)
                    reader.close()
                    grid.close()
                    expected, status = samples(values[np.array(indexes) - 1], shape,
                        method, coordinates=coordinates, nodata=0)
                    actual = cp.asnumpy(backing)
                    payload = actual[:, 1:-1, 1:2 * shape[1] + 1:2]
                    np.testing.assert_allclose(payload, expected, rtol=0,
                        atol=1 if method == Resampling.bilinear else 0)
                    payload[...] = expected
                    guard = np.full(backing.shape, 197, values.dtype)
                    guard[:, 1:-1, 1:2 * shape[1] + 1:2] = expected
                    np.testing.assert_array_equal(actual, guard)
                    np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                    np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
                    facts = result.receipt.file
                    self.assertTrue(facts['complete'])
                    self.assertLessEqual(facts['known_peak_bytes'], 128 << 20)
                    with (self.evidence / 'jpeg2000-file-receipts.jsonl').open('a') as record:
                        record.write(json.dumps(dict(registered=registered, shape=shape,
                            method=method.name, indexes=indexes, facts=facts)) + '\n')
                    decoded = 0
                    for wave in facts['waves']:
                        x, y, columns, rows = wave['destination']
                        points = [coordinates[row * shape[1] + column]
                            for row in range(y, y + rows) for column in range(x, x + columns)]
                        if method == Resampling.nearest:
                            contributors = [(floor(s), floor(t)) for s, t in points]
                        else:
                            contributors = [(c, r) for s, t in points
                                for c in range(floor(s-F(1, 2)), ceil(s-F(1, 2)) + 1)
                                for r in range(floor(t-F(1, 2)), ceil(t-F(1, 2)) + 1)]
                        left, right = min(c for c, _ in contributors), max(c for c, _ in contributors)
                        top, bottom = min(r for _, r in contributors), max(r for _, r in contributors)
                        window = [left, top, right-left+1, bottom-top+1]
                        self.assertEqual(wave['source'], window)
                        packed = window[2] * window[3] * len(indexes) * values.dtype.itemsize
                        self.assertEqual(wave['decoded_bytes'], packed)
                        decoded += packed
                    self.assertEqual(facts['decoded_bytes'], decoded)

    def test_jpeg2000_pending_retains_input_after_source_and_grid_close(self):
        from cugeo.raster.io.jpeg2000 import Jpeg2000Source

        cp = self.cp
        path, values = self.jpeg2000_fixture()
        height, width = values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None] * (1 + s[None, :] / 1024)
        shape = (2, 3)
        transform = Affine(249.75, 0, .75, 0, 625.5, 187.75)
        for method in (Resampling.nearest, Resampling.bilinear):
            with self.subTest(method=method), cp.cuda.Stream(non_blocking=True) as stream, \
                 Jpeg2000Source(path) as source, GeolocationGrid(x, y,
                    source_shape=(height, width), crs=32631, offsets=(width, 0),
                    steps=(-width/2, height/2), convention='center') as grid:
                backing = cp.full((3, 4, 9), 197, values.dtype)
                out = backing[:, 1:-1, 1:7:2]
                status, bits = cp.full(shape, 109, cp.uint8), cp.full(1, 0x80, cp.uint8)
                expected, expected_status = samples(values[[2, 0, 2]], shape, method, nodata=0)
                with grid.enqueue_file(source, out, status, transform, destination_crs=32631,
                        memory_budget_bytes=128 << 20, indexes=[3, 1, 3],
                        destination_validity=bits, resampling=method, source_nodata=0,
                        output_fill=233, nodata_policy=1, preferred_shape=(1, 1), stream=stream) as execution:
                    source.close()
                    grid.close()
                    execution.wait()
                    self.assertTrue(execution.file_receipt['complete'])
                actual = cp.asnumpy(backing)
                guard = np.full(backing.shape, 197, values.dtype)
                guard[:, 1:-1, 1:7:2] = expected
                if method == Resampling.bilinear:
                    np.testing.assert_allclose(actual[:, 1:-1, 1:7:2], expected, rtol=0, atol=1)
                    actual[:, 1:-1, 1:7:2] = expected
                np.testing.assert_array_equal(actual, guard)
                np.testing.assert_array_equal(cp.asnumpy(status), expected_status)
                expected_bits = 0x80 | sum(int(value == 0) << bit
                    for bit, value in enumerate(expected_status.flat))
                np.testing.assert_array_equal(cp.asnumpy(bits), [expected_bits])

    def check_affine_crs_overlap(self, reader, destination_crs, canonical, method):
        cp = self.cp
        backing = cp.full((3, 4, 11), 197, cp.uint16)
        out = backing[:, 1:-1, 1:9:2]
        result = reproject(raster.band(reader, [3, 1, 3]), out,
            dst_crs=destination_crs, dst_transform=reader.transform, resampling=method,
            preferred_shape=(1, 1), memory_budget_bytes=32 << 20,
            return_status=True, return_receipt=True)
        expected = np.full(backing.shape, 197, np.uint16)
        expected[:, 1:-1, 1:9:2] = self.values[[2, 0, 2], :2, :4]
        np.testing.assert_array_equal(cp.asnumpy(backing), expected)
        np.testing.assert_array_equal(cp.asnumpy(result.status), np.zeros((2, 4), np.uint8))
        np.testing.assert_array_equal(cp.asnumpy(result.validity), np.ones((2, 4), bool))
        facts = result.receipt.file
        self.assertTrue(facts['complete'])
        self.assertEqual(facts['completed_pixels'], 8)
        self.assertLessEqual(facts['known_peak_bytes'], 32 << 20)
        assert_affine_crs_overlap(self, facts, reader.crs, canonical)

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.fixture = Path(os.environ.get('CUGEO_RASTER_GPU_FIXTURE',
            Path(__file__).resolve().parents[1] / 'tests/data/sentinel2_bgr_10m_1001x1001.tif'))
        cls.evidence = Path(tempfile.mkdtemp(prefix='geolocation-file-', dir=os.environ['TMPDIR']))
        reference = os.environ['CUGEO_GDAL_REFERENCE_PYTHON']
        subprocess.run([reference, str(Path(__file__).with_name('geolocation_file_reference.py')),
                        str(cls.fixture), str(cls.evidence)], check=True)
        cls.values = np.load(cls.evidence / 'reference.npy')
        identity = json.loads((cls.evidence / 'reference.json').read_text())
        assert identity['gdal'] == '3.8.4' and identity['samples'] == cls.values.size
        cls.nonidentity = identity['nonidentity']
        cls.suggested_file_grid = identity['suggested_file_grid']

    def test_explicit_file_cancellation_preserves_unsubmitted_outputs(self):
        from cugeo.raster.lowlevel import RasterSource, ReadCancellation

        cp = self.cp
        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None]*(1+s[None, :]/1024)
        shape = (2, 3)
        transform = Affine(249.75, 0, .75, 0, 625.5, 187.75)
        for method in (Resampling.nearest, Resampling.bilinear):
            with self.subTest(method=method), RasterSource(self.fixture) as source, GeolocationGrid(x, y,
                    source_shape=(height, width), crs=32631, offsets=(width, 0),
                    steps=(-width/2, height/2), convention='center') as grid:
                backing = cp.full((3, 4, 9), 197, cp.uint16)
                out = backing[:, 1:-1, 1:7:2]
                target = _CudaView(out)
                status = cp.full(shape, 109, cp.uint8)
                bits = cp.full(1, 0xa5, cp.uint8)
                arguments = dict(destination_crs=32631, memory_budget_bytes=3_300_000,
                    indexes=[3, 1, 3], destination_validity=bits, resampling=method,
                    source_nodata=0, output_fill=233, nodata_policy=1,
                    preferred_shape=(1, 1), trace=True)
                for indexes in (iter(()), iter([3, 1]), iter([3, 1, 3, None])):
                    with self.assertRaises(ValueError):
                        grid.enqueue_file(source, target, status, transform,
                            **dict(arguments, indexes=indexes))
                    np.testing.assert_array_equal(cp.asnumpy(backing), np.full(backing.shape, 197, np.uint16))
                    np.testing.assert_array_equal(cp.asnumpy(status), np.full(shape, 109, np.uint8))
                    np.testing.assert_array_equal(cp.asnumpy(bits), [0xa5])
                with ReadCancellation() as cancelled:
                    cancelled.cancel()
                    for _ in range(2):
                        with grid.enqueue_file(source, target, status, transform,
                                cancellation=cancelled, **arguments) as execution:
                            self.assertTrue(execution.query())
                            execution.wait()
                            facts = execution.file_receipt
                            np.testing.assert_array_equal(cp.asnumpy(backing), np.full(backing.shape, 197, np.uint16))
                            np.testing.assert_array_equal(cp.asnumpy(status), np.full(shape, 109, np.uint8))
                            np.testing.assert_array_equal(cp.asnumpy(bits), [0xa5])
                            self.assertTrue(facts['cancelled'])
                            self.assertTrue(facts['complete'])
                            self.assertEqual(facts['requested_pixels'], np.prod(shape))
                            self.assertEqual(facts['submitted_pixels'], 0)
                            self.assertEqual(facts['completed_pixels'], 0)
                            self.assertEqual(facts['wave_count'], 0)
                with self.assertRaises(ValueError):
                    grid.enqueue_file(source, target, status, transform, cancellation=cancelled, **arguments)
                with ReadCancellation() as active:
                    execution = grid.enqueue_file(source, target, status, transform,
                        cancellation=active, **dict(arguments, indexes=iter([3, 1, 3])))
                    source.close()
                    grid.close()
                    active.close()
                    execution.wait()
                    facts = execution.file_receipt
                    execution.close()
                expected, flags = samples(self.values[[2, 0, 2]], shape, method, nodata=0)
                actual = cp.asnumpy(backing)
                payload = actual[:, 1:-1, 1:7:2]
                np.testing.assert_allclose(payload, expected, rtol=0,
                    atol=1 if method == Resampling.bilinear else 0)
                np.testing.assert_array_equal(payload[:, flags != 0], expected[:, flags != 0])
                payload[...] = expected
                guard = np.full(backing.shape, 197, np.uint16)
                guard[:, 1:-1, 1:7:2] = expected
                np.testing.assert_array_equal(actual, guard)
                np.testing.assert_array_equal(cp.asnumpy(status), flags)
                expected_bits = 0xa5 & 0xc0
                for i, flag in enumerate(flags.flat):
                    expected_bits |= int(flag == 0) << i
                np.testing.assert_array_equal(cp.asnumpy(bits), [expected_bits])
                self.assertTrue(facts['complete'])
                self.assertFalse(facts['cancelled'])
                self.assertEqual(facts['submitted_pixels'], np.prod(shape))
                self.assertEqual(facts['completed_pixels'], np.prod(shape))

    def test_explicit_file_context_validation_and_early_close(self):
        import signal
        import threading
        from cugeo.raster.lowlevel import RasterSource
        from cugeo.raster._ffi.cuda_driver import CudaContext, driver, current_context

        cp = self.cp
        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None]*(1+s[None, :]/1024)
        shape = (2, 3)
        transform = Affine(249.75, 0, .75, 0, 625.5, 187.75)
        for method in (Resampling.nearest, Resampling.bilinear):
            for completion in ('wait', 'close'):
                with self.subTest(method=method, completion=completion), RasterSource(self.fixture) as source, GeolocationGrid(x, y,
                        source_shape=(height, width), crs=32631, offsets=(width, 0),
                        steps=(-width/2, height/2), convention='center') as grid:
                    backing = cp.full((3, 4, 9), 197, cp.uint16)
                    out = backing[:, 1:-1, 1:7:2]
                    status = cp.full(shape, 109, cp.uint8)
                    bits = cp.full(1, 0xa5, cp.uint8)
                    execution = grid.enqueue_file(source, out, status, transform,
                        destination_crs=32631, memory_budget_bytes=3_300_000,
                        indexes=[3, 1, 3], destination_validity=bits, resampling=method,
                        source_nodata=0, output_fill=233, nodata_policy=1,
                        preferred_shape=(1, 1), trace=True)
                    try:
                        # docs/geolocation.md: registered execution handles
                        # remain confined to their creating thread and process.
                        actions = (execution.__enter__, execution.query, execution.wait,
                                   lambda: execution.file_receipt, execution.close)
                        child = os.fork()
                        if child == 0:
                            signal.alarm(5)
                            try:
                                for action in actions:
                                    try:
                                        action()
                                    except CugeoRasterError as failure:
                                        if failure.code != 1:
                                            os._exit(2)
                                    else:
                                        os._exit(3)
                                os._exit(0)
                            except BaseException:
                                os._exit(4)
                        self.assertEqual(os.waitpid(child, 0)[1], 0)
                        failures = []
                        creator_context = current_context(driver)
                        def another_thread():
                            with CudaContext(creator_context, driver):
                                for action in actions:
                                    try:
                                        action()
                                    except CugeoRasterError as failure:
                                        failures.append(failure.code)
                                    except BaseException as failure:
                                        failures.append(failure)
                                    else:
                                        failures.append(None)
                        worker = threading.Thread(target=another_thread)
                        worker.start()
                        worker.join()
                        self.assertEqual(failures, [1]*len(actions))
                        source.close()
                        grid.close()
                        self.assertEqual(execution.file_receipt['submitted_pixels'], np.prod(shape))
                        with CudaContext(0, driver):
                            for operation in (execution.query, execution.wait):
                                with self.assertRaises(CugeoRasterError) as failure:
                                    operation()
                                self.assertEqual(failure.exception.code, 5)
                            if completion == 'close':
                                execution.close()
                        if completion == 'wait':
                            execution.wait()
                            self.assertTrue(execution.file_receipt['complete'])
                            self.assertEqual(execution.file_receipt['completed_pixels'], np.prod(shape))
                    finally:
                        execution.close()
                    expected, flags = samples(self.values[[2, 0, 2]], shape, method, nodata=0)
                    actual = cp.asnumpy(backing)
                    payload = actual[:, 1:-1, 1:7:2]
                    np.testing.assert_allclose(payload, expected, rtol=0,
                        atol=1 if method == Resampling.bilinear else 0)
                    np.testing.assert_array_equal(payload[:, flags != 0], expected[:, flags != 0])
                    payload[...] = expected
                    guard = np.full(backing.shape, 197, np.uint16)
                    guard[:, 1:-1, 1:7:2] = expected
                    np.testing.assert_array_equal(actual, guard)
                    np.testing.assert_array_equal(cp.asnumpy(status), flags)
                    expected_bits = 0xa5 & 0xc0
                    for i, flag in enumerate(flags.flat):
                        expected_bits |= int(flag == 0) << i
                    np.testing.assert_array_equal(cp.asnumpy(bits), [expected_bits])

    def test_allocated_results_are_bounded_and_retained_across_calls(self):
        cp = self.cp
        from scripts.generate_geolocation_planning import value

        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None]*(1+s[None, :]/1024)
        raw = self.suggested_file_grid['raw']
        c, a, b, f, d, e = map(value, raw['transform'])
        rx, ry = 400., 600.
        shape = (ceil(raw['height']*(e/-ry)), ceil(raw['width']*(a/rx)))
        transform = Affine(rx, b, c, d, -ry, f)
        points = []
        for row in range(shape[0]):
            for column in range(shape[1]):
                qx = F(c)+F(rx)*(F(column)+F(1, 2))
                qy = F(f)-F(ry)*(F(row)+F(1, 2))
                points.append((qx, qy/(1+qx/1024)))
        retained = []
        with raster.open(self.fixture) as reader, GeolocationGrid(x, y,
                source_shape=(height, width), crs=32631, offsets=(width, 0),
                steps=(-width/2, height/2), convention='center') as grid:
            for method in (Resampling.nearest, Resampling.bilinear, Resampling.nearest):
                result = reproject(raster.band(reader, [3, 1, 3]),
                    src_geoloc_array=grid, dst_crs=32631, dst_nodata=233,
                    dst_resolution=(rx, ry), resampling=method, memory_budget_bytes=3_300_000,
                    preferred_shape=(2, 4), return_status=True, return_receipt=True)
                self.assertIsInstance(result.data, cp.ndarray)
                np.testing.assert_allclose(result.transform.to_gdal(), transform.to_gdal(), rtol=0, atol=2e-9)
                expected, status = samples(self.values[[2, 0, 2]], shape, method, points)
                retained.append((result, expected, status, method))
                self.assertGreater(result.receipt.file['retained_auxiliary_bytes'], 0)
                self.assertLessEqual(result.receipt.file['known_peak_bytes'], 3_300_000)
                self.assertTrue(result.receipt.file['complete'])
                for previous, pixels, flags, previous_method in retained:
                    actual = cp.asnumpy(previous.data)
                    if previous_method == Resampling.bilinear:
                        np.testing.assert_allclose(actual, pixels, rtol=0, atol=1)
                        np.testing.assert_array_equal(actual[:, flags != 0], pixels[:, flags != 0])
                    else:
                        np.testing.assert_array_equal(actual, pixels)
                    np.testing.assert_array_equal(cp.asnumpy(previous.status), flags)
                    np.testing.assert_array_equal(cp.asnumpy(previous.validity), flags == 0)
            with self.assertRaises(CugeoRasterError) as failure:
                reproject(raster.band(reader, [3, 1, 3]), src_geoloc_array=grid,
                    dst_crs=32631, memory_budget_bytes=3_300_000)
            self.assertEqual(failure.exception.code, 8)
            for previous, pixels, flags, previous_method in retained:
                np.testing.assert_allclose(cp.asnumpy(previous.data), pixels, rtol=0,
                    atol=1 if previous_method == Resampling.bilinear else 0)
                np.testing.assert_array_equal(cp.asnumpy(previous.status), flags)
                np.testing.assert_array_equal(cp.asnumpy(previous.validity), flags == 0)

    def test_large_logical_band_complete_nonlinear_pixels(self):
        cp = self.cp
        height, width = self.values.shape[-2:]
        s = np.array([width * .75, width * .25])
        t = np.array([height * .25, height * .75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None] * (1 + s[None, :] / 1024)
        options = dict(source_shape=(height, width), crs=32631, offsets=(width, 0),
                       steps=(-width/2, height/2), convention='center')
        shape = (2, 4)
        transform = Affine(249.75, 0, .75, 0, 625.5, 187.75)
        budget = 3_300_000
        self.assertGreater(self.values.nbytes, budget)
        with raster.open(self.fixture) as reader, GeolocationGrid(x, y, **options) as grid:
            source = raster.band(reader, [3, 1, 3])
            for method in (Resampling.nearest, Resampling.bilinear):
                with self.subTest(method=method):
                    backing = cp.full((3, shape[0]+2, shape[1]*2+3), 197, cp.uint16)
                    out = backing[:, 1:-1, 1:1+shape[1]*2:2]
                    result = reproject(source, out, src_geoloc_array=grid, dst_crs=32631,
                        dst_transform=transform, dst_nodata=233, resampling=method,
                        memory_budget_bytes=budget, preferred_shape=shape,
                        return_status=True, return_receipt=True)
                    expected, status = samples(self.values[[2, 0, 2]], shape, method)
                    guard = np.full(backing.shape, 197, np.uint16)
                    guard[:, 1:-1, 1:1+shape[1]*2:2] = expected
                    self.assertIs(result.data, out)
                    actual = cp.asnumpy(backing)
                    if method == Resampling.nearest:
                        np.testing.assert_array_equal(actual, guard)
                    else:
                        # Integer conversion can straddle a rounding bin after
                        # natural binary64 inverse/interpolation arithmetic.
                        np.testing.assert_allclose(actual[:, 1:-1, 1:1+shape[1]*2:2], expected,
                                                   rtol=0, atol=1)
                        actual[:, 1:-1, 1:1+shape[1]*2:2] = expected
                        np.testing.assert_array_equal(actual, guard)
                    np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                    np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
                    np.testing.assert_array_equal(cp.asnumpy(out)[:, status != 0], expected[:, status != 0])
                    facts = result.receipt.file
                    for wave in facts['waves']:
                        self.assertEqual(wave['source'], source_window((height, width),
                            wave['destination'], method))
                    # File-wave admission and complete retained backing charges
                    # are public in docs/warp-contract.md, Source references.
                    self.assertGreater(facts['wave_count'], 1)
                    self.assertLessEqual(facts['known_peak_bytes'], budget)
                    self.assertGreater(facts['decoded_bytes'], 0)
                    self.assertGreater(facts['host_to_device_bytes'], 0)
                    self.assertTrue(facts['complete'])
                    self.assertEqual(facts['completed_pixels'], np.prod(shape))
                    print('registered file comparison', method, expected.size,
                          json.dumps(facts), flush=True)

    def test_large_literal_crs_admission_and_restored_file_pixels(self):
        from cugeo.raster import CRS

        cp = self.cp
        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None]*(1+s[None, :]/1024)
        base = CRS.from_epsg(32631).to_wkt('WKT2_2019')
        suggested = self.suggested_file_grid['transform']
        c, a, b, f, d, e = map(F, suggested)
        points = []
        for row in range(2):
            for column in range(4):
                qx = c+a*(F(column)+F(1, 2))+b*(F(row)+F(1, 2))
                qy = f+d*(F(column)+F(1, 2))+e*(F(row)+F(1, 2))
                points.append((qx, qy/(1+qx/1024)))
        with raster.open(self.fixture) as reader:
            for name in ('declared chart '+'a'*300000, '地理 café 🛰'*24000):
                crs = CRS.from_wkt(base.replace('WGS 84 / UTM zone 31N', name, 1))
                self.assertEqual(crs.name, name)
                with GeolocationGrid(x, y, source_shape=(height, width), crs=crs,
                        offsets=(width, 0), steps=(-width/2, height/2), convention='center') as grid:
                    for transform in (None, Affine(249.75, 0, .75, 0, 625.5, 187.75)):
                        for method in (Resampling.nearest, Resampling.bilinear):
                            with self.subTest(name_bytes=len(name.encode()), implicit=transform is None, method=method):
                                self.check_affine_crs_overlap(reader, crs, crs, method)
                                backing = cp.full((3, 4, 11), 197, cp.uint16)
                                out = backing[:, 1:-1, 1:9:2]
                                arguments = dict(src_geoloc_array=grid, dst_crs=crs,
                                    dst_transform=transform, dst_nodata=233, resampling=method,
                                    preferred_shape=(1, 1), return_status=True, return_receipt=True)
                                with self.assertRaises(CugeoRasterError) as failure:
                                    reproject(raster.band(reader, [3, 1, 3]), out,
                                        memory_budget_bytes=200000, **arguments)
                                self.assertEqual(failure.exception.code, 8)
                                self.assertEqual(failure.exception.receipt['crs_transport']['materialized_bytes'], 0)
                                np.testing.assert_array_equal(cp.asnumpy(backing), np.full(backing.shape, 197, np.uint16))
                                result = reproject(raster.band(reader, [3, 1, 3]), out,
                                    memory_budget_bytes=32 << 20, **arguments)
                                expected, status = samples(self.values[[2, 0, 2]], (2, 4), method,
                                    points if transform is None else None, nodata=0)
                                actual = cp.asnumpy(backing)
                                payload = actual[:, 1:-1, 1:9:2]
                                np.testing.assert_allclose(payload, expected, rtol=0,
                                    atol=1 if method == Resampling.bilinear else 0)
                                np.testing.assert_array_equal(payload[:, status != 0], expected[:, status != 0])
                                payload[...] = expected
                                guard = np.full(backing.shape, 197, np.uint16)
                                guard[:, 1:-1, 1:9:2] = expected
                                np.testing.assert_array_equal(actual, guard)
                                np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                                np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
                                np.testing.assert_allclose(result.transform.to_gdal(),
                                    suggested if transform is None else transform.to_gdal(), rtol=0, atol=2e-9)
                                self.assertTrue(result.receipt.file['complete'])
                                self.assertEqual(result.receipt.file['completed_pixels'], 8)
                                self.assertGreater(result.receipt.file['wave_count'], 1)
                                self.assertLessEqual(result.receipt.file['known_peak_bytes'], 32 << 20)
                                # docs/warp-contract.md: created CRS owners,
                                # retained native plan and target export overlap.
                                facts = result.receipt.file
                                self.assertGreaterEqual(facts['known_peak_bytes'],
                                    facts['geometry_creation']['retained_bytes']
                                    + sum(value['retained_bytes'] for value in facts.get('crs_preparation', ()))
                                    + crs.to_wkt_into(version='WKT2_2019'))

    def test_raw_crs_forms_preserve_complete_bounded_file_pixels(self):
        from cugeo.raster import CRS

        cp = self.cp
        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None]*(1+s[None, :]/1024)
        base = CRS.from_epsg(32631).to_wkt('WKT2_2019')
        suggested = self.suggested_file_grid['transform']
        c, a, b, f, d, e = map(F, suggested)
        points = []
        for row in range(2):
            for column in range(4):
                qx = c+a*(F(column)+F(1, 2))+b*(F(row)+F(1, 2))
                qy = f+d*(F(column)+F(1, 2))+e*(F(row)+F(1, 2))
                points.append((qx, qy/(1+qx/1024)))
        for name in ('declared chart '+'a'*300000, '地理 café 🛰'*24000):
            canonical = CRS.from_wkt(base.replace('WGS 84 / UTM zone 31N', name, 1))
            definition = canonical.to_wkt('WKT2_2019')
            mapping = canonical.to_dict(projjson=True)

            class Foreign:
                def __init__(self):
                    self.calls = 0
                def to_wkt(self):
                    self.calls += 1
                    return definition

            with raster.open(self.fixture) as reader, GeolocationGrid(x, y,
                    source_shape=(height, width), crs=canonical, offsets=(width, 0),
                    steps=(-width/2, height/2), convention='center') as grid:
                for kind in ('wkt', 'json', 'mapping', 'foreign'):
                    for transform in (None, Affine(249.75, 0, .75, 0, 625.5, 187.75)):
                        for method in (Resampling.nearest, Resampling.bilinear):
                            foreign = Foreign()
                            value = {'wkt': definition, 'json': json.dumps(mapping),
                                'mapping': mapping, 'foreign': foreign}[kind]
                            with self.subTest(kind=kind, implicit=transform is None, method=method,
                                    name_bytes=len(name.encode())):
                                self.check_affine_crs_overlap(reader,
                                    Foreign() if kind == 'foreign' else value, canonical, method)
                                backing = cp.full((3, 4, 11), 197, cp.uint16)
                                out = backing[:, 1:-1, 1:9:2]
                                result = reproject(raster.band(reader, [3, 1, 3]), out,
                                    src_geoloc_array=grid, dst_crs=value, dst_transform=transform,
                                    dst_nodata=233, resampling=method, preferred_shape=(1, 1),
                                    memory_budget_bytes=32 << 20, return_status=True, return_receipt=True)
                                expected, status = samples(self.values[[2, 0, 2]], (2, 4), method,
                                    points if transform is None else None, nodata=0)
                                actual = cp.asnumpy(backing)
                                payload = actual[:, 1:-1, 1:9:2]
                                np.testing.assert_allclose(payload, expected, rtol=0,
                                    atol=1 if method == Resampling.bilinear else 0)
                                np.testing.assert_array_equal(payload[:, status != 0], expected[:, status != 0])
                                payload[...] = expected
                                guard = np.full(backing.shape, 197, np.uint16)
                                guard[:, 1:-1, 1:9:2] = expected
                                np.testing.assert_array_equal(actual, guard)
                                np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                                np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
                                np.testing.assert_allclose(result.transform.to_gdal(),
                                    suggested if transform is None else transform.to_gdal(), rtol=0, atol=2e-9)
                                self.assertEqual(foreign.calls, int(kind == 'foreign'))
                                facts = result.receipt.file
                                self.assertTrue(facts['complete'])
                                self.assertEqual(facts['completed_pixels'], 8)
                                self.assertGreater(facts['wave_count'], 1)
                                self.assertLessEqual(facts['known_peak_bytes'], 32 << 20)
                                self.assertGreater(len(facts['crs_preparation']), 0)
                                for preparation in facts['crs_preparation']:
                                    self.assertGreater(preparation['retained_bytes'], 0)
                                    self.assertIsNone(preparation['opaque_resources_bytes'])
                                # docs/warp-contract.md: these retained owners
                                # coexist with the complete target WKT export.
                                self.assertGreaterEqual(facts['known_peak_bytes'],
                                    facts['geometry_creation']['retained_bytes']
                                    + sum(preparation['retained_bytes'] for preparation in facts['crs_preparation'])
                                    + canonical.to_wkt_into(version='WKT2_2019'))

    def test_no_sample_geometry_causes_keep_status_without_decode(self):
        cp = self.cp
        height, width = self.values.shape[-2:]
        fold_x = np.broadcast_to([0., float(width), 0.], (2, 3)).copy()
        fold_y = np.array([0., float(height)])[:, None] * (1 + fold_x / 1024)
        cases = [
            (np.full((2, 2), 42.), np.zeros((2, 2)), (width, height), 42., 1),
            (np.full((2, 2), np.nan), np.zeros((2, 2)), (width, height), None, 3),
            (fold_x, fold_y, (width / 2, height), None, 3),
        ]
        shape = (2, 3)
        budget = 3_300_000
        with raster.open(self.fixture) as reader:
            source = raster.band(reader, [3, 1, 3])
            for x, y, steps, nodata, cause in cases:
                with GeolocationGrid(x, y, source_shape=(height, width), crs=32631,
                        offsets=(0, 0), steps=steps, convention='corner', x_nodata=nodata) as grid:
                    for method in (Resampling.nearest, Resampling.bilinear):
                        with self.subTest(shape=x.shape, cause=cause, method=method):
                            backing = cp.full((3, 4, 9), 197, cp.uint16)
                            out = backing[:, 1:-1, 1:7:2]
                            result = reproject(source, out, src_geoloc_array=grid,
                                dst_crs=32631, dst_transform=Affine(8, 0, 1, 0, 8, 2),
                                dst_nodata=233, resampling=method, memory_budget_bytes=budget,
                                preferred_shape=shape, minimum_shape=shape,
                                return_status=True, return_receipt=True)
                            guard = np.full(backing.shape, 197, np.uint16)
                            guard[:, 1:-1, 1:7:2] = 233
                            np.testing.assert_array_equal(cp.asnumpy(backing), guard)
                            np.testing.assert_array_equal(cp.asnumpy(result.status),
                                                          np.full(shape, cause, np.uint8))
                            np.testing.assert_array_equal(cp.asnumpy(result.validity),
                                                          np.zeros(shape, bool))
                            facts = result.receipt.file
                            # Source-reference receipts expose no-sample waves
                            # and their decode work in docs/warp-contract.md.
                            self.assertEqual(facts['decoded_bytes'], 0)
                            self.assertGreater(len(facts['waves']), 0)
                            self.assertTrue(all(wave['source'] is None for wave in facts['waves']))
                            self.assertGreater(facts['wave_count'], 0)
                            self.assertEqual(facts['completed_pixels'], np.prod(shape))
                            self.assertLessEqual(facts['known_peak_bytes'], budget)
                            self.assertTrue(facts['complete'])

    def test_identical_fold_edge_roots_deduplicate_before_file_sampling(self):
        cp = self.cp
        height, width = self.values.shape[-2:]
        x = np.broadcast_to([0., float(width), 0.], (2, 3)).copy()
        y = np.array([0., float(height)])[:, None] * (1 + x / 1024)
        qx, qy = width, (height / 2) * (1 + width / 1024)
        # Both cells meet at source (width/2,height/2). With odd dimensions
        # this is an exact pixel center, so both filters copy the same input.
        expected = self.values[[2, 0, 2], height // 2, width // 2].reshape(3, 1, 1)
        with raster.open(self.fixture) as reader, GeolocationGrid(x, y,
                source_shape=(height, width), crs=32631, offsets=(0, 0),
                steps=(width / 2, height), convention='corner') as grid:
            for method in (Resampling.nearest, Resampling.bilinear):
                with self.subTest(method=method):
                    out = cp.full((3, 1, 1), 233, cp.uint16)
                    result = reproject(raster.band(reader, [3, 1, 3]), out,
                        src_geoloc_array=grid, dst_crs=32631,
                        dst_transform=Affine(1, 0, qx-.5, 0, 1, qy-.5), dst_nodata=233,
                        resampling=method, memory_budget_bytes=3_300_000,
                        return_status=True, return_receipt=True)
                    np.testing.assert_array_equal(cp.asnumpy(result.data), expected)
                    np.testing.assert_array_equal(cp.asnumpy(result.status), np.zeros((1, 1), np.uint8))
                    np.testing.assert_array_equal(cp.asnumpy(result.validity), np.ones((1, 1), bool))
                    self.assertTrue(result.receipt.file['complete'])
                    self.assertGreater(result.receipt.file['decoded_bytes'], 0)

    def test_nonidentity_crs_preparation_and_bounded_file_pixels(self):
        cp = self.cp
        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(500000 + s/32, (2, 2)).copy()
        y = 5000000 + t[:, None] * (1 + s[None, :]/1024) / 32
        shape = tuple(self.nonidentity['shape'])
        transform = Affine.from_gdal(*self.nonidentity['transform'])
        points = []
        for qx, qy, *_ in self.nonidentity['projected_coordinates']:
            px = (F(qx)-500000)*32
            points.append((px, (F(qy)-5000000)*32/(1+px/1024)))
        with raster.open(self.fixture) as reader, GeolocationGrid(x, y,
                source_shape=(height, width), crs=32631, offsets=(width, 0),
                steps=(-width/2, height/2), convention='center') as grid:
            for method in (Resampling.nearest, Resampling.bilinear):
                with self.subTest(method=method):
                    backing = cp.full((3, 4, 9), 197, cp.uint16)
                    out = backing[:, 1:-1, 1:7:2]
                    result = reproject(raster.band(reader, [3, 1, 3]), out,
                        src_geoloc_array=grid, dst_crs=4326, dst_transform=transform,
                        dst_nodata=233, resampling=method, memory_budget_bytes=3_300_000,
                        preferred_shape=shape, return_status=True, return_receipt=True)
                    expected, status = samples(self.values[[2, 0, 2]], shape, method, points)
                    actual = cp.asnumpy(backing)
                    guard = np.full(backing.shape, 197, np.uint16)
                    guard[:, 1:-1, 1:7:2] = expected
                    if method == Resampling.nearest:
                        np.testing.assert_array_equal(actual, guard)
                    else:
                        # Natural projection/interpolation arithmetic can move
                        # an integer result across one rounding bin.
                        np.testing.assert_allclose(actual[:, 1:-1, 1:7:2], expected, rtol=0, atol=1)
                        actual[:, 1:-1, 1:7:2] = expected
                        np.testing.assert_array_equal(actual, guard)
                    np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                    np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
                    facts = result.receipt.file
                    self.assertLessEqual(facts['known_peak_bytes'], 3_300_000)
                    self.assertGreater(facts['wave_count'], 0)
                    self.assertGreater(facts['decoded_bytes'], 0)
                    self.assertIsNone(facts['foreign_host_bytes'])
                    self.assertTrue(facts['complete'])

    def test_device_and_mixed_fields_streams_and_retained_outputs(self):
        cp = self.cp
        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None] * (1 + s[None, :]/1024)
        producer, consumer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)

        class Produced:
            def __init__(self, value):
                self.value = value

            @property
            def __cuda_array_interface__(self):
                return self.value.__cuda_array_interface__ | {'stream': producer.ptr}

        retained = []
        with raster.open(self.fixture) as reader:
            for mixed in (False, True):
                for stream in (None, 0, consumer):
                    for method in (Resampling.nearest, Resampling.bilinear):
                        with self.subTest(mixed=mixed, stream=stream, method=method), producer:
                            dx, dy = cp.asarray(x), None if mixed else cp.asarray(y)
                            with GeolocationGrid(Produced(dx), y if mixed else Produced(dy),
                                    source_shape=(height, width), crs=32631, offsets=(width, 0),
                                    steps=(-width/2, height/2), convention='center') as grid:
                                backing = cp.full((3, 4, 11), 197, cp.uint16)
                                out = backing[:, 1:-1, 1:9:2]
                                result = reproject(raster.band(reader, [3, 1, 3]), out,
                                    src_geoloc_array=grid, dst_crs=32631,
                                    dst_transform=Affine(249.75, 0, .75, 0, 625.5, 187.75),
                                    dst_nodata=233, resampling=method, stream=stream,
                                    memory_budget_bytes=3_300_000, preferred_shape=(2, 4),
                                    return_status=True, return_receipt=True)
                                self.assertIs(result.data, out)
                                np.testing.assert_array_equal(cp.asnumpy(dx), x)
                                if dy is not None:
                                    np.testing.assert_array_equal(cp.asnumpy(dy), y)
                                expected, status = samples(self.values[[2, 0, 2]], (2, 4), method)
                                retained.append((result, backing, expected, status, method, mixed))
        for result, backing, expected, status, method, mixed in retained:
            actual = cp.asnumpy(backing)
            guard = np.full(backing.shape, 197, np.uint16)
            guard[:, 1:-1, 1:9:2] = expected
            if method == Resampling.bilinear:
                np.testing.assert_allclose(actual[:, 1:-1, 1:9:2], expected, rtol=0, atol=1)
                actual[:, 1:-1, 1:9:2] = expected
            np.testing.assert_array_equal(actual, guard)
            np.testing.assert_array_equal(cp.asnumpy(result.status), status)
            np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
            # Native preparation receipts distinguish owned uploads from
            # borrowed accessible spans in docs/api-contract.md.
            self.assertEqual(result.receipt.file['retained_coordinate_bytes'], y.nbytes if mixed else 0)
            self.assertEqual(result.receipt.file['external_coordinate_span_bytes'], x.nbytes+y.nbytes)
            self.assertTrue(result.receipt.file['complete'])

    def test_existing_native_tiff_types_codecs_source_forms_and_nodata(self):
        directory = self.evidence / 'formats'
        subprocess.run([os.environ['CUGEO_GDAL_REFERENCE_PYTHON'],
            str(Path(__file__).with_name('geolocation_file_reference.py')),
            '--formats', str(directory)], check=True)
        manifest = json.loads((directory / 'formats.json').read_text())
        self.assertEqual(manifest['gdal'], '3.8.4')
        self.assertTrue(manifest['records'], 'empty native TIFF comparison population')
        comparisons = 0
        for record in manifest['records']:
            values = np.load(Path(record['path']).with_suffix('.npy'))
            height, width = values.shape[-2:]
            self.assertGreater(values.nbytes, 3_300_000)
            s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
            x = np.broadcast_to(s, (2, 2)).copy()
            y = t[:, None] * (1+s[None, :]/1024)
            with raster.open(record['path']) as reader, GeolocationGrid(x, y,
                    source_shape=(height, width), crs=32631, offsets=(width, 0),
                    steps=(-width/2, height/2), convention='center') as grid:
                sources = ((Path(record['path']), values), (reader, values),
                           (raster.band(reader, [3, 1, 3]), values[[2, 0, 2]]))
                for source, resident in sources:
                    for method in (Resampling.nearest, Resampling.bilinear):
                        with self.subTest(dtype=record['dtype'], codec=record['compression'],
                                          form=type(source).__name__, method=method):
                            backing = self.cp.full((3, 4, 11), 197, values.dtype)
                            out = backing[:, 1:-1, 1:9:2]
                            result = reproject(source, out, src_geoloc_array=grid, dst_crs=32631,
                                dst_transform=Affine(249.75, 0, .75, 0, 625.5, 187.75),
                                dst_nodata=233, resampling=method, memory_budget_bytes=3_300_000,
                                preferred_shape=(2, 4), return_status=True, return_receipt=True)
                            expected, status = samples(resident, (2, 4), method, nodata=record['nodata'])
                            actual = self.cp.asnumpy(backing)
                            guard = np.full(backing.shape, 197, values.dtype)
                            guard[:, 1:-1, 1:9:2] = expected
                            if method == Resampling.bilinear:
                                if values.dtype.kind == 'f':
                                    # Binary64 inverse completion is guarded by
                                    # cuda_native_tests; binary64 interpolation
                                    # and RN-even Float32 conversion bound error.
                                    # Copied inputs, fills and statuses stay exact.
                                    magnitude = max(1., float(np.max(np.abs(values[values != record['nodata']]))))
                                    tolerance = 4*np.finfo(np.float32).eps*magnitude
                                else:
                                    tolerance = 1
                                payload = actual[:, 1:-1, 1:9:2]
                                np.testing.assert_allclose(payload, expected, rtol=0, atol=tolerance)
                                np.testing.assert_array_equal(payload[:, status != 0], expected[:, status != 0])
                                payload[...] = expected
                            np.testing.assert_array_equal(actual, guard)
                            np.testing.assert_array_equal(self.cp.asnumpy(result.status), status)
                            np.testing.assert_array_equal(self.cp.asnumpy(result.validity), status == 0)
                            self.assertIs(result.data, out)
                            for wave in result.receipt.file['waves']:
                                self.assertEqual(wave['source'], source_window((height, width),
                                    wave['destination'], method))
                            self.assertGreater(result.receipt.file['wave_count'], 1)
                            self.assertLessEqual(result.receipt.file['known_peak_bytes'], 3_300_000)
                            self.assertTrue(result.receipt.file['complete'])
                            metadata = result.receipt.file['source_metadata']
                            if isinstance(source, Path):
                                self.assertGreater(metadata['retained_bytes'], metadata['control_bytes'])
                                self.assertGreaterEqual(metadata['known_peak_bytes'], metadata['retained_bytes'] + backing.nbytes)
                                self.assertLessEqual(metadata['known_peak_bytes'], 3_300_000)
                                self.assertIsNone(metadata['opaque_resources_bytes'])
                            else:
                                self.assertIsNone(metadata)
                            comparisons += 1
        print('registered native TIFF input comparisons', comparisons, flush=True)

    def test_implicit_grid_planning_and_file_phases_preserve_independent_pixels(self):
        cp = self.cp
        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None]*(1+s[None, :]/1024)
        transform = self.suggested_file_grid['transform']
        c, a, b, f, d, e = map(F, transform)
        points = []
        for row in range(2):
            for column in range(4):
                qx = c+a*(F(column)+F(1, 2))+b*(F(row)+F(1, 2))
                qy = f+d*(F(column)+F(1, 2))+e*(F(row)+F(1, 2))
                points.append((qx, qy/(1+qx/1024)))
        with raster.open(self.fixture) as reader, GeolocationGrid(x, y,
                source_shape=(height, width), crs=32631, offsets=(width, 0),
                steps=(-width/2, height/2), convention='center') as grid:
            for method in (Resampling.nearest, Resampling.bilinear):
                with self.subTest(method=method):
                    backing = cp.full((3, 4, 11), 197, cp.uint16)
                    out = backing[:, 1:-1, 1:9:2]
                    result = reproject(raster.band(reader, [3, 1, 3]), out,
                        src_geoloc_array=grid, dst_crs=32631, dst_nodata=233,
                        resampling=method, memory_budget_bytes=3_300_000,
                        preferred_shape=(2, 4), return_status=True, return_receipt=True)
                    np.testing.assert_allclose(result.transform.to_gdal(), transform, rtol=0, atol=2e-9)
                    expected, status = samples(self.values[[2, 0, 2]], (2, 4), method, points)
                    actual = cp.asnumpy(backing)
                    guard = np.full(backing.shape, 197, np.uint16)
                    guard[:, 1:-1, 1:9:2] = expected
                    if method == Resampling.bilinear:
                        payload = actual[:, 1:-1, 1:9:2]
                        np.testing.assert_allclose(payload, expected, rtol=0, atol=1)
                        np.testing.assert_array_equal(payload[:, status != 0], expected[:, status != 0])
                        payload[...] = expected
                    np.testing.assert_array_equal(actual, guard)
                    np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                    np.testing.assert_array_equal(cp.asnumpy(result.validity), status == 0)
                    planning = result.receipt.geometry_planning
                    self.assertEqual(planning['budget_scope'], 1)
                    self.assertGreater(planning['admission_acquired'], 0)
                    self.assertGreater(planning['retained_coordinate_bytes'], 0)
                    self.assertLessEqual(planning['known_peak_bytes'], 3_300_000)
                    self.assertLessEqual(result.receipt.file['known_peak_bytes'], 3_300_000)
                    self.assertTrue(result.receipt.file['complete'])

    def test_retained_backing_exhaustion_rejects_before_writes_in_both_grid_modes(self):
        cp = self.cp
        height, width = self.values.shape[-2:]
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None]*(1+s[None, :]/1024)
        backing = cp.full((3, 1024, 1024), 197, cp.uint16)
        out = backing[:, :2, :4]
        with raster.open(self.fixture) as reader, GeolocationGrid(x, y,
                source_shape=(height, width), crs=32631, offsets=(width, 0),
                steps=(-width/2, height/2), convention='center') as grid:
            for transform in (None, Affine(249.75, 0, .75, 0, 625.5, 187.75)):
                for target in (out, _CudaView(out)):
                    with self.subTest(implicit=transform is None, unknown=target is not out):
                        with self.assertRaises(CugeoRasterError) as failure:
                            reproject(raster.band(reader, [3, 1, 3]), target,
                                src_geoloc_array=grid, dst_crs=32631, dst_transform=transform,
                                memory_budget_bytes=3_300_000, return_status=True, return_receipt=True)
                        self.assertEqual(failure.exception.code, 8)
                        np.testing.assert_array_equal(cp.asnumpy(backing), np.full(backing.shape, 197, np.uint16))
                        np.testing.assert_array_equal(x, np.broadcast_to(s, (2, 2)))
                        np.testing.assert_array_equal(y, t[:, None]*(1+s[None, :]/1024))
                        self.assertFalse(failure.exception.receipt['complete'])
                        facts = failure.exception.receipt['source_admission']
                        self.assertGreater(facts['required_bytes'], facts['budget_bytes'])
                        if target is out:
                            self.assertEqual(facts['retained_output_bytes'], int(backing.data.mem.size))
                        else:
                            self.assertIsNone(facts['retained_output_bytes'])
                            extent = out.dtype.itemsize + sum((n-1)*stride for n, stride in zip(out.shape, out.strides))
                            self.assertEqual(facts['retained_input_bytes'], extent)

    def test_path_metadata_exhaustion_preserves_output_before_both_grid_modes(self):
        cp = self.cp
        height, width = self.values.shape[-2:]
        with raster.lowlevel.RasterSource(self.fixture, memory_budget_bytes=3_300_000) as source:
            retained = source.memory_info['retained_bytes']
        s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
        x = np.broadcast_to(s, (2, 2)).copy()
        y = t[:, None]*(1+s[None, :]/1024)
        with GeolocationGrid(x, y, source_shape=(height, width), crs=32631,
                offsets=(width, 0), steps=(-width/2, height/2), convention='center') as grid:
            for transform in (None, Affine(249.75, 0, .75, 0, 625.5, 187.75)):
                for method in (Resampling.nearest, Resampling.bilinear):
                    with self.subTest(implicit=transform is None, method=method):
                        backing = cp.full((3, 4, 11), 197, cp.uint16)
                        out = backing[:, 1:-1, 1:9:2]
                        with self.assertRaises(CugeoRasterError) as failure:
                            reproject(self.fixture, out, src_geoloc_array=grid,
                                dst_crs=32631, dst_transform=transform, resampling=method,
                                memory_budget_bytes=retained+backing.nbytes-1,
                                return_status=True, return_receipt=True)
                        self.assertEqual(failure.exception.code, 8)
                        np.testing.assert_array_equal(cp.asnumpy(backing), np.full(backing.shape, 197, np.uint16))
                        np.testing.assert_array_equal(x, np.broadcast_to(s, (2, 2)))
                        np.testing.assert_array_equal(y, t[:, None]*(1+s[None, :]/1024))

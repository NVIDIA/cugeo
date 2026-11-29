# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA masks against independent GDAL fixtures and byte models.

Run through tools/test-masks-cuda.sh under the library's GPU admission.
"""
from cugeo.raster.windows import Window as RasterWindow
from cugeo.raster.enums import Resampling as RasterResampling

import ctypes as ct
from fractions import Fraction
import gc
import hashlib
import json
import os
import subprocess
from pathlib import Path
import unittest
import weakref

import numpy as np

from cugeo.raster import io, CugeoRasterError

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests/data/dataset_masks"
CASES = json.loads((CORPUS / "oracles.json").read_text())
CUDA_CORPUS = ROOT / "tests/data/tiff_cuda_masks"
VALID_CASE = json.loads((CUDA_CORPUS/"oracles.json").read_text())["cases"]["all_valid"]
VALID_MASKS = np.stack([np.frombuffer(bytes.fromhex(plane), dtype="uint8").reshape(VALID_CASE["shape"][1:]) for plane in VALID_CASE["band_masks_hex"]])


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_MASKS_CUDA") == "1", "on-demand CUDA mask suite")
class MasksCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp, bridge
        import cupy as cp
        from cugeo.raster.io import _masks_cuda as bridge
        if cp.cuda.runtime.getDeviceCount() == 0:
            raise RuntimeError("requested CUDA suite has no device")
        cp.empty(1)

    def assert_code(self, code, function):
        with self.assertRaises(CugeoRasterError) as caught:
            function()
        self.assertEqual(caught.exception.code, code)

    def test_rank_selection_identity_strides_and_receipt(self):
        case = VALID_CASE
        oracle = VALID_MASKS
        with io.open(CUDA_CORPUS / "all_valid.tif") as reader:
            pixels = reader.read()
            self.assertIsInstance(pixels, cp.ndarray)
            expected_pixels = np.stack([np.frombuffer(bytes.fromhex(plane), dtype="<u2").reshape(case["shape"][1:]) for plane in case["pixels_hex"]])
            cp.cuda.get_current_stream().synchronize()
            np.testing.assert_array_equal(cp.asnumpy(pixels), expected_pixels)
            for indexes, selected in ((None, [0, 1, 2]), (1, [0]), ([1], [0]), ([2, 1, 2], [1, 0, 1])):
                expected = oracle[selected]
                if isinstance(indexes, int):
                    expected = expected[0]
                allocated, receipt = reader.read_masks(indexes, return_receipt=True)
                self.assertIsInstance(allocated, cp.ndarray)
                np.testing.assert_array_equal(cp.asnumpy(allocated), expected)
                # The array and mask contracts require unchanged unused output bytes
                # and truthful zero source I/O for generation from all-valid facts.
                backing = cp.full(tuple(2*v for v in expected.shape), 93, dtype="uint8")
                output = backing[tuple(slice(None, None, 2) for _ in expected.shape)]
                returned, receipt = reader.read_masks(indexes, out=output, return_receipt=True)
                self.assertIs(returned, output)
                want = np.full(backing.shape, 93, dtype="uint8")
                want[tuple(slice(None, None, 2) for _ in expected.shape)] = expected
                np.testing.assert_array_equal(cp.asnumpy(backing), want)
                self.assertEqual(receipt.output_residency, "cuda-device")
                self.assertEqual(receipt.storage_read_bytes, 0)
                self.assertEqual(receipt.decoded_bytes, 0)
                self.assertEqual(receipt.host_to_device_bytes, 0)
                self.assertEqual(receipt.device_to_host_bytes, 0)
                self.assertGreater(receipt.wait_count, 0)
            combined = reader.dataset_mask()
            cp.cuda.get_current_stream().synchronize()
            np.testing.assert_array_equal(cp.asnumpy(combined), np.frombuffer(bytes.fromhex(case["dataset_mask_hex"]), dtype="uint8").reshape(case["shape"][1:]))
            direct = reader.read_masks(1, boundless=True)
            cp.cuda.get_current_stream().synchronize()
            np.testing.assert_array_equal(cp.asnumpy(direct), oracle[0])
            class ForeignView:
                def __init__(self, array):
                    self.owner = array
                    self.__cuda_array_interface__ = array.__cuda_array_interface__
            foreign = ForeignView(cp.empty((4, 4), dtype="uint8"))
            returned, _ = reader.read_masks(1, out=foreign, return_receipt=True)
            self.assertIs(returned, foreign)
            np.testing.assert_array_equal(cp.asnumpy(foreign.owner), oracle[0])
            empty, receipt = reader.read_masks(1, window=RasterWindow(0, 0, 0, 0), return_receipt=True)
            self.assertEqual(empty.shape, (0, 0))
            self.assertEqual(receipt.output_bytes, 0)
            self.assertEqual(receipt.wait_count, 0)

    def test_current_explicit_default_streams_and_close_lifetime(self):
        for explicit in (None, 0, 1, 2, cp.cuda.Stream(non_blocking=True)):
            with self.subTest(stream=explicit):
                producer, consumer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
                reader = io.open(CUDA_CORPUS / "all_valid.tif")
                with producer:
                    backing = cp.full((3, 8, 8), 93, dtype="uint8")
                    output = backing[:, ::2, ::2]
                    returned = reader.read_masks([2, 1, 2], out=output, stream=explicit)
                selected = producer if explicit is None else explicit
                pointer = int(getattr(selected, "ptr", selected))
                done = cp.cuda.Event()
                done.record(cp.cuda.ExternalStream(pointer))
                reader.close()
                self.assertIs(returned, output)
                with consumer:
                    consumer.wait_event(done)
                    observed = output.copy()
                consumer.synchronize()
                expected = VALID_MASKS[[1, 0, 1]]
                np.testing.assert_array_equal(cp.asnumpy(observed), expected)
                reader = io.open(CUDA_CORPUS / "all_valid.tif")
                with producer:
                    temporary = cp.empty((4, 4), dtype="uint8")
                    reference = weakref.ref(temporary)
                    reader.read_masks(1, out=temporary)
                    del temporary
                reader.close()
                for job in reader._read_retirements:
                    job.join()
                gc.collect()
                self.assertIsNone(reference())

    def test_capability_refusal_is_presubmit_and_output_untouched(self):
        output = cp.full((4, 4), 93, dtype="uint8")
        for name in ("internal", "internal_lzw"):
            with self.subTest(source=name), io.open(CORPUS / (name + ".tif")) as reader:
                self.assert_code(2, lambda: reader.dataset_mask(out=output))
                np.testing.assert_array_equal(cp.asnumpy(output), np.full((4, 4), 93, dtype="uint8"))
        with io.open(CUDA_CORPUS / "all_valid.tif") as reader:
            for kwargs in ({"resampling": RasterResampling.bilinear},):
                self.assert_code(2, lambda: reader.read_masks(1, **kwargs))
            self.assert_code(8, lambda: reader.read_masks(1, out=output, memory_budget_bytes=output.nbytes-1))
            backing = cp.full((64, 64), 93, dtype="uint8")
            self.assert_code(8, lambda: reader.read_masks(1, out=backing[:4, :4], memory_budget_bytes=backing.nbytes-1))
            cancelled = io.ReadCancellation()
            cancelled.cancel()
            self.assert_code(4, lambda: reader.read_masks(1, out=output, cancellation=cancelled))
            cancelled.close()
            self.assert_code(5, lambda: reader.read_masks(1, out=output, context=1))
            np.testing.assert_array_equal(cp.asnumpy(output), np.full((4, 4), 93, dtype="uint8"))
            np.testing.assert_array_equal(cp.asnumpy(backing), np.full((64, 64), 93, dtype="uint8"))

    def test_semantic_errors(self):
        with io.open(CUDA_CORPUS / "all_valid.tif") as reader:
            for output in (cp.empty((4, 4), dtype="float32"), cp.empty((1, 4, 4), dtype="uint8")):
                with self.assertRaises(ValueError):
                    reader.read_masks(1, out=output)
            with self.assertRaises(ValueError):
                reader.read_masks([1], out=cp.empty((4, 4), dtype="uint8"))
            with self.assertRaises(ValueError):
                reader.read_masks(1, out=cp.empty((4, 4), dtype="uint8")[:, ::-1])
            geometry = bridge._read_geometry.request(RasterWindow(0, 0, 4, 4), reader.metadata.images[0], None, boundless=False, fill_value=None)
            with bridge._MaskPlan(reader._source._source, 0, geometry,
                                  memory_budget_bytes=1 << 24) as plan:
                _, spec = plan.sample_spec(0)
            spec.sampling.has_source = 0
            output = cp.full((4, 4), 93, dtype='uint8')
            context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
            self.assert_code(1, lambda: bridge.sample(spec, None, output, stream=cp.cuda.get_current_stream(), context=context, memory_budget_bytes=1 << 24))
            np.testing.assert_array_equal(cp.asnumpy(output), np.full((4, 4), 93, dtype='uint8'))

    def test_shared_source_compute_retains_inputs_and_parameters(self):
        for name in ("nodata", "alpha_u8", "alpha_u16", "per_band_sidecar"):
            case = CASES[name]
            with self.subTest(source=name), io.open(CORPUS / (name + ".tif")) as reader:
                info = reader.metadata.images[0]
                geometry = bridge._read_geometry.request(RasterWindow(0, 0, info.width, info.height), info, None, boundless=False, fill_value=None)
                for band in range(case["shape"][0]):
                    with bridge._MaskPlan(reader._source._source, 0, geometry,
                                          memory_budget_bytes=1 << 24) as plan:
                        _, spec = plan.sample_spec(band)
                    if spec.source.kind == 0:
                        decoded = None
                    elif spec.source.kind == 4:
                        # External storage bands are independently referenced GDAL
                        # masks, supplied as already decoded device samples here.
                        decoded = cp.asarray(case["band_masks"], dtype="uint8")
                    else:
                        decoded = cp.asarray(np.stack([np.frombuffer(bytes.fromhex(p), dtype=case["dtype"]).reshape(case["shape"][1:]) for p in case["pixels_hex"]]))
                    output = cp.empty(case["shape"][1:], dtype="uint8")
                    context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
                    execution = bridge.sample(spec, decoded, output, stream=cp.cuda.get_current_stream(), context=context, memory_budget_bytes=1 << 20)
                    del decoded
                    ct.memset(ct.byref(spec), 0, ct.sizeof(spec))
                    execution.wait()
                    np.testing.assert_array_equal(cp.asnumpy(output), case["band_masks"][band])
                    receipt = execution.explain()
                    execution.wait()
                    self.assertEqual(execution.explain()["host_waits"], receipt["host_waits"])
                    execution.close()

    def test_common_or_unpack_and_input_producer_joins(self):
        class ProducerView:
            def __init__(self, array, producer):
                self.owner = array
                self.__cuda_array_interface__ = {
                    **array.__cuda_array_interface__, "strides": array.strides,
                    "stream": producer.ptr,
                }
        producer, output_producer, consumer = (cp.cuda.Stream(non_blocking=True) for _ in range(3))
        bands = np.asarray([[[0, 128, 0, 0], [0, 0, 1, 0]],
                            [[255, 0, 0, 3], [0, 0, 0, 0]]], dtype="uint8")
        with producer:
            source = ProducerView(cp.asarray(bands), producer)
        with output_producer:
            backing = cp.full((2, 8), 93, dtype="uint8")
            destination = ProducerView(backing[:, ::2], output_producer)
        retained = weakref.ref(source)
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        execution = bridge.any_valid(source, destination, stream=consumer, context=context, memory_budget_bytes=1 << 24)
        del source
        self.assertIsNotNone(retained())
        complete = cp.cuda.Event()
        complete.record(consumer)
        with producer:
            producer.wait_event(complete)
            observed = destination.owner.copy()
        producer.synchronize()
        expected = np.any(bands, axis=0).astype("uint8")*255
        np.testing.assert_array_equal(cp.asnumpy(observed), expected)
        execution.wait()
        execution.close()
        gc.collect()
        self.assertIsNone(retained())
        want = np.full((2, 8), 93, dtype="uint8")
        want[:, ::2] = expected
        np.testing.assert_array_equal(cp.asnumpy(backing), want)
        for fill_order in (1, 2):
            with producer:
                packed = ProducerView(cp.asarray([[0xa5, 0xf0], [0x3c, 0x81]], dtype="uint8"), producer)
            with output_producer:
                backing = cp.full((2, 20), 93, dtype="uint8")
                destination = ProducerView(backing[:, ::2], output_producer)
            execution = bridge.unpack(packed, destination, source_bit_offset=3, fill_order=fill_order,
                                      stream=consumer, context=context, memory_budget_bytes=1 << 24)
            execution.wait()
            execution.close()
            bit_order = "big" if fill_order == 1 else "little"
            expected = np.unpackbits(np.asarray([[0xa5, 0xf0], [0x3c, 0x81]], dtype="uint8"), axis=1, bitorder=bit_order)[:, 3:13]*255
            want = np.full((2, 20), 93, dtype="uint8")
            want[:, ::2] = expected
            np.testing.assert_array_equal(cp.asnumpy(backing), want)

    def test_global_destination_origin_preserves_nearest_seam_and_coverage(self):
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        for name in ('all_valid', 'nodata', 'nan_nodata', 'alpha_u8', 'alpha_u16',
                     'internal_uncompressed', 'shared_sidecar'):
            with self.subTest(source=name), io.open(CORPUS / (name + '.tif')) as reader, \
                 cp.cuda.Stream(non_blocking=True) as stream:
                _, source_height, source_width = CASES[name]['shape']
                geometry = bridge._read_geometry.request(RasterWindow(0, 0, source_width, source_height),
                    reader.metadata.images[0], None, boundless=False, fill_value=None)
                with bridge._MaskPlan(reader._source._source, 0, geometry,
                                      memory_budget_bytes=1 << 24) as plan:
                    _, spec = plan.sample_spec(0)
                self.assertEqual(tuple(spec.sampling.destination_origin), (0, 0))
                kind = spec.source.kind
                raw = (np.arange(96).reshape(3, 32) * 17 + 4).astype(CASES[name]['dtype'])
                if kind == 1:
                    raw[:, 16] = np.nan if np.isnan(spec.source.nodata) else spec.source.nodata
                elif kind == 2 and raw.dtype == np.dtype('uint16'):
                    raw *= 257
                elif kind == 3:
                    raw[:] = (raw.astype('uint64') % 2) * 255
                spec.source.storage_band = 0
                spec.grid.width, spec.grid.height = 32, 3
                spec.grid.has_source = 1
                spec.grid.scale[:] = (1, 1)
                spec.grid.source_window.x = spec.grid.source_window.y = 0
                spec.grid.source_window.width, spec.grid.source_window.height = 32, 3
                spec.sampling.image_width, spec.sampling.image_height = 32, 3
                spec.sampling.has_source = 1
                spec.sampling.destination_to_source[:] = (0, 32 / 31, 0, 0, 0, 3 / 5)
                spec.sampling.physical_bounds[:] = (.75, .5, 30.5, 2.5)
                decoded = None if kind == 0 else cp.asarray(raw)
                for x, y, width, height in ((0, 0, 31, 5), (9, 1, 14, 3),
                                             (0, 0, 9, 2), (23, 4, 8, 1)):
                    spec.sampling.destination_origin[:] = (x, y)
                    spec.sampling.output_width, spec.sampling.output_height = width, height
                    backing = cp.full((height * 2 + 1, width * 2 + 3), 93, dtype='uint8')
                    output = backing[1:1 + 2 * height:2, 2:2 + 2 * width:2]
                    arrays = [(output, bridge._descriptor(output, writable=True)[0])]
                    if decoded is not None:
                        arrays.append((decoded, bridge._descriptor(decoded, writable=False)[0]))
                    retained = bridge._retained_backing_bytes(arrays)
                    exact = retained + bridge.primitive_host_bytes()
                    enqueue = lambda budget: bridge.sample(spec, decoded, output,
                        stream=stream, context=context, memory_budget_bytes=budget)
                    self.assert_code(8, lambda: enqueue(exact - 1))
                    np.testing.assert_array_equal(cp.asnumpy(backing), 93)
                    execution = enqueue(exact)
                    execution.wait()
                    self.assertEqual(execution.explain()['retained_host_bytes'], bridge.primitive_host_bytes())
                    self.assertEqual(execution.explain()['retained_device_bytes'], retained)
                    execution.close()
                    expected = np.full(backing.shape, 93, dtype='uint8')
                    for row in range(height):
                        sy = Fraction(3 * (2 * (y + row) + 1), 10)
                        for col in range(width):
                            sx = Fraction(32 * (2 * (x + col) + 1), 62)
                            value = 0
                            if Fraction(3, 4) <= sx < Fraction(61, 2) and Fraction(1, 2) <= sy < Fraction(5, 2):
                                sample = raw[sy.numerator // sy.denominator, sx.numerator // sx.denominator]
                                if kind == 0:
                                    value = 255
                                elif kind == 1:
                                    invalid = np.isnan(sample) if np.isnan(spec.source.nodata) else sample == spec.source.nodata
                                    value = 0 if invalid else 255
                                elif kind == 2 and raw.dtype == np.dtype('uint16'):
                                    value = 0 if sample == 0 else max(1, int(sample) * 255 // 65535)
                                else:
                                    value = int(sample)
                            expected[1 + row * 2, 2 + col * 2] = value
                    np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                    if decoded is not None:
                        np.testing.assert_array_equal(cp.asnumpy(decoded), raw)

    def test_selected_phase_physical_bounds_and_storage_roi(self):
        for name in ('all_valid', 'nodata', 'alpha_u16'):
            case = CASES[name]
            bands, height, width = case['shape']
            with self.subTest(source=name), io.open(CORPUS/(name+'.tif')) as reader:
                geometry = bridge._read_geometry.request(RasterWindow(0, 0, width, height), reader.metadata.images[0], None, boundless=False, fill_value=None)
                with bridge._MaskPlan(reader._source._source, 0, geometry,
                                      memory_budget_bytes=1 << 24) as plan:
                    _, spec = plan.sample_spec(0)
                pixels = np.stack([np.frombuffer(bytes.fromhex(p), dtype=case['dtype']).reshape(height, width) for p in case['pixels_hex']])
                masks = np.asarray(case['band_masks'][0], dtype='uint8')
                grids = [((Fraction(-3, 4), Fraction(-3, 4)), (0, 0, width, height),
                          (2*height+2, 2*width+2), (-.5, -.5, width-.5, height-.5))]
                if name == 'nodata':
                    grids.append(((Fraction(1), Fraction(1)), (1, 1, 3, 2), (4, 6), (0, 0, 3.5, 2.5)))
                for (x_origin, y_origin), (x, y, roi_width, roi_height), shape, bounds in grids:
                    spec.grid.source_window.x, spec.grid.source_window.y = x, y
                    spec.grid.source_window.width, spec.grid.source_window.height = roi_width, roi_height
                    spec.sampling.output_height, spec.sampling.output_width = shape
                    spec.sampling.destination_to_source[:] = [float(x_origin), .5, 0, float(y_origin), 0, .5]
                    spec.sampling.physical_bounds[:] = bounds
                    decoded = None if spec.source.kind == 0 else cp.asarray(np.ascontiguousarray(pixels[:, y:y+roi_height, x:x+roi_width]))
                    output = cp.empty(shape, dtype='uint8')
                    context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
                    execution = bridge.sample(spec, decoded, output, stream=cp.cuda.get_current_stream(), context=context, memory_budget_bytes=1 << 24)
                    execution.wait()
                    execution.close()
                    expected = np.zeros(shape, dtype='uint8')
                    left, top, right, bottom = map(Fraction, bounds)
                    for row in range(shape[0]):
                        sy = y_origin + Fraction(2*row+1, 4)
                        for column in range(shape[1]):
                            sx = x_origin + Fraction(2*column+1, 4)
                            if 0 <= sx < width and 0 <= sy < height and left <= sx < right and top <= sy < bottom:
                                expected[row, column] = masks[sy.numerator//sy.denominator, sx.numerator//sx.denominator]
                    np.testing.assert_array_equal(cp.asnumpy(output), expected)

    def test_finish_reference_fill_selection_and_padding(self):
        reference = os.environ.get("CUGEO_RASTERIO_FILL_PYTHON")
        if not reference:
            raise RuntimeError("requested CUDA finishing requires pinned Rasterio 1.4.4")
        program = """import json,sys,rasterio
from rasterio.windows import Window
assert (rasterio.__version__,rasterio.__gdal_version__)==('1.4.4','3.8.4')
with rasterio.open(sys.argv[1]) as ds:
 rows=[]
 for window,boundless in ((None,False),(None,True),(Window(-1,-1,6,6),True)):
  rows.append(dict(raw=ds.read(window=window,boundless=boundless).tolist(),
   masks=ds.read_masks(window=window,boundless=boundless).tolist(),
   filled=ds.read(window=window,boundless=boundless,fill_value=7,masked=False).tolist()))
 print(json.dumps(rows))"""
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        for name in ('nodata', 'internal', 'per_band_sidecar'):
            rows = json.loads(subprocess.check_output([reference, '-c', program, str(CORPUS/(name+'.tif'))], text=True))
            for position, row in enumerate(rows):
                raw, masks = np.asarray(row['raw'], dtype='uint8'), np.asarray(row['masks'], dtype='uint8')
                coverage = np.full(raw.shape[1:], 255, dtype='uint8')
                if position == 2:
                    coverage.fill(0)
                    coverage[1:-1, 1:-1] = 255
                for indexes in (None, 1, [1], [2, 1, 2]):
                    selected = list(range(raw.shape[0])) if indexes is None else [i-1 for i in ([indexes] if isinstance(indexes,int) else indexes)]
                    for filled in (False, True):
                        with self.subTest(source=name, row=position, indexes=indexes, filled=filled):
                            want = np.asarray(row['filled'] if filled else row['raw'], dtype='uint8')[selected]
                            mode = 2 if position == 2 else (1 if filled else 0)
                            # Raw sampled padding is deliberately unrelated to the resolved fill.
                            sampled = raw.copy()
                            sampled[:, coverage == 0] = 193
                            fills = (7,) if filled else ((0,) if mode == 2 else ())
                            shape = want.shape[1:] if isinstance(indexes, int) else want.shape
                            want = want.reshape(shape)
                            stream = cp.cuda.Stream(non_blocking=True)
                            with stream:
                                source = cp.asarray(sampled)
                                validity = cp.asarray(masks[selected])
                                cover = cp.asarray(coverage)
                                backing = cp.full(tuple(2*v for v in shape), 93, dtype='uint8')
                                output = backing[tuple(slice(None,None,2) for _ in shape)]
                                execution = bridge.finish_pixels(source, validity, cover, output, indexes=indexes,
                                    fills=fills, mode=mode, stream=stream, context=context, memory_budget_bytes=1<<24)
                            execution.wait()
                            receipt = execution.explain()
                            self.assertEqual(receipt['operation'], 4)
                            self.assertEqual(receipt['output_bytes'], want.nbytes)
                            self.assertEqual(receipt['host_to_device_bytes'], 0)
                            self.assertEqual(receipt['device_to_host_bytes'], 0)
                            execution.close()
                            expected = np.full(backing.shape,93,dtype='uint8')
                            expected[tuple(slice(None,None,2) for _ in shape)] = want
                            np.testing.assert_array_equal(cp.asnumpy(backing), expected)
                            np.testing.assert_array_equal(cp.asnumpy(validity), masks[selected])

    def test_finish_typed_samples_exact_fills_and_refusals(self):
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        for dtype, fill in (('uint8',255),('uint16',65535),('float32',float('nan'))):
            raw = np.asarray([[[7,0],[3,4]],[[0,7],[6,9]]],dtype=dtype)
            masks = np.asarray([[[0,255],[255,255]],[[255,0],[0,255]]],dtype='uint8')
            source, validity = cp.asarray(raw), cp.asarray(masks)
            stream = cp.cuda.get_current_stream()
            for mode in (0,1):
                output = cp.empty_like(source)
                execution = bridge.finish_pixels(source,validity,None,output,fills=() if mode==0 else (fill,),mode=mode,
                    stream=stream,context=context,memory_budget_bytes=1<<24)
                execution.wait()
                execution.close()
                want = raw.copy()
                if mode==1:
                    want[masks==0]=fill
                np.testing.assert_array_equal(cp.asnumpy(output),want)
            output.fill(93)
            self.assert_code(1,lambda:bridge.finish_pixels(source,validity,None,output,fills=(1,2,3),mode=1,
                stream=stream,context=context,memory_budget_bytes=1<<24))
            np.testing.assert_array_equal(cp.asnumpy(output),93)
            self.assert_code(8,lambda:bridge.finish_pixels(source,validity,None,output,
                stream=stream,context=context,memory_budget_bytes=1))
            np.testing.assert_array_equal(cp.asnumpy(output),93)
            with self.assertRaises(IndexError):
                bridge.finish_pixels(source,validity,None,output,indexes=[2**32+1],
                    stream=stream,context=context,memory_budget_bytes=1<<24)
            np.testing.assert_array_equal(cp.asnumpy(output),93)
        source = cp.asarray(np.asarray([0x80000000,0x7fc12345,0x7f800000,0xff800000],dtype='uint32').view('float32').reshape(2,2))
        output = cp.empty_like(source)
        execution = bridge.finish_pixels(source,None,None,output,stream=0,context=context,memory_budget_bytes=1<<24)
        execution.wait()
        execution.close()
        np.testing.assert_array_equal(cp.asnumpy(output).view('uint32'),cp.asnumpy(source).view('uint32'))
        converted = cp.full((2,2),93,dtype='uint16')
        execution = bridge.finish_pixels(source,None,None,converted,stream=0,context=context,memory_budget_bytes=1<<24)
        execution.wait()
        execution.close()
        np.testing.assert_array_equal(cp.asnumpy(converted),np.array([[0,0],[65535,0]],dtype="uint16"))

    def test_async_pool_mask_and_finish_lifetimes(self):
        from contextlib import nullcontext
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        for pool in (None, cp.cuda.MemoryAsyncPool()):
            for selected in (0, cp.cuda.Stream(non_blocking=True)):
                with self.subTest(pool=type(pool).__name__,stream=selected):
                    producer = cp.cuda.Stream(non_blocking=True)
                    allocator = nullcontext() if pool is None else cp.cuda.using_allocator(pool.malloc)
                    with allocator, producer:
                        reader = io.open(CUDA_CORPUS/'all_valid.tif')
                        backing = cp.full((8,8),93,dtype='uint8')
                        output = backing[::2,::2]
                        allocated = reader.read_masks(1,stream=selected)
                        returned = reader.read_masks(1,out=output,stream=selected)
                        self.assertIs(returned,output)
                        pixels = cp.arange(16,dtype='uint16').reshape(4,4)
                        finished = cp.empty_like(pixels)
                        execution = bridge.finish_pixels(pixels,output,None,finished,mode=1,fills=(7,),
                            stream=selected,context=context,memory_budget_bytes=1<<24,owners=(reader,))
                        references = tuple(weakref.ref(v) for v in (pixels,output,finished))
                        del pixels,output,finished,returned
                    reader.close()
                    gc.collect()
                    self.assertTrue(all(v() is not None for v in references))
                    execution.wait()
                    np.testing.assert_array_equal(cp.asnumpy(references[-1]()),np.arange(16,dtype='uint16').reshape(4,4))
                    execution.close()
                    np.testing.assert_array_equal(cp.asnumpy(allocated),VALID_MASKS[0])
                    for job in reader._read_retirements:
                        job.join()
                    gc.collect()
                    self.assertTrue(all(v() is None for v in references))
                    expected = np.full((8,8),93,dtype='uint8')
                    expected[::2,::2]=255
                    np.testing.assert_array_equal(cp.asnumpy(backing),expected)

    def test_native_pointer_context_extent_and_vmm_gaps_refuse(self):
        from python_tests.cuda_vmm import VirtualMemory
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        stream = cp.cuda.Stream(non_blocking=True)
        output = cp.full((3,1),93,dtype='uint8')
        destination, _ = bridge._descriptor(output,writable=True)
        spec = bridge._MaskPixelFinishSpec()
        spec.abi_size = ct.sizeof(spec)
        options = bridge._MaskCudaOptions()
        options.abi_size = ct.sizeof(options)
        options.context, options.stream = context, stream.ptr
        options.memory_budget_bytes = 1<<28
        options.retained_device_bytes = 1<<26
        error = bridge._core._error()
        def refuse(source, expected):
            execution = ct.c_void_p()
            code = bridge._library().cugeo_raster_mask_cuda_finish_pixels(ct.byref(spec),ct.byref(source),None,None,
                ct.byref(destination),ct.byref(options),ct.byref(execution),ct.byref(error))
            self.assertEqual(code,expected)
            self.assertIsNone(execution.value)
            np.testing.assert_array_equal(cp.asnumpy(output),93)
        with VirtualMemory(cp,stream,chunks=3,mappings=((0,1),(2,1))) as memory:
            source, _ = bridge._descriptor(memory.array((3,1),np.uint8,strides=(memory.granularity,1)),writable=False)
            refuse(source,3)
            source.extent_bytes = memory.size+1
            refuse(source,3)
        legacy = cp.empty((3,1),dtype='uint8')
        source, _ = bridge._descriptor(legacy,writable=False)
        source.extent_bytes = 1<<25
        refuse(source,3)
        # Foreign allocations are live; only their context differs from the bound context.
        driver = bridge.cuda_driver.driver()
        driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p),ct.c_uint,ct.c_int]
        driver.cuCtxCreate_v2.restype = ct.c_int
        driver.cuMemAlloc_v2.argtypes = [ct.POINTER(ct.c_uint64),ct.c_size_t]
        driver.cuMemAlloc_v2.restype = ct.c_int
        driver.cuMemFree_v2.argtypes = [ct.c_uint64]
        driver.cuMemFree_v2.restype = ct.c_int
        driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        driver.cuCtxDestroy_v2.restype = ct.c_int
        other, foreign = ct.c_void_p(), ct.c_uint64()
        self.assertEqual(driver.cuCtxCreate_v2(ct.byref(other),0,cp.cuda.runtime.getDevice()),0)
        try:
            self.assertEqual(driver.cuMemAlloc_v2(ct.byref(foreign),3),0)
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(context)),0)
            source.data, source.extent_bytes = foreign.value,3
            refuse(source,1)
            options.context = other.value
            refuse(source,5)
        finally:
            self.assertEqual(driver.cuCtxSetCurrent(other),0)
            if foreign.value:
                self.assertEqual(driver.cuMemFree_v2(foreign),0)
            self.assertEqual(driver.cuCtxDestroy_v2(other),0)
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(context)),0)

    def test_existing_admitted_pixel_mask_pairs(self):
        path = ROOT / "tests/data/read_sampling/08a8168e772755f0e2d20b556e91b2f1d74c92324210126e2fbe8b7ff56a7751.tif"
        # The pinned reference stores original full-resolution source samples.
        rows = json.loads((path.parent / "reference.json").read_text())["cases"]
        row = next(row for row in rows if row["source_file"] == path.name)
        expected = np.asarray(row["source_values"], dtype="uint16")
        with io.open(path) as reader:
            pixels = reader.read()
            masks = reader.read_masks()
            self.assertIsInstance(pixels, cp.ndarray)
            self.assertIsInstance(masks, cp.ndarray)
            cp.cuda.get_current_stream().synchronize()
            np.testing.assert_array_equal(cp.asnumpy(pixels), expected)
            np.testing.assert_array_equal(cp.asnumpy(masks), np.full(expected.shape, 255, dtype="uint8"))
        path = ROOT / "tests/data/nvtiff_c1/deflate_tile16_p2.tif"
        manifest = json.loads((path.parent / "oracle_windows_v1.json").read_text())
        self.assertIn("GDAL 3.8.4", manifest["producer"])
        record = manifest["fixtures"][path.name]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["sha256"])
        raw = path.with_suffix(".u16").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), record["windows"]["full"]["sha256"])
        source = np.frombuffer(raw, dtype="<u2").reshape(71, 83)
        with io.open(path) as reader:
            for row in record["windows"].values():
                x, y, width, height = row["window"]
                window = RasterWindow(x, y, width, height)
                expected = source[y:y+height, x:x+width]
                self.assertEqual(hashlib.sha256(expected.tobytes()).hexdigest(), row["sha256"])
                pixels = reader.read(1, window=window)
                masks = reader.read_masks(1, window=window)
                self.assertIsInstance(pixels, cp.ndarray)
                self.assertIsInstance(masks, cp.ndarray)
                cp.cuda.get_current_stream().synchronize()
                np.testing.assert_array_equal(cp.asnumpy(pixels), expected)
                np.testing.assert_array_equal(cp.asnumpy(masks), np.full(expected.shape, 255, dtype="uint8"))


if __name__ == "__main__":
    unittest.main()

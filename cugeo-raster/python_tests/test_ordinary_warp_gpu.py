# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real CuPy ordinary warp checks; run through gpu_run admission."""

import gc
import os
from pathlib import Path
import subprocess
import sys
import unittest
import weakref

import numpy as np
from affine import Affine
import cugeo.raster as raster
from cugeo.raster._resampling import Resampling
from python_tests.test_ordinary_warp import policy_cases


@unittest.skipUnless(
    os.environ.get("CUGEO_RASTER_RUN_ORDINARY_WARP_GPU") == "1",
    "SKIP on-demand CUDA ordinary warp qualification",
)
class OrdinaryWarpCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp

        cls.cp = cp
        cp.cuda.runtime.getDevice()
        if not all(
            raster.diagnostics.capabilities().get(f) for f in ("cuda", "cugeo_proj")
        ):
            raise RuntimeError(
                "CUDA + cugeo-proj build required for requested qualification"
            )

    def test_masked_descriptors_refuse_before_output_mutation(self):
        from contextlib import closing
        from cugeo.raster.cuda import SampleMinimumSpec

        class Masked:
            def __init__(self, owner, *, mask=True):
                self.owner = owner
                self.__cuda_array_interface__ = dict(
                    owner.__cuda_array_interface__, mask=owner if mask else None
                )

        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.arange(18, dtype="uint16").reshape(2, 3, 3).transpose(2, 0, 1)
            output = cp.full((2, 3, 3), 241, dtype="uint16").transpose(2, 0, 1)
            status = cp.full(6, 93, dtype="uint8")
            bits = cp.full(1, 255, dtype="uint8")
            plan = raster.lowlevel.AffineWarp(
                source.shape, output.shape, source.dtype, Affine.identity()
            )
            with closing(plan), closing(plan.prepare_cuda()) as prepared:
                for role in ("source", "destination", "status", "source_validity", "destination_validity"):
                    with self.subTest(role=role):
                        args = dict(source=source, destination=output, status=status,
                                    source_validity=bits, destination_validity=bits)
                        args[role] = Masked(args[role])
                        with self.assertRaises(raster.UnsupportedError):
                            prepared.enqueue(**args, stream=stream)
            with SampleMinimumSpec(3, 2, (Affine.identity(),) * 4).prepare_cuda() as prepared:
                with self.assertRaises(raster.UnsupportedError):
                    prepared.enqueue((source,) * 4, output, Masked(status), stream=stream)
            for field in (source, Masked(source)):
                options = dict(out=Masked(output)) if field is source else dict(out=output)
                with self.assertRaises(raster.UnsupportedError):
                    raster.warp_affine(field, Affine.identity(), stream=stream, **options)
            stream.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(output), 241)
            np.testing.assert_array_equal(cp.asnumpy(status), 93)
            np.testing.assert_array_equal(cp.asnumpy(bits), 255)
            valid = np.array([[True, False, True], [False, True, True]])
            result = raster.warp_affine(
                Masked(source, mask=False), Affine.identity(), stream=stream,
                source_validity=Masked(cp.asarray(valid), mask=False),
                output_fill=253, return_status=True,
            )
            expected = np.arange(18, dtype="uint16").reshape(2, 3, 3).transpose(2, 0, 1)
            expected[:, ~valid] = 253
            np.testing.assert_array_equal(cp.asnumpy(result.data), expected)
            np.testing.assert_array_equal(cp.asnumpy(result.validity), valid)
            np.testing.assert_array_equal(cp.asnumpy(result.status), np.where(valid, 0, 2))

    def test_prepared_warp_uses_admitted_status_descriptor(self):
        """Merge tier: status storage and producer metadata come from one descriptor."""
        from contextlib import closing

        class ForeignStatus:
            def __init__(self, owner):
                self.owner = owner
                self.interface = dict(owner.__cuda_array_interface__)

            @property
            def __cuda_array_interface__(self):
                interface = self.interface
                self.interface = dict(interface, stream=0, mask=self.owner)
                return interface

        cp = self.cp
        values = np.arange(1, 19, dtype="uint16").reshape(2, 3, 3)
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(values).transpose(2, 0, 1)
            output = cp.full(values.shape, 241, dtype="uint16").transpose(2, 0, 1)
            status = cp.full(6, 93, dtype="uint8")
            plan = raster.lowlevel.AffineWarp(
                source.shape, output.shape, source.dtype, Affine.identity()
            )
            with closing(plan), closing(plan.prepare_cuda()) as prepared:
                with prepared.enqueue(source, output, ForeignStatus(status), stream=stream) as execution:
                    execution.wait()
            np.testing.assert_array_equal(output.get(stream=stream), values.transpose(2, 0, 1))
            np.testing.assert_array_equal(status.get(stream=stream), np.zeros(6, dtype="uint8"))

    def test_prepared_validity_complete_bytes_tails_and_canaries(self):
        from contextlib import closing

        cp = self.cp
        for bands in (1, 3):
            for count in (1, 7, 8, 11, 16):
                for tail in (0xA5, 0x5A):
                    with self.subTest(bands=bands, count=count, tail=tail), cp.cuda.Stream(non_blocking=True) as stream:
                        values = np.arange(1, count * bands + 1, dtype="uint16").reshape(1, count, bands)
                        source = cp.asarray(values).transpose(2, 0, 1)
                        output_storage = cp.full(count * bands + 2, 0xDEAD, dtype="uint16")
                        output = output_storage[1:-1].reshape(1, count, bands).transpose(2, 0, 1)
                        status_storage = cp.full(count + 2, 0xCD, dtype="uint8")
                        status = status_storage[1:-1]
                        byte_count = (count + 7) // 8
                        memory = cp.cuda.Memory(byte_count + 2)
                        bits_storage = cp.ndarray((byte_count + 2,), dtype="uint8",
                            memptr=cp.cuda.MemoryPointer(memory, 0))
                        bits_storage[0] = 0x3C
                        bits_storage[-1] = 0xC3
                        bits = bits_storage[1:-1]
                        # Only caller-owned tail bits require an initial value.
                        if count % 8:
                            bits[-1] = tail
                        plan = raster.lowlevel.AffineWarp(source.shape, output.shape,
                            source.dtype, Affine.translation(1, 0),
                            source_nodata=7 if bands == 1 else None)
                        with closing(plan), closing(plan.prepare_cuda()) as prepared:
                            with prepared.enqueue(source, output, status, stream=stream,
                                    destination_validity=bits) as execution:
                                execution.wait()
                        expected = np.zeros_like(values)
                        expected[:, :-1] = values[:, 1:]
                        expected_status = np.zeros(count, dtype="uint8")
                        expected_status[-1] = 1
                        if bands == 1:
                            nodata = np.any(expected[0] == 7, axis=1)
                            expected_status[nodata] = 2
                            expected[0, nodata] = 0
                        valid = expected_status == 0
                        expected_bits = np.packbits(valid, bitorder="little")
                        if count % 8:
                            expected_bits[-1] |= tail & (0xFF << (count % 8))
                        np.testing.assert_array_equal(output_storage.get(stream=stream),
                            np.concatenate(([0xDEAD], expected.ravel(), [0xDEAD])))
                        np.testing.assert_array_equal(status_storage.get(stream=stream),
                            np.concatenate(([0xCD], expected_status, [0xCD])))
                        np.testing.assert_array_equal(bits_storage.get(stream=stream),
                            np.concatenate(([0x3C], expected_bits, [0xC3])))
                        np.testing.assert_array_equal(source.get(stream=stream), values.transpose(2, 0, 1))

    def test_affine_allocated_shapes_strides_streams_and_result_flags(self):
        cp = self.cp
        compared = 0
        for selected in (cp.cuda.Stream.null, cp.cuda.ExternalStream(1),
                         cp.cuda.Stream.ptds, cp.cuda.Stream(non_blocking=True)):
            for dtype in (np.uint8, np.uint16, np.float32):
                for shape in ((2, 3), (1, 2, 3), (2, 2, 3)):
                    values = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
                    with selected:
                        backing = cp.zeros((*shape[:-2], 4, 8), dtype=dtype)
                        source = backing[..., 1:3, 1:7:2]
                        source[:] = cp.asarray(values)
                    for requested in (None, (3, 4), (1, 3, 4)):
                        if requested == (1, 3, 4) and shape[0] == 2 and len(shape) == 3:
                            continue
                        hw = shape[-2:] if requested is None else requested[-2:]
                        expected_shape = (*shape[:-2], *hw)
                        if requested == (1, 3, 4):
                            expected_shape = requested
                        expected = np.full(expected_shape, 253, dtype=dtype)
                        expected[..., :2, :2] = values[..., :, 1:]
                        for explicit, status, receipt in (
                            (False, False, False), (True, True, False),
                            (False, False, True), (True, True, True),
                        ):
                            with self.subTest(stream=selected.ptr, dtype=dtype,
                                              shape=shape, requested=requested,
                                              explicit=explicit, status=status,
                                              receipt=receipt), selected:
                                result = raster.warp_affine(
                                    source, Affine.translation(1, 0),
                                    destination_shape=requested, output_fill=253,
                                    stream=selected if explicit else None,
                                    return_status=status, return_receipt=receipt,
                                )
                                data = result.data if status or receipt else result
                                self.assertIs(type(data), cp.ndarray)
                                self.assertEqual(data.shape, expected_shape)
                                self.assertEqual(data.dtype, values.dtype)
                                consumed = data + 1
                                np.testing.assert_array_equal(
                                    consumed.get(stream=selected), expected + 1)
                                if status or receipt:
                                    self.assertIsNone(result.transform)
                                    self.assertEqual(result.receipt is not None, receipt)
                                    if status:
                                        codes = np.ones(hw, np.uint8)
                                        codes[:2, :2] = 0
                                        np.testing.assert_array_equal(cp.asnumpy(result.status), codes)
                                        np.testing.assert_array_equal(cp.asnumpy(result.validity), codes == 0)
                                    else:
                                        self.assertIsNone(result.status)
                                        self.assertIsNone(result.validity)
                                if receipt:
                                    # warp-contract.md: output allocation is distinct from scratch.
                                    pixels = hw[0] * hw[1]
                                    scratch = pixels + (pixels + (pixels + 7) // 8 if status else 0)
                                    self.assertEqual(result.receipt.scratch_bytes, scratch)
                                    self.assertEqual(result.receipt.allocated_bytes, scratch + data.nbytes)
                                    self.assertEqual(result.receipt.allocation_count, 4 if status else 2)
                                    self.assertEqual(result.receipt.retained_destination_bytes, data.data.mem.size)
                                    self.assertEqual(result.receipt.host_to_device_transfer_bytes, 0)
                                    self.assertEqual(result.receipt.device_to_host_transfer_bytes, 0)
                                compared += data.size
        self.assertGreater(compared, 0)

    def test_affine_allocated_gdal_sampling_policies(self):
        cp = self.cp
        compared = 0
        with cp.cuda.Stream(non_blocking=True):
            for case in policy_cases():
                if case["policy"] != "any_band" or case["reproject"]:
                    continue
                with self.subTest(case=case["name"]):
                    values = np.array(case["source"], dtype=case["dtype"]).reshape(case["source_shape"]).transpose(2, 0, 1)
                    result = raster.warp_affine(
                        cp.asarray(values), Affine.from_gdal(*case["transform"]),
                        destination_shape=case["shape"],
                        source_nodata=np.nan if case["nodata"] == "nan" else case["nodata"],
                        source_validity=cp.asarray(np.array(case["mask"], bool).reshape(values.shape[-2:])),
                        output_fill=case["fill"], resampling=Resampling[case["method"]],
                        return_status=True, return_receipt=True,
                    )
                    expected = np.array(case["values"], dtype=case["dtype"]).reshape(*case["shape"], values.shape[0]).transpose(2, 0, 1)
                    if values.dtype == np.float32:
                        np.testing.assert_allclose(cp.asnumpy(result.data), expected, atol=1e-5, rtol=1e-6, equal_nan=True)
                    else:
                        np.testing.assert_array_equal(cp.asnumpy(result.data), expected)
                    codes = np.array(case["status"], np.uint8).reshape(case["shape"])
                    np.testing.assert_array_equal(cp.asnumpy(result.status), codes)
                    np.testing.assert_array_equal(cp.asnumpy(result.validity), codes == 0)
                    compared += result.data.size
        self.assertGreater(compared, 0)

    def test_affine_allocated_failure_releases_pool_on_selected_stream(self):
        cp = self.cp
        selected = cp.cuda.Stream(non_blocking=True)
        source = cp.arange(6, dtype=cp.uint16).reshape(2, 3)
        for fail_after in (0, 1, 2):
            with self.subTest(fail_after=fail_after):
                pool = cp.cuda.MemoryPool()
                observed = []

                def allocate(size):
                    observed.append(cp.cuda.get_current_stream().ptr)
                    self.assertEqual(observed[-1], selected.ptr)
                    if len(observed) > fail_after:
                        raise MemoryError("injected allocator exhaustion")
                    return pool.malloc(size)

                with cp.cuda.using_allocator(allocate), self.assertRaises(MemoryError):
                    raster.warp_affine(source, Affine.identity(), stream=selected,
                                       return_status=True, return_receipt=True)
                gc.collect()
                self.assertTrue(observed)
                self.assertTrue(selected.done)
                self.assertEqual(pool.used_bytes(), 0)
                pool.free_all_blocks()
        np.testing.assert_array_equal(cp.asnumpy(source), np.arange(6).reshape(2, 3))

    def test_affine_without_cupy_requires_output_and_explicit_stream(self):
        from contextlib import closing
        from unittest.mock import patch
        from python_tests.test_reproject_cuda_runtime import _CudaArray, _CudaRuntime

        values = np.arange(6, dtype=np.uint16).reshape(2, 3)
        with closing(_CudaRuntime()) as runtime, closing(
            _CudaArray(runtime, values.shape, values.dtype, source=values)
        ) as source, closing(_CudaArray(runtime, values.shape, values.dtype)) as out:
            with patch.dict(sys.modules, {"cupy": None}):
                for kwargs in ({}, {"stream": runtime.ptr}, {"out": out}):
                    with self.subTest(arguments=tuple(kwargs)):
                        with self.assertRaises(raster.UnsupportedError) as caught:
                            raster.warp_affine(source, Affine.identity(), **kwargs)
                        self.assertEqual(caught.exception.code, 2)
                result = raster.warp_affine(source, Affine.identity(), out=out,
                                           stream=runtime.ptr, return_receipt=True)
                self.assertIs(result.data, out)
                np.testing.assert_array_equal(out.get(), values)

    def test_full_crs_pixels_on_explicit_current_and_default_streams(self):
        from python_tests.test_full_crs_operations import full_crs_cases, check_pixels

        cp = self.cp
        compared = 0
        for mode in ("explicit", "current", "default"):
            selected = cp.cuda.Stream.null if mode == "default" else cp.cuda.Stream(non_blocking=True)
            with selected:
                for source_crs, target_crs, source_grid, target_grid, values, expected, method in full_crs_cases():
                    source = cp.asarray(values)
                    backing = cp.full((3, 6, 18), 241, values.dtype)
                    out = backing[:, :, 1:17:2]
                    result = raster.warp.reproject(source, out,
                        src_crs=source_crs, dst_crs=target_crs,
                        src_transform=source_grid, dst_transform=target_grid,
                        resampling=method, stream=selected if mode == "explicit" else None,
                        return_status=True)
                    self.assertIs(result.data, out)
                    consumed = result.data + 1
                    selected.synchronize()
                    check_pixels(cp.asnumpy(consumed) - 1, expected,
                                 cp.asnumpy(result.status), cp.asnumpy(result.validity))
                    np.testing.assert_array_equal(cp.asnumpy(backing[:, :, ::2]), 241)
                    compared += out.size
        self.assertGreater(compared, 0)

    def test_full_crs_orthorect_pixels_match_gdal(self):
        from python_tests.test_full_crs_operations import full_crs_ortho_plan

        self._check_full_crs_ortho(full_crs_ortho_plan, 0, defaults=True)

    def test_ordinary_orthorectify_stream_selection_and_restore(self):
        """On demand: identity RPC pixels, caller readiness and stream restoration."""
        import tempfile
        from unittest import mock
        from python_tests.test_orthorect import geotiff_strip, identity_rpc_values

        cp = self.cp
        expected = np.array([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.uint16)

        class Published:
            def __init__(self, owner):
                self.owner = owner
                self.__cuda_array_interface__ = dict(owner.__cuda_array_interface__)

        with tempfile.TemporaryDirectory() as directory:
            image, dem = Path(directory)/"image.tif", Path(directory)/"dem.tif"
            image.write_bytes(geotiff_strip(4, 2, 16, 1, expected.tobytes(),
                                           rpc=identity_rpc_values()))
            dem.write_bytes(geotiff_strip(4, 2, 32, 3,
                                         np.zeros((2, 4), dtype=np.float32).tobytes()))
            options = dict(destination_transform=Affine.identity(), destination_crs=4326,
                           terrain_vertical_reference="wgs84_ellipsoid",
                           resampling=Resampling.nearest, terrain_resampling=Resampling.nearest,
                           preferred_shape=(2, 2), minimum_shape=(1, 1),
                           memory_budget_bytes=1 << 20, return_status=True, return_receipt=True)
            custom = cp.cuda.Stream(non_blocking=True)
            for argument, selected in ((None, custom), (custom, custom),
                                       (0, cp.cuda.Stream.null), (1, cp.cuda.ExternalStream(1)),
                                       (2, cp.cuda.Stream.ptds)):
                with self.subTest(stream=selected.ptr, omitted=argument is None):
                    with selected:
                        backing = cp.full((2, 6), 54321, dtype=cp.uint16)
                        out = Published(backing[:, :4])
                    caller = selected if argument is None else cp.cuda.Stream(non_blocking=True)
                    with caller:
                        result = raster.orthorectify(image, dem, out=out, stream=argument, **options)
                        self.assertEqual(cp.cuda.get_current_stream().ptr, caller.ptr)
                        self.assertIs(result.data, out)
                        np.testing.assert_array_equal(result.status, 0)
                        np.testing.assert_array_equal(result.validity, True)
                        actual = backing.get(stream=selected)
                        np.testing.assert_array_equal(actual[:, :4], expected)
                        np.testing.assert_array_equal(actual[:, 4:], 54321)
                        self.assertLessEqual(result.receipt.device_arena_capacity_bytes, 1 << 20)
                        with mock.patch.object(cp, "empty", side_effect=MemoryError), self.assertRaises(MemoryError):
                            raster.orthorectify(image, dem, out=out, stream=argument, **options)
                        self.assertEqual(cp.cuda.get_current_stream().ptr, caller.ptr)
            caller = cp.cuda.Stream(non_blocking=True)
            with caller:
                foreign = cp.full((2, 4), 54321, dtype=cp.uint16)
                caller.synchronize()
                with self.assertRaises(ValueError):
                    raster.orthorectify(image, dem, out=foreign, stream=custom, **options)
                self.assertEqual(cp.cuda.get_current_stream().ptr, caller.ptr)
                np.testing.assert_array_equal(foreign.get(stream=caller), 54321)

    def test_full_compound_wkt_epoch_and_grid_match_independent_proj(self):
        import tempfile
        from python_tests.test_full_crs_operations import full_crs_vertical_plan

        with tempfile.TemporaryDirectory() as directory:
            self._check_full_crs_ortho(lambda: full_crs_vertical_plan(directory), 100)

    def test_projected_destination_over_geographic_orthometric_terrain(self):
        import tempfile
        from python_tests.test_full_crs_operations import full_crs_vertical_plan

        with tempfile.TemporaryDirectory() as directory:
            self._check_full_crs_ortho(
                lambda: full_crs_vertical_plan(directory, projected_destination=True), 100)

    def _check_full_crs_ortho(self, factory, height, *, defaults=False):
        from python_tests.test_full_crs_operations import check_pixels

        cp = self.cp
        cp.cuda.runtime.free(0)
        rpc, terrain, plan, values, expected = factory()
        try:
            streams = (cp.cuda.Stream.null, cp.cuda.ExternalStream(1), cp.cuda.Stream.ptds) if defaults else (cp.cuda.Stream(non_blocking=True),)
            for stream in streams:
                for explicit in (False, True):
                    with stream, plan.prepare_cuda(maximum_pixels=48) as prepared:
                        dem = cp.full(terrain.shape, height, dtype=cp.int16)
                        layout = prepared.scratch_layout((0, 0, 8, 6))
                        scratch = cp.empty(layout["bytes"], dtype=cp.uint8)
                        status = cp.empty(48, dtype=cp.uint8)
                        with prepared.plan_geometry(dem, tile=(0, 0, 8, 6), scratch=scratch,
                                status=status, stream=stream if explicit else None).wait() as geometry:
                            x, y, width, roi_height = geometry.source_window
                            source = cp.asarray(values[:, y:y+roi_height, x:x+width])
                            output = cp.empty(expected.shape, dtype=values.dtype)
                            validity = cp.zeros(6, dtype=cp.uint8)
                            with prepared.sample(geometry, source, output, source_origin=(x, y),
                                    destination_validity=validity, stream=stream if explicit else None) as execution:
                                result = execution.wait()
                                check_pixels(cp.asnumpy(result.data), expected,
                                    cp.asnumpy(result.status).reshape(6, 8),
                                    np.unpackbits(cp.asnumpy(result.validity), bitorder="little", count=48).reshape(6, 8).astype(bool))
        finally:
            plan.close()
            terrain.close()
            rpc.close()

    def test_full_crs_foreign_producer_handoff_and_completed_receipt(self):
        from python_tests.test_full_crs_operations import full_crs_cases, check_pixels

        cp = self.cp
        source_crs, target_crs, source_grid, target_grid, values, expected, method = next(full_crs_cases())
        producer, selected = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        with producer:
            source = cp.asarray(values)
        class Foreign:
            @property
            def __cuda_array_interface__(self):
                return dict(source.__cuda_array_interface__, stream=producer.ptr)
        with selected:
            output = cp.empty_like(source)
            result = raster.warp.reproject(Foreign(), output,
                src_crs=source_crs, dst_crs=target_crs, src_transform=source_grid,
                dst_transform=target_grid, resampling=method, stream=selected,
                return_status=True, return_receipt=True)
            self.assertIs(result.data, output)
            check_pixels(cp.asnumpy(output), expected,
                         cp.asnumpy(result.status), cp.asnumpy(result.validity))
            self.assertEqual(result.receipt.host_to_device_transfer_bytes, 0)
            self.assertEqual(result.receipt.device_to_host_transfer_bytes, 0)
            self.assertGreater(result.receipt.wait_count, 0)
        producer.synchronize()

    def test_full_crs_blocked_tail_retains_owners_without_return_wait(self):
        from unittest.mock import patch
        from cugeo.raster._ffi import arrays, cuda_driver
        from cugeo.raster._ffi.facade import library
        from python_tests.cuda_stream_gate import StreamGate
        from python_tests.test_full_crs_operations import full_crs_cases, check_pixels

        cp = self.cp
        source_crs, target_crs, source_grid, target_grid, values, expected, method = next(full_crs_cases())
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.asarray(values)
            output = cp.empty_like(source)
            source_owner = weakref.ref(source)
            stream.synchronize()
            original = arrays.convert_validity
            gates = []
            def gate_unpack(*args, **kwargs):
                if not kwargs["pack"]:
                    gates.append(StreamGate(library(), cuda_driver.driver(), stream,
                        context=cuda_driver.current_context(cuda_driver.driver), timeout=5))
                return original(*args, **kwargs)
            try:
                with patch.object(arrays, "convert_validity", gate_unpack):
                    result = raster.warp.reproject(source, output,
                        src_crs=source_crs, dst_crs=target_crs, src_transform=source_grid,
                        dst_transform=target_grid, resampling=method, return_status=True)
                self.assertEqual(len(gates), 1)
                self.assertTrue(gates[0].claim(), "ordinary return waited for full-CRS completion")
                status, validity = result.status, result.validity
                del source, result
                gc.collect()
                self.assertIsNotNone(source_owner())
            finally:
                for gate in gates:
                    gate.close()
            check_pixels(cp.asnumpy(output), expected, cp.asnumpy(status), cp.asnumpy(validity))
        for job in __import__("threading").enumerate():
            if job.name == "cugeo-raster-retirement":
                job.join(timeout=5)
        gc.collect()
        self.assertIsNone(source_owner())

    def test_affine_explicit_channel_axis_must_match_supplied_output(self):
        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            for source_shape in ((2, 3), (1, 2, 3)):
                with self.subTest(source=source_shape):
                    source = cp.arange(1, 7, dtype=cp.uint16).reshape(source_shape)
                    out = cp.full((2, 3), 241, cp.uint16)
                    with self.assertRaises(ValueError):
                        raster.warp_affine(
                            source, Affine.identity(), destination_shape=(1, 2, 3),
                            out=out, stream=stream,
                        )
                    np.testing.assert_array_equal(
                        cp.asnumpy(out), np.full((2, 3), 241, np.uint16)
                    )

    def test_affine_supplied_output_axes_and_spatial_requests(self):
        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            for bands in (1, 2):
                values = np.arange(1, bands * 6 + 1, dtype=np.uint16).reshape(bands, 2, 3)
                expected = np.full_like(values, 253)
                expected[:, :, :-1] = values[:, :, 1:]
                shapes = ((2, 3), (1, 2, 3)) if bands == 1 else ((bands, 2, 3),)
                for source_shape in shapes:
                    source = cp.asarray(values.reshape(source_shape))
                    for out_shape in shapes:
                        requests = (None, (2, 3))
                        if len(out_shape) == 3:
                            requests += (out_shape,)
                        for requested in requests:
                            with self.subTest(
                                source=source_shape, out=out_shape, requested=requested,
                            ):
                                out = cp.full(out_shape, 241, cp.uint16)
                                result = raster.warp_affine(
                                    source, Affine.translation(1, 0),
                                    destination_shape=requested, out=out,
                                    output_fill=253, stream=stream,
                                )
                                self.assertIs(result, out)
                                self.assertEqual(result.shape, out_shape)
                                np.testing.assert_array_equal(
                                    cp.asnumpy(result), expected.reshape(out_shape)
                                )

    def test_vmm_contiguous_mappings_ordinary_prepared_and_validity(self):
        from contextlib import ExitStack, closing
        from cugeo.raster._ffi import arrays, cuda_driver
        from python_tests.cuda_vmm import VirtualMemory

        cp = self.cp
        values = np.array([[3, 7, 11], [13, 17, 19]], np.uint16)
        expected = np.array([[7, 11, 253], [17, 19, 253]], np.uint16)
        statuses = np.array([[0, 0, 1], [0, 0, 1]], np.uint8)
        grid = Affine(10, 0, 500000, 0, -10, 30)
        target = Affine(10, 0, 500010, 0, -10, 30)
        for mappings in (((0, 2),), ((0, 1), (1, 1))):
            with self.subTest(mappings=mappings), cp.cuda.Stream(
                non_blocking=True
            ) as stream, ExitStack() as owners:
                memory = [
                    owners.enter_context(VirtualMemory(cp, stream, mappings=mappings))
                    for _ in range(4)
                ]
                granularity = memory[0].granularity
                source = memory[0].array((2, 3), np.uint16, strides=(granularity, 2))
                out = memory[1].array((2, 3), np.uint16, strides=(granularity, 2))
                status = memory[2].array((6,), np.uint8, offset=granularity - 3)
                source[:] = cp.asarray(values)
                for affine in (True, False):
                    out.fill(241)
                    if affine:
                        result = raster.warp_affine(
                            source,
                            Affine.translation(1, 0),
                            out=out,
                            output_fill=253,
                            return_status=True,
                            return_receipt=True,
                        )
                    else:
                        result = raster.warp.reproject(
                            source,
                            out,
                            src_transform=grid,
                            dst_transform=target,
                            src_crs=32631,
                            dst_crs=32631,
                            dst_nodata=253,
                            return_status=True,
                            return_receipt=True,
                        )
                        self.assertEqual(result.transform, target)
                    self.assertIs(result.data, out)
                    np.testing.assert_array_equal(cp.asnumpy(out), expected)
                    np.testing.assert_array_equal(cp.asnumpy(result.status), statuses)
                    np.testing.assert_array_equal(
                        cp.asnumpy(result.validity), statuses == 0
                    )
                    plan = (
                        raster.lowlevel.AffineWarp(
                            source.shape,
                            out.shape,
                            source.dtype,
                            Affine.translation(1, 0),
                            output_fill=253,
                        )
                        if affine
                        else raster.lowlevel.Reproject(
                            source.shape,
                            out.shape,
                            source.dtype,
                            grid,
                            target,
                            source_crs=32631,
                            destination_crs=32631,
                            output_fill=253,
                        )
                    )
                    with closing(plan), closing(plan.prepare_cuda()) as prepared:
                        args = (source, out, status)
                        if not affine:
                            scratch = memory[3].array(
                                (plan.cuda_scratch_bytes(),),
                                np.uint8,
                                offset=granularity - 8,
                            )
                            args += (scratch,)
                        out.fill(241)
                        with prepared.enqueue(*args, stream=stream) as execution:
                            execution.wait()
                            np.testing.assert_array_equal(cp.asnumpy(out), expected)
                            np.testing.assert_array_equal(
                                cp.asnumpy(status).reshape(2, 3), statuses
                            )
                booleans = memory[2].array((2, 3), bool, strides=(granularity, 1))
                unpacked = memory[3].array((2, 3), bool, strides=(granularity, 1))
                mask = np.array([[True, False, True], [False, True, True]])
                booleans[:] = cp.asarray(mask)
                bits = cp.full((1,), 192, cp.uint8)
                context = cuda_driver.current_context(cuda_driver.driver)
                arrays.convert_validity(
                    booleans, bits, pack=True, context=context, stream=stream.ptr
                )
                arrays.convert_validity(
                    unpacked, bits, pack=False, context=context, stream=stream.ptr
                )
                np.testing.assert_array_equal(cp.asnumpy(bits), [245])
                np.testing.assert_array_equal(cp.asnumpy(unpacked), mask)

    def test_vmm_gap_refuses_ordinary_and_prepared_before_mutation(self):
        from contextlib import closing
        from python_tests.cuda_vmm import VirtualMemory

        cp = self.cp
        grid = Affine(10, 0, 500000, 0, -10, 30)
        with cp.cuda.Stream(non_blocking=True) as stream, VirtualMemory(
            cp, stream, chunks=3, mappings=((0, 1), (2, 1))
        ) as memory:
            source = memory.array(
                (2, 3), np.uint16, strides=(2 * memory.granularity, 2)
            )
            source[:] = cp.asarray([[3, 7, 11], [13, 17, 19]], np.uint16)
            out = cp.full((1, 3), 241, cp.uint16)
            status = cp.full((3,), 241, cp.uint8)
            # All possible samples are mapped; admission still must reject the gap in the declared span.
            for affine in (True, False):
                with self.assertRaises(raster.CugeoRasterError) as caught:
                    if affine:
                        raster.warp_affine(source, Affine.identity(), out=out)
                    else:
                        raster.warp.reproject(
                            source,
                            out,
                            src_transform=grid,
                            dst_transform=grid,
                            src_crs=32631,
                            dst_crs=32631,
                        )
                self.assertEqual(caught.exception.code, 3)
                plan = (
                    raster.lowlevel.AffineWarp(
                        source.shape, out.shape, source.dtype, Affine.identity()
                    )
                    if affine
                    else raster.lowlevel.Reproject(
                        source.shape,
                        out.shape,
                        source.dtype,
                        grid,
                        grid,
                        source_crs=32631,
                        destination_crs=32631,
                    )
                )
                with closing(plan), closing(plan.prepare_cuda()) as prepared:
                    args = (source, out, status)
                    if not affine:
                        args += (cp.empty((plan.cuda_scratch_bytes(),), cp.uint8),)
                    with self.assertRaises(raster.CugeoRasterError) as caught:
                        prepared.enqueue(*args, stream=stream)
                    self.assertEqual(caught.exception.code, 3)
                np.testing.assert_array_equal(cp.asnumpy(out), 241)
                np.testing.assert_array_equal(cp.asnumpy(status), 241)

    def test_vmm_invalid_spans_stop_before_later_buffer_admission(self):
        import ctypes as ct
        from cugeo.raster._ffi import cuda_driver
        from cugeo.raster._ffi.facade import library
        from cugeo.raster._ffi.structures import _ValidityIo, _Error
        from python_tests.cuda_vmm import VirtualMemory

        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream, VirtualMemory(
            cp, stream, chunks=3, mappings=((0, 1), (2, 1))
        ) as memory:
            driver = memory.driver
            primary = cuda_driver.current_context(cuda_driver.driver)
            driver.cuCtxCreate_v2.argtypes = [
                ct.POINTER(ct.c_void_p),
                ct.c_uint,
                ct.c_int,
            ]
            driver.cuCtxCreate_v2.restype = ct.c_int
            driver.cuMemAlloc_v2.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
            driver.cuMemAlloc_v2.restype = ct.c_int
            driver.cuMemFree_v2.argtypes = [ct.c_uint64]
            driver.cuMemFree_v2.restype = ct.c_int
            driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
            driver.cuCtxDestroy_v2.restype = ct.c_int
            other, foreign, legacy = ct.c_void_p(), ct.c_uint64(), ct.c_uint64()
            self.assertEqual(
                driver.cuCtxCreate_v2(ct.byref(other), 0, memory.device), 0
            )
            try:
                self.assertEqual(driver.cuMemAlloc_v2(ct.byref(foreign), 1), 0)
                self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(primary)), 0)
                self.assertEqual(driver.cuMemAlloc_v2(ct.byref(legacy), 1), 0)
                # The later foreign bitmap always prevents kernel submission if span validation is broken.
                for pointer, length in (
                    (memory.pointer.value, 2 * memory.granularity + 1),
                    (memory.pointer.value, memory.size + 1),
                    (legacy.value, 2),
                ):
                    io = _ValidityIo(
                        ct.sizeof(_ValidityIo),
                        0,
                        3,
                        0,
                        ct.cast(pointer, ct.POINTER(ct.c_uint8)),
                        length,
                        length,
                        1,
                        length,
                        1,
                        ct.cast(foreign.value, ct.POINTER(ct.c_uint8)),
                        (length + 7) // 8,
                        primary,
                        stream.ptr,
                    )
                    error = _Error()
                    error.abi_size = ct.sizeof(_Error)
                    self.assertEqual(
                        library().cugeo_raster_validity_convert(
                            ct.byref(io), ct.byref(error)
                        ),
                        3,
                    )
            finally:
                self.assertEqual(driver.cuCtxSetCurrent(other), 0)
                if foreign.value:
                    self.assertEqual(driver.cuMemFree_v2(foreign), 0)
                self.assertEqual(driver.cuCtxDestroy_v2(other), 0)
                self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(primary)), 0)
                if legacy.value:
                    self.assertEqual(driver.cuMemFree_v2(legacy), 0)

    def test_allocation_families_ordinary_prepared_and_validity(self):
        from contextlib import closing
        from cugeo.raster._ffi import arrays, cuda_driver

        cp = self.cp
        source_values = np.arange(12, dtype=np.uint16).reshape(3, 4)
        mask_values = np.array([[True, False, True, True]] * 3)
        expected = source_values.copy()
        expected[~mask_values] = 253
        case = next(
            c
            for c in policy_cases()
            if c["policy"] == "all_bands"
            and c["reproject"]
            and all(c["mask"])
            and c["method"] == "nearest"
            and c["dtype"] == "uint16"
        )
        image = (
            np.array(case["source"], np.uint16)
            .reshape(case["source_shape"])
            .transpose(2, 0, 1)
        )
        wanted = (
            np.array(case["values"], np.uint16)
            .reshape(*case["shape"], image.shape[0])
            .transpose(2, 0, 1)
        )
        src_grid = Affine.from_gdal(*case["source_grid"])
        dst_grid = Affine.from_gdal(*case["destination_grid"])
        for pool in (
            cp.cuda.MemoryPool(),
            cp.cuda.MemoryPool(cp.cuda.malloc_managed),
            cp.cuda.MemoryAsyncPool(),
        ):
            with self.subTest(allocator=type(pool).__name__), cp.cuda.using_allocator(
                pool.malloc
            ), cp.cuda.Stream(non_blocking=True) as stream:
                source = cp.asarray(source_values)
                mask = cp.asarray(mask_values)
                out = cp.empty_like(source)
                result = raster.warp_affine(
                    source,
                    Affine.identity(),
                    out=out,
                    source_validity=mask,
                    output_fill=253,
                    return_status=True,
                    return_receipt=True,
                )
                self.assertIs(result.data, out)
                np.testing.assert_array_equal(cp.asnumpy(out), expected)
                np.testing.assert_array_equal(cp.asnumpy(result.validity), mask_values)
                grid = Affine(10, 0, 500000, 0, -10, 30)
                result = raster.warp.reproject(
                    source,
                    out,
                    src_transform=grid,
                    dst_transform=grid,
                    src_crs=32631,
                    dst_crs=32631,
                    return_receipt=True,
                )
                self.assertIs(result.data, out)
                np.testing.assert_array_equal(cp.asnumpy(out), source_values)
                projected_source = cp.asarray(image)
                projected_out = cp.empty(wanted.shape, dtype=cp.uint16)
                result = raster.warp.reproject(
                    projected_source,
                    projected_out,
                    src_transform=src_grid,
                    dst_transform=dst_grid,
                    src_crs=32631,
                    dst_crs=4326,
                    src_nodata=case["nodata"],
                    dst_nodata=case["fill"],
                    return_status=True,
                    return_receipt=True,
                )
                self.assertIs(result.data, projected_out)
                np.testing.assert_array_equal(cp.asnumpy(projected_out), wanted)
                for affine in (True, False):
                    plan = (
                        raster.lowlevel.AffineWarp(
                            source.shape,
                            out.shape,
                            source.dtype,
                            Affine.identity(),
                            output_fill=253,
                        )
                        if affine
                        else raster.lowlevel.Reproject(
                            source.shape,
                            out.shape,
                            source.dtype,
                            grid,
                            grid,
                            source_crs=32631,
                            destination_crs=32631,
                            output_fill=253,
                        )
                    )
                    with closing(plan), closing(plan.prepare_cuda()) as prepared:
                        status = cp.empty((12,), cp.uint8)
                        source_bits = cp.zeros((2,), cp.uint8)
                        bits = cp.zeros((2,), cp.uint8)
                        booleans = cp.empty_like(mask)
                        context = cuda_driver.current_context(cuda_driver.driver)
                        arrays.convert_validity(
                            mask,
                            source_bits,
                            pack=True,
                            context=context,
                            stream=stream.ptr,
                        )
                        args = (
                            (source, out, status)
                            if affine
                            else (
                                source,
                                out,
                                status,
                                cp.empty((plan.cuda_scratch_bytes(),), cp.uint8),
                            )
                        )
                        with prepared.enqueue(
                            *args,
                            stream=stream,
                            source_validity=source_bits,
                            destination_validity=bits
                        ) as execution:
                            arrays.convert_validity(
                                booleans,
                                bits,
                                pack=False,
                                context=context,
                                stream=stream.ptr,
                            )
                            stream.synchronize()
                            execution.wait()
                            np.testing.assert_array_equal(cp.asnumpy(out), expected)
                            np.testing.assert_array_equal(
                                cp.asnumpy(booleans), mask_values
                            )
                stream.synchronize()

    def test_native_buffer_extent_and_foreign_context(self):
        import ctypes as ct
        from cugeo.raster._ffi import cuda_driver
        from cugeo.raster._ffi.facade import library
        from cugeo.raster._ffi.structures import _ValidityIo, _Error

        cp = self.cp
        driver = cuda_driver.driver()
        driver.cuMemGetAddressRange_v2.argtypes = [
            ct.POINTER(ct.c_uint64),
            ct.POINTER(ct.c_size_t),
            ct.c_uint64,
        ]
        driver.cuMemGetAddressRange_v2.restype = ct.c_int
        with cp.cuda.using_allocator(cp.cuda.MemoryAsyncPool().malloc), cp.cuda.Stream(
            non_blocking=True
        ) as stream:
            source = cp.ones((12,), cp.uint8)
            base, size = ct.c_uint64(), ct.c_size_t()
            self.assertEqual(
                driver.cuMemGetAddressRange_v2(
                    ct.byref(base), ct.byref(size), source.data.ptr
                ),
                0,
            )
            bits = cp.full(((size.value + 8) // 8,), 241, cp.uint8)
            io = _ValidityIo(
                ct.sizeof(_ValidityIo),
                0,
                3,
                0,
                ct.cast(base.value, ct.POINTER(ct.c_uint8)),
                size.value + 1,
                size.value + 1,
                1,
                size.value + 1,
                1,
                ct.cast(bits.data.ptr, ct.POINTER(ct.c_uint8)),
                bits.nbytes,
                cuda_driver.current_context(cuda_driver.driver),
                stream.ptr,
            )
            error = _Error()
            error.abi_size = ct.sizeof(_Error)
            self.assertEqual(
                library().cugeo_raster_validity_convert(ct.byref(io), ct.byref(error)),
                3,
            )
            np.testing.assert_array_equal(cp.asnumpy(bits), 241)
        primary = cuda_driver.current_context(cuda_driver.driver)
        driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        driver.cuCtxCreate_v2.restype = ct.c_int
        driver.cuMemAlloc_v2.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
        driver.cuMemAlloc_v2.restype = ct.c_int
        driver.cuMemFree_v2.argtypes = [ct.c_uint64]
        driver.cuMemFree_v2.restype = ct.c_int
        driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        driver.cuCtxDestroy_v2.restype = ct.c_int
        other, foreign = ct.c_void_p(), ct.c_uint64()
        self.assertEqual(
            driver.cuCtxCreate_v2(ct.byref(other), 0, cp.cuda.runtime.getDevice()), 0
        )
        try:
            self.assertEqual(driver.cuMemAlloc_v2(ct.byref(foreign), 12), 0)
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(primary)), 0)
            with cp.cuda.Stream(non_blocking=True) as stream:
                bits = cp.full((2,), 241, cp.uint8)
                io = _ValidityIo(
                    ct.sizeof(_ValidityIo),
                    0,
                    3,
                    0,
                    ct.cast(foreign.value, ct.POINTER(ct.c_uint8)),
                    12,
                    4,
                    3,
                    4,
                    1,
                    ct.cast(bits.data.ptr, ct.POINTER(ct.c_uint8)),
                    2,
                    primary,
                    stream.ptr,
                )
                error = _Error()
                error.abi_size = ct.sizeof(_Error)
                self.assertEqual(
                    library().cugeo_raster_validity_convert(
                        ct.byref(io), ct.byref(error)
                    ),
                    1,
                )
                np.testing.assert_array_equal(cp.asnumpy(bits), 241)
        finally:
            self.assertEqual(driver.cuCtxSetCurrent(other), 0)
            if foreign.value:
                self.assertEqual(driver.cuMemFree_v2(foreign), 0)
            self.assertEqual(driver.cuCtxDestroy_v2(other), 0)
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(primary)), 0)

    def test_full_independent_policy_pixels_on_selected_streams(self):
        cp = self.cp
        compared = 0
        for selected in (
            cp.cuda.Stream.null,
            cp.cuda.ExternalStream(1),
            cp.cuda.Stream.ptds,
            cp.cuda.Stream(non_blocking=True),
        ):
            for case in policy_cases():
                if case["policy"] != "all_bands" or not all(case["mask"]):
                    continue
                image = (
                    np.array(case["source"], dtype=case["dtype"])
                    .reshape(case["source_shape"])
                    .transpose(2, 0, 1)
                )
                height = image.shape[-2]
                c, a, b, f, d, e = case["transform"]
                src_grid = Affine.from_gdal(
                    *(case["source_grid"] or [0, 1, 0, height, 0, -1])
                )
                dst_grid = Affine.from_gdal(
                    *(case["destination_grid"] or [c, a, b, height - f, -d, -e])
                )
                expected = (
                    np.array(case["values"], dtype=case["dtype"])
                    .reshape(*case["shape"], image.shape[0])
                    .transpose(2, 0, 1)
                )
                status = np.array(case["status"], np.uint8).reshape(case["shape"])
                for initialize in (False, True):
                    with self.subTest(
                        case=case["name"], stream=selected.ptr, initialize=initialize
                    ), selected:
                        source = cp.asarray(image)
                        backing = cp.full(
                            (
                                image.shape[0],
                                case["shape"][0] + 2,
                                case["shape"][1] * 2 + 2,
                            ),
                            241,
                            dtype=image.dtype,
                        )
                        out = backing[:, 1:-1, 1:-1:2]
                        result = raster.warp.reproject(
                            source,
                            out,
                            src_transform=src_grid,
                            dst_transform=dst_grid,
                            src_crs=case.get("source_epsg", 32631),
                            dst_crs=4326 if case["reproject"] else 32631,
                            src_nodata=(
                                np.nan if case["nodata"] == "nan" else case["nodata"]
                            ),
                            dst_nodata=case["fill"],
                            resampling=raster.enums.Resampling[case["method"]],
                            init_dest_nodata=initialize,
                            return_status=True,
                            return_receipt=True,
                        )
                        self.assertIs(result.data, out)
                        wanted = expected.copy()
                        if not initialize:
                            wanted[:, status != 0] = 241
                        actual = cp.asnumpy(out)
                        if image.dtype == np.float32:
                            np.testing.assert_allclose(
                                actual, wanted, atol=1e-5, rtol=1e-6, equal_nan=True
                            )
                        else:
                            np.testing.assert_array_equal(actual, wanted)
                        np.testing.assert_array_equal(cp.asnumpy(result.status), status)
                        np.testing.assert_array_equal(
                            cp.asnumpy(result.validity), status == 0
                        )
                        np.testing.assert_array_equal(
                            cp.asnumpy(backing)[:, :, 0::2], 241
                        )
                        self.assertEqual(
                            result.receipt.host_to_device_transfer_bytes, 0
                        )
                        self.assertEqual(
                            result.receipt.device_to_host_transfer_bytes, 0
                        )
                        self.assertGreater(result.receipt.scratch_bytes, 0)
                        self.assertGreater(result.receipt.wait_count, 0)
                        compared += out.size
        self.assertGreater(compared, 0)

    def test_affine_mask_strides_handoff_and_output_identity(self):
        cp = self.cp
        producer = cp.cuda.Stream(non_blocking=True)
        selected = cp.cuda.Stream(non_blocking=True)
        with producer:
            source = cp.arange(24, dtype=cp.uint16).reshape(2, 3, 4)
            mask_backing = cp.zeros((3, 10), bool)
            mask = mask_backing[:, 1:9:2]
            mask[:] = cp.asarray([[True, False, True, True]] * 3)

        # A real foreign CAI owner retains its original producer declaration.
        class Foreign:
            def __init__(self, array):
                self.array = array

            @property
            def __cuda_array_interface__(self):
                return dict(self.array.__cuda_array_interface__, stream=producer.ptr)

        with selected:
            backing = cp.full((3, 8, 2), 241, cp.uint16)
            supplied = backing[:, 1::2, :].transpose(2, 0, 1)
            self._check_affine_handoff(Foreign(source), Foreign(mask), selected, supplied)
            self._check_affine_handoff(Foreign(source), Foreign(mask), selected, None)
        producer.synchronize()
        selected.synchronize()

    def _check_affine_handoff(self, source, mask, selected, out):
        cp = self.cp
        with selected:
            result = raster.warp_affine(
                source,
                Affine.identity(),
                out=out,
                source_validity=mask,
                stream=selected,
                output_fill=253,
                return_status=True,
            )
            if out is not None:
                self.assertIs(result.data, out)
            consumer = cp.cuda.Stream(non_blocking=True)
            ready = cp.cuda.Event()
            ready.record(selected)
        with consumer:
            consumer.wait_event(ready)
            consumed = result.data + cp.uint16(1)
        wanted = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
        wanted[:, :, 1] = 253
        np.testing.assert_array_equal(consumed.get(stream=consumer), wanted + 1)
        with selected:
            repeated = raster.warp_affine(
                result.data,
                Affine.identity(),
                out=cp.empty_like(result.data),
                source_validity=result.validity,
                return_status=True,
                return_receipt=True,
            )
            np.testing.assert_array_equal(
                cp.asnumpy(repeated.validity), [[True, False, True, True]] * 3
            )

    def test_explicit_noncurrent_stream_and_hw_singleton(self):
        cp = self.cp
        selected = cp.cuda.Stream(non_blocking=True)
        a = Affine(10, 0, 500000, 0, -10, 30)
        for shape in ((3, 4), (1, 3, 4)):
            source = cp.arange(12, dtype=cp.uint16).reshape(shape)
            out = cp.empty(shape, dtype=cp.uint16)
            result, transform = raster.warp.reproject(
                source,
                out,
                src_transform=a,
                dst_transform=a,
                src_crs=32631,
                dst_crs=32631,
                stream=selected,
            )
            self.assertIs(result, out)
            self.assertEqual(transform, a)
            np.testing.assert_array_equal(
                out.get(stream=selected), np.arange(12).reshape(shape)
            )

    def test_backing_extent_and_receipt_accounting(self):
        cp = self.cp
        with cp.cuda.Stream(non_blocking=True):
            source = cp.arange(12, dtype=cp.uint16).reshape(3, 4)
            output = cp.full_like(source, 241)
            invalid = cp.lib.stride_tricks.as_strided(
                source, shape=(3, 4), strides=(4096, 2)
            )
            with self.assertRaises(ValueError):
                raster.warp_affine(invalid, Affine.identity(), out=output)
            np.testing.assert_array_equal(cp.asnumpy(output), 241)
            result = raster.warp_affine(
                source,
                Affine.identity(),
                out=output,
                source_validity=cp.ones((3, 4), bool),
                return_status=True,
                return_receipt=True,
            )
            receipt = result.receipt
            self.assertEqual(receipt.scratch_bytes, 12 + 2 + 12 + 2)
            self.assertEqual(receipt.allocated_bytes, receipt.scratch_bytes)
            self.assertEqual(receipt.allocation_count, 4)
            self.assertEqual(receipt.wait_count, 3)
            self.assertEqual(receipt.retained_source_bytes, source.data.mem.size)
            self.assertEqual(receipt.retained_destination_bytes, output.data.mem.size)

    def test_graph_capture_refuses_before_output_mutation(self):
        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            source = cp.arange(6, dtype=cp.uint16).reshape(2, 3)
            out = cp.full_like(source, 241)
            stream.synchronize()
            stream.begin_capture()
            try:
                with self.assertRaises(raster.UnsupportedError) as caught:
                    raster.warp_affine(source, Affine.identity(), out=out)
                self.assertEqual(caught.exception.code, 2)
            finally:
                graph = stream.end_capture()
            graph.launch(stream)
            stream.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(out), 241)

    def test_blocked_completion_returns_and_retains_tail_owners(self):
        cp = self.cp
        for allocator in (
            cp.cuda.MemoryPool().malloc,
            cp.cuda.MemoryAsyncPool().malloc,
        ):
            with cp.cuda.using_allocator(allocator):
                for supplied in (False, True):
                    with self.subTest(supplied=supplied):
                        self._check_blocked_completion(supplied)

    def _check_blocked_completion(self, supplied):
        from unittest.mock import patch
        from cugeo.raster._ffi import cuda_driver, arrays
        from cugeo.raster._ffi.facade import library
        from python_tests.cuda_stream_gate import StreamGate

        cp = self.cp
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            source = cp.arange(12, dtype=cp.uint16).reshape(3, 4)
            output = cp.empty_like(source) if supplied else None
            mask = cp.ones((3, 4), bool)
            source_ref, mask_ref = weakref.ref(source), weakref.ref(mask)
            stream.synchronize()
            original = arrays.convert_validity
            gates = []

            def gate_pack(*args, **kwargs):
                if kwargs["pack"]:
                    gates.append(
                        StreamGate(
                            library(),
                            cuda_driver.driver(),
                            stream,
                            context=cuda_driver.current_context(cuda_driver.driver),
                            timeout=5,
                        )
                    )
                return original(*args, **kwargs)

            try:
                with patch.object(arrays, "convert_validity", gate_pack):
                    result = raster.warp_affine(
                        source,
                        Affine.identity(),
                        out=output,
                        source_validity=mask,
                        return_status=True,
                    )
                self.assertEqual(len(gates), 1)
                self.assertTrue(
                    gates[0].claim(), "ordinary return waited for completion"
                )
                output_owner = weakref.ref(result.data)
                consumed = result.data + 1
                status, validity = result.status, result.validity
                del source, mask, result
                gc.collect()
                self.assertIsNotNone(source_ref())
                self.assertIsNotNone(mask_ref())
                self.assertIsNotNone(output_owner())
            finally:
                for gate in gates:
                    gate.close()
            np.testing.assert_array_equal(
                cp.asnumpy(consumed), np.arange(1, 13).reshape(3, 4)
            )
            np.testing.assert_array_equal(cp.asnumpy(status), 0)
            np.testing.assert_array_equal(cp.asnumpy(validity), True)
        for job in __import__("threading").enumerate():
            if job.name == "cugeo-raster-retirement":
                job.join(timeout=5)
        gc.collect()
        self.assertIsNone(source_ref())
        self.assertIsNone(mask_ref())
        if not supplied:
            self.assertIsNone(output_owner())

    def test_partial_unpack_failure_drains_submitted_compute(self):
        from unittest.mock import patch
        from cugeo.raster._ffi import arrays

        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.arange(12, dtype=cp.uint16).reshape(3, 4)
            original = arrays.convert_validity
            for fail_pack, supplied in ((False, False), (False, True),
                                        (True, False), (True, True)):
                output = cp.full_like(source, 241) if supplied else None
                pool = cp.cuda.MemoryPool()

                def fail_conversion(*args, **kwargs):
                    result = original(*args, **kwargs)
                    if kwargs["pack"] == fail_pack:
                        raise RuntimeError("injected adapter publication failure")
                    return result

                with cp.cuda.using_allocator(pool.malloc), patch.object(
                    arrays, "convert_validity", fail_conversion
                ):
                    with self.assertRaisesRegex(RuntimeError, "publication failure"):
                        raster.warp_affine(
                            source,
                            Affine.identity(),
                            out=output,
                            source_validity=cp.ones((3, 4), bool),
                            return_status=True,
                        )
                self.assertTrue(stream.done)
                if supplied:
                    np.testing.assert_array_equal(
                        cp.asnumpy(output),
                        241 if fail_pack else np.arange(12).reshape(3, 4),
                    )
                gc.collect()
                self.assertEqual(pool.used_bytes(), 0)
                pool.free_all_blocks()

    def test_current_context_drift_refuses_before_mutation(self):
        import ctypes as ct
        from unittest.mock import patch
        from cugeo.raster._ffi import cuda_driver
        from cugeo.raster._operations.warp import CudaWarp

        cp = self.cp
        driver = cuda_driver.driver()
        primary = cuda_driver.current_context(cuda_driver.driver)
        driver.cuCtxCreate_v2.argtypes = [ct.POINTER(ct.c_void_p), ct.c_uint, ct.c_int]
        driver.cuCtxCreate_v2.restype = ct.c_int
        driver.cuCtxDestroy_v2.argtypes = [ct.c_void_p]
        driver.cuCtxDestroy_v2.restype = ct.c_int
        other = ct.c_void_p()
        self.assertEqual(driver.cuCtxCreate_v2(ct.byref(other), 0, 0), 0)
        self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(primary)), 0)
        original = CudaWarp.enqueue
        try:
            with cp.cuda.Stream(non_blocking=True) as stream:
                source = cp.arange(12, dtype=cp.uint16).reshape(3, 4)
                output = cp.full_like(source, 241)
                stream.synchronize()

                def drift(prepared, *args, **kwargs):
                    with cuda_driver.CudaContext(other.value, cuda_driver.driver):
                        return original(prepared, *args, **kwargs)

                with patch.object(CudaWarp, "enqueue", drift):
                    with self.assertRaises(raster.CugeoRasterError) as caught:
                        raster.warp_affine(source, Affine.identity(), out=output)
                self.assertEqual(caught.exception.code, 5)
                np.testing.assert_array_equal(cp.asnumpy(output), 241)
                self.assertEqual(
                    cuda_driver.current_context(cuda_driver.driver), primary
                )
        finally:
            self.assertEqual(driver.cuCtxDestroy_v2(other), 0)
            self.assertEqual(driver.cuCtxSetCurrent(ct.c_void_p(primary)), 0)

    def test_early_release_keeps_source_and_status_alive(self):
        cp = self.cp
        with cp.cuda.Stream(non_blocking=True) as stream:
            source = cp.arange(12, dtype=cp.uint16).reshape(3, 4)
            out = cp.empty_like(source)
            source_owner = weakref.ref(source)
            result = raster.warp_affine(
                source, Affine.identity(), out=out, return_status=True
            )
            del source
            gc.collect()
            consumed = result.data + cp.uint16(1)
            del result
            gc.collect()
            np.testing.assert_array_equal(
                consumed.get(stream=stream), np.arange(1, 13).reshape(3, 4)
            )
        # Release timing while a result is live is unspecified; stream completion
        # permits the ordinary retirement worker to release its retained source.
        for job in __import__("threading").enumerate():
            if job.name == "cugeo-raster-retirement":
                job.join()
        gc.collect()
        self.assertIsNone(source_owner())


if __name__ == "__main__":
    if os.environ.get("CUGEO_RASTER_RUN_ORDINARY_WARP_GPU") != "1":
        print("SKIP set CUGEO_RASTER_RUN_ORDINARY_WARP_GPU=1 under gpu_run")
        raise SystemExit(77)
    unittest.main()

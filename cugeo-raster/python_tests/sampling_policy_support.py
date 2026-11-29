# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared public C-ABI policy qualification for host and admitted CUDA tests."""

import ctypes as ct
import json
from pathlib import Path

import numpy as np

from cugeo.raster import _core
from cugeo.raster._ffi.facade import library
from cugeo.raster._ffi.structures import (
    _ComputeReceiptV1, _Grid, _Raster, _ReprojectOptions, _ValidityIo,
    _WarpIo, _WarpOptions,
)


def fixtures():
    packet = json.loads((Path(__file__).resolve().parents[1] /
                         "tests/data/sampling_policies.json").read_text())
    if packet["gdal_release"] != "3.8.4" or not packet["cases"]:
        raise AssertionError("missing pinned sampling policy oracle")
    return packet["cases"]


def pointer(array):
    return int(array.ctypes.data) if isinstance(array, np.ndarray) else int(array.data.ptr)


def extent(array):
    return sum((size - 1) * stride for size, stride in zip(array.shape, array.strides)) + array.dtype.itemsize


def raster(array):
    height, width, bands = array.shape
    return _Raster(ct.sizeof(_Raster), {"uint8": 1, "uint16": 2, "float32": 3}[array.dtype.name],
                   pointer(array), extent(array), width, height, bands, *array.strides)


def options(case, invalid_output=0, reproject=False):
    height, width, bands = case["source_shape"]
    dh, dw = case["shape"]
    dtype = {"uint8": 1, "uint16": 2, "float32": 3}[case["dtype"]]
    method = 1 if case["method"] == "nearest" else 2
    nodata = np.nan if case["nodata"] == "nan" else case["nodata"]
    common = dict(dtype=dtype, interpolation=method, has_source_nodata=nodata is not None,
                  source_nodata=0 if nodata is None else nodata, output_fill=case["fill"],
                  nodata_policy=int(case["policy"] == "all_bands"),
                  invalid_output_policy=invalid_output)
    transform = (ct.c_double * 6)(*case["transform"])
    if not reproject:
        return _WarpOptions(abi_size=ct.sizeof(_WarpOptions), source_width=width, source_height=height,
                            destination_width=dw, destination_height=dh, bands=bands,
                            destination_to_source=transform, **common)
    c, a, b, f, d, e = transform
    return _ReprojectOptions(abi_size=ct.sizeof(_ReprojectOptions), source_crs=f"EPSG:{case.get('source_epsg', 32631)}".encode(),
                             destination_crs=b"EPSG:4326", bands=bands,
                             source_grid=_Grid(ct.sizeof(_Grid), 0, width, height,
                                               (ct.c_double * 6)(*case["source_grid"])),
                             destination_grid=_Grid(ct.sizeof(_Grid), 0, dw, dh,
                                                    (ct.c_double * 6)(*case["destination_grid"])),
                             **common)


def check(code, error):
    if code:
        raise AssertionError(f"native status {code}: {bytes(error.message)!r}")


def convert(booleans, bitmap, direction, context=0, stream=0):
    io = _ValidityIo(ct.sizeof(_ValidityIo), direction, 3 if context else 1, 0,
                       ct.cast(pointer(booleans), ct.POINTER(ct.c_uint8)), extent(booleans),
                       booleans.shape[1], booleans.shape[0], *booleans.strides,
                       ct.cast(pointer(bitmap), ct.POINTER(ct.c_uint8)), bitmap.nbytes, context, stream)
    error = _core._error()
    check(library().cugeo_raster_validity_convert(ct.byref(io), ct.byref(error)), error)


def run_case(test, case, preserve, layout, reproject=False, cp=None, origin=(0, 0)):
    xp = np if cp is None else cp
    lib, error = library(), _core._error()
    stream = 0 if cp is None else cp.cuda.get_current_stream().ptr
    context = 0 if cp is None else cp.cuda.driver.ctxGetCurrent()
    def host(array):
        return array if cp is None else cp.asnumpy(array)
    source = xp.array(np.array(case["source"], dtype=case["dtype"]).reshape(case["source_shape"]))
    if layout == "generic":
        source = xp.ascontiguousarray(source.transpose(2, 0, 1)).transpose(1, 2, 0)
    full_dh, full_dw = case["shape"]
    dh, dw = full_dh - origin[1], full_dw - origin[0]
    bands = source.shape[2]
    sentinel = 241
    backing = xp.full((dh, dw + 2, bands * (2 if layout == "generic" else 1)), sentinel, dtype=source.dtype)
    output = backing[:, 1:-1, ::2] if layout == "generic" else backing[:, 1:-1]
    untouched = np.ones(backing.shape, bool)
    untouched[:, 1:-1, ::2 if layout == "generic" else 1] = False
    status = xp.full((dh, dw), 251, dtype=np.uint8)
    bits = xp.full((dh * dw + 7) // 8, 0xA5, dtype=np.uint8)
    mask_backing = xp.full((source.shape[0], source.shape[1] * 2 + 2), 7, dtype=np.uint8)
    mask = mask_backing[:, 1:-1:2]
    mask[:] = xp.array(np.array(case["mask"], dtype=np.uint8).reshape(source.shape[:2]))
    src_bits = xp.full((mask.size + 7) // 8, 0xA5, dtype=np.uint8)
    convert(mask, src_bits, 0, context, stream)
    # Omitted declarations exercise identity and packed UInt16 accelerators without masks.
    use_mask = not all(case["mask"])
    io = _WarpIo()
    io.abi_size = ct.sizeof(io)
    io.source, io.destination = raster(source), raster(output)
    if use_mask:
        io.source_validity = ct.cast(pointer(src_bits), ct.POINTER(ct.c_uint8))
        io.source_validity_bytes = src_bits.nbytes
    io.destination_validity = ct.cast(pointer(bits), ct.POINTER(ct.c_uint8))
    io.destination_validity_bytes = bits.nbytes
    io.status = ct.cast(pointer(status), ct.POINTER(ct.c_uint8))
    io.status_bytes = status.nbytes
    io.destination_x, io.destination_y = origin
    opts = options(case, int(preserve), reproject)
    plan, prepared, execution = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    prefix = "cugeo_raster_reproject_" if reproject else "cugeo_raster_"
    plan_create = lib.cugeo_raster_reproject_plan_create if reproject else lib.cugeo_raster_plan_create
    plan_close = lib.cugeo_raster_reproject_plan_close_v1 if reproject else lib.cugeo_raster_plan_close_v1
    try:
        arguments = (ct.byref(opts), 0, 0, None) if reproject else (ct.byref(opts),)
        check(plan_create(*arguments, ct.byref(plan), ct.byref(error)), error)
        if cp is None:
            receipt = _ComputeReceiptV1()
            receipt.abi_size = ct.sizeof(receipt)
            function = lib.cugeo_raster_reproject_host_with_receipt_v1 if reproject else lib.cugeo_raster_warp_host_with_receipt_v1
            check(function(plan, ct.byref(io), ct.byref(receipt), ct.byref(error)), error)
        else:
            scratch = None
            if reproject:
                check(lib.cugeo_raster_reproject_prepare_cuda(plan, context, dh * dw, ct.byref(prepared), ct.byref(error)), error)
                size = ct.c_size_t()
                check(lib.cugeo_raster_reproject_plan_cuda_scratch_bytes(plan, dw, dh, ct.byref(size), ct.byref(error)), error)
                scratch = xp.empty(size.value, dtype=np.uint8)
                check(lib.cugeo_raster_reproject_cuda_enqueue(prepared, ct.byref(io), pointer(scratch),
                      scratch.nbytes, stream, ct.byref(execution), ct.byref(error)), error)
            else:
                check(lib.cugeo_raster_prepare_cuda(plan, context, ct.byref(prepared), ct.byref(error)), error)
                check(lib.cugeo_raster_warp_cuda_enqueue(prepared, ct.byref(io), stream,
                      ct.byref(execution), ct.byref(error)), error)
        valid_backing = xp.full((dh, dw * 2 + 2), 17, dtype=np.uint8)
        valid = valid_backing[:, 1:-1:2]
        convert(valid, bits, 1, context, stream)
        if cp is not None:
            # Observe the shared execution before closing any caller buffer/plan.
            check(getattr(lib, prefix + "execution_wait")(execution, ct.byref(error)), error)
            cp.cuda.get_current_stream().synchronize()
        expected = np.array(case["values"], dtype=case["dtype"]).reshape(full_dh, full_dw, bands)[origin[1]:, origin[0]:].copy()
        oracle_status = np.array(case["status"], dtype=np.uint8).reshape(full_dh, full_dw)[origin[1]:, origin[0]:]
        if preserve:
            expected[oracle_status != 0] = sentinel
        actual = host(output)
        if source.dtype == np.float32:
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-6, equal_nan=True)
        else:
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(host(status), oracle_status)
        np.testing.assert_array_equal(host(valid), oracle_status == 0)
        np.testing.assert_array_equal(host(backing)[untouched], sentinel)
        np.testing.assert_array_equal(host(valid_backing)[:, 0::2], 17)
        np.testing.assert_array_equal(host(valid_backing)[:, -1], 17)
        if (dh * dw) % 8:
            active = (1 << ((dh * dw) % 8)) - 1
            test.assertEqual(int(host(bits)[-1]) & ~active, 0xA5 & ~active)
        np.testing.assert_array_equal(host(source), np.array(case["source"], dtype=case["dtype"]).reshape(source.shape))
    finally:
        if execution.value:
            check(getattr(lib, prefix + "execution_close_v1")(ct.byref(execution), ct.byref(error)), error)
        if prepared.value:
            function = lib.cugeo_raster_reproject_prepared_close_v1 if reproject else lib.cugeo_raster_prepared_close_v1
            check(function(ct.byref(prepared), ct.byref(error)), error)
        if plan.value:
            check(plan_close(ct.byref(plan), ct.byref(error)), error)


def check_boolean_layouts(test, xp=np, context=0, stream=0):
    expected = np.array([[1, 0, 1], [0, 1, 0]], dtype=np.uint8)

    def host(array):
        return array if xp is np else xp.asnumpy(array)

    def view(backing, strides):
        if xp is np:
            return np.ndarray((2, 3), dtype=np.uint8, buffer=backing, strides=strides)
        return xp.ndarray((2, 3), dtype=xp.uint8, memptr=backing.data, strides=strides)

    for strides in ((3, 2), (1, 1)):
        with test.subTest(source_strides=strides):
            initial = np.full(strides[0] + 2 * strides[1] + 1, 0x7B, dtype=np.uint8)
            for row, column in np.ndindex(expected.shape):
                initial[row * strides[0] + column * strides[1]] = expected[row, column]
            source_backing = xp.array(initial, copy=True)
            source = view(source_backing, strides)
            if xp is np:
                source.setflags(write=False)
            bits = xp.full(1, 0xC0, dtype=np.uint8)
            destination_backing = xp.full(8, 0x6E, dtype=np.uint8)
            destination = view(destination_backing, (3, 2))
            convert(source, bits, 0, context, stream)
            convert(destination, bits, 1, context, stream)
            expected_backing = np.full(8, 0x6E, dtype=np.uint8)
            for row, column in np.ndindex(expected.shape):
                expected_backing[row * 3 + column * 2] = expected[row, column]
            np.testing.assert_array_equal(host(bits), [0xD5])
            np.testing.assert_array_equal(host(source_backing), initial)
            np.testing.assert_array_equal(host(destination_backing), expected_backing)
            np.testing.assert_array_equal(host(destination), expected)

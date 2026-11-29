#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execute the T1 cuTile kernels and compare them with small CPU references."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import pathlib
import tempfile

import numpy as np

os.environ.setdefault(
    "CUDA_TILE_CACHE_DIR", str(pathlib.Path(tempfile.gettempdir()) / "cugeo-raster-cutile-cache")
)

import cuda.tile as tile

from affine_bilinear import affine_bilinear_u16
from affine_nearest import affine_nearest_u16
from layout import interleaved_to_planar_u16


class Runtime:
    def __init__(self) -> None:
        self.library = ct.CDLL("/usr/local/cuda/lib64/libcudart.so")
        self.library.cudaMalloc.argtypes = [ct.POINTER(ct.c_void_p), ct.c_size_t]
        self.library.cudaMalloc.restype = ct.c_int
        self.library.cudaFree.argtypes = [ct.c_void_p]
        self.library.cudaFree.restype = ct.c_int
        self.library.cudaMemcpy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
        self.library.cudaMemcpy.restype = ct.c_int
        self.library.cudaStreamCreateWithFlags.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_uint,
        ]
        self.library.cudaStreamCreateWithFlags.restype = ct.c_int
        self.library.cudaStreamSynchronize.argtypes = [ct.c_void_p]
        self.library.cudaStreamSynchronize.restype = ct.c_int
        self.library.cudaStreamDestroy.argtypes = [ct.c_void_p]
        self.library.cudaStreamDestroy.restype = ct.c_int
        self.library.cudaEventCreate.argtypes = [ct.POINTER(ct.c_void_p)]
        self.library.cudaEventCreate.restype = ct.c_int
        self.library.cudaEventRecord.argtypes = [ct.c_void_p, ct.c_void_p]
        self.library.cudaEventRecord.restype = ct.c_int
        self.library.cudaEventSynchronize.argtypes = [ct.c_void_p]
        self.library.cudaEventSynchronize.restype = ct.c_int
        self.library.cudaEventElapsedTime.argtypes = [
            ct.POINTER(ct.c_float),
            ct.c_void_p,
            ct.c_void_p,
        ]
        self.library.cudaEventElapsedTime.restype = ct.c_int
        self.library.cudaEventDestroy.argtypes = [ct.c_void_p]
        self.library.cudaEventDestroy.restype = ct.c_int
        self.stream = ct.c_void_p()
        self.check(self.library.cudaStreamCreateWithFlags(ct.byref(self.stream), 1))

    @staticmethod
    def check(status: int) -> None:
        if status != 0:
            raise RuntimeError(f"CUDA Runtime API status {status}")

    def synchronize(self) -> None:
        self.check(self.library.cudaStreamSynchronize(self.stream))

    def close(self) -> None:
        if self.stream:
            self.check(self.library.cudaStreamDestroy(self.stream))
            self.stream = ct.c_void_p()


class DeviceArray:
    def __init__(self, runtime: Runtime, host: np.ndarray) -> None:
        self.runtime = runtime
        self.host_shape = host.shape
        self.host_dtype = host.dtype
        self.pointer = ct.c_void_p()
        runtime.check(runtime.library.cudaMalloc(ct.byref(self.pointer), host.nbytes))
        runtime.check(
            runtime.library.cudaMemcpy(
                self.pointer,
                host.ctypes.data_as(ct.c_void_p),
                host.nbytes,
                1,
            )
        )
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": host.shape,
            "strides": None,
            "typestr": host.dtype.str,
            "data": (self.pointer.value, False),
            "stream": runtime.stream.value,
        }

    def copy_to_host(self) -> np.ndarray:
        result = np.empty(self.host_shape, dtype=self.host_dtype)
        self.runtime.check(
            self.runtime.library.cudaMemcpy(
                result.ctypes.data_as(ct.c_void_p),
                self.pointer,
                result.nbytes,
                2,
            )
        )
        return result

    def close(self) -> None:
        if self.pointer:
            self.runtime.check(self.runtime.library.cudaFree(self.pointer))
            self.pointer = ct.c_void_p()


def device_arrays(runtime: Runtime, *values: np.ndarray):
    return [DeviceArray(runtime, np.ascontiguousarray(value)) for value in values]


def test_layout(runtime: Runtime) -> None:
    source_host = np.arange(1, 19, dtype=np.uint16)
    destination_host = np.zeros_like(source_host)
    arrays = device_arrays(runtime, source_host, destination_host)
    source, destination = arrays
    tile.launch(
        runtime.stream.value,
        (1,),
        interleaved_to_planar_u16,
        (source, destination, 6, 3),
    )
    runtime.synchronize()
    expected = source_host.reshape(6, 3).T.reshape(-1)
    np.testing.assert_array_equal(destination.copy_to_host(), expected)
    for array in reversed(arrays):
        array.close()


def run_affine(
    runtime: Runtime,
    kernel,
    source_host: np.ndarray,
    destination_shape: tuple[int, int, int],
    transform: tuple[float, float, float, float, float, float],
    source_valid: np.ndarray,
    nodata: int,
    fill: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_height, source_width, bands = source_host.shape
    destination_height, destination_width, destination_bands = destination_shape
    assert bands == destination_bands
    destination_host = np.zeros(np.prod(destination_shape), dtype=np.uint16)
    source_bits = np.packbits(source_valid.reshape(-1), bitorder="little")
    destination_bits = np.zeros(
        (destination_width * destination_height + 7) // 8, dtype=np.uint8
    )
    status_host = np.full(destination_width * destination_height, 255, dtype=np.uint8)
    arrays = device_arrays(
        runtime,
        source_host.reshape(-1),
        destination_host,
        source_bits,
        destination_bits,
        status_host,
    )
    source, destination, source_validity, destination_validity, status = arrays
    grid = ((destination_width * destination_height + 255) // 256,)
    tile.launch(
        runtime.stream.value,
        grid,
        kernel,
        (
            source,
            destination,
            source_validity,
            destination_validity,
            status,
            source_width,
            source_height,
            destination_width,
            destination_height,
            bands,
            *transform,
            True,
            nodata,
            fill,
        ),
    )
    runtime.synchronize()
    pixels = destination.copy_to_host().reshape(destination_shape)
    valid = np.unpackbits(
        destination_validity.copy_to_host(),
        bitorder="little",
        count=destination_width * destination_height,
    ).reshape(destination_height, destination_width)
    statuses = status.copy_to_host().reshape(
        destination_height, destination_width
    )
    for array in reversed(arrays):
        array.close()
    return pixels, valid.astype(bool), statuses


def test_nearest(runtime: Runtime) -> None:
    source = np.arange(18, dtype=np.uint16).reshape(2, 3, 3) + 10
    source[1, 1, 1] = 99
    source_valid = np.ones((2, 3), dtype=bool)
    source_valid[0, 2] = False
    pixels, valid, status = run_affine(
        runtime,
        affine_nearest_u16,
        source,
        source.shape,
        (0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        source_valid,
        99,
        65535,
    )
    expected_valid = source_valid.copy()
    expected_valid[1, 1] = False
    expected = source.copy()
    expected[~expected_valid] = 65535
    np.testing.assert_array_equal(pixels, expected)
    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_array_equal(status, np.where(expected_valid, 0, 2))


def test_bilinear(runtime: Runtime) -> None:
    source = (np.arange(27, dtype=np.uint16).reshape(3, 3, 3) * 4) + 1
    pixels, valid, status = run_affine(
        runtime,
        affine_bilinear_u16,
        source,
        (2, 2, 3),
        (0.25, 1.0, 0.0, 0.25, 0.0, 1.0),
        np.ones((3, 3), dtype=bool),
        65535,
        0,
    )
    expected = np.empty((2, 2, 3), dtype=np.uint16)
    for row in range(2):
        for column in range(2):
            values = (
                source[row, column] * 0.75 * 0.75
                + source[row, column + 1] * 0.25 * 0.75
                + source[row + 1, column] * 0.75 * 0.25
                + source[row + 1, column + 1] * 0.25 * 0.25
            )
            expected[row, column] = np.rint(values).astype(np.uint16)
    np.testing.assert_array_equal(pixels, expected)
    np.testing.assert_array_equal(valid, True)
    np.testing.assert_array_equal(status, 0)


def benchmark_affine(runtime: Runtime, kernel, name: str, size: int, iterations: int) -> dict:
    bands = 3
    values = size * size * bands
    source_host = ((np.arange(values, dtype=np.uint64) * 17 + 23) % 65521).astype(
        np.uint16
    )
    destination_host = np.zeros(values, dtype=np.uint16)
    source_bits = np.full((size * size + 7) // 8, 0xFF, dtype=np.uint8)
    destination_bits = np.full_like(source_bits, 0xA5)
    status_host = np.full(size * size, 255, dtype=np.uint8)
    arrays = device_arrays(
        runtime,
        source_host,
        destination_host,
        source_bits,
        destination_bits,
        status_host,
    )
    source, destination, source_validity, destination_validity, status = arrays
    grid = ((size * size + 255) // 256,)
    arguments = (
        source,
        destination,
        source_validity,
        destination_validity,
        status,
        size,
        size,
        size,
        size,
        bands,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        False,
        65535,
        0,
    )
    for _ in range(3):
        tile.launch(runtime.stream.value, grid, kernel, arguments)
    runtime.synchronize()
    start = ct.c_void_p()
    stop = ct.c_void_p()
    runtime.check(runtime.library.cudaEventCreate(ct.byref(start)))
    runtime.check(runtime.library.cudaEventCreate(ct.byref(stop)))
    try:
        runtime.check(runtime.library.cudaEventRecord(start, runtime.stream))
        for _ in range(iterations):
            tile.launch(runtime.stream.value, grid, kernel, arguments)
        runtime.check(runtime.library.cudaEventRecord(stop, runtime.stream))
        runtime.check(runtime.library.cudaEventSynchronize(stop))
        elapsed = ct.c_float()
        runtime.check(
            runtime.library.cudaEventElapsedTime(ct.byref(elapsed), start, stop)
        )
    finally:
        runtime.check(runtime.library.cudaEventDestroy(stop))
        runtime.check(runtime.library.cudaEventDestroy(start))
    np.testing.assert_array_equal(destination.copy_to_host(), source_host)
    np.testing.assert_array_equal(status.copy_to_host(), 0)
    validity = np.unpackbits(
        destination_validity.copy_to_host(), bitorder="little", count=size * size
    )
    np.testing.assert_array_equal(validity, 1)
    for array in reversed(arrays):
        array.close()
    device_ms = elapsed.value / iterations
    return {
        "backend": "cutile",
        "width": size,
        "height": size,
        "bands": bands,
        "interpolation": name,
        "source_validity": True,
        "validity": True,
        "iterations": iterations,
        "device_ms": device_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-size", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=20)
    arguments = parser.parse_args()
    runtime = Runtime()
    try:
        test_layout(runtime)
        test_nearest(runtime)
        test_bilinear(runtime)
        if arguments.benchmark_size:
            if arguments.benchmark_size <= 0 or arguments.iterations <= 0:
                parser.error("benchmark size and iterations must be positive")
            print(
                json.dumps(
                    benchmark_affine(
                        runtime,
                        affine_nearest_u16,
                        "nearest",
                        arguments.benchmark_size,
                        arguments.iterations,
                    ),
                    sort_keys=True,
                )
            )
            print(
                json.dumps(
                    benchmark_affine(
                        runtime,
                        affine_bilinear_u16,
                        "bilinear",
                        arguments.benchmark_size,
                        arguments.iterations,
                    ),
                    sort_keys=True,
                )
            )
    finally:
        runtime.close()
    print("cuTile layout and affine nearest/bilinear runtime checks passed")


if __name__ == "__main__":
    main()

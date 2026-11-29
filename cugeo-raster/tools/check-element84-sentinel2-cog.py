#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in exact native I/O check for the pinned Element 84 Sentinel-2 B02 COG."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import os
import pathlib
import tempfile

import numpy as np

import cugeo.raster


MANIFEST = pathlib.Path(__file__).resolve().parents[1] / "benchmarks/data/geotiff-corpus.json"
WINDOWS = ((1024, 2048, 31, 37), (1025, 2051, 31, 37), (10900, 10910, 80, 70))
DEVICE_WINDOWS = {
    "full": (0, 0, 10980, 10980),
    "odd_roi": (1025, 2051, 31, 37),
    "tile_crossing_roi": (1000, 1000, 100, 60),
    "edge_roi": (10900, 10910, 80, 70),
}
SENTINEL = 0xA5


class _Cuda:
    def __init__(self):
        self.runtime = ct.CDLL(os.environ.get("CUGEO_RASTER_CUDART", "libcudart.so"))
        for name, argtypes in {
            "cudaSetDevice": [ct.c_int],
            "cudaStreamCreateWithFlags": [ct.POINTER(ct.c_void_p), ct.c_uint],
            "cudaStreamDestroy": [ct.c_void_p],
            "cudaMalloc": [ct.POINTER(ct.c_void_p), ct.c_size_t],
            "cudaMemset": [ct.c_void_p, ct.c_int, ct.c_size_t],
            "cudaMemcpy": [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int],
            "cudaFree": [ct.c_void_p],
            "cudaDeviceSynchronize": [],
        }.items():
            getattr(self.runtime, name).argtypes = argtypes
            getattr(self.runtime, name).restype = ct.c_int
        self.check(self.runtime.cudaSetDevice(0), "cudaSetDevice")
        stream = ct.c_void_p()
        self.check(self.runtime.cudaStreamCreateWithFlags(ct.byref(stream), 1), "cudaStreamCreate")
        self.stream = stream.value

    @staticmethod
    def check(status, operation):
        if status != 0:
            raise RuntimeError(f"{operation} failed with CUDA status {status}")

    def output(self, width, height, pitch):
        pointer = ct.c_void_p()
        self.check(self.runtime.cudaMalloc(ct.byref(pointer), pitch * height), "cudaMalloc")
        self.check(self.runtime.cudaMemset(pointer, SENTINEL, pitch * height), "cudaMemset")
        self.check(self.runtime.cudaDeviceSynchronize(), "cudaDeviceSynchronize")
        return type("DeviceOutput", (), {"pointer": pointer.value, "__cuda_array_interface__": {
            "version": 3, "shape": (height, width), "typestr": "<u2",
            "data": (pointer.value, False), "strides": (pitch, 2), "stream": self.stream,
        }})()

    def copy(self, output, width, height, pitch):
        storage = (ct.c_ubyte * (pitch * height))()
        self.check(self.runtime.cudaMemcpy(storage, ct.c_void_p(output.pointer), pitch * height, 2), "cudaMemcpy")
        raw = bytes(storage)
        padding_intact = all(
            raw[row * pitch + width * 2 : (row + 1) * pitch] == bytes([SENTINEL]) * (pitch - width * 2)
            for row in range(height)
        )
        values = np.ndarray((height, width), dtype="<u2", buffer=raw, strides=(pitch, 2)).copy()
        self.check(self.runtime.cudaFree(ct.c_void_p(output.pointer)), "cudaFree")
        return values, padding_intact


def loaded_library(name: str) -> dict[str, str] | None:
    for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1]
        if f"/{name}" in path and pathlib.Path(path).is_file():
            return {"path": path, "sha256": digest(pathlib.Path(path))}
    return None


def device_checks(path: pathlib.Path, oracle) -> dict:
    cuda = _Cuda()
    results = []
    rejection = None
    with cugeo.raster.open(path) as source:
        for label, (x, y, width, height) in DEVICE_WINDOWS.items():
            expected = oracle.GetRasterBand(1).ReadAsArray(x, y, width, height)
            for pitch in (width * 2, width * 2 + 34):
                output = cuda.output(width, height, pitch)
                try:
                    _, receipt = source.read(
                        indexes=1, window=cugeo.raster.windows.Window(x, y, width, height),
                        out=output, stream=cuda.stream, return_receipt=True,
                    )
                except cugeo.raster.UnsupportedError as error:
                    cuda.copy(output, width, height, pitch)
                    rejection = str(error)
                    break
                actual, padding_intact = cuda.copy(output, width, height, pitch)
                if not np.array_equal(actual, expected) or not padding_intact or receipt.fallback:
                    raise AssertionError(f"direct nvTIFF differs from GDAL at {label} pitch {pitch}")
                results.append({"window": label, "region": [x, y, width, height],
                                "pitch_bytes": pitch, "exact_pixels": int(actual.size),
                                "padding_intact": padding_intact, "route": receipt.route,
                                "codec": receipt.codec, "fallback": receipt.fallback})
            if rejection is not None:
                break
    cuda.check(cuda.runtime.cudaStreamDestroy(ct.c_void_p(cuda.stream)), "cudaStreamDestroy")
    return {
        "status": "rejected" if rejection else "exact",
        "rejection": rejection,
        "reads": results,
        "loaded": {name: loaded_library(name) for name in ("libnvtiff.so.0", "libnvcomp.so.6", "libcugeo_raster.so")},
    }


def digest(path: pathlib.Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=pathlib.Path, help="pinned B02.tif from Element 84")
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument(
        "--device", action="store_true",
        help="also read through direct nvTIFF into caller-owned CUDA memory",
    )
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    files = manifest.get("files")
    if manifest.get("format") != "cugeo-geotiff-corpus" or not isinstance(files, list):
        parser.error("invalid GeoTIFF corpus manifest")
    entries = [item for item in files if isinstance(item, dict) and item.get("filename") == "B02.tif"]
    if len(entries) != 1:
        parser.error("manifest must contain exactly one B02.tif entry")
    entry = entries[0]
    size, sha256 = entry.get("bytes"), entry.get("sha256")
    if (not isinstance(size, int) or isinstance(size, bool) or size <= 0
            or not isinstance(sha256, str) or len(sha256) != 64
            or any(char not in "0123456789abcdef" for char in sha256)):
        parser.error("invalid B02 size or SHA-256 in manifest")
    if not args.file.is_file() or args.file.stat().st_size != size or digest(args.file) != sha256:
        parser.error("the file does not match the pinned B02 size and SHA-256")
    try:
        from osgeo import gdal
    except ImportError:
        parser.error("this external oracle check requires development-only GDAL Python bindings")
    gdal.UseExceptions()
    oracle = gdal.Open(str(args.file))
    if oracle is None:
        raise RuntimeError("GDAL could not open the pinned COG")
    checks = []
    with cugeo.raster.open(args.file) as source:
        info = source.metadata.images[0]
        band = info.band_info[0]
        if (info.width, info.height, info.bands, info.dtype.value,
            info.compression, info.predictor, info.tiled,
            info.block_width, info.block_height, source.crs.to_epsg(),
            source.metadata.georeference.pixel_interpretation, source.nodata) != (
            10980, 10980, 1, "uint16", "deflate", 2, True,
            1024, 1024, 32752, "area", 0.0,
        ):
            raise AssertionError("native TIFF parser profile differs from the pinned B02")
        if (band.scale, band.offset) != (0.0001, -0.1):
            raise AssertionError("native TIFF scale or offset differs from the pinned B02")
        for x, y, width, height in WINDOWS:
            actual, receipt = source.read(
                indexes=1, window=cugeo.raster.windows.Window(x, y, width, height),
                return_receipt=True,
            )
            expected = oracle.GetRasterBand(1).ReadAsArray(x, y, width, height)
            if not np.array_equal(actual, expected) or receipt.fallback:
                raise AssertionError(f"native read differs from GDAL at {(x, y, width, height)}")
            checks.append({"window": [x, y, width, height],
                           "exact_pixels": int(actual.size), "route": receipt.route,
                           "codec": receipt.codec, "fallback": receipt.fallback})
        x, y = WINDOWS[0][:2]
        pixel = source.read(indexes=1, window=cugeo.raster.windows.Window(x, y, 1, 1))
        transform = source.transform
        crop_transform = cugeo.raster.Affine(
            transform.a, transform.b,
            transform.c + x * transform.a + y * transform.b,
            transform.d, transform.e,
            transform.f + x * transform.d + y * transform.e,
        )
        profile = cugeo.raster.RasterWriteProfile(
            driver="GTiff", width=1, height=1, count=1, dtype="uint16",
            transform=crop_transform, crs=source.crs,
            pixel_interpretation="area", nodata=source.nodata,
            colorinterp=("gray",), scales=(band.scale,), offsets=(band.offset,),
            compression="deflate", rows_per_strip=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = pathlib.Path(directory) / "sample.tif"
            with cugeo.raster.open(output, "w", profile=profile) as writer:
                writer.write(pixel, indexes=1)
            writer_receipt = writer.receipt
            independent = gdal.Open(str(output))
            written = independent.GetRasterBand(1)
            actual_pixel = written.ReadAsArray(0, 0, 1, 1)
            if not np.array_equal(actual_pixel, pixel):
                raise AssertionError("written pixel differs from the native read")
            if independent.GetSpatialRef().GetAuthorityCode(None) != "32752":
                raise AssertionError("written CRS differs from the provider COG")
            if any(abs(left - right) > 1e-8 for left, right in zip(
                independent.GetGeoTransform(), crop_transform.to_gdal())):
                raise AssertionError("written transform differs from the source window")
            if (written.GetNoDataValue(), written.GetScale(), written.GetOffset()) != (
                0.0, 0.0001, -0.1):
                raise AssertionError("written nodata, scale or offset differs")
    result = {
        "source_sha256": sha256,
        "provider_profile": "Element 84 Sentinel-2 L2A B02 tiled UInt16 C1 Deflate predictor 2",
        "windows": checks,
        "writer": {"pixel": int(pixel[0, 0]), "compression": writer_receipt.compression,
                   "reopened_by_gdal": True},
    }
    if args.device:
        result["direct_nvtiff"] = device_checks(args.file, oracle)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

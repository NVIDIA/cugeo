#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Emit Rasterio 1.4.4 ordinary fills over independent GDAL JP2 samples."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.windows import Window


def source_samples(corpus, fact, discard):
    resolved = fact if not discard else next(row for row in fact["resolutions"]
        if row["discard_levels"] == discard)
    record = resolved["pixels"]
    raw = (corpus / record["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise RuntimeError("independent resolved source pixels hash mismatch")
    bands, height, width = resolved["shape"]
    source = np.frombuffer(raw, dtype=fact["dtype"])
    return (source.reshape(bands, height, width) if discard else
            source.reshape(height, width, bands).transpose(2, 0, 1))


def partition_rows(corpus, facts, names=("allvalid_tiled", "native_nodata_tiled", "native_nodata_u16")):
    rows = []
    for name in names:
        fact = facts[name]
        for grid, (discard, resized) in enumerate(((0, False), (1, False), (0, True))):
            source = source_samples(corpus, fact, discard)
            bands, height, width = source.shape
            with MemoryFile() as file:
                with file.open(driver="GTiff", width=width, height=height, count=bands,
                               dtype=fact["dtype"], nodata=fact["nodata"][0]) as writer:
                    writer.write(source)
                    writer.colorinterp = tuple(rasterio.enums.ColorInterp[name] for name in fact["colorinterp"])
                with file.open() as reader:
                    observed_flags = [sum(int(flag) for flag in flags) for flags in reader.mask_flag_enums]
                    if observed_flags != fact["flags"]:
                        raise RuntimeError("ordinary-fill reference changed independent source mask flags")
                    for position, indexes in enumerate((1, [1], [bands, 1, bands], None)):
                        fill = None if (position + grid) % 2 else 7
                        boundless = bool(((position + grid) // 2) % 2)
                        shape = (37, 49) if resized else (height, width)
                        count = bands if indexes is None else 1 if isinstance(indexes, int) else len(indexes)
                        out_shape = shape if isinstance(indexes, int) else (count, *shape)
                        kwargs = {} if fill is None else {"fill_value": fill}
                        pixels = reader.read(indexes, out_shape=out_shape, boundless=boundless,
                                             masked=False, **kwargs)
                        rows.append({"source": name, "indexes": indexes, "discard_levels": discard,
                            "resized": resized, "boundless": boundless, "fill": fill,
                            "shape": pixels.shape, "dtype": pixels.dtype.str,
                            "pixels": base64.b64encode(pixels.tobytes()).decode("ascii")})
    return rows


def partition_window_rows(corpus, facts):
    rows = []
    for name in ("allvalid_tiled", "native_nodata_tiled", "native_nodata_u16",
                 "allvalid_u16", "raw_u8_c4", "safe_absent_tiled",
                 "safe_zero_tiled", "safe_finite_tiled"):
        fact = facts[name]
        bands, height, width = fact["shape"]
        frames = (
            ("crop", [3, 5, 32, 16], False, (16, 32), 0),
            ("global-seam", [0, 0, 32, 16], False, (16, 31), 0),
            ("fractional", [.25, 1.25, 31.5, 15.5], False, (7, 11), 0),
            ("clipped", [-2, -2, 34, 18], False, (16, 32), 0),
            ("boundless", [-4, -4, 40, 24], True, (24, 40), 0),
            ("outside", [width + 2, height + 1, 32, 16], True, (16, 32), 0),
            ("mixed", [-32, -16, 64, 32], True, (16, 32), 0),
            ("reduced-resized", [2, 2, 64, 32], False, (7, 31), 1),
        )
        for number, (frame, window, boundless, shape, discard) in enumerate(frames):
            source = source_samples(corpus, fact, discard)
            indexes = (1, [1], [bands, 1, bands], None)[number % 4]
            count = bands if indexes is None else 1 if isinstance(indexes, int) else len(indexes)
            out_shape = shape if isinstance(indexes, int) else (count, *shape)
            fill = (None, 7, int(np.iinfo(source.dtype).max))[number % 3]
            with MemoryFile() as file:
                with file.open(driver="GTiff", width=source.shape[2], height=source.shape[1],
                        count=bands, dtype=fact["dtype"], nodata=fact["nodata"][0]) as writer:
                    writer.write(source)
                    writer.colorinterp = tuple(rasterio.enums.ColorInterp[value] for value in fact["colorinterp"])
                with file.open() as reader:
                    flags = [sum(int(flag) for flag in values) for values in reader.mask_flag_enums]
                    if flags != fact["flags"]:
                        raise RuntimeError("ordinary window reference changed source mask flags")
                    scaled_window = Window(*(value / (1 << discard) for value in window))
                    pixels = reader.read(indexes, window=scaled_window, boundless=boundless,
                        out_shape=out_shape, masked=False,
                        **({} if fill is None else {"fill_value": fill}))
            rows.append(dict(source=name, frame=frame, window=window, boundless=boundless,
                discard_levels=discard, indexes=indexes, fill=fill, shape=pixels.shape,
                dtype=pixels.dtype.str, partitions=2 if name == "raw_u8_c4" else 4,
                pixels=base64.b64encode(pixels.tobytes()).decode("ascii")))
    return rows


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--partitioned", action="store_true")
    modes.add_argument("--partition-families", action="store_true")
    modes.add_argument("--partition-windows", action="store_true")
    args = parser.parse_args()
    if (rasterio.__version__, rasterio.__gdal_version__) != ("1.4.4", "3.8.4"):
        raise RuntimeError("fill reference requires Rasterio 1.4.4/GDAL 3.8.4")
    corpus = Path(__file__).resolve().parents[1] / "tests/data/jpeg2000_masks"
    facts = json.loads((corpus / "oracles.json").read_text())
    if args.partition_windows:
        print(json.dumps({"rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
                          "cases": partition_window_rows(corpus, facts)}))
        return
    if args.partition_families:
        cases = partition_rows(corpus, facts, ("allvalid_u16", "raw_u8_c4",
            "safe_absent_tiled", "safe_zero_tiled", "safe_finite_tiled"))
        for row in cases:
            row["partitions"] = 2 if row["source"] == "raw_u8_c4" else 4
        print(json.dumps({"rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__, "cases": cases}))
        return
    if args.partitioned:
        print(json.dumps({"rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
                          "cases": partition_rows(corpus, facts)}))
        return
    rows = []
    for name in ("allvalid_u8", "native_nodata", "native_nodata_u16", "gml_nil",
                 "safe_absent", "safe_zero", "safe_finite"):
        fact = facts[name]
        bands, height, width = fact["shape"]
        record = fact["pixels"]
        raw = (corpus / record["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise RuntimeError("independent source pixels hash mismatch")
        source = np.frombuffer(raw, dtype=fact["dtype"]).reshape(height, width, bands).transpose(2, 0, 1)
        with MemoryFile() as file:
            with file.open(driver="GTiff", width=width, height=height, count=bands,
                           dtype=fact["dtype"], nodata=fact["nodata"][0]) as writer:
                writer.write(source)
            with file.open() as reader:
                fills = (None, 7, int(np.iinfo(source.dtype).max)) if source.dtype.itemsize > 1 else (None, 7)
                requests = [(indexes, None, boundless, fill)
                            for indexes in (1, [1], [bands, 1, bands], None)
                            for boundless in (False, True) for fill in fills]
                requests += [(None, [-1, -1, 6, 3], True, 7)]
                if fact.get("mask_refusal"):
                    requests = requests[-1:]
                for indexes, window, boundless, fill in requests:
                    kwargs = {} if fill is None else {"fill_value": fill}
                    pixels = reader.read(indexes, window=None if window is None else Window(*window),
                                         boundless=boundless, masked=False, **kwargs)
                    rows.append({"source": name, "indexes": indexes, "window": window,
                                 "boundless": boundless, "fill": fill, "shape": pixels.shape,
                                 "mask_refusal": fact.get("mask_refusal", False),
                                 "dtype": pixels.dtype.str,
                                 "pixels": base64.b64encode(pixels.tobytes()).decode("ascii")})
    print(json.dumps({"rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__, "cases": rows}))


if __name__ == "__main__":
    main()

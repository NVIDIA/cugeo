#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Rasterio 1.4.4/GDAL 3.8.4 warnings and complete supplied-source arrays."""

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import rasterio


def capture(directory):
    if (rasterio.__version__, rasterio.__gdal_version__) != ("1.4.4", "3.8.4"):
        raise RuntimeError("source-built Rasterio 1.4.4 linked to GDAL 3.8.4 is required")
    observations = []
    canaries = []
    empty_observations = []
    for path in sorted(Path(directory).glob("*.tif")):
        with rasterio.open(path) as dataset:
            selections = (None, 1, [1], [1, 1], [3, 1], [4]) if dataset.count == 4 else (None,)
            for indexes in selections:
                for repeat in range(2):
                    with warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always")
                        value = dataset.read_masks(indexes)
                    observations.append(dict(source=path.name, method="read_masks", indexes=indexes,
                        repeat=repeat, shape=value.shape, dtype=value.dtype.str, bytes=value.tobytes().hex(),
                        categories=[w.category.__name__ for w in seen]))
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                value = dataset.dataset_mask()
            observations.append(dict(source=path.name, method="dataset_mask", shape=value.shape,
                dtype=value.dtype.str, bytes=value.tobytes().hex(), categories=[w.category.__name__ for w in seen]))
            for method in ("read_masks", "dataset_mask"):
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    value = getattr(dataset, method)(*([1] if method == "read_masks" else []),
                        window=rasterio.windows.Window(0, 0, 0, 0))
                empty_observations.append(dict(source=path.name, method=method, shape=value.shape,
                    dtype=value.dtype.str, bytes=value.tobytes().hex(), categories=[w.category.__name__ for w in seen]))
            filters = {}
            for action in ("always", "default", "once", "ignore", "error"):
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter(action)
                    try:
                        dataset.read_masks(1)
                    except rasterio.errors.NodataShadowWarning:
                        filters[action] = "NodataShadowWarning"
                    else:
                        filters[action] = len(seen)
            observations.append(dict(source=path.name, filters=filters,
                flags=[[int(f) for f in flags] for flags in dataset.mask_flag_enums],
                pixels=dataset.read().tobytes().hex(), shape=dataset.read().shape,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                sidecars={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(str(path) + ".msk"), Path(str(path) + ".aux.xml")) if p.is_file()}))
            if filters["error"] == "NodataShadowWarning":
                for indexes in (1, [1], [1, 1], "dataset"):
                    shape = (dataset.height, dataset.width) if indexes in (1, "dataset") else (len(indexes), dataset.height, dataset.width)
                    output = np.full(shape, 79, "uint8")
                    before = dict(shape=output.shape, strides=output.strides,
                                  dtype=output.dtype.str, pointer=output.ctypes.data,
                                  bytes=output.tobytes().hex())
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", rasterio.errors.NodataShadowWarning)
                        try:
                            if indexes == "dataset":
                                dataset.dataset_mask(out=output)
                            else:
                                dataset.read_masks(indexes, out=output)
                        except rasterio.errors.NodataShadowWarning:
                            pass
                        else:
                            raise AssertionError("reference failed to promote the warning")
                    after = dict(shape=output.shape, strides=output.strides,
                                 dtype=output.dtype.str, pointer=output.ctypes.data,
                                 bytes=output.tobytes().hex())
                    if any(before[key] != after[key] for key in ("bytes", "dtype", "pointer")):
                        raise AssertionError("reference changed sample storage")
                    canaries.append(dict(source=path.name, indexes=indexes, before=before, after=after))
    if not observations:
        raise RuntimeError("no independent source fixtures")
    return dict(rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__,
                numpy=np.__version__, observations=observations, canaries=canaries,
                empty_observations=empty_observations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(capture(args.directory), indent=2) + "\n")

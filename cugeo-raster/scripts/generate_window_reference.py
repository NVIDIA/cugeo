# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check the admitted Window matrix with Rasterio 1.4.4/GDAL 3.8.4.

Run through the raster uv project with an isolated source-built reference.
The reference is imported only by generation, never by cuGeo or matrix readers.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "tests/data/windows/reference.json"
MANIFEST = PATH.with_name("manifest.json")
REFERENCE = {"rasterio": "1.4.4", "gdal": "3.8.4", "affine": "3.0.1"}


def provenance(reference_bytes):
    return {
        "schema": "cugeo.raster.window-reference/v1",
        "reference": REFERENCE,
        "generator": {
            "path": "scripts/generate_window_reference.py",
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "files": {"reference.json": {"sha256": hashlib.sha256(reference_bytes).hexdigest()}},
    }


def verify_provenance(path=PATH, manifest=MANIFEST):
    if json.loads(manifest.read_text()) != provenance(path.read_bytes()):
        raise ValueError("Window reference provenance is missing, stale or has an invalid hash")


def cases():
    result = []
    for value in ("nan", "inf", "-inf"):
        result.append(dict(operation="constructor", fields=[value, 0, 1, 1]))
    for fields in ([0, 0, 1, 1], [-2, -1, 4, 3], [.75, .25, 2.5, 2.5],
                   [.899, .9, .499, .5], [1.899, -1.1, 3.5, 0],
                   [9, 7, 0, 0], [7, 6, 8, 5], [12, 11, 3, 2], [0, 0, -1, 2]):
        result.append(dict(operation="constructor", fields=fields))
        if fields[2] >= 0:
            for method in ("flatten", "todict", "toranges", "toslices", "round_offsets", "round_lengths", "crop"):
                result.append(dict(operation=method, fields=fields))
    for rows, cols in (([None, None], [None, None]), ([-3, None], [-4, -1]),
                       ([4, 1], [1, 5]), ([.5, 2.5], [.25, 3.75]),
                       ([-20, -10], [-15, -9]), ([0, 2], [0, 3, 4])):
        for size in (False, True):
            for boundless in (False, True):
                for slices in (False, True):
                    result.append(dict(operation="from_slices", rows=rows, cols=cols,
                                       size=size, boundless=boundless, slices=slices))
    for operation in ("transform", "bounds"):
        for fields in ([1, 2, 3, 4], [-.5, .25, 2.5, 0], [0, 0, 0, 0]):
            result.append(dict(operation=operation, fields=fields))
        for rows, cols in (([1, None], [2, 5]), ([-1, 2], [0, 2]),
                           ([None, None], [-3, None])):
            for slices in (False, True):
                for dimensions in ((False, True) if operation == "bounds" else (False,)):
                    result.append(dict(operation=operation, rows=rows, cols=cols,
                                       slices=slices, dimensions=dimensions))
    return result


def evaluate(case, windows):
    operation = case["operation"]
    if operation == "from_slices":
        rows, cols = case["rows"], case["cols"]
        if case["slices"]:
            if len(rows) == 2:
                rows = slice(*rows, 7)
            if len(cols) == 2:
                cols = slice(*cols, -2)
        options = dict(height=8, width=10) if case["size"] else {}
        value = windows.Window.from_slices(rows, cols, boundless=case["boundless"], **options)
    else:
        if "fields" in case:
            value = windows.Window(*(float(item) if isinstance(item, str) else item
                                     for item in case["fields"]))
        else:
            value = tuple(slice(*case[name]) if case["slices"] else case[name]
                          for name in ("rows", "cols"))
        if operation in ("transform", "bounds"):
            from affine import Affine
            options = dict(height=8, width=10) if case.get("dimensions") else {}
            value = getattr(windows, operation)(value, Affine(2, 1, 10, -1, -3, 20), **options)
            if operation == "transform":
                value = list(value)
        elif operation != "constructor":
            value = getattr(value, operation)(8, 10) if operation == "crop" else getattr(value, operation)()
    if hasattr(value, "flatten"):
        value = value.flatten()
    return encode(value)


def encode(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, slice):
        return dict(start=value.start, stop=value.stop, step=value.step)
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    return value


def generate():
    import rasterio
    import affine
    from rasterio import windows
    if dict(rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__, affine=affine.__version__) != REFERENCE:
        raise RuntimeError("reference requires Rasterio 1.4.4 linked to GDAL 3.8.4 and affine 3.0.1")
    records = []
    for case in cases():
        try:
            expected = dict(value=evaluate(case, windows))
        except (ValueError, TypeError, rasterio.errors.WindowError) as error:
            expected = dict(error=type(error).__name__)
        records.append(dict(input=case, expected=expected))
    if not records:
        raise RuntimeError("empty reference matrix")
    return dict(rasterio="1.4.4", gdal="3.8.4", cases=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = generate()
    rendered = (json.dumps(generated, indent=2) + "\n").encode()
    if args.check:
        verify_provenance(PATH, MANIFEST)
        if PATH.read_bytes() != rendered:
            raise SystemExit("Window reference is incomplete or differs from the pinned engine")
    else:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_bytes(rendered)
        MANIFEST.write_text(json.dumps(provenance(rendered), indent=2) + "\n")
    print(f"Window reference: {len(generated['cases'])} cases")


if __name__ == "__main__":
    main()

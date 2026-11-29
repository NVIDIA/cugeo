# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check merge-tier coordinate observations with Rasterio 1.4.4.

Run through the raster uv project with --reference-python selecting the
isolated reference. Linked GDAL is recorded separately from native fixtures.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import warnings

PATH = Path(__file__).resolve().parents[1] / "tests/data/dataset_coordinates/reference.json"


def cases():
    transforms = [[2, 1, 10, -1, 3, 20], [-2, .5, 8, .25, 4, -10],
                  [0, -2, 7, 4, 0, 9], [1, 0, 0, 0, 1, 0]]
    xy = []
    for transform in transforms:
        for offset in ("center", "ul", "ur", "ll", "lr"):
            for row, col in ((2.25, -3.5), ([0, -2.25, 20], 3),
                             ([-1], [2, 5.5]), ([3, 0], [-2, 4]),
                             ([], []), ([], 2), ([2], [])):
                xy.append({"transform": transform, "row": row, "col": col, "offset": offset})
    index = []
    for transform in transforms:
        for x, y in ((10, 20), (-9.125, 3.5), (1000, -200)):
            for op in (None, "floor", "ceil", "round"):
                index.append({"transform": transform, "x": x, "y": y, "op": op})
    for transform in ([1, 0, 0, 0, 1, 0], [-2, 0, 0, 0, 4, 0]):
        for boundary in (-3., -1., 0., 1., 4.):
            for value in (math.nextafter(boundary, -math.inf), boundary,
                          math.nextafter(boundary, math.inf)):
                for x, y in ((value * transform[0], 2.), (2., value * transform[4])):
                    index.append({"transform": transform, "x": x, "y": y, "op": None})
    return {"xy": xy, "index": index}


def generate():
    import numpy as np
    import rasterio
    from rasterio.io import MemoryFile
    from affine import Affine

    if rasterio.__version__ != "1.4.4":
        raise RuntimeError(f"requires Rasterio 1.4.4, found {rasterio.__version__}")
    matrix = cases()
    observed = {"xy": [], "index": []}
    for kind, inputs in matrix.items():
        for case in inputs:
            with warnings.catch_warnings(), MemoryFile() as memory:
                warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
                with memory.open(driver="GTiff", width=8, height=6, count=1,
                                 dtype="uint8", transform=Affine(*case["transform"])) as dataset:
                    if kind == "xy":
                        output = dataset.xy(case["row"], case["col"], offset=case["offset"])
                        observed[kind].append([np.asarray(v).tolist() for v in output])
                    else:
                        op = {None: None, "floor": math.floor, "ceil": math.ceil, "round": round}[case["op"]]
                        observed[kind].append(list(dataset.index(case["x"], case["y"], op=op)))
    return {"reference": {"rasterio": rasterio.__version__, "linked_gdal": rasterio.__gdal_version__},
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "inputs": matrix, "outputs": observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--observe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.observe:
        print(json.dumps(generate(), allow_nan=False))
        return
    if args.reference_python is None:
        parser.error("--reference-python is required")
    output = subprocess.check_output([str(args.reference_python), str(Path(__file__).resolve()), "--observe"], text=True)
    value = json.loads(output)
    if not all(value["inputs"].values()) or any(len(value["inputs"][key]) != len(value["outputs"][key]) for key in value["inputs"]):
        raise RuntimeError("empty or incomplete coordinate observations")
    rendered = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if args.check:
        if PATH.read_text() != rendered:
            raise RuntimeError("coordinate reference differs; regenerate with pinned reference")
    else:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_text(rendered)
    print(f"coordinate reference: {sum(map(len, value['inputs'].values()))} cases; {value['reference']}")


if __name__ == "__main__":
    main()

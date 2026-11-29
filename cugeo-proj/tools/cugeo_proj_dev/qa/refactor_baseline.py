#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture the local comparison snapshot for architecture remediation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import platform
import struct
import subprocess
import sys
from typing import Any


from ..paths import ROOT
DEFAULT_OUTPUT = ROOT / ".baselines" / "architecture-remediation-m0.json"


def _command(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        args,
        cwd=ROOT,
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def _float_record(value: float) -> dict[str, Any]:
    bits = struct.unpack(">Q", struct.pack(">d", float(value)))[0]
    exponent = (bits >> 52) & 0x7FF
    fraction = bits & ((1 << 52) - 1)
    return {
        "bits_hex": f"{bits:016x}",
        "is_finite": math.isfinite(value),
        "is_nan": math.isnan(value),
        "is_quiet_nan": exponent == 0x7FF
        and fraction != 0
        and bool(fraction & (1 << 51)),
    }


def _coordinate_record(
    name: str,
    inputs: list[list[float]],
    outputs: tuple[Any, ...],
    input_validity: list[bool],
) -> dict[str, Any]:
    coordinates = outputs[:-1]
    statuses = [int(value) for value in outputs[-1].tolist()]
    record = {
        "name": name,
        "inputs": [
            [_float_record(float(value)) for value in ordinate] for ordinate in inputs
        ],
        "input_validity": input_validity,
        "outputs": [
            [_float_record(float(value)) for value in ordinate]
            for ordinate in coordinates
        ],
        "statuses": statuses,
        "output_validity": [status == 0 for status in statuses],
    }
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    record["sha256"] = hashlib.sha256(encoded).hexdigest()
    return record


def _exported_symbols(library: pathlib.Path) -> list[str]:
    output = _command("nm", "-D", "--defined-only", str(library))
    symbols = []
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[-1].startswith("cugeo_proj_"):
            symbols.append(fields[-1])
    return sorted(set(symbols))


def _prepared_explains(transformers: dict[str, Any]) -> dict[str, Any]:
    try:
        import cupy as cp

        cp.cuda.runtime.getDeviceCount()
    except Exception as exc:  # CUDA is an optional local lane.
        return {"status": "UNTESTED", "reason": f"CUDA unavailable: {exc}"}

    records: dict[str, Any] = {}
    for name, transformer in transformers.items():
        try:
            if hasattr(transformer, "prepared_explain"):
                records[name] = transformer.prepared_explain()
        except Exception as exc:  # Preserve per-artifact availability.
            records[name] = {"status": "UNTESTED", "reason": str(exc)}
    return {"status": "CAPTURED", "records": records}


def _load_source_package():
    package_root = ROOT / "cugeo" / "proj"
    spec = importlib.util.spec_from_file_location(
        "cugeo.proj",
        package_root / "__init__.py",
        submodule_search_locations=[str(package_root)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the source-tree cugeo.proj package")
    module = importlib.util.module_from_spec(spec)
    sys.modules["cugeo.proj"] = module
    spec.loader.exec_module(module)
    return module


def capture(library: pathlib.Path, checkpoint: str) -> dict[str, Any]:
    os.environ["CUGEO_PROJ_LIBRARY"] = str(library)

    import numpy as np

    cugeo_proj = _load_source_package()

    projection = cugeo_proj.Transformer.from_crs(4326, 32631)
    composed = cugeo_proj.Transformer.from_crs(32631, 3857)
    helmert = cugeo_proj.HelmertTransformer.from_crs(4614, 4979)
    geocentric = cugeo_proj.GeocentricTransformer.from_crs(4979, 4978)
    frame = cugeo_proj.FrameTransformer.from_crs(2932, 32639)

    projection_inputs = [[3.0, float("nan"), 4.0], [0.0, 0.0, 1.0]]
    projection_validity = [True, True, False]
    projection_outputs = projection.transform(
        *(np.asarray(values, dtype=np.float64) for values in projection_inputs),
        validity=projection_validity,
        return_status=True,
    )

    composed_inputs = [[500000.0, float("inf"), 400000.0], [0.0, 0.0, 1.0e6]]
    composed_validity = [True, True, False]
    composed_outputs = composed.transform(
        *(np.asarray(values, dtype=np.float64) for values in composed_inputs),
        validity=composed_validity,
        return_status=True,
    )

    geocentric_inputs = [
        [3.0, float("nan"), 4.0],
        [0.0, 0.0, 91.0],
        [0.0, 0.0, 10.0],
    ]
    geocentric_validity = [True, True, False]
    geocentric_outputs = geocentric.transform(
        *(np.asarray(values, dtype=np.float64) for values in geocentric_inputs),
        validity=geocentric_validity,
        return_status=True,
    )

    transformers = {
        "projection": projection,
        "composed": composed,
        "helmert": helmert,
        "geocentric": geocentric,
        "frame": frame,
    }
    head = _command("git", "rev-parse", "HEAD")
    status = _command("git", "status", "--short", check=False).splitlines()
    return {
        "schema": "cugeo.proj.architecture-remediation-baseline.v1",
        "checkpoint": {
            "name": checkpoint,
            "commit": head,
            "working_tree_changes": status,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "rustc": _command("rustc", "--version"),
            "cargo": _command("cargo", "--version"),
            "library": str(library.resolve()),
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        },
        "public_python": {
            "version": cugeo_proj.__version__,
            "exports": sorted(cugeo_proj.__all__),
        },
        "exported_c_symbols": _exported_symbols(library),
        "capabilities": cugeo_proj.capabilities(),
        "plan_explains": {
            name: transformer.explain() for name, transformer in transformers.items()
        },
        "prepared_explains": _prepared_explains(transformers),
        "host_fingerprints": [
            _coordinate_record(
                "projection-epsg-4326-to-32631",
                projection_inputs,
                projection_outputs,
                projection_validity,
            ),
            _coordinate_record(
                "composed-epsg-32631-to-3857",
                composed_inputs,
                composed_outputs,
                composed_validity,
            ),
            _coordinate_record(
                "geocentric-epsg-4979-to-4978",
                geocentric_inputs,
                geocentric_outputs,
                geocentric_validity,
            ),
        ],
        "host_unavailable": {
            "helmert": "the public operation is CUDA-only",
            "frame": "the public operation is CUDA-only",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=pathlib.Path,
        default=ROOT / "target" / "debug" / "libcugeo_proj.so",
    )
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", default="pre-architecture-remediation")
    args = parser.parse_args()
    if not args.library.is_file():
        parser.error(f"native library does not exist: {args.library}")
    payload = capture(args.library, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

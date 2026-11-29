# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand multigranule inventory, mask, fingerprint and release qualification."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import cupy as cp
import numpy as np
from lut_resources import LutResources
from multigranule import iter_multigranule, load_observations
from prepared_tables import PreparedSen2CorTables
from run import (
    DEFAULT_OUTPUT_DEMAND,
    OutputDemand,
    demand_arguments,
    product_fields,
    source_hashes,
)


def inspect_outputs(configs, products, grids, receipt, *, stream, output_demand):
    """Check complete requested inventories/masks and fingerprint every array.

    Internal finite/status/validity consistency supplements independent reference
    comparison; fingerprints never substitute for expected physical values.
    """
    if set(products) != {c["calibration"]["band"] for c in configs}:
        raise ValueError("Output bands differ from the requested population")
    report = {}
    for band, modes in products.items():
        if tuple(modes) != output_demand.resampling:
            raise ValueError("Output resampling differs from demand")
        report[band] = {}
        for mode, arrays in modes.items():
            required = product_fields(output_demand, receipt["band_receipts"][band])
            if not required <= arrays.keys() or (
                not output_demand.diagnostics and set(arrays) != required
            ):
                raise ValueError("Output materializations differ from demand")
            surface = arrays["surface"].get(stream=stream)
            status = arrays["status"].get(stream=stream)
            packed = arrays["validity"].get(stream=stream)
            valid = np.unpackbits(packed, bitorder="little")[: surface.size].reshape(
                surface.shape
            )
            if not np.isfinite(surface).any():
                raise ValueError("Observation contains no finite surface pixels")
            np.testing.assert_array_equal(valid != 0, status == 0)
            np.testing.assert_array_equal(np.isfinite(surface), status == 0)
            host_arrays = {"surface": surface, "status": status, "validity": packed}
            fingerprints = {}
            for name, array in arrays.items():
                value = (
                    host_arrays[name]
                    if name in host_arrays
                    else array.get(stream=stream)
                )
                fingerprints[name] = {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                }
            report[band][mode] = {
                "finite_surface_pixels": int(np.isfinite(surface).sum()),
                "total_pixels": int(surface.size),
                "arrays": fingerprints,
            }
    return {"integrity": report, "independent_numerical_qualification": False}


def result_record(result, evidence, qualification_seconds):
    """Detach JSON evidence from a completed resident result without array owners."""
    receipt = dict(result["receipt"])
    receipt.pop("diagnostic_visibility", None)
    return {
        **{
            key: result[key]
            for key in (
                "product_id",
                "observation_index",
                "input_manifest",
                "prepared_tables",
                "processing_seconds",
            )
        },
        "receipt": receipt,
        "outputs": evidence,
        "qualification_seconds": qualification_seconds,
    }


def qualify_multigranule(
    observations,
    *,
    stream,
    lut_resources,
    output_demand=DEFAULT_OUTPUT_DEMAND,
    **options,
):
    """Inspect every yielded granule, release arrays and retain detached evidence.

    Inventory/mask checks and full-array downloads/hashing run outside each
    processing_seconds boundary. The external table owner remains caller-owned,
    including on failure. No independent physical numerical acceptance is made.
    """
    baseline = lut_resources.tables.receipt()
    pool = cp.get_default_memory_pool()
    pool_baseline = pool.used_bytes()
    records = []
    with closing(
        iter_multigranule(
            observations,
            stream=stream,
            lut_resources=lut_resources,
            output_demand=output_demand,
            **options,
        )
    ) as results:
        for result in results:
            tick = time.monotonic()
            try:
                evidence = inspect_outputs(
                    result["configurations"],
                    result["products"],
                    result["grids"],
                    result["receipt"],
                    stream=stream,
                    output_demand=output_demand,
                )
                record = result_record(result, evidence, time.monotonic() - tick)
            finally:
                del result
                gc.collect()
            record["caller_pool_used_bytes_after_release"] = pool.used_bytes()
            record["caller_pool_reserved_bytes_after_release"] = pool.total_bytes()
            records.append(record)
    return {
        "observations": records,
        "caller_pool_used_bytes_before_workload": pool_baseline,
        "output_demand": asdict(output_demand),
        "prepared_tables": lut_resources.receipt(baseline),
        "numerical_qualification": "integrity only; no independent physical oracle",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("session-library", "inverse-library", "helper-library"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--grid-step", type=float, default=64)
    parser.add_argument("--retained-table-bytes", type=int, default=2752512)
    parser.add_argument(
        "--correction",
        choices=("terrain", "adjacency", "sequential", "weak-brdf"),
        default="sequential",
    )
    parser.add_argument(
        "--ordering", choices=("ortho-first", "source-first"), default="ortho-first"
    )
    demand_arguments(parser)
    args = parser.parse_args()
    demand = OutputDemand(
        tuple(args.resampling), tuple(args.materialize), args.diagnostics
    )
    if not os.environ.get("CUGEO_GPU_HELD"):
        parser.error("Run through exclusive gpu_run")
    if any(
        importlib.util.find_spec(name) is not None for name in ("osgeo", "rasterio")
    ):
        parser.error("Use an isolated runtime without reference engines")
    if args.output.exists():
        parser.error("Fresh output required")
    observations = load_observations(args.manifest)
    os.environ["CUGEO_RASTER_LIBRARY"] = str(args.session_library.resolve())
    stream = cp.cuda.Stream(non_blocking=True)
    with PreparedSen2CorTables(
        stream=stream, retained_table_bytes=args.retained_table_bytes
    ) as tables:
        result = qualify_multigranule(
            observations,
            stream=stream,
            lut_resources=LutResources(tables),
            output_demand=demand,
            session_library=args.session_library,
            inverse_library=args.inverse_library,
            helper_library=args.helper_library,
            grid_step=args.grid_step,
            correction=args.correction,
            ordering=args.ordering,
        )
    result["prepared_tables"]["closed"] = tables.receipt()
    result["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    result["source_sha256"] = source_hashes(
        "multiband.py", "multigranule.py", "check_multigranule.py"
    )
    result["libraries"] = {
        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (args.session_library, args.inverse_library, args.helper_library)
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

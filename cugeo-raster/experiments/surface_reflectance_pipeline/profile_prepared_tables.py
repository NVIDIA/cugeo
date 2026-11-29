# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand matched single-table owner profile with independent raw-XDR checks.

Run through exclusive gpu_run, optionally under nsys with CUDA/NVTX tracing.
Pass --lut, --sha256, --band, --resolution, --spacecraft and --output. CUDA
import/context setup is separate from table-cold, warmup and steady operations.
One bootstrap preparation/sample isolates native first use from table-cold
measurements. Host intervals include the blocking API; sampling event intervals include host
submission gaps. Native preparation combines parse/copy/completion; separate
decoder and CUDA trace evidence must be collected independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from prepared_table_oracle import sample_raw
from prepared_tables import TABLE_BYTES, PreparedSen2CorTables


def distribution(values):
    return {
        "count": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lut", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--band", required=True)
    parser.add_argument("--resolution", type=int, choices=(10, 20, 60), required=True)
    parser.add_argument("--spacecraft", choices=("S2A", "S2B", "S2C"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--allocation", choices=("raw", "pool"), default="raw")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("Nonempty repetitions and nonnegative warmup are required")
    if not os.environ.get("CUGEO_GPU_HELD"):
        parser.error("Run through cugeo-geometry/tools/gpu_run --exclusive --")
    tick = time.perf_counter_ns()
    import cupy as cp

    stream = cp.cuda.Stream(non_blocking=True)
    stream.synchronize()
    initialization_ns = time.perf_counter_ns() - tick

    @contextmanager
    def phase(label):
        cp.cuda.nvtx.RangePush(label)
        try:
            yield
        finally:
            cp.cuda.nvtx.RangePop()

    raw = args.lut.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256.lower():
        raise ValueError("Independent oracle input differs from declared digest")
    coordinates = np.array(
        [
            [v, z, h, w, a]
            for v, h in ((5, 0), (13, 3.25), (23, 3.5), (120, 100), (4, 0), (np.nan, 0))
            for z, w, a in ((0, 0, 0), (25, 7, 75), (70, 10, 180))
        ],
        np.float32,
    )
    expected = sample_raw(
        raw, band=args.band, resolution=args.resolution, coordinates=coordinates
    )
    assert np.isfinite(expected).sum() > 0 and np.isnan(expected).sum() > 0
    with phase("fields"), stream:
        inputs = dict(
            zip(
                (
                    "visibility_km",
                    "solar_zenith_deg",
                    "elevation_km",
                    "view_zenith_deg",
                    "relative_azimuth_deg",
                ),
                (cp.asarray(coordinates[:, i][None, :]) for i in range(5)),
            )
        )
        outputs = tuple(cp.empty((1, len(coordinates)), cp.float32) for _ in range(6))
        start, end = cp.cuda.Event(), cp.cuda.Event()
        stream.synchronize()
    pool = cp.cuda.MemoryPool() if args.allocation == "pool" else None
    from cugeo.raster.extensions.sentinel2.surface_reflectance import _library

    with phase("bindings"):
        tick = time.perf_counter_ns()
        _library()
        binding_initialization_ns = time.perf_counter_ns() - tick
    record = {
        "initialization_ns": initialization_ns,
        "binding_initialization_ns": binding_initialization_ns,
        "allocation": args.allocation,
        "resource": {
            "path": str(args.lut.resolve()),
            "sha256": args.sha256.lower(),
            "bytes": len(raw),
        },
        "request": {
            "band": args.band,
            "resolution": args.resolution,
            "spacecraft": args.spacecraft,
        },
        "oracle": {
            "finite": int(np.isfinite(expected).sum()),
            "nan": int(np.isnan(expected).sum()),
            "rtol": 4e-7,
            "atol": 1e-6,
        },
        "modes": {},
    }
    for mode, budget in (("bootstrap", 2752512), ("retained", 2752512), ("bypass", 0)):
        owner = PreparedSen2CorTables(
            stream=stream, retained_table_bytes=budget, memory_pool=pool
        )
        rows = []
        try:
            with phase(f"register/{mode}"):
                token = owner.register(args.lut, args.sha256)
            uses = 1 if mode == "bootstrap" else 1 + args.warmup + args.repeats
            for i in range(uses):
                kind = "cold" if i == 0 else "warmup" if i <= args.warmup else "steady"
                before = owner.receipt()
                with phase(f"prepare/{mode}/{kind}"):
                    tick = time.perf_counter_ns()
                    lease = owner.borrow(
                        token,
                        band=args.band,
                        resolution=args.resolution,
                        spacecraft=args.spacecraft,
                    )
                    lookup_ns = time.perf_counter_ns() - tick
                try:
                    with phase(f"sample/{mode}/{kind}"), stream:
                        start.record(stream)
                        tick = time.perf_counter_ns()
                        lease.sample(**inputs, out=outputs, stream=stream.ptr)
                        sample_ns = time.perf_counter_ns() - tick
                        end.record(stream)
                        end.synchronize()
                        event_ms = cp.cuda.get_elapsed_time(start, end)
                    with phase(f"validate/{mode}"):
                        actual = np.array([a.get(stream=stream)[0] for a in outputs]).T
                        np.testing.assert_allclose(
                            actual, expected, rtol=4e-7, atol=1e-6, equal_nan=True
                        )
                finally:
                    lease.close()
                after = owner.receipt()
                rows.append(
                    {
                        "kind": kind,
                        "lookup_ns": lookup_ns,
                        "sample_ns": sample_ns,
                        "sample_event_ms": event_ms,
                        "native_prepare_seconds": after["prepare_seconds"]
                        - before["prepare_seconds"],
                        "uploads": after["uploads_completed"]
                        - before["uploads_completed"],
                        "payload": {
                            name: after[name]
                            for name in (
                                "retained_bytes",
                                "active_bytes",
                                "source_bytes",
                            )
                        },
                    }
                )
            before_close = owner.receipt()
        finally:
            with phase(f"close/{mode}"):
                owner.close()
        after_close = owner.receipt()
        assert all(
            after_close[key] == 0
            for key in (
                "retained_bytes",
                "active_bytes",
                "source_bytes",
                "live_borrows",
            )
        )
        count = 1 if budget else len(rows)
        assert before_close["uploads_completed"] == count
        assert before_close["upload_bytes"] == count * TABLE_BYTES
        assert before_close["source_verifications"] == 1
        steady = [row for row in rows if row["kind"] == "steady"]
        record["modes"][mode] = {
            "rows": rows,
            "steady": {}
            if not steady
            else {
                key: distribution([row[key] for row in steady])
                for key in (
                    "lookup_ns",
                    "sample_ns",
                    "sample_event_ms",
                    "native_prepare_seconds",
                )
            },
            "before_close": before_close,
            "after_close": after_close,
            "caller_pool_after_close": None
            if pool is None
            else {
                "used_bytes": pool.used_bytes(),
                "reserved_bytes": pool.total_bytes(),
            },
        }
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "modes": {
                    name: mode["steady"] for name, mode in record["modes"].items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

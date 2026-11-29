# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attribute completed physical-stage NVTX ranges from an Nsight SQLite export."""

import argparse
import csv
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(libraries):
    import cupy as cp
    import numpy as np

    here = Path(__file__).resolve().parent
    root = here.parents[1]
    gpu = next(
        csv.reader(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(cp.cuda.runtime.getDevice()),
                    "--query-gpu=name,uuid,driver_version,pci.bus_id",
                    "--format=csv,noheader",
                ],
                text=True,
            ).splitlines()
        )
    )
    paths = {
        **libraries,
        **{
            name: os.environ[name]
            for name in (
                "CUGEO_PHYSICAL_MODEL_LIBRARY",
                "CUGEO_PHYSICAL_TERRAIN_LIBRARY",
                "CUGEO_PROJ_LIBRARY",
            )
        },
    }
    files = [
        *(
            here / name
            for name in (
                "run.py",
                "granule.py",
                "geometry.py",
                "multiband.py",
                "benchmark_physical.py",
                "benchmark_profile.py",
            )
        ),
        *(here.parent / "native_ortho/physical").rglob("*.py"),
        *(here.parent / "native_ortho/physical/cuda").glob("*.cu"),
    ]
    files.extend(
        here.parent / "native_ortho" / name
        for name in (
            "warp.py",
            "warp_driver.rs",
            "inverse.cu",
            "inverse.h",
            "cast.cu",
            "decode.rs",
            "metadata_driver.rs",
        )
    )
    native = here.parent / "native_ortho/physical_native"
    files.extend(
        p
        for p in native.rglob("*")
        if p.suffix in (".rs", ".cu", ".h", ".cpp", ".toml", ".lock")
    )
    builds = {}
    for name, path in paths.items():
        receipt = Path(path).parent / "BUILD.json"
        if receipt.is_file():
            build = json.loads(receipt.read_text())
            builds[name] = {
                k: build[k]
                for k in ("architecture", "cuda_flags", "rustc", "nvcc")
                if k in build
            }
    return {
        "builds": builds,
        "head": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "sources": {str(p.relative_to(root)): sha(p) for p in sorted(files)},
        "libraries": {
            name: {
                "path": str(Path(p).resolve()),
                "sha256": sha(p),
                "build_receipt_sha256": sha(Path(p).parent / "BUILD.json")
                if (Path(p).parent / "BUILD.json").is_file()
                else None,
            }
            for name, p in paths.items()
        },
        "gpu": dict(
            zip(("name", "uuid", "driver", "pci_bus_id"), (v.strip() for v in gpu))
        ),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cupy": cp.__version__,
        "platform": platform.platform(),
        "cargo_lock_sha256": sha(root / "Cargo.lock"),
        "clocks_power_policy": "uncontrolled",
        "streams": 1,
    }


def allocation_peak(connection, process, start, end):
    """Peak live bytes of traced Device/Array/Managed allocations, not GPU usage."""
    if not connection.execute(
        "SELECT 1 FROM sqlite_master WHERE name='CUDA_GPU_MEMORY_USAGE_EVENTS'"
    ).fetchone():
        return None
    rows = connection.execute(
        "SELECT e.start,e.deviceId,e.contextId,e.address,e.bytes,o.name "
        "FROM CUDA_GPU_MEMORY_USAGE_EVENTS e "
        "JOIN ENUM_CUDA_MEM_KIND k ON k.id=e.memKind "
        "JOIN ENUM_CUDA_DEV_MEM_EVENT_OPER o ON o.id=e.memoryOperationType "
        "WHERE e.globalPid=? AND e.start<=? AND k.name IN "
        "('CUDA_MEMOPR_MEMORY_KIND_DEVICE','CUDA_MEMOPR_MEMORY_KIND_ARRAY','CUDA_MEMOPR_MEMORY_KIND_MANAGED') "
        "ORDER BY e.start",
        (process, end),
    ).fetchall()
    live = {}
    total = peak = baseline = allocations = 0
    for time, device, context, address, size, operation in rows:
        if time < start:
            baseline = None
        elif baseline is None:
            baseline = total
            peak = total
        key = (device, context, address)
        if operation == "CUDA_DEV_MEM_EVENT_OPR_ALLOCATION":
            if key in live:
                raise ValueError("Duplicate live allocation in profile")
            live[key] = size
            total += size
            allocations += int(time >= start)
        elif operation == "CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION":
            if key not in live:
                raise ValueError("Unmatched allocation release in profile")
            total -= live.pop(key)
        else:
            raise ValueError("Unknown allocation operation in profile: " + operation)
        if time >= start:
            peak = max(peak, total)
    if baseline is None:
        baseline = peak = total
    return {
        "baseline_bytes": baseline,
        "peak_live_bytes": peak,
        "end_live_bytes": total,
        "allocations_in_range": allocations,
        "scope": "Live Device/Array/Managed allocations reported by Nsight; excludes context/driver memory, pinned host memory and untraced foreign storage",
    }


def attribute(benchmark, capture, database):
    target = json.loads(benchmark.read_text())
    profiled = json.loads(capture.read_text())
    for key in ("identity", "inputs", "grid_step", "bands", "boundary"):
        if target[key] != profiled[key]:
            raise ValueError("Profile and benchmark differ: " + key)
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    measured = []
    for record in profiled["records"]:
        ranges = connection.execute(
            "SELECT e.start,e.end,e.globalTid FROM NVTX_EVENTS e LEFT JOIN StringIds s ON s.id=e.textId "
            "WHERE COALESCE(e.text,s.value)=?",
            (record["profile_range"],),
        ).fetchall()
        if len(ranges) != 1 or ranges[0]["end"] is None:
            raise ValueError(
                "Missing/ambiguous completed physical range: " + record["profile_range"]
            )
        start, end, thread = ranges[0]
        process = thread & ~((1 << 24) - 1)
        transfers = connection.execute(
            "SELECT k.name,COUNT(*) AS count,SUM(m.bytes) AS bytes "
            "FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN ENUM_CUDA_MEMCPY_OPER k ON m.copyKind=k.id "
            "WHERE m.globalPid=? AND m.start>=? AND m.end<=? GROUP BY k.name",
            (process, start, end),
        ).fetchall()
        totals = {
            row["name"]: {"count": row["count"], "bytes": row["bytes"]}
            for row in transfers
        }
        population = connection.execute(
            "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY "
            "WHERE globalPid=? AND start>=? AND end<=?",
            (process, start, end),
        ).fetchone()[0]
        if sum(row["count"] for row in transfers) != population:
            raise ValueError("Unrecognized copy kind in physical range")
        if not totals.get("CUDA_MEMCPY_KIND_HTOD", {}).get("bytes") or not totals.get(
            "CUDA_MEMCPY_KIND_DTOH", {}
        ).get("bytes"):
            raise ValueError("Physical range contains no H2D/D2H comparison population")
        measured.append(
            {
                "strategy": record["strategy"],
                "iteration": record["iteration"],
                "profile_range": record["profile_range"],
                "global_process": process,
                "transfers": totals,
                "traced_device_allocations": allocation_peak(
                    connection, process, start, end
                ),
            }
        )
    if not measured or len(measured) != len(target["records"]):
        raise ValueError("Incomplete profile/benchmark population")
    for record, measurement in zip(target["records"], measured):
        if (record["strategy"], record["iteration"]) != (
            measurement["strategy"],
            measurement["iteration"],
        ):
            raise ValueError("Profile record order differs")
        record["physical_stage_transfers"] = measurement
    target["profile_attribution"] = {
        "database": str(database.resolve()),
        "database_sha256": sha(database),
        "capture": str(capture.resolve()),
        "capture_sha256": sha(capture),
        "command": "benchmark_profile.py --benchmark BENCHMARK.json --capture CAPTURE.json --sqlite CAPTURE.sqlite",
        "scope": "CUPTI GPU copy start/end enclosed by the completed physical-stage NVTX range in its process; includes native uploads and report scalars; excludes full result exports",
        "memory_scope": "Traced allocation peaks are separate from sampled device-use deltas and process maxrss; copy totals do not establish peaks",
    }
    benchmark.write_text(json.dumps(target, indent=2) + "\n")
    return measured


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--sqlite", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(attribute(a.benchmark, a.capture, a.sqlite), indent=2))


if __name__ == "__main__":
    main()

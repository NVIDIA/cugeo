# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize actual CUDA transfers/APIs within the table profile's NVTX ranges.

Read an nsys SQLite export and its matching profile JSON. Fail on missing or
empty table-copy evidence, mismatched actual upload counters, or transfers on
retained hits. GPU copy duration and memcpy API duration are separate measures;
neither is decoder time or an end-to-end pipeline timing.
"""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def summarize(trace, profile):
    groups = defaultdict(list)
    with sqlite3.connect(f"file:{trace.resolve()}?mode=ro", uri=True) as database:
        database.row_factory = sqlite3.Row
        kinds = dict(database.execute("SELECT name, id FROM ENUM_CUDA_MEMCPY_OPER"))
        h2d = kinds["CUDA_MEMCPY_KIND_HTOD"]
        ranges = database.execute(
            "SELECT start,end,text,globalTid FROM NVTX_EVENTS "
            "WHERE text LIKE 'prepare/%' AND end IS NOT NULL"
        ).fetchall()
        if not ranges:
            raise ValueError("No completed preparation ranges")
        for span in ranges:
            _, mode, kind = span["text"].split("/")
            apis = database.execute(
                "SELECT r.*,s.value AS name FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON r.nameId=s.id "
                "WHERE r.start>=? AND r.end<=? AND r.globalTid=?",
                (span["start"], span["end"], span["globalTid"]),
            ).fetchall()
            copies = database.execute(
                "SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?",
                (span["start"], span["end"]),
            ).fetchall()
            if any(copy["copyKind"] != h2d for copy in copies):
                raise ValueError("Unexpected preparation transfer direction")
            copy_apis = [
                api for api in apis if api["name"].startswith("cudaMemcpyAsync_")
            ]
            if len(copies) != len(copy_apis):
                raise ValueError("Copy/API evidence is incomplete")
            if {copy["correlationId"] for copy in copies} != {
                api["correlationId"] for api in copy_apis
            }:
                raise ValueError("Copy/API correlation differs")
            groups[(mode, kind)].append(
                {
                    "range_ns": span["end"] - span["start"],
                    "h2d_bytes": sum(copy["bytes"] for copy in copies),
                    "copies": len(copies),
                    "gpu_copy_ns": [copy["end"] - copy["start"] for copy in copies],
                    "memcpy_api_ns": [api["end"] - api["start"] for api in copy_apis],
                    "apis": [
                        {"name": api["name"], "ns": api["end"] - api["start"]}
                        for api in apis
                    ],
                }
            )
    modes = profile.get("modes", {})
    if not modes or set(modes) != {mode for mode, _ in groups}:
        raise ValueError("Preparation mode population differs from profile")
    for mode, data in modes.items():
        if not data["rows"]:
            raise ValueError("Empty expected preparation population")
        spans = [
            span for (m, _), values in groups.items() if m == mode for span in values
        ]
        if len(spans) != len(data["rows"]):
            raise ValueError("Preparation range population differs from profile")
        observed = data["before_close"]
        if sum(span["copies"] for span in spans) != observed["uploads_completed"]:
            raise ValueError("Traced copy count differs from observed uploads")
        if sum(span["h2d_bytes"] for span in spans) != observed["upload_bytes"]:
            raise ValueError("Traced H2D bytes differ from observed upload bytes")
        if mode == "retained" and any(
            span["copies"]
            for (m, k), values in groups.items()
            if m == mode and k != "cold"
            for span in values
        ):
            raise ValueError("A retained hit transferred a table")
    if not sum(span["copies"] for values in groups.values() for span in values):
        raise ValueError("No actual table copy compared")
    with sqlite3.connect(f"file:{trace.resolve()}?mode=ro", uri=True) as database:
        kinds = dict(database.execute("SELECT name,id FROM ENUM_CUDA_MEM_KIND"))
        operations = dict(
            database.execute("SELECT name,id FROM ENUM_CUDA_DEV_MEM_EVENT_OPER")
        )
        live = peak = allocations = deallocations = 0
        for size, operation in database.execute(
            "SELECT bytes,memoryOperationType FROM CUDA_GPU_MEMORY_USAGE_EVENTS "
            "WHERE memKind=? ORDER BY start",
            (kinds["CUDA_MEMOPR_MEMORY_KIND_DEVICE"],),
        ):
            if operation == operations["CUDA_DEV_MEM_EVENT_OPR_ALLOCATION"]:
                live += size
                allocations += 1
            elif operation == operations["CUDA_DEV_MEM_EVENT_OPR_DEALLOCATION"]:
                live -= size
                deallocations += 1
            else:
                raise ValueError("Unknown traced memory operation")
            if live < 0:
                raise ValueError("Incomplete allocation trace")
            peak = max(peak, live)
        if not allocations:
            raise ValueError("No device allocations traced")
    return {
        "ranges": {"/".join(key): value for key, value in groups.items()},
        "traced_device_allocations": {
            "peak_live_bytes": peak,
            "final_live_bytes": live,
            "allocations": allocations,
            "deallocations": deallocations,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.trace, json.loads(args.profile.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Compared {sum(len(v) for v in result['ranges'].values())} preparation ranges"
    )


if __name__ == "__main__":
    main()

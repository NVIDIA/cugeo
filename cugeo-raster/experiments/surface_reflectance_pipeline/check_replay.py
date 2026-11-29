# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mandatory local on-demand execution/count checks for retained LUT replay.

Compatible observations demand the same semantic/content keys and fit retention;
transition mode checks two disjoint spacecraft cohorts. Numerical qualification
is independent. Optional Nsight SQLite evidence compares actual table H2D/API
events inside sen2cor/prepare ranges, not multiplied cached-use counts.
"""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from run import OutputDemand


def keys(configurations):
    by_band = {c["calibration"]["band"]: c for c in configurations}
    result = {
        (c["hashes"]["lut"].lower(), b, c["resolution"], c["spacecraft"])
        for b, c in by_band.items()
    }
    wide = by_band["B12"]
    result.update(
        (wide["hashes"]["lut"].lower(), b, 20, wide["spacecraft"])
        for b in ("B04", "B12")
    )
    return result


def check(manifest, result, mode, trace=None):
    demand = OutputDemand.from_receipt(result)
    sources = result["source_sha256"]
    if (
        not {
            "run.py",
            "operation.py",
            "multiband.py",
            "multigranule.py",
            "check_multigranule.py",
            "prepared_tables.py",
            "lut_resources.py",
        }
        <= sources.keys()
    ):
        raise ValueError("Missing prepared pipeline source identities")
    for name, digest in sources.items():
        if (
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            != digest
        ):
            raise ValueError(f"Pipeline source identity changed: {name}")
    expected = json.loads(Path(manifest).read_text())["observations"]
    rows = result["observations"]
    if not expected or len(expected) != len(rows):
        raise ValueError("Empty or incomplete replay population")
    if (
        result["manifest_sha256"]
        != hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    ):
        raise ValueError("Replay manifest identity differs")
    populations, counts = [], []
    for declaration, row in zip(expected, rows):
        for name in ("product_id", "observation_index"):
            if row[name] != declaration[name]:
                raise ValueError("Original observation identity differs")
        configs = []
        for source in declaration["inputs"]:
            raw = Path(source["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != source["sha256"]:
                raise ValueError("Configuration identity changed")
            config = json.loads(raw)
            if Path(config["paths"]["granule"]).name != row["product_id"]:
                raise ValueError("Observation product was relabeled")
            configs.append(config)
        population = keys(configs)
        populations.append(population)
        work = row["prepared_tables"]["work"]
        counts.append(work["uploads_completed"])
        if work["upload_bytes"] != work["uploads_completed"] * 172032:
            raise ValueError(
                "Completed upload bytes differ from the public LUT contract"
            )
        if set(row["outputs"]["integrity"]) != {
            c["calibration"]["band"] for c in configs
        }:
            raise ValueError("Incomplete band output checks")
        for c in configs:
            fields = row["outputs"]["integrity"][c["calibration"]["band"]]
            if set(fields) != set(demand.resampling):
                raise ValueError("Incomplete requested-mode checks")
            for output in fields.values():
                if (
                    output["total_pixels"]
                    != c["destination"]["width"] * c["destination"]["height"]
                    or output["finite_surface_pixels"] <= 0
                ):
                    raise ValueError("Empty or incomplete output population")
        after = row["prepared_tables"]["after"]
        if after["active_bytes"] or after["live_borrows"]:
            raise ValueError("Observation retained active borrows")
        if (
            row["caller_pool_used_bytes_after_release"]
            != result["caller_pool_used_bytes_before_workload"]
        ):
            raise ValueError("Observation retained caller field allocations")
    if mode == "compatible":
        if any(p != populations[0] for p in populations):
            raise ValueError("Compatible replay changed demanded identities")
        wanted = [len(populations[0]), *([0] * (len(rows) - 1))]
    elif mode == "transition":
        if len(rows) != 2 or {k[3] for k in populations[0]} & {
            k[3] for k in populations[1]
        }:
            raise ValueError("Transition requires two different spacecraft")
        wanted = list(map(len, populations))
        if not result["prepared_tables"]["work"]["table_evictions"]:
            raise ValueError("Transition did not exercise idle eviction")
    else:
        if any(
            row["prepared_tables"]["after"]["retained_budget_bytes"] != 0
            for row in rows
        ):
            raise ValueError("Bypass requires zero retention")
        wanted = [
            2 + len(row["receipt"]["bands"]) * len(demand.resampling) for row in rows
        ]
    if counts != wanted:
        raise ValueError(f"Once-while-retained contract differs: {counts} != {wanted}")
    after = result["prepared_tables"]["after"]
    for payload, bound in (
        ("retained_high_water_bytes", "retained_budget_bytes"),
        ("active_high_water_bytes", "active_budget_bytes"),
        ("source_high_water_bytes", "source_budget_bytes"),
    ):
        if after[payload] > after[bound]:
            raise ValueError("Prepared payload exceeded its bound")
    closed = result["prepared_tables"]["closed"]
    if any(
        closed[name]
        for name in (
            "retained_bytes",
            "active_bytes",
            "source_bytes",
            "source_records",
            "live_borrows",
        )
    ):
        raise ValueError("Workload close retained payload")
    evidence = {
        "execution_contract_passed": True,
        "observations": len(rows),
        "distinct_products": len({r["product_id"] for r in rows}),
        "uploads": counts,
        "independent_numerical_qualification": False,
    }
    if trace is not None:
        with sqlite3.connect(
            f"file:{Path(trace).resolve()}?mode=ro", uri=True
        ) as database:
            database.row_factory = sqlite3.Row
            ranges = database.execute(
                "SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='sen2cor/prepare' AND end IS NOT NULL"
            ).fetchall()
            if not ranges:
                raise ValueError("No table preparation ranges")
            h2d = database.execute(
                "SELECT id FROM ENUM_CUDA_MEMCPY_OPER WHERE name='CUDA_MEMCPY_KIND_HTOD'"
            ).fetchone()[0]
            copies, durations, api_durations = [], [], []
            for span in ranges:
                transfers = database.execute(
                    "SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND end<=?",
                    (span["start"], span["end"]),
                ).fetchall()
                apis = database.execute(
                    "SELECT r.* FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id WHERE r.start>=? AND r.end<=? AND r.globalTid=? AND s.value LIKE 'cudaMemcpyAsync_%'",
                    (span["start"], span["end"], span["globalTid"]),
                ).fetchall()
                if (
                    {t["correlationId"] for t in transfers}
                    != {a["correlationId"] for a in apis}
                    or len(transfers) != len(apis)
                    or any(
                        t["copyKind"] != h2d or t["bytes"] != 172032 for t in transfers
                    )
                ):
                    raise ValueError("Unrecognized or uncorrelated table copy")
                copies.extend(transfers)
                durations.extend(t["end"] - t["start"] for t in transfers)
                api_durations.extend(a["end"] - a["start"] for a in apis)
            if (
                not copies
                or len(copies) != sum(counts)
                or sum(c["bytes"] for c in copies)
                != result["prepared_tables"]["work"]["upload_bytes"]
            ):
                raise ValueError("Actual traced table transfer population differs")
            evidence["trace"] = {
                "preparation_ranges": len(ranges),
                "actual_copies": len(copies),
                "actual_h2d_bytes": sum(c["bytes"] for c in copies),
                "gpu_copy_ns": durations,
                "memcpy_api_ns": api_durations,
            }
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("compatible", "transition", "bypass"), required=True
    )
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = check(
        args.manifest, json.loads(args.result.read_text()), args.mode, args.trace
    )
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()

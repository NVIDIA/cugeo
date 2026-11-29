#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare strictly compatible characterization packets across run directories."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
from collections import defaultdict
from typing import Any


def packet_files(run_root: pathlib.Path) -> list[pathlib.Path]:
    run = json.loads((run_root / "run.json").read_text())
    paths = []
    for value in run["packets"]:
        path = pathlib.Path(value)
        if not path.is_absolute():
            path = run_root / path
        paths.append(path)
    return paths


def load_passed(run_root: pathlib.Path, allow_dirty: bool) -> list[dict[str, Any]]:
    packets = []
    for path in packet_files(run_root):
        packet = json.loads(path.read_text())
        if packet["status"] != "passed":
            continue
        if packet["correctness"]["status"] != "passed":
            raise RuntimeError(f"passed packet lacks passed correctness: {path}")
        if packet["identity"].get("dirty") and not allow_dirty:
            raise RuntimeError(
                f"refusing dirty baseline packet {path}; use --allow-dirty for local diagnostics"
            )
        packet["_path"] = str(path)
        packet["_run_root"] = str(run_root)
        packets.append(packet)
    return packets


def comparable_key(packet: dict[str, Any]) -> str:
    identity = packet["identity"]
    environment = packet["environment"]
    def contract_parameters(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: contract_parameters(item)
                for key, item in value.items()
                if not key.endswith("_seconds") and "sample" not in key
            }
        if isinstance(value, list):
            return [contract_parameters(item) for item in value]
        return value

    document = {
        "row_id": packet["row_id"],
        "semantic_variant": packet["workload"]["semantic_variant"],
        "parameters": contract_parameters(packet["workload"]["parameters"]),
        "timing_boundary": packet["workload"]["timing_boundary"],
        "fixture": packet["fixture"],
        "routes": packet["routes"],
        "configuration": packet["configuration"],
        "cargo_lock_sha256": identity.get("cargo_lock_sha256"),
        "features": identity.get("features"),
        "environment_comparison_sha256": environment.get(
            "comparison_sha256", environment.get("sha256")
        ),
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=pathlib.Path)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--output", type=pathlib.Path)
    arguments = parser.parse_args()
    if len(arguments.runs) < 2:
        parser.error("at least two run directories are required")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run_root in arguments.runs:
        for packet in load_passed(run_root.resolve(), arguments.allow_dirty):
            grouped[comparable_key(packet)].append(packet)

    trends = []
    rejected_singletons = 0
    for compatible in grouped.values():
        run_count = len({packet["_run_root"] for packet in compatible})
        if run_count < 2:
            rejected_singletons += 1
            continue
        compatible.sort(key=lambda packet: packet["_run_root"])
        medians = [packet["timing"]["summary_seconds"]["median"] for packet in compatible]
        if any(value is None for value in medians):
            continue
        baseline = float(medians[0])
        latest = float(medians[-1])
        normal_variation = None
        threshold_status = "insufficient-history"
        if run_count >= 3:
            relative = [float(value) / baseline - 1.0 for value in medians[1:]]
            normal_variation = statistics.median(abs(value) for value in relative)
            threshold_status = "variance-observed-no-fail-threshold"
        trends.append(
            {
                "row_id": compatible[-1]["row_id"],
                "semantic_variant": compatible[-1]["workload"]["semantic_variant"],
                "timing_boundary": compatible[-1]["workload"]["timing_boundary"],
                "captures": run_count,
                "baseline_median_seconds": baseline,
                "latest_median_seconds": latest,
                "relative_change": latest / baseline - 1.0 if baseline else None,
                "normal_relative_variation": normal_variation,
                "threshold_status": threshold_status,
                "sources": [packet["_path"] for packet in compatible],
            }
        )
    trends.sort(
        key=lambda item: (
            -(item["relative_change"] if item["relative_change"] is not None else 0.0),
            item["row_id"],
        )
    )
    report = {
        "schema_version": 1,
        "role": "characterization-trend-report",
        "runs": [str(path.resolve()) for path in arguments.runs],
        "strict_match_fields": [
            "fixture and workload",
            "route and timing boundary",
            "configuration",
            "Cargo lock, build features, and toolchain/dependency environment",
            "stable environment identity",
        ],
        "threshold_policy": "no regression threshold before three compatible captures",
        "compatible_trends": trends,
        "unmatched_packet_groups": rejected_singletons,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()

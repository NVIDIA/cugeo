#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize runner responses into per-shape, per-count staged/fused effects.

Usage: ``analyze.py RUN_DIR [RUN_DIR ...]``; writes ``summary.json`` and
``summary.txt`` into the first RUN_DIR. Exits 1 when no response exists, when
a RUN_DIR has no ``identity.json``, or when any shape a RUN_DIR records exited
nonzero, wrote no response or reported a result other than PASSED.

Responses combine only when they agree on the device, the source digests,
the library, linked PROJ and runner digests and the timing settings, and,
for one shape, on the route, grids and corpus. Pairs, boundaries and counts
may differ. Every compared field must be recorded: present, not null and,
except the route's extra arguments and a grid-free shape's grid digests, not
empty. A response with an unrecorded field, or one that disagrees with the
first response read, is left out of the summary, each field is named on
stderr, and the exit status is 1.

Each staged-fused cell reports the staged/fused ratio of medians (above 1
means fused is faster), a 95% bootstrap interval of that ratio over the
paired samples, the paired-ratio quantiles, the ratio of the marginal p97.5
times, and each side's interquartile spread. The noise floor of a cell is the
larger of the staged-staged and fused-fused A/A deviations of the median
ratio from 1 at the same shape, count and boundary, or 1% when no A/A ran.

A cell is a gain when the interval's lower bound exceeds 1 + floor, the
median ratio is at least 1.05 and the p97.5 ratio is at least 1. It is a
regression when the interval's upper bound is below 1 / (1 + floor). Any
other cell is noise or below the 5% materiality threshold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MATERIALITY = 1.05
DEFAULT_FLOOR = 0.01
BOOTSTRAP = 4000


def median_ratio_interval(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    index = rng.integers(0, len(a), size=(BOOTSTRAP, len(a)))
    ratios = np.median(a[index], axis=1) / np.median(b[index], axis=1)
    return float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def cell(timing: dict, rng: np.random.Generator) -> dict:
    a, b = np.asarray(timing["a_ms"]), np.asarray(timing["b_ms"])
    low, high = median_ratio_interval(a, b, rng)
    paired = a / b
    return {
        "repeats": timing["repeats"],
        "spin_extensions": timing["spin_extensions"],
        "a_median_ms": float(np.median(a)),
        "b_median_ms": float(np.median(b)),
        "a_iqr_pct": float(
            100 * (np.quantile(a, 0.75) - np.quantile(a, 0.25)) / np.median(a)
        ),
        "b_iqr_pct": float(
            100 * (np.quantile(b, 0.75) - np.quantile(b, 0.25)) / np.median(b)
        ),
        "median_ratio": float(np.median(a) / np.median(b)),
        "median_ratio_ci95": [low, high],
        "p975_ratio": float(np.quantile(a, 0.975) / np.quantile(b, 0.975)),
        "paired_ratio_quantiles": [
            float(np.quantile(paired, q)) for q in (0.025, 0.5, 0.975)
        ],
        "a_host_enqueue_median_ms": float(np.median(timing["a_host_enqueue_ms"])),
        "b_host_enqueue_median_ms": float(np.median(timing["b_host_enqueue_ms"])),
    }


def classify(result: dict, floor: float) -> str:
    low, high = result["median_ratio_ci95"]
    if (
        low > 1 + floor
        and result["median_ratio"] >= MATERIALITY
        and result["p975_ratio"] >= 1.0
    ):
        return "gain"
    if high < 1 / (1 + floor):
        return "regression"
    if low > 1 + floor:
        return "resolved-below-materiality"
    return "noise"


MISSING = object()
DEVICE_FIELDS = (
    "name",
    "compute_capability",
    "multiprocessors",
    "uuid",
    "driver_version",
    "runtime_version",
    "integrated",
)
SOURCE_FIELDS = ("commit", "working_tree_dirty", "files_sha256")
TIMING_FIELDS = (
    "warmup_pairs",
    "sample_pairs",
    "calibration_chunks",
    "target_ms",
    "maximum_repeats",
)
ROUTE_FIELDS = ("source", "target", "extra", "cartesian")
CORPUS_FIELDS = ("corpus_sha256", "corpus_rows", "seed", "grids_sha256")
MAY_BE_EMPTY = frozenset({"route.extra", "corpus.grids_sha256"})


def lookup(record: object, *path: str) -> object:
    for key in path:
        if not isinstance(record, dict) or key not in record:
            return MISSING
        record = record[key]
    return record


def run_identity(identity: dict, response: dict) -> dict[str, object]:
    """What every combined response must share, whatever its shape."""

    request = response.get("request", {})
    return {
        **{f"device.{key}": lookup(response, "device", key) for key in DEVICE_FIELDS},
        **{f"source.{key}": lookup(identity, "source", key) for key in SOURCE_FIELDS},
        "library.sha256": lookup(identity, "library", "sha256"),
        "proj.sha256": lookup(identity, "proj", "sha256"),
        "build.runner_sha256": lookup(identity, "build", "runner_sha256"),
        "build.nvcc_version": lookup(identity, "build", "nvcc_version"),
        **{f"timing.{key}": lookup(request, key) for key in TIMING_FIELDS},
    }


def shape_identity(identity: dict, response: dict, name: str) -> dict[str, object]:
    """What the responses of one shape must share."""

    request = response.get("request", {})
    record = lookup(identity, "shapes", name)
    return {
        **{f"route.{key}": lookup(request, key) for key in ROUTE_FIELDS},
        **{f"corpus.{key}": lookup(record, key) for key in CORPUS_FIELDS},
    }


def unrecorded(key: str, value: object) -> bool:
    """A field is unrecorded when absent, null, or, outside MAY_BE_EMPTY, an
    empty string, list or mapping; 0 and False are recorded values."""

    if value is MISSING or value is None:
        return True
    return (
        key not in MAY_BE_EMPTY and isinstance(value, (str, list, dict)) and not value
    )


def disagreements(
    reference: tuple[str, dict[str, object]], candidate: dict[str, object]
) -> list[str]:
    where, recorded = reference
    return [
        f"{key} missing or empty"
        if unrecorded(key, value)
        else f"{key} differs from {where}"
        for key, value in candidate.items()
        if unrecorded(key, value) or value != recorded[key]
    ]


def main(run_dirs: list[Path]) -> int:
    rng = np.random.default_rng(407)
    shapes: dict[str, dict] = {}
    resources: dict[str, dict] = {}
    failures: list[str] = []
    run_reference: tuple[str, dict[str, object]] | None = None
    shape_references: dict[str, tuple[str, dict[str, object]]] = {}
    for run_dir in run_dirs:
        identity_path = run_dir / "identity.json"
        if not identity_path.is_file():
            failures.append(f"{run_dir}: no identity.json")
            identity: dict = {}
        else:
            identity = json.loads(identity_path.read_text())
        recorded: dict[str, dict] = identity.get("shapes", {})
        for name, record in recorded.items():
            if record["exit_status"] != 0:
                failures.append(f"{run_dir}/{name}: exit {record['exit_status']}")
            if not (run_dir / f"{name}.response.json").is_file():
                failures.append(f"{run_dir}/{name}: no response")
        for response_path in sorted(run_dir.glob("*.response.json")):
            response = json.loads(response_path.read_text())
            name = response_path.name.removesuffix(".response.json")
            if name not in recorded:
                failures.append(f"{run_dir}/{name}: response not in identity.json")
            if response["result"] != "PASSED":
                failures.append(f"{run_dir}/{name}: result {response['result']}")
            where = f"{run_dir}/{name}"
            current_run = run_identity(identity, response)
            current_shape = shape_identity(identity, response, name)
            if run_reference is None:
                run_reference = (where, current_run)
            shape_references.setdefault(name, (where, current_shape))
            differing = disagreements(run_reference, current_run) + disagreements(
                shape_references[name], current_shape
            )
            if differing:
                failures.append(f"{where}: not combined; " + "; ".join(differing))
                continue
            explain = response["route_explain"]
            shape = shapes.setdefault(
                name,
                {
                    "result": "PASSED",
                    "kernel_launches_per_enqueue": explain.get(
                        "kernel_launches_per_enqueue"
                    ),
                    "steps": [
                        step["kind"]["method"] for step in explain["route"]["steps"]
                    ],
                    "grids": {
                        g["name"]: g["grid"]["sha256"]
                        for g in explain["route"]["grids"]
                    },
                    "oracle_status_cause_counts": response["oracle"][
                        "status_cause_counts"
                    ],
                    "counts": {},
                },
            )
            if response["result"] != "PASSED":
                shape["result"] = response["result"]
            resources["fused_route_kernel"] = response["fused_kernel"]
            for entry in response["counts"]:
                count = shape["counts"].setdefault(
                    str(entry["count"]),
                    {
                        "equality": entry["equality"],
                        "equality_after_timing": entry["equality_after_timing"],
                        "oracle": entry["oracle"],
                        "cells": {},
                    },
                )
                for timing in entry["timings"]:
                    key = f"{timing['pair']}/{timing['boundary']}"
                    count["cells"][key] = cell(timing, rng)
    if not shapes:
        print(
            "no runner responses in " + ", ".join(map(str, run_dirs)), file=sys.stderr
        )
        for failure in failures:
            print(f"FAILED: {failure}", file=sys.stderr)
        return 1
    for shape in shapes.values():
        for count in shape["counts"].values():
            for key, result in count["cells"].items():
                pair, boundary = key.split("/")
                if pair != "staged-fused":
                    continue
                deviations = [
                    abs(count["cells"][f"{control}/{boundary}"]["median_ratio"] - 1.0)
                    for control in ("staged-staged", "fused-fused")
                    if f"{control}/{boundary}" in count["cells"]
                ]
                floor = max(deviations) if deviations else DEFAULT_FLOOR
                result["noise_floor"] = floor
                result["noise_floor_source"] = "a/a" if deviations else "default"
                result["verdict"] = classify(result, floor)

    lines = []
    for name, shape in shapes.items():
        lines.append(
            f"{name}: {shape['result']}; {shape['kernel_launches_per_enqueue']} staged launches; "
            f"steps {', '.join(shape['steps'])}"
        )
        for count_name, count in shape["counts"].items():
            oracle = count["oracle"]
            lines.append(
                f"  {int(count_name):>8} rows: equality {count['equality']}/{count['equality_after_timing']}; "
                f"PROJ mismatches staged {oracle['staged_mismatches']} fused {oracle['fused_mismatches']}; "
                f"worst {oracle['staged_worst_error_metres']:.3g} m"
            )
            for key, r in sorted(count["cells"].items()):
                verdict = r.get("verdict", "control")
                lines.append(
                    f"    {key:<28} R={r['repeats']:<4} a {r['a_median_ms'] * 1e3:10.2f} us (IQR {r['a_iqr_pct']:4.1f}%)"
                    f"  b {r['b_median_ms'] * 1e3:10.2f} us (IQR {r['b_iqr_pct']:4.1f}%)"
                    f"  a/b {r['median_ratio']:.3f} [{r['median_ratio_ci95'][0]:.3f}, {r['median_ratio_ci95'][1]:.3f}]"
                    f"  p97.5 {r['p975_ratio']:.3f}  {verdict}"
                )
    summary = {
        "rule": __doc__,
        "fused_kernel": resources.get("fused_route_kernel"),
        "shapes": shapes,
    }
    (run_dirs[0] / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dirs[0] / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for failure in failures:
        print(f"FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    raise SystemExit(main([Path(arg) for arg in sys.argv[1:]]))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""experiments/route-staged-fused/analyze.py combines only comparable runs.

Its docstring states the contract: responses from several RUN_DIRs combine
only when they agree on device, source, library, PROJ, runner, timing
settings and, per shape, route, grids and corpus, and only when each of
those fields is recorded; otherwise it leaves the response out and exits 1. These cases put the staged-fused pair in one run
and its A/A controls in another, so a wrongly combined control would set the
noise floor of the staged-fused cell. Merge tier; host only.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

ANALYZE = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "route-staged-fused"
    / "analyze.py"
)
SHAPE = "geoid18-vertical-fwd"


def identity() -> dict:
    return {
        "source": {
            "commit": "a" * 40,
            "working_tree_dirty": False,
            "files_sha256": {"experiments/route-staged-fused/runner.cu": "1" * 64},
        },
        "library": {"path_name": "libcugeo_proj.so", "sha256": "2" * 64},
        "proj": {"sha256": "3" * 64},
        "build": {"nvcc_version": "cuda_13.4", "runner_sha256": "4" * 64},
        "shapes": {
            SHAPE: {
                "grids_sha256": {"us_noaa_g2018u0.tif": "5" * 64},
                "corpus_sha256": "6" * 64,
                "corpus_rows": 1048576,
                "seed": 407,
                "exit_status": 0,
            }
        },
    }


def timing(pair: str, a_ms: float, b_ms: float) -> dict:
    samples = 8
    return {
        "pair": pair,
        "boundary": "device-ready",
        "repeats": 4,
        "spin_extensions": 0,
        "a_ms": [a_ms + 0.001 * (i % 3) for i in range(samples)],
        "b_ms": [b_ms + 0.001 * (i % 3) for i in range(samples)],
        "a_host_enqueue_ms": [0.01] * samples,
        "b_host_enqueue_ms": [0.01] * samples,
    }


def response(pairs: list[dict]) -> dict:
    return {
        "request": {
            "warmup_pairs": "20",
            "sample_pairs": "102",
            "calibration_chunks": "8",
            "target_ms": "0.1",
            "maximum_repeats": "64",
            "source": "EPSG:6318+5703",
            "target": "EPSG:6319",
            "extra": "",
            "cartesian": "0",
        },
        "device": {
            "name": "NVIDIA RTX 6000 Ada Generation",
            "compute_capability": "8.9",
            "multiprocessors": 142,
            "uuid": "2bf97bed11b751da2c1794e1946f5b06",
            "driver_version": 13030,
            "runtime_version": 13040,
            "integrated": 0,
        },
        "fused_kernel": {"registers": 64},
        "route_explain": {
            "kernel_launches_per_enqueue": 7,
            "route": {
                "steps": [{"kind": {"method": "vertical_grid_shift"}}],
                "grids": [],
            },
        },
        "oracle": {"status_cause_counts": {"0/0": 1}},
        "counts": [
            {
                "count": 1024,
                "equality": "exact",
                "equality_after_timing": "exact",
                "oracle": {
                    "staged_mismatches": 0,
                    "fused_mismatches": 0,
                    "staged_worst_error_metres": 0.0,
                },
                "timings": pairs,
            }
        ],
        "result": "PASSED",
    }


def write_run(directory: Path, run_identity: dict, run_response: dict) -> Path:
    directory.mkdir()
    (directory / "identity.json").write_text(json.dumps(run_identity))
    (directory / f"{SHAPE}.response.json").write_text(json.dumps(run_response))
    return directory


def analyze(
    tmp_path: Path, mutate, mutate_measured=lambda _i, _r: None
) -> tuple[int, str, dict | None]:
    measured_identity, measured_response = (
        identity(),
        response([timing("staged-fused", 1.5, 1.0)]),
    )
    mutate_measured(measured_identity, measured_response)
    measured = write_run(tmp_path / "measured", measured_identity, measured_response)
    control_identity, control_response = (
        identity(),
        response([timing("staged-staged", 1.0, 1.4), timing("fused-fused", 1.0, 1.0)]),
    )
    mutate(control_identity, control_response)
    control = write_run(tmp_path / "control", control_identity, control_response)
    result = subprocess.run(
        [sys.executable, str(ANALYZE), str(measured), str(control)],
        capture_output=True,
        text=True,
        check=False,
    )
    summary_path = measured / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    return result.returncode, result.stderr, summary


def refusals(stderr: str, run: str) -> list[str]:
    return [line for line in stderr.splitlines() if f"/{run}/{SHAPE}:" in line]


def staged_fused_cell(summary: dict) -> dict:
    cells = summary["shapes"][SHAPE]["counts"]["1024"]["cells"]
    return cells["staged-fused/device-ready"] | {"keys": sorted(cells)}


def set_path(record: dict, path: tuple[str, ...], value) -> None:
    for key in path[:-1]:
        record = record[key]
    record[path[-1]] = value


def drop_path(record: dict, path: tuple[str, ...]) -> None:
    for key in path[:-1]:
        record = record[key]
    del record[path[-1]]


def mutation(record: str, path: tuple[str, ...], value):
    """Set `path` of the identity or response to `value`; DROP removes it."""

    def mutate(run_identity: dict, run_response: dict) -> None:
        target = run_identity if record == "identity" else run_response
        if value is DROP:
            drop_path(target, path)
        else:
            set_path(target, path, copy.deepcopy(value))

    return mutate


DROP = object()


def test_matching_runs_combine_and_controls_set_the_floor(tmp_path: Path) -> None:
    status, stderr, summary = analyze(tmp_path, lambda _i, _r: None)
    assert status == 0, stderr
    cell = staged_fused_cell(summary)
    assert cell["noise_floor_source"] == "a/a"
    assert cell["keys"] == [
        "fused-fused/device-ready",
        "staged-fused/device-ready",
        "staged-staged/device-ready",
    ]


# (field, record, path, replacement) for the control run only.
MISMATCHES = [
    ("device.uuid", "response", ("device", "uuid"), "another-gpu"),
    ("device.driver_version", "response", ("device", "driver_version"), 12080),
    ("source.commit", "identity", ("source", "commit"), "b" * 40),
    (
        "source.files_sha256",
        "identity",
        ("source", "files_sha256", "experiments/route-staged-fused/runner.cu"),
        "7" * 64,
    ),
    ("library.sha256", "identity", ("library", "sha256"), "8" * 64),
    ("proj.sha256", "identity", ("proj", "sha256"), "9" * 64),
    ("build.runner_sha256", "identity", ("build", "runner_sha256"), "a" * 64),
    ("build.nvcc_version", "identity", ("build", "nvcc_version"), "cuda_12.9"),
    ("timing.warmup_pairs", "response", ("request", "warmup_pairs"), "5"),
    ("timing.sample_pairs", "response", ("request", "sample_pairs"), "50"),
    ("timing.calibration_chunks", "response", ("request", "calibration_chunks"), "4"),
    ("timing.target_ms", "response", ("request", "target_ms"), "0.5"),
    ("timing.maximum_repeats", "response", ("request", "maximum_repeats"), "16"),
    ("route.target", "response", ("request", "target"), "EPSG:4979"),
    ("corpus.corpus_sha256", "identity", ("shapes", SHAPE, "corpus_sha256"), "c" * 64),
    ("corpus.seed", "identity", ("shapes", SHAPE, "seed"), 408),
    (
        "corpus.grids_sha256",
        "identity",
        ("shapes", SHAPE, "grids_sha256"),
        {"us_noaa_g2018u0.tif": "d" * 64},
    ),
]


@pytest.mark.parametrize(
    ("key", "record", "path", "value"),
    MISMATCHES,
    ids=[f"{m[0]}:{'.'.join(m[2])}" for m in MISMATCHES],
)
def test_mismatched_run_is_not_combined(
    tmp_path: Path, key: str, record: str, path: tuple[str, ...], value
) -> None:
    status, stderr, summary = analyze(tmp_path, mutation(record, path, value))
    assert status == 1
    cell = staged_fused_cell(summary)
    assert cell["keys"] == ["staged-fused/device-ready"]
    assert cell["noise_floor_source"] == "default"
    refused = refusals(stderr, "control")
    assert refused and f"{key} differs from " in refused[0], stderr


# (field, record, path, replacement) applied alike to both runs, so the two
# identities agree and only the requirement that each field be recorded can
# keep them apart.
UNRECORDED = [
    ("device.uuid", "response", ("device", "uuid"), DROP),
    ("device.uuid", "response", ("device", "uuid"), ""),
    ("device.name", "response", ("device",), DROP),
    ("source.commit", "identity", ("source", "commit"), DROP),
    ("source.files_sha256", "identity", ("source", "files_sha256"), {}),
    ("source.commit", "identity", ("source",), DROP),
    ("library.sha256", "identity", ("library", "sha256"), ""),
    ("library.sha256", "identity", ("library",), DROP),
    ("proj.sha256", "identity", ("proj", "sha256"), None),
    ("build.runner_sha256", "identity", ("build", "runner_sha256"), ""),
    ("build.nvcc_version", "identity", ("build", "nvcc_version"), DROP),
    ("timing.warmup_pairs", "response", ("request", "warmup_pairs"), DROP),
    ("timing.sample_pairs", "response", ("request", "sample_pairs"), ""),
    ("timing.calibration_chunks", "response", ("request", "calibration_chunks"), None),
    ("timing.target_ms", "response", ("request", "target_ms"), ""),
    ("timing.maximum_repeats", "response", ("request", "maximum_repeats"), DROP),
    ("route.target", "response", ("request", "target"), ""),
    ("route.extra", "response", ("request", "extra"), DROP),
    ("corpus.corpus_sha256", "identity", ("shapes", SHAPE, "corpus_sha256"), ""),
    ("corpus.corpus_rows", "identity", ("shapes", SHAPE, "corpus_rows"), DROP),
    ("corpus.seed", "identity", ("shapes", SHAPE, "seed"), None),
    ("corpus.grids_sha256", "identity", ("shapes", SHAPE, "grids_sha256"), DROP),
]


@pytest.mark.parametrize(
    ("key", "record", "path", "value"),
    UNRECORDED,
    ids=[
        f"{m[0]}:{'.'.join(m[2])}={'drop' if m[3] is DROP else repr(m[3])}"
        for m in UNRECORDED
    ],
)
def test_equally_incomplete_runs_are_not_combined(
    tmp_path: Path, key: str, record: str, path: tuple[str, ...], value
) -> None:
    mutate = mutation(record, path, value)
    status, stderr, summary = analyze(tmp_path, mutate, mutate)
    assert status == 1
    assert summary is None
    for run in ("measured", "control"):
        refused = refusals(stderr, run)
        assert refused and f"{key} missing or empty" in refused[0], stderr


def test_fields_that_may_be_empty_combine(tmp_path: Path) -> None:
    """A route without extra arguments and a shape without grids record "" and {}."""

    def mutate(run_identity: dict, run_response: dict) -> None:
        run_identity["shapes"][SHAPE]["grids_sha256"] = {}
        run_response["request"]["extra"] = ""
        run_response["device"]["integrated"] = 0
        run_identity["source"]["working_tree_dirty"] = False

    status, stderr, summary = analyze(tmp_path, mutate, mutate)
    assert status == 0, stderr
    assert staged_fused_cell(summary)["noise_floor_source"] == "a/a"

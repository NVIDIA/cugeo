#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run correctness-gated cugeo-raster capability and performance characterization."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.characterization.common import (  # noqa: E402
    atomic_write_json,
    environment_identity,
    repository_identity,
    utc_now,
)
from benchmarks.characterization.ledger import generate_ledger  # noqa: E402
from benchmarks.characterization.packet import (  # noqa: E402
    affine_host_packets,
    annual_state_packets,
    cpu_io_packets,
    layout_packets,
    nvtiff_batch_packets,
    orthorect_packets,
    temporal_packets,
    unmeasured_packet,
)
from benchmarks.characterization.probes import run_focused_probes  # noqa: E402
from benchmarks.characterization.report import write_reports  # noqa: E402


AREAS = ("capabilities", "io", "layout", "affine", "reproject", "orthorect", "temporal", "annual")
PROFILES = {
    "smoke": {"warmups": 0, "iterations": 1, "shape": 64, "request_count": 4},
    "standard": {"warmups": 1, "iterations": 5, "shape": 2048, "request_count": 64},
    "large": {"warmups": 2, "iterations": 11, "shape": 8192, "request_count": 64},
    "xlarge": {"warmups": 2, "iterations": 11, "shape": 8192, "request_count": 64},
}


def parse_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def run_command(
    command: list[str],
    *,
    output: pathlib.Path | None = None,
    environment_updates: dict[str, str] | None = None,
) -> dict[str, Any]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT)] + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
    )
    if environment_updates:
        environment.update(environment_updates)
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=3600,
    )
    invocation = {
        "command": command,
        "exit_code": completed.returncode,
        "wall_seconds": time.perf_counter() - started,
        "stderr": completed.stderr,
    }
    if completed.returncode != 0:
        raise RuntimeError(
            f"runner failed ({completed.returncode}): {' '.join(command)}\n{completed.stderr}\n{completed.stdout}"
        )
    if output is not None:
        document = json.loads(output.read_text())
    else:
        document = json.loads(completed.stdout)
    document["characterization_invocation"] = invocation
    return document


def plan_document(arguments: argparse.Namespace, selected: list[str]) -> dict[str, Any]:
    registry = json.loads(
        (ROOT / "benchmarks/characterization/runners.json").read_text()
    )
    applicable = [
        runner
        for runner in registry["runners"]
        if arguments.profile in runner["profiles"]
        and any(area in selected for area in runner["area"].split(","))
    ]
    return {
        "schema_version": 1,
        "profile": arguments.profile,
        "selected_areas": selected,
        "data_root": str(arguments.data_root),
        "results_root": str(arguments.results_root),
        "inputs": [str(path) for path in arguments.input],
        "nvtiff_inputs": [str(path) for path in arguments.nvtiff_input],
        "annual_manifests": [str(path) for path in arguments.annual_manifest],
        "qualification_binary": (
            str(arguments.qualification_binary)
            if arguments.qualification_binary
            else None
        ),
        "prepare_data": arguments.prepare_data,
        "annual_geometry": arguments.annual_geometry,
        "minimum_free_bytes": arguments.minimum_free_bytes,
        "features": parse_csv(arguments.features),
        "registered_runners": applicable,
        "protocol": PROFILES[arguments.profile],
        "dry_run": arguments.dry_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--only", default=",".join(AREAS))
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--results-root", type=pathlib.Path)
    parser.add_argument("--input", type=pathlib.Path, action="append", default=[])
    parser.add_argument(
        "--nvtiff-input",
        type=pathlib.Path,
        action="append",
        default=[],
        help="UInt16 C3 input for the explicit nvTIFF batch lane; repeat at least twice",
    )
    parser.add_argument("--nvtiff-width", type=int)
    parser.add_argument("--nvtiff-height", type=int)
    parser.add_argument("--nvtiff-bands", type=int, default=3)
    parser.add_argument("--nvtiff-benchmark-binary", type=pathlib.Path)
    parser.add_argument(
        "--qualification-binary",
        type=pathlib.Path,
        help="prebuilt qualification binary for the temporal CPU matrix",
    )
    parser.add_argument(
        "--qualification-library-path",
        type=pathlib.Path,
        action="append",
        default=[],
    )
    parser.add_argument(
        "--annual-manifest", type=pathlib.Path, action="append", default=[]
    )
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="generate missing aligned and affine annual-state corpora after disk preflight",
    )
    parser.add_argument(
        "--annual-geometry",
        choices=("aligned", "affine", "both"),
        default="both",
        help="geometry corpus selection for --prepare-data",
    )
    parser.add_argument("--minimum-free-bytes", type=int, default=1024**4)
    parser.add_argument("--features", default="")
    parser.add_argument("--extras-path", type=pathlib.Path)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    if arguments.results_root is None:
        arguments.results_root = arguments.data_root / "results"
    selected = parse_csv(arguments.only)
    unknown = sorted(set(selected) - set(AREAS))
    if unknown:
        parser.error(f"--only contains unknown areas: {unknown}; choose from {AREAS}")
    if arguments.nvtiff_input:
        if len(arguments.nvtiff_input) < 2:
            parser.error("repeat --nvtiff-input at least twice")
        if arguments.nvtiff_width is None or arguments.nvtiff_height is None:
            parser.error("--nvtiff-width and --nvtiff-height are required with --nvtiff-input")
    if (
        arguments.profile == "xlarge"
        and arguments.prepare_data
        and arguments.annual_geometry == "both"
    ):
        parser.error(
            "xlarge corpus creation is targeted: choose --annual-geometry aligned or affine"
        )
    plan = plan_document(arguments, selected)
    if arguments.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return

    features = parse_csv(arguments.features)
    revision = subprocess.check_output(
        ["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True
    ).strip()
    run_id = (
        time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        + f"-{time.time_ns() % 1_000_000_000:09d}"
    )
    host = platform.node() or "unknown-host"
    run_root = arguments.results_root / host / revision / run_id
    raw_root = run_root / "raw"
    packet_root = run_root / "packets"
    raw_root.mkdir(parents=True, exist_ok=False)
    packet_root.mkdir(parents=True)
    atomic_write_json(run_root / "run-plan.json", plan | {"started_at": utc_now()})

    identity = repository_identity(features)
    environment = environment_identity(arguments.data_root)
    evidence_paths: list[pathlib.Path] = []
    packets: list[dict[str, Any]] = []

    probes_path = raw_root / "focused-probes.json"
    run_focused_probes(probes_path, features=features, data_root=arguments.data_root)
    evidence_paths.append(probes_path)
    provisional_ledger_path = run_root / "capability-ledger.json"
    initial_ledger = generate_ledger(
        output=provisional_ledger_path,
        features=features,
        evidence_paths=evidence_paths,
        data_root=arguments.data_root,
    )
    initial_rows = {row["id"]: row for row in initial_ledger["rows"]}

    protocol = PROFILES[arguments.profile]
    if "io" in selected:
        inputs = [path.resolve() for path in arguments.input]
        if not inputs and arguments.profile == "smoke":
            inputs = [(ROOT / "tests/data/sentinel2_bgr_10m_1001x1001.tif").resolve()]
        if inputs:
            raw_path = raw_root / "cpu-io.json"
            command = [
                sys.executable,
                str(ROOT / "benchmarks/run_cpu_io_suite.py"),
                *map(str, inputs),
                "--backends", "cugeo-raster,gdal",
                "--operations", "random" if arguments.profile == "smoke" else "full,scan,random",
                "--threads", "1" if arguments.profile == "smoke" else "1,4,8",
                "--request-sizes", "64" if arguments.profile == "smoke" else "128,512,2048",
                "--request-count", str(protocol["request_count"]),
                "--warmup", str(protocol["warmups"]),
                "--iterations", str(protocol["iterations"]),
                "--output", str(raw_path),
            ]
            if arguments.extras_path:
                command.extend(("--extras-path", str(arguments.extras_path.resolve())))
            report = run_command(command, output=raw_path)
            atomic_write_json(raw_path, report)
            generated = cpu_io_packets(
                report, raw_path=raw_path, identity=identity, environment=environment
            )
            packets.extend(generated)

        if arguments.nvtiff_input:
            raw_path = raw_root / "nvtiff-batch.json"
            command = [
                sys.executable,
                str(ROOT / "benchmarks/run_nvtiff_batch_suite.py"),
                *[str(path.resolve()) for path in arguments.nvtiff_input],
                "--width",
                str(arguments.nvtiff_width),
                "--height",
                str(arguments.nvtiff_height),
                "--bands",
                str(arguments.nvtiff_bands),
                "--iterations",
                str(protocol["iterations"]),
                "--output",
                str(raw_path),
            ]
            if arguments.nvtiff_benchmark_binary:
                command.extend(
                    (
                        "--benchmark-binary",
                        str(arguments.nvtiff_benchmark_binary.resolve()),
                    )
                )
            if arguments.extras_path:
                command.extend(("--extras-path", str(arguments.extras_path.resolve())))
            report = run_command(command, output=raw_path)
            atomic_write_json(raw_path, report)
            packets.extend(
                nvtiff_batch_packets(
                    report,
                    raw_path=raw_path,
                    identity=identity,
                    environment=environment,
                )
            )

    if "layout" in selected:
        raw_path = raw_root / "layout-host.json"
        report = run_command(
            [
                sys.executable,
                str(ROOT / "benchmarks/benchmark_layout_copy.py"),
                "--height", str(protocol["shape"]),
                "--width", str(protocol["shape"]),
                "--warmup", str(protocol["warmups"]),
                "--iterations", str(protocol["iterations"]),
                "--cargo-features", ",".join(features) or "none",
            ]
        )
        atomic_write_json(raw_path, report)
        packets.extend(
            layout_packets(report, raw_path=raw_path, identity=identity, environment=environment)
        )

    if "affine" in selected:
        raw_path = raw_root / "affine-host.json"
        report = run_command(
            [
                sys.executable,
                str(ROOT / "benchmarks/benchmark_affine_host.py"),
                "--height",
                str(protocol["shape"]),
                "--width",
                str(protocol["shape"]),
                "--warmup",
                str(protocol["warmups"]),
                "--iterations",
                str(protocol["iterations"]),
            ]
        )
        atomic_write_json(raw_path, report)
        packets.extend(
            affine_host_packets(
                report,
                raw_path=raw_path,
                identity=identity,
                environment=environment,
            )
        )

    if "temporal" in selected and arguments.qualification_binary:
        raw_path = raw_root / "temporal-host.json"
        shapes = "64x64" if arguments.profile == "smoke" else "256x256"
        scenes = "3" if arguments.profile == "smoke" else "3,12,24,100"
        command = [
            sys.executable,
            str(ROOT / "benchmarks/run_composite_cpu_suite.py"),
            "--cugeo-raster-binary",
            str(arguments.qualification_binary.resolve()),
            "--shapes",
            shapes,
            "--bands",
            "3",
            "--scenes",
            scenes,
            "--reducers",
            "first,mean,quantile",
            "--warmup",
            str(protocol["warmups"]),
            "--iterations",
            str(protocol["iterations"]),
            "--output",
            str(raw_path),
        ]
        for library_path in arguments.qualification_library_path:
            command.extend(("--library-path", str(library_path.resolve())))
        report = run_command(command, output=raw_path)
        atomic_write_json(raw_path, report)
        packets.extend(
            temporal_packets(
                report,
                raw_path=raw_path,
                identity=identity,
                environment=environment,
            )
        )

    if (
        "orthorect" in selected
        and arguments.qualification_binary
        and initial_rows["orthorectify.host"]["maturity"] != "unsupported"
    ):
        raw_path = raw_root / "orthorect-host.json"
        shape = {
            "smoke": 64,
            "standard": 1024,
            "large": 2048,
            "xlarge": 2048,
        }[arguments.profile]
        command = [
            str(arguments.qualification_binary.resolve()),
            "--backend",
            "host",
            "--workload",
            "orthorectify",
            "--width",
            str(shape),
            "--height",
            str(shape),
            "--bands",
            "3",
            "--scenes",
            "3",
            "--warmup",
            str(protocol["warmups"]),
            "--iterations",
            str(protocol["iterations"]),
        ]
        loader_paths = [
            str(path.resolve()) for path in arguments.qualification_library_path
        ]
        if os.environ.get("LD_LIBRARY_PATH"):
            loader_paths.append(os.environ["LD_LIBRARY_PATH"])
        report = run_command(
            command,
            environment_updates={"LD_LIBRARY_PATH": os.pathsep.join(loader_paths)},
        )
        atomic_write_json(raw_path, report)
        packets.extend(
            orthorect_packets(
                report,
                raw_path=raw_path,
                identity=identity,
                environment=environment,
            )
        )

    annual_manifests = [path.resolve() for path in arguments.annual_manifest]
    if "annual" in selected and arguments.prepare_data:
        geometries = (
            ("aligned", "affine")
            if arguments.annual_geometry == "both"
            else (arguments.annual_geometry,)
        )
        for geometry in geometries:
            generated = run_command(
                [
                    sys.executable,
                    str(ROOT / "scripts/generate_annual_state.py"),
                    "--data-root",
                    str(arguments.data_root.resolve()),
                    "--profile",
                    arguments.profile,
                    "--geometry",
                    geometry,
                    "--minimum-free-bytes",
                    str(arguments.minimum_free_bytes),
                ]
            )
            manifest_value = generated.get("manifest")
            manifest_path = pathlib.Path(manifest_value)
            if manifest_path.is_dir():
                manifest_path = manifest_path / "manifest.json"
            annual_manifests.append(manifest_path.resolve())
    if "annual" in selected:
        for index, manifest_path in enumerate(annual_manifests):
            raw_path = raw_root / f"annual-state-{index:02d}.json"
            command = [
                sys.executable,
                str(ROOT / "benchmarks/run_annual_state_suite.py"),
                str(manifest_path),
                "--tile-size",
                "128" if arguments.profile == "smoke" else "512",
                "--warmup",
                str(protocol["warmups"]),
                "--iterations",
                str(protocol["iterations"]),
                "--output",
                str(raw_path),
            ]
            if arguments.extras_path:
                command.extend(("--extras-path", str(arguments.extras_path.resolve())))
            report = run_command(command, output=raw_path)
            atomic_write_json(raw_path, report)
            packets.extend(
                annual_state_packets(
                    report,
                    raw_path=raw_path,
                    identity=identity,
                    environment=environment,
                )
            )

    if arguments.profile == "smoke":
        for packet in packets:
            packet["evidence"]["qualifies_capability"] = False
            packet["evidence"]["profile_note"] = (
                "smoke timing is descriptive correctness/schema evidence only"
            )

    # Preserve every declared row in the raw packet set, including unsupported
    # and not-yet-measured lanes. This is intentionally not a performance pass.
    ledger = generate_ledger(
        output=provisional_ledger_path,
        features=features,
        evidence_paths=evidence_paths,
        data_root=arguments.data_root,
    )
    packet_ids = {packet["row_id"] for packet in packets}
    for row in ledger["rows"]:
        if row["id"] in packet_ids:
            continue
        status = "unsupported" if row["maturity"] == "unsupported" else "unmeasured"
        packets.append(
            unmeasured_packet(
                row_id=row["id"],
                operation=row["operation"],
                semantic_variant=row["semantic_variant"],
                reason=row["unsupported_reason"] or "no selected runner produced a correctness-gated timing",
                identity=identity,
                environment=environment,
                status=status,
            )
        )
    for index, packet in enumerate(packets):
        path = packet_root / f"{index:03d}-{packet['row_id']}.json"
        atomic_write_json(path, packet)
        evidence_paths.append(path)

    # Reconcile measured packet evidence into the final ledger only after all
    # packets validate and are durably written.
    ledger = generate_ledger(
        output=provisional_ledger_path,
        features=features,
        evidence_paths=evidence_paths,
        data_root=arguments.data_root,
    )
    write_reports(
        ledger,
        packets,
        run_root / "scorecard.md",
        run_root / "scorecard.html",
        run_root / "comparisons.json",
    )
    packet_statuses = {packet["status"] for packet in packets}
    if "failed" in packet_statuses or "capacity-rejected" in packet_statuses:
        run_status = "failed"
    elif "contaminated" in packet_statuses:
        run_status = "contaminated"
    elif "deferred-contended" in packet_statuses:
        run_status = "deferred-contended"
    else:
        run_status = "passed"
    atomic_write_json(
        run_root / "run.json",
        {
            "schema_version": 1,
            "status": run_status,
            "completed_at": utc_now(),
            "profile": arguments.profile,
            "ledger": str(provisional_ledger_path),
            "packets": [str(path) for path in sorted(packet_root.glob("*.json"))],
            "scorecard_markdown": str(run_root / "scorecard.md"),
            "scorecard_html": str(run_root / "scorecard.html"),
            "comparisons": str(run_root / "comparisons.json"),
        },
    )
    print(run_root)


if __name__ == "__main__":
    main()

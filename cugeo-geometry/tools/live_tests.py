#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run every live (GPU, native-DSO, or dataset-backed) Rust test for real.

Live tests are marked ``#[ignore = "live: needs VAR[, VAR...]; ..."]`` so a plain
``cargo test`` reports them as ignored instead of passing without running. This
runner builds the test binaries with the native request feature, fills the
prerequisite environment from a dev build directory and an SF1 directory, and
runs each live test in its own process under ``tools/gpu_run`` (one slot of device 0), a timeout and a
host-memory cap (``--memory-max``, 48G by default) that the container the runner is in or a fresh systemd scope holds
(``tools/memory_cap.py``). With neither available the run is refused (exit 70, naming the refusal class) and no test
runs. A test a signal killed is reported as an OOM kill under the cap only when its cgroup counted the limit reached
over the run, as an OOM kill from outside the cap when it counted only an OOM kill, and else with its cause unknown.

Required prerequisites (the cugeo-geometry-cudf DSO, the test-support and extraction-readback DSOs, the installed SDK library,
and SF1 trip/zone data) fail the run loudly when absent. SF1
oracles are checked in beside each gate's fixture. A test whose optional prerequisite is absent (for
example an external oracle TSV) is reported as SKIP with the missing variable,
and a test that prints ``SKIP`` (also in Rust's first-output line) is reported as SKIP with
that line; neither is ever counted as a pass. The SF0.1 forced-generic differential
(``forced_generic_differential::sf0.1``, see DIFFERENTIAL_SCALES), a nightly test, runs after the Rust tests;
the merge gate runs the SF1 differential inside tier 2 (``tools/run_all_suites.sh``).

Each test has a tier (``tools/tiers.py``): a ``tier:<tier>`` clause of its ignore reason
(``#[ignore = "live: needs VAR; tier:nightly; ..."]``), else merge; a ``DIFFERENTIAL_SCALES`` entry gives its own.
``--tier`` (default ``CUGEO_TEST_TIER``, else merge) selects the tiers that run; a test outside them is reported as
SKIP. The test binaries in ``CTEST_OWNED`` run
only in the cugeo-geometry-cudf ctests; ``tools/test_membership.py`` fails an ``#[ignore]`` test of theirs that no
ctest entry that ran selects.

    uv run python tools/live_tests.py --build-dir build/dev/<lane> --sf1 <sf1 dir>

``--list`` builds and prints every live test this runner owns with its tier, ``label<TAB>tier``; a run writes the
same lines to ``listing.tsv`` in the log directory before any test runs, and ``summary.json`` there records each
test's status, detail and tier. ``tools/test_membership.py`` reads both.
``--cargo-log`` writes the complete release build's JSON stdout; stderr remains in the caller's log.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GPU_RUN = ROOT / "tools/gpu_run"
GPU_RUN_TIMEOUT_EXIT = 124  # tools/gpu_run --timeout
INFRASTRUCTURE_EXIT = 70  # no host-memory cap can hold a test
KILL_AFTER = 30  # seconds `timeout` waits after its TERM before it kills a test
sys.path.insert(0, str(ROOT / "tools"))
import memory_cap  # noqa: E402
import tiers  # noqa: E402
import cargo_artifacts  # noqa: E402

SOURCE_DIRS = (
    ROOT / "crates/execution/tests",
    ROOT / "crates/execution/src",
    ROOT / "backends/cuda/bindings/rust/tests",
)
REQUIRED = (
    "CUGEO_GEOMETRY_CUDF_EXTRACTION_READBACKS",
    "CUGEO_GEOMETRY_CUDF_LIBRARY",
    "CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO",
    "CUGEO_GEOMETRY_CUDA_TEST_LIBRARY",
    "SPATIALBENCH_TRIP_PARQUET",
    "SPATIALBENCH_ZONE_PARQUET",
)
IGNORE = re.compile(r'#\[ignore\s*=\s*"((?:[^"\\]|\\.)*)"\]')
FN = re.compile(r"\bfn\s+(\w+)")
ENV_NAME = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b")
SKIP_LINE = re.compile(r"^SKIP\b")
TIER_CLAUSE = re.compile(r"\btier:([\w-]*)")


def ignore_reasons() -> dict[str, str]:
    """Map test function name -> ignore reason, from the Rust sources."""
    reasons: dict[str, str] = {}
    for directory in SOURCE_DIRS:
        for path in sorted(directory.rglob("*")):
            if path.suffix not in (".rs", ".inc"):
                continue
            lines = path.read_text().splitlines()
            for index, line in enumerate(lines):
                match = IGNORE.search(line)
                reason = None
                if match:
                    reason = match.group(1)
                elif "#[ignore = \"" in line:
                    # A reason continued across lines with trailing backslashes.
                    text = line.split('#[ignore = "', 1)[1]
                    cursor = index
                    while not text.rstrip().endswith('"]'):
                        cursor += 1
                        text = text.rstrip("\\ ") + " " + lines[cursor].strip()
                    reason = text.rstrip()[:-2]
                if reason is None:
                    continue
                for following in lines[index + 1 : index + 12]:
                    name = FN.search(following)
                    if name:
                        reasons[name.group(1)] = reason
                        break
    return reasons


def prerequisites(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)

    def default(name: str, path: Path | None) -> None:
        if not env.get(name) and path is not None and path.exists():
            env[name] = str(path)

    build = args.build_dir.resolve() if args.build_dir else None
    cudf = build / "cugeo-geometry-cudf-build" if build else None
    sdk = build / "cugeo-geometry-cuda-sdk/lib" if build else None
    default("CUGEO_GEOMETRY_CUDF_LIBRARY", cudf and cudf / "libcugeo_geometry_cudf.so")
    default("CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO", cudf and cudf / "cugeo_geometry_cudf_test_support.so")
    default("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY", sdk and sdk / "libcugeo_geometry_cuda.so")
    default("CUGEO_GEOMETRY_CUDF_EXTRACTION_READBACKS", cudf and cudf / "libcugeo_geometry_cudf_extraction_readbacks.so")
    sf1 = args.sf1.resolve() if args.sf1 else None
    for table in ("trip", "zone", "building", "customer"):
        path = sf1 and sf1 / table
        # A single-file table is passed as that file; some gates require a file.
        files = sorted(path.glob("*.parquet")) if path and path.is_dir() else []
        default(f"SPATIALBENCH_{table.upper()}_PARQUET", files[0] if len(files) == 1 else path)
    env["CUGEO_GEOMETRY_CUDF_QUERY_PROFILE"] = "1"
    if not env.get("BINDGEN_EXTRA_CLANG_ARGS"):
        include = subprocess.check_output(["gcc", "-print-file-name=include"], text=True)
        env["BINDGEN_EXTRA_CLANG_ARGS"] = f"-I{include.strip()}"
    return env


# The cugeo-geometry-execution features of the release test build.
FEATURES = ("cudf-request", "postgis")


def build(env: dict[str, str], cargo_log: Path | None = None) -> tuple[list[dict], str | None]:
    command = [
        "cargo", "test", "--release", "--locked", "--no-run",
        "-p", "cugeo-geometry-execution", "-p", "cugeo-geometry-cuda",
        "--features", ",".join(f"cugeo-geometry-execution/{feature}" for feature in FEATURES),
        "--tests", "--message-format=json-render-diagnostics",
    ]
    print("+ " + " ".join(command), flush=True)
    completed = subprocess.run(
        command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, check=False
    )
    if cargo_log is not None:
        cargo_log.parent.mkdir(parents=True, exist_ok=True)
        cargo_log.write_text(completed.stdout)
    if completed.returncode != 0:
        if cargo_log is None:
            print(completed.stdout, file=sys.stderr)
        sys.exit(f"live-tests: build failed ({completed.returncode})")
    binaries = []
    geometry_query = None
    for message in cargo_artifacts.compiler_artifacts(completed.stdout):
        if (
            message.get("executable")
            and not message["profile"]["test"]
            and message["target"]["name"] == "cugeo-geometry-query"
        ):
            geometry_query = message["executable"]  # built for the package's integration tests
        if (
            message.get("executable")
            and message["profile"]["test"]
        ):
            binaries.append(
                {
                    "name": message["target"]["name"],
                    "path": message["executable"],
                    "package": str(Path(message["manifest_path"]).parent),
                }
            )
    return binaries, geometry_query


# Tool-driven live checks: label -> (SpatialBench scale, tier). The forced-generic differential runs every admitted
# case on the default route and, where that route selects a fused implementation, with --force-generic, and grades
# both against the case's reference by its [compare] rule (tools/spatialbench_generalization/run.py differential,
# cases/README.md). Its data is the --sf1 directory's sibling of the scale. It is nightly: the merge gate grades the
# SF1 generic route in tier 2.
DIFFERENTIAL_SCALES = {"forced_generic_differential::sf0.1": ("sf0.1", "nightly")}


def reason_tier(reason: str) -> str:
    """The tier of an ignore reason's ``tier:<tier>`` clause, else merge; ValueError on an unknown tier or two
    clauses."""
    found = TIER_CLAUSE.findall(reason)
    if len(found) > 1:
        raise ValueError(f"two tier clauses in the ignore reason {reason!r}")
    return tiers.checked(found[0]) if found else "merge"


def listing(binaries: list[dict], env: dict[str, str], reasons: dict[str, str]) -> dict[str, str]:
    """Every live test label this runner owns -> its tier."""
    found = {label: tier for label, (_, tier) in DIFFERENTIAL_SCALES.items()}
    for binary in binaries:
        if binary["name"] in CTEST_OWNED:
            continue
        for test in ignored_tests(binary, env):
            found[f"{binary['name']}::{test}"] = reason_tier(reasons.get(test.rsplit("::", 1)[-1], ""))
    return found


# Test binaries whose live tests only the cugeo-geometry-cudf ctests run, with the failure-injection environments they
# need.
CTEST_OWNED = {"cugeo_geometry_cudf_native_parity"}


def differential(label: str, scale: str, geometry_query: str | None, env: dict[str, str],
                 args: argparse.Namespace, log_dir: Path, run_tier: str) -> tuple[str, str, str]:
    root = args.sf1.resolve().parent if args.sf1 else None
    if root is None or not (root / scale / "trip").is_dir():
        return "SKIP", label, f"missing SpatialBench {scale} data beside --sf1 ({root and root / scale})"
    if geometry_query is None:
        return "FAIL", label, "the test build produced no cugeo-geometry-query binary"
    out = log_dir / label.replace("::", ".")
    command = [
        str(GPU_RUN), "--timeout", str(args.differential_timeout), "--", sys.executable,
        str(ROOT / "tools/spatialbench_generalization/run.py"), "differential", "--scale", scale, "--out", str(out),
        "--timeout", str(args.case_timeout), "--refs", str(args.refs.resolve() if args.refs else log_dir / "refs"),
        "--tier", run_tier,
    ]
    # The cugeo-geometry-query runs inside take no lock of their own under this slot; run.py caps each one's host memory.
    run_env = dict(env, CUGEO_GEOMETRY_QUERY=geometry_query, SPATIALBENCH_DATA=str(root), SBR_MEM_MAX=args.memory_max)
    print(f"RUN  {label}", flush=True)
    log = log_dir / f"{label.replace('::', '.')}.log"
    with log.open("w") as stream:
        completed = subprocess.run(command, cwd=ROOT, env=run_env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if completed.returncode == 0:
        return "PASS", label, ""
    if completed.returncode == GPU_RUN_TIMEOUT_EXIT:
        return "FAIL", label, f"timeout after {args.differential_timeout}s; log {log}"
    return "FAIL", label, f"exit {completed.returncode}; log {log} (table {out / 'differential.tsv'})"


def ignored_tests(binary: dict, env: dict[str, str]) -> list[str]:
    listed = subprocess.run(
        [binary["path"], "--list", "--ignored", "--format", "terse"],
        cwd=binary["package"], env=env, capture_output=True, text=True, check=True,
    ).stdout
    return [line[: -len(": test")] for line in listed.splitlines() if line.endswith(": test")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--build-dir", type=Path, help="dev build dir holding cugeo-geometry-cudf-build and cugeo-geometry-cuda-sdk")
    parser.add_argument("--sf1", type=Path, help="SpatialBench SF1 directory (trip/zone/building/customer)")
    parser.add_argument("--timeout", type=int, default=1800, help="per-test timeout in seconds")
    parser.add_argument("--differential-timeout", type=int, default=3600,
                        help="timeout in seconds for each whole forced-generic differential table, "
                             "counted from its start in its tools/gpu_run slot")
    parser.add_argument("--case-timeout", type=int, default=1800,
                        help="timeout in seconds for each cugeo-geometry-query run within a differential")
    parser.add_argument("--refs", type=Path,
                        help="the differential's reference cache, shared with tier 2 (default: LOG_DIR/refs)")
    parser.add_argument("--memory-max", default="48G",
                        help="host memory cap of each test and of each run of the differential (default 48G)")
    parser.add_argument("--filter", default="", help="only run tests whose binary::name contains this")
    parser.add_argument("--log-dir", type=Path, help="per-test logs (default: new build/dev/live-tests/<utc>)")
    parser.add_argument("--build-only", action="store_true",
                        help="build the test binaries and cugeo-geometry-query, then exit (no prerequisites needed)")
    parser.add_argument("--cargo-log", type=Path, help="write the complete release test build output to this file")
    parser.add_argument("--list", action="store_true",
                        help="build the test binaries, print one `label<TAB>tier` line per live test, then exit")
    parser.add_argument("--tier", choices=tiers.TIERS, default=None,
                        help=f"run the tests of this tier and the tiers before it (default ${tiers.ENVIRONMENT}, "
                             "else merge)")
    args = parser.parse_args()
    run_tier = args.tier or tiers.selected()

    env = prerequisites(args)
    if args.build_only:
        build(env, args.cargo_log)
        return 0
    reasons = ignore_reasons()
    if args.list:
        binaries, _ = build(env, args.cargo_log)
        for label, test_tier in sorted(listing(binaries, env, reasons).items()):
            print(f"{label}\t{test_tier}")
        return 0
    missing = [name for name in REQUIRED if not env.get(name) or not Path(env[name]).exists()]
    if missing:
        for name in missing:
            print(f"live-tests: missing required prerequisite {name}={env.get(name, '')!r}", file=sys.stderr)
        print("live-tests: pass --build-dir and --sf1, or export the variables above", file=sys.stderr)
        return 2

    try:
        held_by = memory_cap.owner(args.memory_max)
    except memory_cap.Unavailable as refusal:
        print(f"live-tests: {refusal}; no test runs", file=sys.stderr)
        return INFRASTRUCTURE_EXIT
    binaries, geometry_query = build(env, args.cargo_log)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    log_dir = (args.log_dir or ROOT / "build/dev/live-tests" / stamp).resolve()
    log_dir.mkdir(parents=True, exist_ok=False)
    listed = listing(binaries, env, reasons)
    (log_dir / "listing.tsv").write_text("".join(f"{label}\t{tier}\n" for label, tier in sorted(listed.items())))

    results: list[tuple[str, str, str]] = []
    for binary in sorted(binaries, key=lambda item: item["name"]):
        if binary["name"] in CTEST_OWNED:
            continue
        for test in ignored_tests(binary, env):
            label = f"{binary['name']}::{test}"
            if args.filter not in label:
                continue
            test_tier = listed[label]
            if not tiers.runs(test_tier, run_tier):
                results.append(("SKIP", label, f"tier {test_tier}: not in a {run_tier} run"))
                continue
            reason = reasons.get(test.rsplit("::", 1)[-1], "")
            if not reason.startswith("live:"):
                results.append(("SKIP", label, f"not a live gate: {reason or 'unknown ignore reason'}"))
                continue
            absent = [
                name for name in ENV_NAME.findall(reason.split(";", 1)[0])
                if not env.get(name) or not Path(env[name]).exists()
            ]
            if absent:
                results.append(("SKIP", label, "missing " + ", ".join(absent)))
                continue
            log = log_dir / f"{binary['name']}.{test.replace('::', '.')}.log"
            marker = log.with_suffix(".cap")
            command = [str(GPU_RUN), "--", *memory_cap.command(
                held_by, args.memory_max, args.timeout, KILL_AFTER,
                [binary["path"], test, "--exact", "--include-ignored", "--nocapture", "--test-threads=1"],
                marker, verbose=True)]
            print(f"RUN  {label}", flush=True)
            test_env = dict(env, CARGO_MANIFEST_DIR=binary["package"])
            if "CUGEO_GEOMETRY_CUDF_EXTRACTION_READBACKS" in reason:
                test_env["LD_PRELOAD"] = ":".join(filter(None, (
                    env["CUGEO_GEOMETRY_CUDF_EXTRACTION_READBACKS"], env.get("LD_PRELOAD"))))
            with log.open("w") as stream:
                completed = subprocess.run(
                    command, cwd=binary["package"], env=test_env,
                    stdout=stream, stderr=subprocess.STDOUT, check=False,
                )
            text = log.read_text(errors="replace")
            lines = text.splitlines()
            prefix = f"test {test} ... "
            skipped = [line for line in lines if SKIP_LINE.match(line.removeprefix(prefix))]
            if completed.returncode == 0 and "test result: ok. 1 passed" in text:
                results.append(("SKIP", label, skipped[0]) if skipped else ("PASS", label, ""))
            elif "timeout: sending signal" in text:
                # timeout --verbose reports only when it fires itself.
                results.append(("FAIL", label, f"timeout after {args.timeout}s; log {log}"))
            elif not marker.exists():
                results.append(("FAIL", label, f"the test did not start under its {args.memory_max} host-memory cap "
                                               f"(exit {completed.returncode}); log {log}"))
            elif memory_cap.exit_signal(completed.returncode) is not None:
                number = memory_cap.exit_signal(completed.returncode)
                killed = {"cap": f"OOM kill under the {args.memory_max} host-memory cap",
                          "outside": "OOM kill from outside the cap"}.get(memory_cap.cause(completed.returncode, marker),
                                                                           f"killed by signal {number}; cause unknown")
                results.append(("FAIL", label, f"{killed} (exit {completed.returncode}); log {log}"))
            else:
                results.append(("FAIL", label, f"exit {completed.returncode}; log {log}"))
            print(f"{results[-1][0]} {label}", flush=True)

    for label, (scale, test_tier) in DIFFERENTIAL_SCALES.items():
        if args.filter not in label:
            continue
        if not tiers.runs(test_tier, run_tier):
            results.append(("SKIP", label, f"tier {test_tier}: not in a {run_tier} run"))
            continue
        results.append(differential(label, scale, geometry_query, env, args, log_dir, run_tier))
        print(f"{results[-1][0]} {label}", flush=True)

    print("\n== live test summary ==")
    for status, label, detail in results:
        if status != "PASS":
            print(f"{status} {label}: {detail}")
    counts = {status: sum(1 for item in results if item[0] == status) for status in ("PASS", "FAIL", "SKIP")}
    print(f"pass={counts['PASS']} fail={counts['FAIL']} skip={counts['SKIP']} logs={log_dir}")
    (log_dir / "summary.json").write_text(
        json.dumps([dict(status=s, test=t, detail=d, tier=listed[t]) for s, t, d in results],
                   indent=2) + "\n"
    )
    return 1 if counts["FAIL"] or not results else 0


if __name__ == "__main__":
    sys.exit(main())

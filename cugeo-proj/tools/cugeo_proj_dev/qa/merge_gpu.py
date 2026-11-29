# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run required native, CUDA Python and matched-PROJ merge checks under caller GPU admission.

Builds in <build-dir>/proj-gpu and writes raw logs, JUnit and identity under
<log-dir>/proj-gpu-evidence. Any unavailable, incomplete or unrecognized required
result fails. --nightly includes published grids, the candidate-grid guard and
Compute Sanitizer. The retained DEM test is on demand. All other Python tests run.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from ..paths import ROOT
from ..build.contract import cuda_environment
from .verify import PROJ_ORACLE_TESTS, _PROJ_VERSIONS, _cuda_reason

DEFERRED_TESTS = ("python_tests/test_real_vertical_grids.py", "python_tests/test_utm_retained.py")
NIGHTLY_GRID_GUARD = (
    "python_tests/test_plan_per_point.py::TestPlanPerPoint::"
    "test_candidates_needing_absent_grids_are_untested"
)
sys.path.insert(0, str(ROOT.parent / "tools"))
from gpu_results import Run, require_completion, python_results, record_sources, native_identities, completion_counts


def oracle_selection() -> list[str]:
    return [*PROJ_ORACLE_TESTS, f"--deselect={NIGHTLY_GRID_GUARD}"]


def native_results(directory: Path) -> list[tuple[str, str]]:
    """Grade every executable the native runner selected; return name and failure reason."""
    expected = (directory / "expected.txt").read_text().splitlines()
    rows = [line.split("\t") for line in (directory / "results.tsv").read_text().splitlines()]
    if (not expected or len(set(expected)) != len(expected)
            or any(not re.fullmatch(r"[A-Za-z0-9_:]+", name) for name in expected)
            or any(len(row) != 2 or not row[1].isdigit() for row in rows)
            or len({row[0] for row in rows}) != len(rows)
            or {row[0] for row in rows} - set(expected)):
        raise ValueError("empty, duplicate or unknown native selection/result")
    statuses = dict(rows)
    results = []
    for name in expected:
        log = directory / f"{name}.log"
        output = log.read_text() if log.is_file() else ""
        if name.startswith("cuda::") or name.startswith("ffi::"):
            marker = r"^test result: ok\. 1 passed;"
        elif name == "cugeo_proj_convergence_gpu_tests":
            marker = r"^[1-9][0-9]* successful, [1-9][0-9]* rejected host/CUDA PROJ "
        elif name == "cugeo_proj_utm_domain":
            marker = r"^surface=[0-9]+ compared=[1-9][0-9]* "
        else:
            marker = r"\bPASS\b"
        reason = ""
        if statuses.get(name) != "0":
            reason = f"native exit {statuses.get(name, 'missing')}; see {log.name}"
        elif re.search(r"^(UNTESTED|SKIP|FAIL)(:|\s)", output, re.MULTILINE):
            reason = f"native partial or failed result; see {log.name}"
        elif not re.search(marker, output, re.MULTILINE):
            reason = f"missing or unknown live result; see {log.name}"
        results.append((name, reason))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--nightly", action="store_true")
    args = parser.parse_args()
    suite = "proj-nightly" if args.nightly else "proj-gpu"
    target = args.build.resolve() / suite
    logs = args.logs.resolve() / f"{suite}-evidence"
    shutil.rmtree(logs, ignore_errors=True)
    logs.mkdir(parents=True)
    target.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ("UV_PROJECT", "VIRTUAL_ENV", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "CUGEO_PROJ_GPU_LOG_DIR"):
        env.pop(key, None)
    env.update(CARGO_TARGET_DIR=str(target / "cargo"), UV_PROJECT_ENVIRONMENT=str(target / "venv"),
               PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT.parent / "tools"))), CUGEO_PROJ_REQUIRE_CUDA_TESTS="1", CUGEO_PROJ_REQUIRE_PROJ_ORACLE="1",
               PROJ_NETWORK="OFF", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    if args.nightly:
        env["CUGEO_GPU_RECORD_IDENTITIES"] = "1"
    run = Run(logs, env, root=ROOT, suite=suite)
    try:
        # A new run cannot read an earlier run's native observations or pytest outcomes.
        run.outcome("started", "checks have not completed", pending=True)
        admission = ROOT.parent / "cugeo-geometry/tools/gpu_run"
        subprocess.run([str(admission), "--held"], env=env, check=True)
        env.update(cuda_environment(env))
        device = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
            env=env, text=True).strip()
        arches = {row.split(",")[1].strip().replace(".", "") for row in device.splitlines()}
        arch = env.get("CUGEO_RUNNER_CUDA_ARCH") or next(iter(arches))
        if arches != {arch} or not arch.isdigit():
            raise ValueError(f"device architectures {arches} differ from selected {arch}")
        env["CUGEO_PROJ_CUDA_ARCHS"] = arch
        prefix = Path(env.get("CUGEO_PROJ_CI_PREFIX", "/opt/cugeo/proj-gpu"))
        if prefix.is_dir():
            env.update(PROJ_LIB_DIR=str(prefix / "lib"), PROJ_DATA=str(prefix / "share/proj"),
                       PROJ_DIR=str(prefix), PKG_CONFIG_PATH=str(prefix / "lib/pkgconfig"),
                       UV_NO_BINARY_PACKAGE="pyproj")
        toolkit = subprocess.check_output([env["CUDACXX"], "--version"], text=True)
        # The verification probe reads the process environment for CUDA selection.
        os.environ["CUDACXX"] = env["CUDACXX"]
        if reason := _cuda_reason():
            raise ValueError(reason)
        identity = {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "device": device, "toolkit": toolkit, "architecture": arch, "target": str(target),
            "deferred": list(DEFERRED_TESTS), "proj_lib_dir": env.get("PROJ_LIB_DIR"),
            "deferred_nodes": {} if args.nightly else {NIGHTLY_GRID_GUARD: "nightly"},
            "tier": "nightly" if args.nightly else "merge",
        }
        if args.nightly:
            identity["source_inputs_sha256"] = record_sources(logs, ROOT.parent, ["cugeo-proj", "tools/gpu_results.py"])
            identity["rustc"] = subprocess.check_output(["rustc", "-Vv"], cwd=ROOT, text=True)
        (logs / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        if args.nightly:
            env.setdefault("CUGEO_PROJ_RESOURCE_DIRECTORY", "/opt/cugeo/proj-grids")
            status = run.command("grid-identities", [sys.executable, "tools/cugeo_proj_dev/qa/grids.py", "check",
                env["CUGEO_PROJ_RESOURCE_DIRECTORY"]])
            run.outcome("grid-identities", "" if status == 0 else "required published grids unavailable or changed; see grid-identities.log")
        if not args.nightly:
            print(f"DEFER {NIGHTLY_GRID_GUARD} tier=nightly", flush=True)
        setup_status = run.command("python-setup", ["uv", "sync", "--locked", "--extra", "cu13", "--extra", "test",
                                                   "--no-install-project"])
        if not args.nightly:
            run.report.clear()
        else:
            run.outcome("started")
        run.report.set("name", suite)
        for name in ("native", "oracle-version", "python-cuda", "proj-oracle"):
            run.outcome(name, "required step has not completed", pending=True)
        run.outcome("python-setup", "required Python dependencies unavailable; see python-setup.log"
                    if setup_status else "")
        run.outcome("device")
        py = ["uv", "run", "--no-sync", "python"]
        env["CUGEO_PROJ_GPU_LOG_DIR"] = str(logs / "native")
        native_status = run.command("native", ["bash", "tools/test-gpu.sh"])
        try:
            for name, reason in native_results(logs / "native"):
                run.outcome(name, reason)
        except (OSError, ValueError) as error:
            run.outcome("native-results", str(error))
        run.outcome("native", "" if native_status == 0 else f"native runner exited {native_status}; see native.log")
        env.pop("CUGEO_PROJ_GPU_LOG_DIR", None)
        library = target / "cargo/debug/libcugeo_proj.so"
        env["CUGEO_PROJ_LIBRARY"] = str(library)
        version_path = logs / "oracle-version.json"
        probe = _PROJ_VERSIONS + '''
import pathlib, sys
from cugeo.proj import built_with_cuda
pathlib.Path(sys.argv[1]).write_text(json.dumps({"oracle": oracle, "runtime": runtime, "cuda": built_with_cuda()}))
'''
        status = run.command("oracle-version", [*py, "-c", probe, str(version_path)])
        try:
            versions = json.loads(version_path.read_text())
            if status or not versions["cuda"] or not versions["oracle"] or versions["oracle"] != versions["runtime"]:
                raise ValueError(f"runtime/PyPROJ versions differ or CUDA absent: {versions}")
            run.outcome("oracle-version")
        except (OSError, ValueError, KeyError) as error:
            run.outcome("oracle-version", str(error))
        counts_record = {}
        for name, selection in (
            ("python-cuda", ["python_tests", *(f"--ignore={p}" for p in (*PROJ_ORACLE_TESTS, *DEFERRED_TESTS))]),
            ("proj-oracle", list(PROJ_ORACLE_TESTS) if args.nightly else oracle_selection()),
            *(([("published-grids", ["python_tests/test_real_vertical_grids.py"])]) if args.nightly else []),
        ):
            junit = logs / f"{name}.junit.xml"
            completion = logs / f"{name}.json"
            env["CUGEO_GPU_PYTEST_RECORD"] = str(completion)
            status = run.command(name, [*py, "-m", "pytest", "-v", "-rs", "-p", "no:cacheprovider",
                                        "-p", "gpu_results",
                                        f"--junitxml={junit}", *selection])
            try:
                counts_record[name] = completion_counts(completion)
            except (OSError, ValueError, KeyError) as error:
                counts_record[name] = {"unavailable": str(error)}
            (logs / "counts.json").write_text(json.dumps(counts_record, indent=2) + "\n")
            try:
                counts = python_results(junit)
                require_completion(completion)
                print(f"{name}: {counts}", flush=True)
                run.outcome(name, "" if status == 0 else f"pytest exited {status}; see {name}.log")
            except (OSError, ValueError, KeyError, ET.ParseError) as error:
                run.outcome(name, str(error))
        if args.nightly:
            try:
                identity["native"] = native_identities([library], env, logs)
                (logs / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
            except (OSError, ValueError) as error:
                run.outcome("native-identities", str(error))
            sanitizer = env.get("COMPUTE_SANITIZER") or env.get("CUGEO_COMPUTE_SANITIZER") or str(Path(env["CUDACXX"]).parent / "compute-sanitizer")
            status = run.command("memcheck", [*py, "-m", "tools.cugeo_proj_dev.qa.memcheck",
                "--build-dir", str(target / "cargo/debug"), "--sanitizer", sanitizer,
                "--logs", str(logs / "memcheck")])
            run.outcome("memcheck", "" if status == 0 else f"memcheck exited {status}; see memcheck.log")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        run.outcome("setup", str(error))
    return 1 if run.report.findall("./testcase/failure") else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run reproducible local verification lanes without making release claims."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Sequence


from ..paths import ROOT
DEFAULT_RECORD = ROOT / ".local-evidence" / "verification.json"
PROJ_ORACLE_TESTS = (
    "python_tests/test_srid_routes.py",
    "python_tests/test_plan_per_point.py",
    "python_tests/test_utm_domain.py",
)
# Prints the PROJ release PyPROJ links, or null without PyPROJ, and the one the
# library runs.
_PROJ_VERSIONS = """
import json
from cugeo.proj import Resolution
try:
    import pyproj
    oracle = pyproj.proj_version_str
except ImportError:
    oracle = None
with Resolution.resolve("EPSG:4326", "EPSG:3857") as resolution:
    runtime = resolution.explain()["resolution"]["database"]["proj_version"]
print(json.dumps({"oracle": oracle, "runtime": runtime}))
"""


@dataclass
class Step:
    name: str
    command: list[str]
    status: str
    exit_code: int | None
    seconds: float
    reason: str | None = None


@dataclass
class Lane:
    name: str
    status: str
    steps: list[Step]
    reason: str | None = None


def _run_step(
    name: str,
    command: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    cwd: pathlib.Path = ROOT,
) -> Step:
    print(f"[{name}] {' '.join(command)}", flush=True)
    started = time.monotonic()
    result = subprocess.run(command, cwd=cwd, env=env, check=False)
    seconds = time.monotonic() - started
    status = "PASSED" if result.returncode == 0 else "FAILED"
    return Step(name, list(command), status, result.returncode, seconds)


def _lane_status(steps: list[Step]) -> str:
    """FAILED when a step fails, otherwise UNTESTED or PARTIAL when a step
    is, otherwise PASSED."""

    for status in ("FAILED", "UNTESTED", "PARTIAL"):
        if any(step.status == status for step in steps):
            return status
    return "PASSED"


def _oracle_python() -> pathlib.Path:
    return pathlib.Path(os.environ.get("CUGEO_PROJ_ORACLE_PYTHON", ROOT / ".venv/bin/python"))


def _proj_versions(python: pathlib.Path, library: str) -> dict[str, str | None]:
    result = subprocess.run(
        [str(python), "-c", _PROJ_VERSIONS],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT), "CUGEO_PROJ_LIBRARY": library},
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return json.loads(result.stdout)


def _proj_oracle_step(library: str, env: dict[str, str]) -> Step:
    """Run the PyPROJ-graded tests with the oracle required. They run under
    the interpreter CUGEO_PROJ_ORACLE_PYTHON names, by default the repository
    environment, and are UNTESTED when its PyPROJ is missing or links another
    PROJ release than the library."""

    python = _oracle_python()
    command = [str(python), "-m", "pytest", "-q", "-rs", *PROJ_ORACLE_TESTS]
    try:
        versions = _proj_versions(python, library)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        return Step("proj-oracle", command, "FAILED", None, 0.0, f"version probe failed: {error}")
    if versions["oracle"] != versions["runtime"]:
        oracle = (
            f"pyproj linking PROJ {versions['oracle']}" if versions["oracle"] else "no pyproj"
        )
        return Step(
            "proj-oracle",
            command,
            "UNTESTED",
            None,
            0.0,
            f"{python} has {oracle}, and the library runs PROJ {versions['runtime']}; "
            "set CUGEO_PROJ_ORACLE_PYTHON to an interpreter whose pyproj links that release",
        )
    return _run_step(
        "proj-oracle",
        command,
        env={
            **env,
            "PYTHONPATH": str(ROOT),
            "CUGEO_PROJ_LIBRARY": library,
            "CUGEO_PROJ_REQUIRE_PROJ_ORACLE": "1",
        },
    )


def host_lane() -> Lane:
    python = ROOT / ".venv/bin/python"
    if not python.is_file():
        return Lane(
            "host",
            "FAILED",
            [],
            "repository virtual environment is unavailable at .venv/bin/python",
        )
    with tempfile.TemporaryDirectory(prefix="cugeo-proj-refactor-host-", dir="/tmp") as target:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = target
        steps = [
            _run_step("rust-format", ["cargo", "fmt", "--all", "--check"]),
            _run_step(
                "rust-clippy",
                ["cargo", "clippy", "--all-targets", "--", "-D", "warnings"],
                env=env,
            ),
            _run_step("rust-test-clean", ["cargo", "test", "--locked"], env=env),
            _run_step("rust-build-host", ["cargo", "build", "--locked"], env=env),
            _run_step(
                "python-tests",
                [
                    str(python),
                    "-m",
                    "pytest",
                    "-q",
                    "-rs",
                    "python_tests",
                    *(f"--ignore={path}" for path in PROJ_ORACLE_TESTS),
                ],
                env={**env, "CUGEO_PROJ_LIBRARY": f"{target}/debug/libcugeo_proj.so"},
            ),
            _proj_oracle_step(f"{target}/debug/libcugeo_proj.so", env),
            _run_step("generated-files", [sys.executable, "tools/generate.py", "--check"]),
            _run_step(
                "implementation-qa",
                [sys.executable, "tools/qa_matrix.py", "--through", "implementation"],
            ),
            _run_step("native-host", ["./tools/test-native.sh"]),
        ]
    status = _lane_status(steps)
    reason = next((entry.reason for entry in steps if entry.status == status), None)
    return Lane("host", status, steps, reason)


def _cuda_reason() -> str | None:
    if not pathlib.Path(os.environ.get("CUDACXX", "/usr/local/cuda/bin/nvcc")).is_file():
        return "NVCC is unavailable"
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        if driver.cuInit(0) != 0:
            return "CUDA driver initialization failed"
        count = ctypes.c_int()
        if driver.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value < 1:
            return "no CUDA device is available"
    except OSError as exc:
        return f"CUDA driver is unavailable: {exc}"
    return None


def gpu_lane() -> Lane:
    if reason := _cuda_reason():
        return Lane("gpu", "UNTESTED", [], reason)
    step = _run_step("gpu-runtime", ["./tools/test-gpu.sh"])
    if step.exit_code == 77:
        step.status = "UNTESTED"
        step.reason = "GPU harness reported unavailable hardware"
        return Lane("gpu", "UNTESTED", [step], step.reason)
    library = str(ROOT / "target/debug/libcugeo_proj.so")
    env = {**os.environ, "CUGEO_PROJ_LIBRARY": library, "CUGEO_PROJ_REQUIRE_CUDA_TESTS": "1"}
    python_step = _run_step(
        "python-cuda-tests",
        [
            str(ROOT / ".venv/bin/python"),
            "-m",
            "pytest",
            "-q",
            "python_tests",
            *(f"--ignore={path}" for path in PROJ_ORACLE_TESTS),
        ],
        env=env,
    )
    oracle_step = _proj_oracle_step(library, env)
    steps = [step, python_step, oracle_step]
    if step.exit_code == 78:
        step.status = "PARTIAL"
        step.reason = "some GPU cases are UNTESTED on this machine; see the harness output"
    status = _lane_status(steps)
    reason = next((entry.reason for entry in steps if entry.status == status), None)
    return Lane("gpu", status, steps, reason)


def _usd_dependency_reason() -> str | None:
    lock = json.loads((ROOT / "integrations/usd/dependency-lock.json").read_text())
    exchange = lock["usd_exchange"]
    openusd = lock["openusd"]
    dependency_root = (
        ROOT
        / ".deps/usdex"
        / f"{exchange['version']}-{exchange['flavor']}-{openusd['version']}"
        / "staging/target-deps"
    )
    config = dependency_root / "usd-exchange/release/lib/cmake/usd-exchange/usd-exchange-config.cmake"
    if not config.is_file():
        return f"pinned OpenUSD Exchange dependencies are unavailable at {dependency_root}"
    return None


def usd_lane() -> Lane:
    if reason := _usd_dependency_reason():
        return Lane("usd", "UNTESTED", [], reason)
    with tempfile.TemporaryDirectory(prefix="cugeo-proj-refactor-usd-", dir="/tmp") as build:
        build_path = pathlib.Path(build)
        rust_target = build_path / "rust-target"
        rust_env = os.environ.copy()
        rust_env["CARGO_TARGET_DIR"] = str(rust_target)
        steps = [
            _run_step(
                "usd-rust-library",
                ["cargo", "build", "--locked", "--release"],
                env=rust_env,
            ),
            _run_step(
                "usd-configure",
                [
                    "cmake",
                    "-S",
                    "integrations/usd",
                    "-B",
                    build,
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DCUGEO_PROJ_USD_ENABLE_CUDA=OFF",
                    f"-DCUGEO_PROJ_LIBRARY={rust_target / 'release/libcugeo_proj.so'}",
                ],
            ),
            _run_step("usd-build", ["cmake", "--build", build, "--parallel"]),
            _run_step(
                "usd-tests",
                ["ctest", "--test-dir", build, "--output-on-failure"],
            ),
        ]
    return Lane("usd", _lane_status(steps), steps)


def packaging_lane() -> Lane:
    build_python = ROOT / ".venv/bin/python"
    if not build_python.is_file():
        return Lane(
            "packaging",
            "FAILED",
            [],
            "repository virtual environment is unavailable at .venv/bin/python",
        )
    with tempfile.TemporaryDirectory(prefix="cugeo-proj-refactor-package-", dir="/tmp") as temp:
        base = pathlib.Path(temp)
        wheel_dir = base / "wheel"
        egg_dir = base / "egg"
        build_dir = base / "build"
        bdist_dir = base / "bdist"
        venv = base / "venv"
        for directory in (wheel_dir, egg_dir, build_dir, bdist_dir):
            directory.mkdir()
        build_env = os.environ.copy()
        build_env["CARGO_TARGET_DIR"] = str(base / "cargo-target")
        build_env["CUGEO_PROJ_CARGO_OFFLINE"] = "1"
        steps = [
            _run_step(
                "package-build",
                [
                    str(build_python),
                    "setup.py",
                    "egg_info",
                    "--egg-base",
                    str(egg_dir),
                    "build",
                    "--build-base",
                    str(build_dir),
                    "bdist_wheel",
                    "--bdist-dir",
                    str(bdist_dir),
                    "--dist-dir",
                    str(wheel_dir),
                ],
                env=build_env,
            )
        ]
        if steps[-1].status == "FAILED":
            return Lane("packaging", "FAILED", steps)
        wheels = sorted(wheel_dir.glob("cugeo_proj-*.whl"))
        if len(wheels) != 1:
            return Lane("packaging", "FAILED", steps, f"expected one wheel, found {len(wheels)}")
        steps.append(
            _run_step(
                "package-venv",
                [sys.executable, "-m", "venv", str(venv)],
            )
        )
        if steps[-1].status == "PASSED":
            python = venv / "bin/python"
            source_site = pathlib.Path(
                subprocess.run(
                    [
                        str(build_python),
                        "-c",
                        "import site; print(site.getsitepackages()[0])",
                    ],
                    check=True,
                    text=True,
                    stdout=subprocess.PIPE,
                ).stdout.strip()
            )
            target_site = pathlib.Path(
                subprocess.run(
                    [
                        str(python),
                        "-c",
                        "import site; print(site.getsitepackages()[0])",
                    ],
                    check=True,
                    text=True,
                    stdout=subprocess.PIPE,
                ).stdout.strip()
            )
            dependency_started = time.monotonic()
            dependency_sources = [
                source_site / "numpy",
                source_site / "numpy.libs",
                *source_site.glob("numpy-*.dist-info"),
            ]
            dependency_status = "PASSED"
            dependency_reason = None
            try:
                for source in dependency_sources:
                    if source.exists():
                        shutil.copytree(source, target_site / source.name)
                subprocess.run(
                    [
                        str(python),
                        "-c",
                        "import numpy; assert int(numpy.__version__.split('.')[0]) >= 2",
                    ],
                    check=True,
                )
            except (OSError, subprocess.CalledProcessError) as exc:
                dependency_status = "FAILED"
                dependency_reason = str(exc)
            steps.append(
                Step(
                    "package-dependency",
                    ["stage", "numpy>=2", str(source_site), str(target_site)],
                    dependency_status,
                    0 if dependency_status == "PASSED" else 1,
                    time.monotonic() - dependency_started,
                    dependency_reason,
                )
            )
            pip = venv / "bin/pip"
            steps.extend(
                [
                    _run_step(
                        "package-install",
                        [str(pip), "install", "--no-deps", str(wheels[0])],
                    ),
                    _run_step("package-check", [str(pip), "check"]),
                    _run_step(
                        "package-smoke",
                        [
                            str(python),
                            "-c",
                            "import cugeo.proj; assert cugeo.proj.capabilities()['schema_version'] == 4",
                        ],
                        cwd=base,
                    ),
                ]
            )
    return Lane("packaging", _lane_status(steps), steps)


LANES = {
    "host": host_lane,
    "gpu": gpu_lane,
    "usd": usd_lane,
    "packaging": packaging_lane,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=(*LANES, "all"))
    parser.add_argument("--record", type=pathlib.Path, default=DEFAULT_RECORD)
    args = parser.parse_args()
    selected = list(LANES) if args.lane == "all" else [args.lane]
    lanes = [LANES[name]() for name in selected]
    payload = {
        "schema": "cugeo.proj.local-verification.v1",
        "release_evidence": False,
        "source_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout.strip(),
        "lanes": [asdict(lane) for lane in lanes],
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    for lane in lanes:
        suffix = f": {lane.reason}" if lane.reason else ""
        print(f"{lane.name.upper()}: {lane.status}{suffix}")
    print(f"record: {args.record}")
    if any(lane.status == "FAILED" for lane in lanes):
        return 1
    return 0 if all(lane.status == "PASSED" for lane in lanes) else 78


if __name__ == "__main__":
    raise SystemExit(main())

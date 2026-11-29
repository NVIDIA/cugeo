#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and grade Raster's merge or nightly GPU selection under caller admission.

test-gpu.sh --merge owns the ordered command plan. Rust inventories come from
libtest; Python selections and outcomes come from pytest. Empty, incomplete,
skipped, unknown or failing results fail. Logs, plans, JUnit and identities
survive failure. --nightly runs the complete architecture GPU owner, including
nvImageCodec and sanitizers; its caller holds exclusive GPU admission.
--append PLAN ARGS... writes the merge command plan; --run LOGS ARGS...
executes one nightly command with completion evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET

RASTER = Path(__file__).resolve().parents[1]
ROOT = RASTER.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "cugeo-proj"))
from gpu_results import Run, python_results, require_completion, file_identity, native_identities
from ci_gate import caller_env
from tools.cugeo_proj_dev.build.contract import cuda_environment, toolkit_version_from_nvcc_output

DEFERRED = {
    "nvImageCodec, Compute Sanitizer, full architecture sweep": "approved nightly tier; deferred, no scheduled GPU job",
    "JPEG2000 affine, Sentinel-2 L1B, mask and point-sampling qualifiers": "existing on-demand owners",
}

RPC_POINT_CLASSES = (
    "python_tests.test_rpc_transform_gpu.RpcDeviceTests",
    "python_tests.test_rpc_correction_gpu.CorrectedRpcDeviceTests",
)
RPC_PENDING_TESTS = {
    f"{owner}.{method}" for owner in RPC_POINT_CLASSES for method in (
        "test_retirement_keeps_complete_backings_until_completion",
        "test_warmed_large_dem_enqueue_returns_before_producer_release",
        "test_completed_dem_retirement_does_not_wait_for_next_producer",
    )
}


def rpc_pending_windows(output: str, *, require_observed: bool) -> dict[str, str]:
    """Require every point/correction window report; normal qualification proves all are pending."""
    observations = {}
    for line in output.splitlines():
        if not line.startswith("RPC pending window:"):
            continue
        row = json.loads(line.removeprefix("RPC pending window:"))
        if (not isinstance(row, dict) or set(row) != {"test", "window"}
                or not isinstance(row["test"], str) or row["test"] not in RPC_PENDING_TESTS
                or row["test"] in observations or row["window"] not in ("observed", "unavailable")):
            raise ValueError("duplicate or unknown RPC pending-window observation")
        observations[row["test"]] = row["window"]
    if set(observations) != RPC_PENDING_TESTS:
        raise ValueError("missing RPC pending-window observations")
    if require_observed and any(value != "observed" for value in observations.values()):
        raise ValueError("normal RPC qualification did not observe every pending ownership window")
    return observations


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rust_selection(output: str) -> list[str]:
    names = []
    for line in output.splitlines():
        if line.endswith(": test"):
            names.append(line.removesuffix(": test"))
        elif line and not re.fullmatch(r"\d+ tests?, \d+ benchmarks?", line):
            raise ValueError(f"unknown libtest inventory: {line!r}")
    if len(names) != len(set(names)):
        raise ValueError("duplicate libtest inventory")
    return names


def rust_completion(output: str, expected: list[str], record: Path | None = None, status: int = 0) -> None:
    rows = []
    for line in output.splitlines():
        match = re.fullmatch(r"(ok|failed|ignored|ignored: .+) (\S+)", line)
        if match is None:
            raise ValueError(f"unknown libtest result: {line!r}")
        value, name = match.groups()
        value = value.split(": ", 1)[0]
        rows.append((name, value))
    passed = [name for name, value in rows if value == "ok"]
    if record is not None:
        record.write_text(json.dumps({"selected": expected,
            "outcomes": {name: {"ok": "passed", "failed": "failed", "ignored": "skipped"}[value]
                         for name, value in rows if name in expected}, "exit": status}) + "\n")
        require_completion(record)
    if (not expected or len(passed) != len(set(passed)) or set(passed) != set(expected)
            or status != 0 or any(value == "failed" for _, value in rows)):
        raise ValueError("empty, partial, skipped or failed libtest run")


def command_environment(argv: list[str], env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    selected = dict(env)
    if argv[0] == "env":
        argv = argv[1:]
        while argv and "=" in argv[0]:
            key, value = argv.pop(0).split("=", 1)
            selected[key] = value
    if not argv:
        raise ValueError("empty merge command")
    return argv, selected


def execute_plan(run: Run, plan: Path) -> None:
    commands = [json.loads(line) for line in plan.read_text().splitlines()]
    if (not commands or any(not isinstance(argv, list) or not argv or not argv[0]
            or any(not isinstance(arg, str) for arg in argv) for argv in commands)):
        raise ValueError("empty or invalid merge command plan")
    for index, command in enumerate(commands):
        name = f"step-{index:02d}"
        run.outcome(name, "selected command has not completed", pending=True)
    for index, command in enumerate(commands):
        execute_command(run, f"step-{index:02d}", command)


def execute_command(run: Run, name: str, command: list[str]) -> int:
    (run.logs / f"{name}.json").unlink(missing_ok=True)
    (run.logs / f"{name}.pending-windows.json").unlink(missing_ok=True)
    argv, env = command_environment(command, run.env)
    def invoke(argv):
        timeout = int(env.get("CUGEO_RASTER_GPU_RUNTIME_TIMEOUT", "120"))
        if env.get("CUGEO_GPU_RECORD_IDENTITIES") == "1":
            return run.command(name, ["timeout", "--signal=TERM", "--kill-after=5s", f"{timeout}s", *prefix, *argv], env=env)
        return run.command(name, [*prefix, *argv], env=env, timeout=timeout)
    status = 1
    try:
        prefix = []
        if Path(argv[0]).name == "compute-sanitizer":
            try:
                offset = next(i for i, arg in enumerate(argv[1:], 1)
                              if arg == "env" or re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", Path(arg).name) or "/debug/deps/" in arg)
            except StopIteration:
                raise ValueError("unknown sanitizer command")
            prefix, argv = argv[:offset], argv[offset:]
            argv, env = command_environment(argv, env)
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "tools"), env.get("PYTHONPATH", "")))
        if env.get("CUGEO_GPU_RECORD_IDENTITIES") == "1":
            executable = shutil.which(argv[0], path=env.get("PATH"))
            if not executable:
                raise ValueError(f"selected executable unavailable: {argv[0]}")
            identity = {"executable": file_identity(Path(executable))}
            if not Path(argv[0]).name.startswith(("python", "cargo")):
                identity["native"] = native_identities([Path(executable)], env, run.logs)
            (run.logs / f"{name}.identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        python_module = "-m" in argv and Path(argv[0]).name.startswith("python")
        if python_module:
            offset = argv.index("-m")
            module = argv[offset + 1]
            selectors = argv[offset + 2:] if module == "unittest" else [module]
            selectors = [arg for arg in selectors if arg not in ("-v", "-q")]
            rpc_points = any(selector == owner.rsplit(".", 1)[0] or selector == owner
                             or selector.startswith(owner + ".")
                             for selector in selectors for owner in RPC_POINT_CLASSES)
            converted = []
            for selector in selectors:
                package, module, *node = selector.split(".")
                converted.append(f"{package}/{module}.py" + "".join(f"::{part}" for part in node))
            selectors = converted
            junit, completion = run.logs / f"{name}.junit.xml", run.logs / f"{name}.json"
            env["CUGEO_GPU_PYTEST_RECORD"] = str(completion)
            capture = ["-s"] if rpc_points else []
            status = invoke([argv[0], "-m", "pytest", "-v", "-rs", *capture, "-p", "no:cacheprovider",
                                        "-p", "gpu_results", f"--junitxml={junit}", *selectors])
            python_results(junit)
            require_completion(completion)
            if rpc_points:
                observations = rpc_pending_windows((run.logs / f"{name}.log").read_text(),
                                                   require_observed=not prefix)
                (run.logs / f"{name}.pending-windows.json").write_text(
                    json.dumps({"required": "observed" if not prefix else "reported",
                                "observations": observations}, indent=2) + "\n")
        elif Path(argv[0]).name == "cargo" or "/debug/deps/" in argv[0]:
            inventory = [*argv, "--list", "--format", "terse"]
            listed = subprocess.run(inventory, cwd=run.root, env=env, capture_output=True, text=True, check=True)
            (run.logs / f"{name}.listing.log").write_text(listed.stdout + listed.stderr)
            expected = rust_selection(listed.stdout)
            if "--ignored" not in argv and "--include-ignored" not in argv:
                ignored = subprocess.check_output([*inventory, "--ignored"], cwd=run.root, env=env, text=True)
                expected = [test for test in expected if test not in rust_selection(ignored)]
            (run.logs / f"{name}.selected.json").write_text(json.dumps(expected) + "\n")
            result_log = run.logs / f"{name}.libtest.log"
            # Child libtest processes can inherit stdout; this file belongs to the selected parent.
            result_log.unlink(missing_ok=True)
            status = invoke([*argv, "--nocapture", "--logfile", str(result_log)])
            rust_completion(result_log.read_text(), expected,
                            run.logs / f"{name}.json", status)
        else:
            status = invoke(argv)
            output = (run.logs / f"{name}.log").read_text()
            if Path(argv[0]).name == "masks-cuda-runtime":
                marker = r"^PASS public C/C\+\+ mask lifecycle"
            elif "test-reflectance-upload.py" in " ".join(argv):
                marker = r"^upload completion: [1-9][0-9]* cases passed$"
            elif "layout-gpu-smoke" in argv[0]:
                marker = r"^cugeo-raster CUDA layout C\+\+ RAII smoke passed$"
            elif "nvimagecodec-scalar" in argv[0]:
                marker = r"PASS exact native TIFF agreement"
            elif "jpeg2000-affine-runtime" in argv[0]:
                marker = r"^same-stream JPEG2000 affine synthetic runtime passed$"
            elif "gpu-smoke" in argv[0]:
                marker = r"^cugeo-raster GPU smoke passed$"
            else:
                raise ValueError(f"unknown native merge command: {argv}")
            if not re.search(marker, output, re.M) or re.search(r"^(SKIP|UNTESTED|FAIL)\b", output, re.M):
                raise ValueError("native result missing, skipped or invalid")
        if status:
            raise ValueError(f"command exited {status}")
        run.outcome(name)
    except (OSError, ValueError, KeyError, ET.ParseError, subprocess.CalledProcessError) as error:
        run.outcome(name, str(error))
    if not (run.logs / f"{name}.json").exists():
        (run.logs / f"{name}.json").write_text(json.dumps({"selected": [" ".join(command)],
            "outcomes": {" ".join(command): "passed" if not run.report.findall("./testcase/failure") else "failed"},
            "exit": status}) + "\n")
    return status


def main(build: Path, log_root: Path, *, nightly: bool = False) -> int:
    suite = "raster-nightly" if nightly else "raster-gpu"
    target, logs = build.resolve() / suite, log_root.resolve() / f"{suite}-evidence"
    # A reused artifact directory must not satisfy a fresh attempt.
    if logs.exists():
        raise ValueError(f"evidence directory already exists: {logs}; select a fresh log directory")
    logs.mkdir(parents=True)
    target.mkdir(parents=True, exist_ok=True)
    env = caller_env(os.environ)
    for key in ("UV_PROJECT", "VIRTUAL_ENV", "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "CUGEO_PROJ_ROOT",
                "CUGEO_PROJ_LIBRARY", "CUGEO_RASTER_LIBRARY", "RMM_ROOT"):
        env.pop(key, None)
    for key in list(env):
        if key.startswith("CUGEO_PROJ_PREBUILT_"):
            env.pop(key)
    env.update(PYTHONPATH=os.pathsep.join((str(RASTER), str(ROOT / "tools"))),
               PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PROJ_NETWORK="OFF")
    if nightly:
        env["CUGEO_GPU_RECORD_IDENTITIES"] = "1"
    run = Run(logs, env, root=RASTER, suite=suite)
    run.outcome("required-selection", "merge selection has not completed", pending=True)
    try:
        base = shutil.which(env.get("PYTHON", "python3"), path=env.get("PATH"))
        if not base:
            raise ValueError("missing capability: caller Python unavailable")
        if run.command("python-caller", [base, "-c",
                "import json, sys; print(json.dumps({'executable': sys.executable, 'prefix': sys.prefix}))"]):
            raise ValueError("caller Python failed; see python-caller.log")
        (logs / "python-caller.json").write_text(json.dumps({
            "tool": sys.executable, "base": json.loads((logs / "python-caller.log").read_text()),
        }) + "\n")
        run.outcome("python-caller")
        subprocess.run([str(ROOT / "cugeo-geometry/tools/gpu_run"), "--held"], env=env, check=True)
        env.update(cuda_environment(env))
        env["CUDA_HOME"] = env["CUDA_PATH"]
        env.setdefault("CUGEO_RASTER_CUDART", "libcudart.so")
        device = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap,driver_version,uuid",
                                          "--format=csv,noheader"], text=True, env=env).strip()
        arches = {row.split(",")[0].strip().replace(".", "") for row in device.splitlines()}
        arch = env.get("CUGEO_RUNNER_CUDA_ARCH") or next(iter(arches))
        if arches != {arch} or not arch.isdigit():
            raise ValueError(f"device capabilities {arches} differ from selected {arch}")
        env.update(CUGEO_PROJ_CUDA_ARCHS=arch, CUGEO_RASTER_CUDA_ARCHS=arch,
                   CUOBJDUMP=str(Path(env["CUDACXX"]).parent / "cuobjdump"))
        identity = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "device": device, "architecture": arch, "deferred": {} if nightly else DEFERRED, "tier": "nightly" if nightly else "merge",
                    "toolkit": subprocess.check_output([env["CUDACXX"], "--version"], text=True),
                    "rustc": subprocess.check_output(["rustc", "-Vv"], cwd=RASTER, text=True),
                    "inputs": {path: sha(ROOT / path) for path in (
                        "cugeo-proj/Cargo.lock", "cugeo-proj/uv.lock", "cugeo-raster/Cargo.lock", "cugeo-raster/uv.lock",
                        "cugeo-raster/config/production-build.txt")}}
        source_files = subprocess.check_output([
            "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
            "cugeo-proj", "cugeo-raster", "tools/gpu_results.py",
        ], cwd=ROOT).decode().split("\0")
        sources = {name: sha(ROOT / name) for name in sorted(set(source_files) - {""})}
        source_record = logs / "source-inputs.json"
        source_record.write_text(json.dumps(sources, indent=2) + "\n")
        identity["source_inputs_sha256"] = sha(source_record)
        (logs / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        proj_target = target / "proj"
        env["CARGO_TARGET_DIR"] = str(proj_target)
        if run.command("proj-build", ["cargo", "build", "--manifest-path", str(ROOT / "cugeo-proj/Cargo.toml"),
                                       "--locked", "--features", "cuda"]):
            raise ValueError("CUDA PROJ build failed; see proj-build.log")
        run.outcome("proj-build")
        library = proj_target / "debug/libcugeo_proj.so"
        env["CUGEO_PROJ_LIBRARY"] = str(library)
        if run.command("python-setup", [base, "tools/prepare-host-python.py", str(target / "python"), str(logs),
                "--cuda-major", str(toolkit_version_from_nvcc_output(identity["toolkit"])[0])]):
            raise ValueError("private Python provisioning failed; see python-setup.log")
        run.outcome("python-setup")
        python = str(target / "python/bin/python")
        reference = shutil.which(env.get("CUGEO_RASTER_RASTERIO_PYTHON", "/opt/cugeo/rasterio-reference/bin/python"),
                                 path=env.get("PATH"))
        env.update(PYTHON=python, CUGEO_RASTER_NATIVE_PYTHON=python, CUGEO_GDAL_REFERENCE_PYTHON=python,
                   PATH=str(target / "python/bin") + os.pathsep + env["PATH"])
        if not reference:
            raise ValueError("missing capability: set CUGEO_RASTER_RASTERIO_PYTHON to the pinned reference")
        prefix = subprocess.check_output([reference, "-I", "-c", "import sys; print(sys.prefix)"], text=True).strip()
        reference_owner = ROOT / "cugeo-geometry/tools/ci_image"
        if run.command("rasterio-reference", [reference, "-I", str(reference_owner / "raster-reference.py"),
                "check", str(reference_owner / "raster-reference.json"), prefix,
                str(RASTER / "docs/qualification-contract.md")]):
            raise ValueError("pinned Rasterio reference unavailable; see rasterio-reference.log")
        env["CUGEO_RASTER_RASTERIO_PYTHON"] = reference
        identity["rasterio_reference_sha256"] = sha(logs / "rasterio-reference.log")
        run.outcome("rasterio-reference")
        requirements = logs / "python-gpu.txt"
        cupy_requirements = logs / "python-cupy.txt"
        for name, argv in (
            ("gpu-export", ["uv", "export", "--locked", "--extra", "nvimagecodec" if nightly else "nvtiff", "--extra", "test", "--extra", "cuda",
                            "--no-default-groups", "--no-dev", "--no-emit-project", "--prune", "numpy",
                            "--prune", "cugeo-proj", "--output-file", str(requirements)]),
            ("gpu-install", ["uv", "pip", "install", "--python", python, "--no-deps", "--require-hashes", "-r", str(requirements)]),
            ("cupy-export", ["uv", "export", "--project", str(ROOT / "cugeo-proj"), "--locked", "--extra", "cu13",
                             "--no-default-groups", "--no-dev", "--no-emit-project", "--prune", "numpy",
                             "--prune", "cuda-pathfinder",
                             "--output-file", str(cupy_requirements)]),
            ("cupy-install", ["uv", "pip", "install", "--python", python, "--no-deps", "--require-hashes", "-r", str(cupy_requirements)]),
        ):
            if run.command(name, argv):
                raise ValueError(f"{name} failed; see {name}.log")
            run.outcome(name)
        probe = '''import ctypes as ct, importlib.metadata as m, json, os, pathlib, cupy
from osgeo import gdal
root = pathlib.Path(os.environ.get("NVTIFF_ROOT") or m.distribution("nvidia-nvtiff-cu13").locate_file("nvidia/nvtiff")).resolve()
sdk = ct.CDLL(str(root / "lib/libnvtiff.so.0"))
sdk.nvtiffGetProperty.argtypes = [ct.c_int, ct.POINTER(ct.c_int)]
sdk.nvtiffGetProperty.restype = ct.c_int
version = []
for property in range(3):
    value = ct.c_int()
    if sdk.nvtiffGetProperty(property, ct.byref(value)) != 0:
        raise RuntimeError("nvTIFF runtime version query failed")
    version.append(value.value)
print(json.dumps({"nvtiff_root": str(root), "nvtiff": m.version("nvidia-nvtiff-cu13"),
 "nvtiff_runtime": version, "cupy": cupy.__version__, "device_count": cupy.cuda.runtime.getDeviceCount(),
 "gdal": gdal.VersionInfo("RELEASE_NAME"), "cuda_python": m.version("cuda-python"),
 "nvcomp": m.version("nvidia-libnvcomp-cu13"), "cuda_pathfinder": m.version("cuda-pathfinder")}))
'''
        versions = json.loads(subprocess.check_output([python, "-c", probe], env=env, text=True))
        if versions["device_count"] < 1:
            raise ValueError("missing capability: CUDA device unavailable")
        versions["gdal_sdk"] = subprocess.check_output(["gdal-config", "--version"], env=env, text=True).strip()
        if versions["gdal_sdk"] != versions["gdal"]:
            raise ValueError(f"GDAL SDK/runtime versions differ: {versions}")
        env["NVTIFF_ROOT"] = env.get("NVTIFF_ROOT") or versions["nvtiff_root"]
        sdk = Path(env["NVTIFF_ROOT"])
        identity["nvtiff_sdk"] = {str(path): sha(path) for path in
                                   (sdk / "include/nvtiff.h", sdk / "lib/libnvtiff.so.0")}
        identity.update(versions=versions, proj={"path": str(library), "sha256": sha(library)})
        (logs / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        cached_fixture = Path("/opt/cugeo/fixtures/cugeo-raster/sentinel2_bgr_10m_1001x1001.tif")
        fixture_destination = RASTER / "tests/data/sentinel2_bgr_10m_1001x1001.tif"
        if nightly and cached_fixture.is_file() and not fixture_destination.exists():
            shutil.copyfile(cached_fixture, fixture_destination)
        if run.command("fixture", ["bash", "scripts/fetch_test_fixture.sh"]):
            raise ValueError("required fixture unavailable; see fixture.log")
        fixture = Path(env.get("CUGEO_RASTER_GPU_FIXTURE") or RASTER / "tests/data/sentinel2_bgr_10m_1001x1001.tif")
        identity["fixture"] = {"path": str(fixture), "sha256": sha(fixture)}
        run.outcome("fixture")
        (target / "tmp").mkdir(exist_ok=True)
        env.update(TMPDIR=str(target / "tmp"), CUGEO_RASTER_GPU_TARGET_DIR=str(target / "cargo"), CUGEO_RASTER_MERGE_LOG_DIR=str(logs),
                   CUGEO_RASTER_CUDA_INSPECTION_OUTPUT=str(logs / "cuda-artifacts.json"),
                   CUGEO_RASTER_GPU_FIXTURE=str(fixture), CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU="1")
        env.pop("CUGEO_RASTER_RUN_NVCOMP_GPU", None)
        if nightly:
            from importlib.util import module_from_spec, spec_from_file_location
            spec = spec_from_file_location("raster_nightly", RASTER / "tools/run-nightly-gpu.py")
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.run_architecture(run, target, identity)
        if run.command("build-selection", ["bash", "tools/test-gpu.sh", "--merge"]):
            raise ValueError("required builds/selection failed; see build-selection.log")
        plan = logs / "commands.jsonl"
        if (logs / "commands.sha256").read_text().strip() != sha(plan):
            raise ValueError("missing or incomplete command plan")
        compiled = [json.loads(line) for line in (logs / "cargo-artifacts.jsonl").read_text().splitlines()]
        executables = {row["executable"] for row in compiled
                       if row.get("reason") == "compiler-artifact" and row.get("executable")}
        for command in map(json.loads, plan.read_text().splitlines()):
            argv, _ = command_environment(command, env)
            if Path(argv[0]).is_absolute() and "gpu-smoke" in Path(argv[0]).name:
                executables.add(argv[0])
        identity["compiled_executables"] = {name: sha(Path(name)) for name in sorted(executables)}
        artifact = target / "cargo/debug/libcugeo_raster.so"
        identity["raster"] = {"path": str(artifact), "sha256": sha(artifact), "features": ["cuda", "nvtiff", "orthorect", "extension-sentinel2"]}
        capability_env = env | {"CUGEO_RASTER_LIBRARY": str(artifact), "LD_LIBRARY_PATH": os.pathsep.join((
            str(artifact.parent), str(sdk / "lib"), str(library.parent), env.get("LD_LIBRARY_PATH", "")))}
        package_env = {key: value for key, value in capability_env.items()
                       if not key.startswith("CUGEO_RASTER_BUILD_")}
        package_env.update(CUGEO_RASTER_PREBUILT_LIBRARY=str(artifact), CUGEO_RASTER_BUILD_CUDA="1",
                           CUGEO_RASTER_BUILD_NVTIFF="1", CUGEO_RASTER_BUILD_ORTHORECT="1",
                           CUGEO_RASTER_BUILD_EXTENSIONS="sentinel2")
        if run.command("python-package", ["uv", "pip", "install", "--python", python, "--no-deps",
                "--no-build-isolation", "--editable", str(RASTER)], env=package_env):
            raise ValueError("Raster Python package provisioning failed; see python-package.log")
        run.outcome("python-package")
        capabilities = json.loads(subprocess.check_output([python, "-c",
            "import json; from cugeo.raster.extensions.sentinel2 import surface_reflectance; "
            "from cugeo.raster.diagnostics import capabilities; print(json.dumps(capabilities()))"],
            env=capability_env, text=True))
        if (not all(capabilities.get(key) is True for key in ("cuda", "nvtiff", "device_read", "orthorect_cuda"))
                or capabilities.get("extensions", {}).get("sentinel2") is not True):
            raise ValueError(f"loaded Raster lacks required features: {capabilities}")
        identity["capabilities"] = capabilities
        dependencies = {}
        for name, binary in (("proj", library), ("raster", artifact), ("nvtiff", sdk / "lib/libnvtiff.so.0")):
            linked = subprocess.check_output(["ldd", str(binary)], env=capability_env, text=True)
            (logs / f"{name}.ldd.log").write_text(linked)
            if "not found" in linked:
                raise ValueError(f"missing native dependency; see {name}.ldd.log")
            dependencies.update({path: sha(Path(path)) for path in re.findall(r"=> (/\S+) \(", linked)})
        identity["native_dependencies"] = dependencies
        (logs / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
        run.outcome("build-selection")
        execute_plan(run, plan)
        failures = [case.get("name") for case in run.report
                    if case.get("name") != "required-selection" and case.find("failure") is not None]
        run.outcome("required-selection", f"failed or incomplete steps: {failures}" if failures else "")
    except (OSError, ValueError, KeyError, ET.ParseError, subprocess.CalledProcessError) as error:
        run.outcome("required-selection", str(error))
    return int(bool(run.report.findall("./testcase/failure")))


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "--append":
        with Path(sys.argv[2]).open("a") as output:
            output.write(json.dumps(sys.argv[3:]) + "\n")
    elif len(sys.argv) > 3 and sys.argv[1] == "--run":
        logs = Path(sys.argv[2]).resolve() / uuid.uuid4().hex
        logs.mkdir(parents=True)
        run = Run(logs, dict(os.environ), root=Path.cwd(), suite=f"raster-nightly-{logs.name}")
        status = execute_command(run, "runtime", sys.argv[3:])
        output = logs / "runtime.log"
        if output.exists():
            print(output.read_text(), end="", flush=True)
        sys.exit(status if status else int(bool(run.report.findall("./testcase/failure"))))
    elif len(sys.argv) == 4 and sys.argv[3] == "--nightly":
        sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2]), nightly=True))
    elif len(sys.argv) == 3:
        sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
    else:
        sys.exit("usage: run-merge-gpu.py BUILD LOGS | --append PLAN COMMAND...")

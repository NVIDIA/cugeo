#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Build and run registered documentation programs with isolated same-commit packages.

Run with the locked docs environment (docs/site/README.md). Host mode explicitly
excludes GPU cases. GPU mode requires every selected case; skips fail the run.
Only this command writes build.json, after successful setup. Reuse verifies its
commit, features, package inventory and native artifact digests before execution.
Exit 0 requires every selected case to pass; 1 means a failed or skipped case;
2 means unreadable inputs or invalid selection. GPU admission waits outside the
execution timeout. Host mode records its exclusion of GPU work in results.json.
Cases whose registry entry names the same `build` share one build directory.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import doctest
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

from ci_gate import CLEAN_ENV, ci_root, locked
import proj_install

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "tools/docs_examples.json"
STATUS_LABELS = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}
RASTER_CUDA_FEATURES = ("cuda", "nvtiff", "nvcomp", "orthorect")


def build_features(library: str, gpu: bool) -> str:
    if library == "raster" and gpu:
        return ",".join(RASTER_CUDA_FEATURES)
    return "cuda13" if library == "proj" and gpu else "default"


def package_profile(library: str, libraries: list[str], gpu: bool, commit: str) -> dict:
    extras = (["test", "cu13"] if gpu else ["test"]) if library == "proj" else []
    if library == "raster" and gpu:
        extras = ["cuda", "nvtiff"]
    groups = ["docs", "cudf"] if library == "geometry" else []
    if library == "geometry":
        extras = ["geopandas"]
    if library == "proj" and "geometry" in libraries:
        extras.append("arrow")
    return {"commit": commit, "source": f"cugeo-{library}",
            "features": build_features(library, gpu), "extras": extras, "groups": groups}


def cache_profile(libraries: list[str], gpu: bool) -> str:
    profile = {name: package_profile(name, libraries, gpu, "") for name in libraries}
    return hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_registry(path: Path) -> dict:
    data = json.loads(path.read_text())
    cases = data["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("registry needs nonempty, unique cases")
    for case in cases:
        if not isinstance(case["id"], str) or not case["id"] or Path(case["id"]).name != case["id"] \
                or case["id"] in (".", ".."):
            raise ValueError("case id must be one nonempty filename")
        libraries = case["libraries"]
        if (not isinstance(libraries, list) or not libraries
                or any(name not in ("geometry", "proj", "raster") for name in libraries)
                or len(set(libraries)) != len(libraries) or type(case["gpu"]) is not bool):
            raise ValueError(f"invalid case {case}")
        if case["gpu"] and "raster" in libraries and "proj" not in libraries:
            raise ValueError("a CUDA raster case needs the CUDA proj package it loads")
        if type(case.get("stdout_ellipsis", False)) is not bool or (
                case.get("stdout_ellipsis") and (not isinstance(case.get("stdout"), str) or not case["stdout"].strip(". \n"))):
            raise ValueError("ellipsis comparison requires a nonempty expected output")
        if case.get("kind", "program") not in ("program", "sphinx") or (
                case.get("kind") == "sphinx" and (not isinstance(case.get("group"), str)
                                                  or not case["group"] or case["args"])):
            raise ValueError("unknown execution kind or missing Sphinx group")
        shared = case.get("build", case["id"])
        if not isinstance(shared, str) or not shared or Path(shared).name != shared or shared in (".", ".."):
            raise ValueError("build must be one nonempty filename")
        if shared != case["id"] and any(
                other["id"] == shared or (other.get("build", other["id"]) == shared
                                          and (other["libraries"], other["gpu"]) != (libraries, case["gpu"]))
                for other in cases):
            raise ValueError(f"build {shared} is another case or mixes package selections")
        for name in (case["source"], *case["inputs"]):
            if not (ROOT / name).resolve().is_relative_to(ROOT) or not (ROOT / name).is_file():
                raise ValueError(f"missing or foreign input: {name}")
    return data


def selection(cases: list[dict], mode: str, ids: list[str] | None) -> list[dict]:
    known = {case["id"] for case in cases}
    if ids is not None and (not ids or set(ids) - known):
        raise ValueError("empty or unknown selection")
    selected = [case for case in cases if (ids is None or case["id"] in ids)
                and (mode == "gpu" or not case["gpu"])]
    if not selected or (ids and set(ids) != {case["id"] for case in selected}):
        raise ValueError("empty selection or GPU case requested in explicit host mode")
    return selected


def command(argv: list[str], log: Path, env: dict, cwd: Path = ROOT) -> None:
    with log.open("a") as stream:
        stream.write(json.dumps(argv) + "\n")
        stream.flush()
        subprocess.run(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def packages(python: Path) -> list[dict]:
    return json.loads(subprocess.check_output(
        ["uv", "pip", "list", "--python", str(python), "--format", "json"], text=True))


def artifacts(directory: Path, source_packages: dict | None = None) -> dict[str, str]:
    found = {str(path.relative_to(directory)): digest(path) for path in directory.rglob("*")
             if path.is_file() and not path.is_symlink()
             and (".so" in path.suffixes or path.suffix == ".py" and "cugeo" in path.parts
                  or path.parent.name.endswith(".dist-info") and path.name in ("METADATA", "RECORD", "direct_url.json"))}
    for record in (source_packages or {}).values():
        found.update(record["artifacts"])
    if not found:
        raise ValueError(f"no native artifacts in {directory}")
    return found


def package_builds(python: Path, libraries: list[str], gpu: bool, commit: str,
                   current_source: bool = False) -> dict:
    code = """
import importlib.metadata as m, json, sys
data = {}
for library in sys.argv[1:]:
    distribution = m.distribution('cugeo-' + library)
    data[library] = dict(version=distribution.version,
        installed_from=json.loads(distribution.read_text('direct_url.json'))['url'],
        files=[str(distribution.locate_file(file).resolve()) for file in distribution.files
               if '.so' in file.suffixes or file.suffix == '.py'])
print(json.dumps(data))
"""
    try:
        installed = json.loads(subprocess.check_output([str(python), "-c", code, *libraries],
                                                      text=True, stderr=subprocess.PIPE))
    except subprocess.SubprocessError as error:
        raise ValueError(f"unavailable installed source packages: {libraries}") from error
    directory = python.parent.parent.resolve()
    records = {}
    for library, record in installed.items():
        files = [Path(name) for name in record.pop("files")]
        if not files or not any(".so" in path.suffixes for path in files):
            raise ValueError(f"missing installed native package: {library}")
        if current_source and record["installed_from"] != (ROOT / f"cugeo-{library}").as_uri():
            raise ValueError(f"package was not installed from this checkout: {library}")
        records[library] = package_profile(library, libraries, gpu, commit) | record | {
            "artifacts": {str(path.relative_to(directory)): digest(path) for path in files}}
    return records


def validate_build(saved: dict, libraries: list[str], gpu: bool, commit: str) -> None:
    expected = {"commit": commit, "libraries": {name: build_features(name, gpu) for name in libraries}}
    if any(saved["identity"][key] != value for key, value in expected.items()) or not saved["artifacts"]:
        raise ValueError("missing successful build identity")
    if set(saved["package_builds"]) != set(libraries):
        raise ValueError("missing or unexpected source package build")
    versions = {package["name"]: package["version"] for package in saved["packages"]}
    for library in libraries:
        record = saved["package_builds"][library]
        if (any(record[key] != value for key, value in package_profile(library, libraries, gpu, commit).items())
                or record["version"] != versions[f"cugeo-{library}"] or not record["artifacts"]
                or not any(".so" in Path(path).suffixes for path in record["artifacts"])
                or any(saved["artifacts"].get(path) != value for path, value in record["artifacts"].items())):
            raise ValueError(f"incomplete source package identity: {library}")
        if library == "proj" and gpu and not any(
                Path(path).name == f"libcugeo_proj_{build_features(library, gpu)}.so"
                for path in record["artifacts"]):
            raise ValueError("missing CUDA-enabled proj artifact")


NATIVE_TREES = (("cugeo-geometry-cuda-build", "cugeo-geometry/backends/cuda"),
                ("cugeo-geometry-cudf-build", "cugeo-geometry/backends/cudf"),
                ("cugeo-proj-package", "cugeo-proj"))


def invalidate_native_trees(directory: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cugeo-geometry/tools"))
    from membership.ctest import cmake_cache

    for tree, source_directory in NATIVE_TREES:
        cache = directory / "native" / tree / "CMakeCache.txt"
        if cache.is_file():
            source = cmake_cache(cache).get("CMAKE_HOME_DIRECTORY", "")
            if Path(source).resolve() != (ROOT / source_directory).resolve():
                shutil.rmtree(cache.parent)


def environment(directory: Path, libraries: list[str], gpu: bool, *, runtime: bool = False) -> dict:
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("CUGEO_PROJ_", "CUGEO_RASTER_", "CUGEO_GEOMETRY_CUDF_"))
           and key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CARGO_TARGET_DIR", "PYTHONOPTIMIZE")}
    env["CARGO_TARGET_DIR"] = str(directory / "target")
    if "proj" in libraries and gpu:
        env.update(CUGEO_PROJ_BUILD_CUDA="1", CUGEO_PROJ_CUDA_MAJOR="13")
    if runtime and "geometry" in libraries:
        env["CUGEO_GEOMETRY_CUDF_LIBRARY"] = str(directory / "native/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so")
        env["LD_LIBRARY_PATH"] = str(directory / "native/env/lib") + (
            os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env = {key: value for key, value in env.items() if not key.startswith("CUGEO_GPU_")}
    return env


def install_cuda_raster(directory: Path, python: Path, log: Path, env: dict, admitted: list[str]) -> None:
    """Build cugeo-raster with CUDA against the CUDA cugeo-proj already installed in the environment.

    The nvTIFF and nvCOMP wheels come from cugeo-raster's lock before the build,
    which reads their headers; the build follows cugeo-proj's checkout workflow.
    """
    requirements = directory / "raster-cuda-requirements.txt"
    command(["uv", "export", "--project", str(ROOT / "cugeo-raster"), "--locked", "--no-default-groups", "--no-dev",
             "--no-emit-project", "--no-hashes", "--format", "requirements-txt", "--prune", "cugeo-proj",
             "--prune", "numpy", *(arg for extra in package_profile("raster", ["raster"], True, "")["extras"]
                                   for arg in ("--extra", extra)),
             "--output-file", str(requirements)], log, env)
    command([*admitted, "uv", "pip", "install", "--python", str(python), "-r", str(requirements),
             *proj_install.ordinary_requirements("raster")], log, env)
    wheels = next((directory / "venv/lib").glob("python*/site-packages/nvidia"))
    build_env = env | {"NVTIFF_ROOT": str(wheels / "nvtiff"), "NVCOMP_ROOT": str(wheels / "libnvcomp")}
    for feature in RASTER_CUDA_FEATURES:
        build_env[f"CUGEO_RASTER_BUILD_{feature.upper()}"] = "1"
    command([sys.executable, str(ROOT / "tools/proj_install.py"), "check", str(python)], log, env)
    target = str(ROOT / "cugeo-raster")
    command([*admitted, *proj_install.install_command(str(python), target)[:-1],
             "--no-cache", "--reinstall-package", "cugeo-raster", target], log, build_env)
    probe = subprocess.run(
        [*admitted, str(python), "-c", "import json; from cugeo.raster.diagnostics import capabilities; "
         "print(json.dumps(capabilities()))"], env=environment(directory, ["raster", "proj"], True, runtime=True),
        capture_output=True, text=True)
    missing = missing_cuda_capabilities(json.loads(probe.stdout.splitlines()[-1])) if probe.returncode == 0 else None
    if missing is None or missing:
        raise ValueError(f"cugeo-raster lacks CUDA capabilities {missing}: {probe.stdout}{probe.stderr}")


def missing_cuda_capabilities(capabilities: dict) -> list[str]:
    """Names of the capabilities a CUDA Raster build must report that `capabilities()` does not report true."""
    return [name for name in ("cuda", "nvtiff", "nvcomp", "orthorect_cuda") if capabilities.get(name) is not True]


def build(directory: Path, libraries: list[str], gpu: bool, commit: str, reuse: bool, refresh: bool = False) -> dict:
    identity = {"commit": commit, "libraries": {name: build_features(name, gpu) for name in libraries},
                "machine": platform.machine()}
    stamp = directory / "build.json"
    python = directory / "venv/bin/python"
    if stamp.exists():
        saved = json.loads(stamp.read_text())
        validate_build(saved, libraries, gpu, saved["identity"]["commit"])
        installed = package_builds(python, libraries, gpu, saved["identity"]["commit"])
        if saved["artifacts"] != artifacts(directory / "venv", installed) or saved["packages"] != packages(python):
            raise ValueError(f"mismatched build identity: {stamp}; use a fresh output directory")
        if saved["package_builds"] != installed:
            raise ValueError(f"mismatched installed source packages: {stamp}")
        if "geometry" in libraries and saved["native"] != artifacts(directory / "native"):
            raise ValueError(f"mismatched geometry native artifacts: {stamp}")
        if saved["identity"] == identity:
            return saved
        if not refresh or reuse or saved["identity"] | {"commit": commit} != identity:
            raise ValueError(f"mismatched build identity: {stamp}; use a fresh output directory")
        stamp.unlink()
    if reuse:
        raise ValueError(f"missing build identity: {stamp}")
    directory.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    env = environment(directory, libraries, gpu)
    log = directory / "setup.log"
    if not python.is_file():
        command(["uv", "venv", "--python", "3.12", str(directory / "venv")], log, env)
    requirements = directory / "docs-requirements.txt"
    command(["uv", "export", "--project", str(ROOT / "cugeo-geometry"), "--locked", "--only-group", "docs",
             "--no-hashes", "--format", "requirements-txt", "--output-file", str(requirements)], log, env)
    command(["uv", "pip", "install", "--python", str(python), "-r", str(requirements)], log, env)
    if "geometry" in libraries:
        env["UV_PROJECT_ENVIRONMENT"] = str(directory / "venv")
        command(["uv", "sync", "--project", str(ROOT / "cugeo-geometry"), "--locked",
                 "--no-editable", "--reinstall-package", "cugeo-geometry",
                 "--no-default-groups", "--group", "docs", "--group", "cudf", "--extra", "geopandas"],
                log, env)
    install = ["uv", "pip", "install", "--python", str(python), "--no-cache"]
    cuda_raster = gpu and "raster" in libraries
    for library in libraries:
        if library == "geometry" or library == "raster" and cuda_raster:
            continue
        extras = package_profile(library, libraries, gpu, commit)["extras"]
        package = str(ROOT / f"cugeo-{library}") + ("[" + ",".join(extras) + "]" if extras else "")
        install += ["--reinstall-package", f"cugeo-{library}", package]
    admitted = [str(ROOT / "cugeo-geometry/tools/gpu_run"), "--"] if gpu else []
    if "--reinstall-package" in install:
        command([*admitted, *install], log, env)
    if cuda_raster:
        install_cuda_raster(directory, python, log, env, admitted)
    if "geometry" in libraries:
        invalidate_native_trees(directory)
        command([str(ROOT / "cugeo-geometry/tools/gpu_run"), "--",
                 *CLEAN_ENV, "bash", str(ROOT / "cugeo-geometry/tools/build_native.sh"),
                 "--prefix", str(directory / "native")], log, env)
    installed = package_builds(python, libraries, gpu, commit, current_source=True)
    saved = {"identity": identity, "artifacts": artifacts(directory / "venv", installed),
             "package_builds": installed,
             "packages": packages(python),
             "python": subprocess.check_output([str(python), "--version"], text=True).strip()}
    saved["uv"] = subprocess.check_output(["uv", "--version"], text=True).strip()
    saved["platform"] = platform.platform()
    saved["libc"] = platform.libc_ver()
    saved["caller_environment"] = {key: env[key] for key in ("CUDACXX", "CUDAHOSTCXX", "CC", "CXX", "RUSTC", "CARGO",
                            "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CMAKE_PREFIX_PATH", "LD_LIBRARY_PATH",
                            "CUGEO_RUNNER_JOB_CPUS") if key in env}
    saved["toolchain_queries"] = {}
    for tool in ("cargo", "rustc", "nvcc") if gpu else ("cargo", "rustc"):
        program = env.get({"cargo": "CARGO", "rustc": "RUSTC", "nvcc": "CUDACXX"}[tool]) or shutil.which(tool)
        if program:
            probe = subprocess.run([program, "--version"], cwd=ROOT / f"cugeo-{libraries[0]}", env=env,
                                   capture_output=True, text=True, check=False)
            saved["toolchain_queries"][tool] = {"program": program, "returncode": probe.returncode,
                                                "output": probe.stdout + probe.stderr}
    if "geometry" in libraries:
        saved["native"] = artifacts(directory / "native")
        saved["native_configuration"] = {path.name: path.read_text()
                                         for path in (directory / "native/logs").glob("*configure.log")}
    saved["setup_seconds"] = time.monotonic() - start
    validate_build(saved, libraries, gpu, commit)
    stamp.write_text(json.dumps(saved, indent=2) + "\n")
    return saved


def execute(case: dict, directory: Path, out: Path, commit: str, reuse: bool, refresh: bool = False) -> dict:
    start = time.monotonic()
    result = {"id": case["id"], "status": "failed", "gpu": case["gpu"], "execution_seconds": None,
              "args": case["args"], "kind": case.get("kind", "program"), "group": case.get("group"),
              "source": case["source"], "sha256": digest(ROOT / case["source"]),
              "inputs": {name: digest(ROOT / name) for name in case["inputs"]}}
    try:
        if case["gpu"]:
            if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
                result.update(status="skipped", reason="required CUDA GPU unavailable")
                return result
            if not shutil.which("nvidia-smi"):
                result.update(status="skipped", reason="required CUDA GPU telemetry unavailable")
                return result
            telemetry = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                        "--format=csv,noheader"], capture_output=True, text=True)
            result["gpu_identity"] = telemetry.stdout.strip()
            if telemetry.returncode or not telemetry.stdout.strip():
                result.update(status="skipped", reason="required CUDA GPU unavailable")
                return result
        result["build"] = build(directory, case["libraries"], case["gpu"], commit, reuse, refresh)
        result["build_directory"] = str(directory)
        result["setup_seconds"] = time.monotonic() - start
        if digest(ROOT / case["source"]) != result["sha256"]:
            raise ValueError("example source changed during setup")
        if {name: digest(ROOT / name) for name in case["inputs"]} != result["inputs"]:
            raise ValueError("example inputs changed during setup")
        env = environment(directory, case["libraries"], case["gpu"], runtime=True)
        argv = [str(directory / "venv/bin/python"), str(ROOT / case["source"]), *case["args"]]
        sphinx_out = out / case["id"]
        receipt = sphinx_out / "receipt.json"
        if case.get("kind") == "sphinx":
            receipt.unlink(missing_ok=True)
            argv = [str(directory / "venv/bin/python"), str(ROOT / "tools/docs_sphinx.py"),
                    "--page", case["source"], "--group", case["group"], "--out", str(sphinx_out)]
        if case["gpu"]:
            argv = [str(ROOT / "cugeo-geometry/tools/gpu_run"), "--timeout", "120", "--", *argv]
        result["command"] = argv
        execution = time.monotonic()
        cwd = ROOT / f"cugeo-{case['libraries'][0]}" if case.get("kind") == "sphinx" else ROOT
        done = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True,
                              timeout=None if case["gpu"] else 300)
        result["execution_seconds"] = time.monotonic() - execution
        (out / f"{case['id']}.log").write_text(done.stdout + done.stderr)
        result["returncode"] = done.returncode
        expected = case.get("stdout", f"PASS {case['id']}\n")
        recognized = done.stdout == expected
        if case.get("stdout_ellipsis"):
            recognized = doctest.OutputChecker().check_output(expected, done.stdout, doctest.ELLIPSIS)
        if case.get("kind") == "sphinx":
            result["sphinx"] = json.loads(receipt.read_text())
            native = result["sphinx"]
            recognized = (native["status"] == "passed" and native["returncode"] == 0
                          and native["page"] == case["source"] and native["group"] == case["group"]
                          and native["page_sha256"] == result["sha256"] and len(native["groups"]) == 1
                          and native["groups"][0]["status"] == "passed"
                          and native["groups"][0]["counts"]["tests"]["attempted"] > 0)
        unchanged = digest(ROOT / case["source"]) == result["sha256"] and {
            name: digest(ROOT / name) for name in case["inputs"]} == result["inputs"]
        if done.returncode == 0 and recognized and unchanged:
            result["status"] = "passed"
        else:
            result["reason"] = "failed program or unrecognized output"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        result["reason"] = str(error)
    finally:
        result["wall_seconds"] = time.monotonic() - start
        result.setdefault("setup_seconds", result["wall_seconds"] - (result["execution_seconds"] or 0))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("host", "gpu"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--ci-cache", action="store_true",
                        help="keep one managed profile per case under ci_gate's cache root; refresh changed commits")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / "results.json"
    target.unlink(missing_ok=True)
    try:
        data = read_registry(REGISTRY)
        cases = selection(data["cases"], args.mode, args.cases)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "cugeo-geometry", "cugeo-proj", "cugeo-raster"],
                       cwd=ROOT, check=True)
        untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "--",
                                             "cugeo-geometry", "cugeo-proj", "cugeo-raster"], cwd=ROOT, text=True)
        if untracked:
            raise ValueError("uncommitted library inputs: " + untracked)
        builds = (ci_root(os.environ) / "cache/docs-examples" if args.ci_cache else out / "builds").resolve()
        results = []
        with locked(builds.parent / "docs-examples.lock") if args.ci_cache else nullcontext():
            for case in cases:
                directory = builds / case.get("build", case["id"])
                if args.ci_cache:
                    directory /= cache_profile(case["libraries"], case["gpu"])
                result = execute(case, directory, out, commit, args.reuse, args.ci_cache)
                if args.ci_cache and not args.reuse and "build" in result:
                    for previous in directory.parent.iterdir():
                        if (previous != directory and re.fullmatch(r"[0-9a-f]{64}", previous.name)
                                and not previous.is_symlink() and previous.is_dir()):
                            shutil.rmtree(previous)
                if (directory / "setup.log").is_file():
                    shutil.copyfile(directory / "setup.log", out / f"{case['id']}-setup.log")
                if (directory / "native/logs").is_dir():
                    shutil.copytree(directory / "native/logs", out / f"{case['id']}-native-logs", dirs_exist_ok=True)
                (out / f"{case['id']}.json").write_text(json.dumps(result, indent=2) + "\n")
                results.append(result)
        selected = [case["id"] for case in cases]
        report = {"commit": commit, "mode": args.mode, "host_only": args.mode == "host",
                  "selected": selected, "cases": results}
        target.write_text(json.dumps(report, indent=2) + "\n")
        for result in results:
            label = STATUS_LABELS[result["status"]]
            print(f"{label} {result['id']}" + (f": {result['reason']}" if result.get("reason") else ""))
        complete = len(results) == len(selected) and {result["id"] for result in results} == set(selected)
        return 0 if complete and results and all(result["status"] == "passed" for result in results) else 1
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"docs_examples: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

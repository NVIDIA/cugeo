#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA source-install qualification with admitted installed-device reads."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def installed(stage: Path) -> None:
    subprocess.run([sys.executable, str(ROOT / "cugeo-geometry/tools/gpu_run"), "--held"], check=True)
    import cupy as cp
    import numpy as np
    import cugeo.proj
    import cugeo.raster
    from cugeo.raster.windows import Window

    identity = json.loads((stage / "identity.json").read_text())
    prefix = stage / "python"
    for module in (cugeo.raster, cugeo.proj, cp, np):
        if not Path(module.__file__).resolve().is_relative_to(prefix):
            raise RuntimeError(f"module outside the fresh environment: {module.__file__}")
    library = Path(cugeo.raster.__file__).with_name("libcugeo_raster.so")
    if sha256(library) != identity["native_sha256"]:
        raise RuntimeError("installed Raster library differs from the fresh wheel/build")
    capabilities = cugeo.raster.diagnostics.capabilities()
    for name in ("cuda", "nvtiff"):
        if capabilities.get(name) is not True:
            raise RuntimeError(f"installed artifact lacks native {name}: {capabilities}")
    if cugeo.proj.built_with_cuda() is not True:
        raise RuntimeError("installed Raster requires a CUDA-enabled cugeo-proj payload")
    oracle_path = stage / "source/cugeo-raster/tests/data/nvtiff_u16_c3_oracle_v1.json"
    oracle = json.loads(oracle_path.read_text())
    fixture = stage / "source/cugeo-raster" / oracle["fixture"]
    if sha256(fixture) != oracle["fixture_sha256"]:
        raise RuntimeError("fixture differs from the independent GDAL oracle")
    if not oracle["windows"]:
        raise RuntimeError("oracle contains no windows")
    checks = []
    with cp.cuda.Stream(non_blocking=True) as stream, cugeo.raster.open(fixture) as reader:
        for case in oracle["windows"]:
            with stream:
                pixels, receipt = reader.read(
                    window=Window(*case["window"]), stream=stream, return_receipt=True,
                )
            if not isinstance(pixels, cp.ndarray):
                raise RuntimeError("allocating read did not return CuPy output")
            if receipt.fallback or receipt.codec != "nvtiff" or receipt.output_residency != "cuda-device":
                raise RuntimeError(f"read did not execute direct CUDA TIFF: {receipt}")
            stream.synchronize()
            host = cp.asnumpy(pixels)
            expected_shape = (reader.count, case["window"][3], case["window"][2])
            if host.shape != expected_shape or host.dtype != np.dtype("uint16"):
                raise RuntimeError(f"unexpected output shape/dtype: {host.shape}, {host.dtype}")
            # The GDAL oracle stores tight little-endian BIP; Python exposes CHW.
            digest = hashlib.sha256(host.transpose(1, 2, 0).astype("<u2").tobytes()).hexdigest()
            if digest != case["sha256"]:
                raise RuntimeError(f"GDAL pixel mismatch for {case['name']}: {digest}")
            checks.append({"name": case["name"], "sha256": digest, "receipt": asdict(receipt)})
    identity.update(
        installed_library=str(library), capabilities=capabilities,
        proj_library=str(cugeo.proj.native_library_path()),
        proj_sha256=sha256(cugeo.proj.native_library_path()),
        versions={name: metadata.version(name) for name in (
            "cugeo-raster", "cugeo-proj", "cupy-cuda13x", "cuda-python",
            "nvidia-nvtiff-cu13", "nvidia-libnvcomp-cu13", "numpy", "affine",
        )},
        device=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode(),
        driver=cp.cuda.runtime.driverGetVersion(), runtime=cp.cuda.runtime.runtimeGetVersion(),
        fixture_sha256=sha256(fixture), oracle_sha256=sha256(oracle_path),
        checks=checks, status="passed",
    )
    (stage / "result.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(f"PASS installed CUDA source artifact: {len(checks)} GDAL pixel windows; {library}")


def qualify(stage: Path) -> None:
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "cugeo-raster", "cugeo-proj"],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    stage.mkdir(parents=True)
    environment = {key: value for key, value in os.environ.items() if not (
        key.startswith(("CUGEO_RASTER_", "CUGEO_PROJ_")) or key in (
            "PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "CARGO_TARGET_DIR", "NVTIFF_ROOT",
        )
    )}
    environment["PYTHONNOUSERSITE"] = "1"
    for name in ("CUGEO_RASTER_CUDA_ARCHS", "CUGEO_PROJ_CUDA_ARCHS"):
        if arches := os.environ.get(name):
            environment[name] = arches

    def run(name: str, arguments: list[str], cwd: Path = stage) -> None:
        print(f"{name}: {' '.join(map(str, arguments))}", flush=True)
        with (stage / "commands.jsonl").open("a") as commands:
            commands.write(json.dumps({"name": name, "argv": arguments, "cwd": str(cwd)}) + "\n")
        with (stage / f"{name}.log").open("x") as log:
            result = subprocess.run(arguments, cwd=cwd, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{name} failed ({result.returncode}); see {stage / (name + '.log')}")

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    archive = stage / "source.tar"
    run("archive", ["git", "archive", "--format=tar", f"--output={archive}", revision,
                    "cugeo-raster", "cugeo-proj"], ROOT)
    source = stage / "source"
    source.mkdir()
    run("extract", ["tar", "-xf", str(archive), "-C", str(source)])
    python = str(stage / "python/bin/python")
    run("venv", ["uv", "venv", "--python", sys.executable, str(stage / "python")])
    run("build-dependencies", ["uv", "pip", "install", "--python", python, "setuptools>=68", "wheel"])
    environment.update(CARGO_TARGET_DIR=str(stage / "proj-target"),
                       CUGEO_PROJ_BUILD_CUDA="1", CUGEO_PROJ_CUDA_MAJOR="13")
    run("proj-install", ["uv", "pip", "install", "--python", python, "--no-build-isolation",
                         f"{source / 'cugeo-proj'}[cu13]"])
    raster = source / "cugeo-raster"
    project = tomllib.loads((raster / "pyproject.toml").read_text())["project"]
    requirements = [item for extra in ("cuda", "nvtiff") for item in project["optional-dependencies"][extra]]
    run("cuda-dependencies", ["uv", "pip", "install", "--python", python,
                              *[item for item in project["dependencies"] if not item.startswith("cugeo-proj")],
                              *requirements])
    sdk = subprocess.check_output([python, "-I", "-c",
        "from importlib.metadata import distribution; print(distribution('nvidia-nvtiff-cu13').locate_file('nvidia/nvtiff'))"],
        env=environment, text=True).strip()
    environment.update(CUGEO_RASTER_BUILD_CUDA="1", CUGEO_RASTER_BUILD_NVTIFF="1",
                       NVTIFF_ROOT=sdk, CARGO_TARGET_DIR=str(stage / "raster-target"))
    run("wheel-build", ["uv", "build", "--python", python, "--wheel", "--no-build-isolation",
                        "--out-dir", str(stage / "wheels"), str(raster)])
    wheels = list((stage / "wheels").glob("*.whl"))
    if len(wheels) != 1 or wheels[0].name.endswith("-any.whl"):
        raise RuntimeError(f"expected one native wheel: {wheels}")
    wheel = wheels[0]
    library = stage / "raster-target/release/libcugeo_raster.so"
    native_sha256 = sha256(library)
    with zipfile.ZipFile(wheel) as package:
        if hashlib.sha256(package.read("cugeo/raster/libcugeo_raster.so")).hexdigest() != native_sha256:
            raise RuntimeError("wheel library differs from the fresh native build")
    identity = {
        "revision": revision, "source_sha256": sha256(archive),
        "wheel": str(wheel), "wheel_sha256": sha256(wheel), "native_sha256": native_sha256,
        "build_environment": {key: value for key, value in environment.items() if
                              key.startswith(("CUGEO_RASTER_", "CUGEO_PROJ_"))
                              or key in ("CUDA_HOME", "CUDACXX", "NVTIFF_ROOT")},
    }
    (stage / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    run("wheel-install", ["uv", "pip", "install", "--python", python, f"{wheel}[cuda,nvtiff]"])
    run("fixture", ["bash", str(raster / "scripts/fetch_test_fixture.sh")])
    run("toolkit", [environment.get("CUDACXX", "nvcc"), "--version"])
    run("rustc", ["rustc", "-Vv"], raster)
    run("installed-smoke", [sys.executable, str(ROOT / "cugeo-geometry/tools/gpu_run"),
                            "--timeout", "300", "--", python, "-I",
                            str(Path(__file__).resolve()), "--installed", str(stage)])
    print((stage / "installed-smoke.log").read_text(), end="")
    print(f"evidence: {stage / 'result.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("evidence", type=Path, help="fresh directory; retained on success or failure")
    args = parser.parse_args()
    if args.installed:
        installed(args.evidence.resolve())
    else:
        qualify(args.evidence.resolve())


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _build(tmp_path: pathlib.Path, **environment: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for name in (
        "CUGEO_PROJ_BUILD_CUDA",
        "CUGEO_PROJ_CUDA_MAJOR",
        "CUGEO_PROJ_PREBUILT_CUDA12_LIBRARY",
        "CUGEO_PROJ_PREBUILT_CUDA13_LIBRARY",
        "CUGEO_PROJ_PREBUILT_LIBRARY",
    ):
        env.pop(name, None)
    env.update(environment)
    return subprocess.run(
        [
            sys.executable,
            "setup.py",
            "build",
            "--build-lib",
            str(tmp_path / "build"),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_cuda_source_build_requires_explicit_major(tmp_path: pathlib.Path) -> None:
    result = _build(tmp_path, CUGEO_PROJ_BUILD_CUDA="1")
    assert result.returncode != 0
    assert "CUGEO_PROJ_CUDA_MAJOR=12 or 13" in result.stderr


def test_cuda_major_without_cuda_build_is_rejected(tmp_path: pathlib.Path) -> None:
    result = _build(tmp_path, CUGEO_PROJ_CUDA_MAJOR="13")
    assert result.returncode != 0
    assert "CUGEO_PROJ_CUDA_MAJOR requires CUGEO_PROJ_BUILD_CUDA=1" in result.stderr


@pytest.mark.parametrize(("requested", "compiler"), [(12, 13), (13, 12)])
def test_cuda_source_build_rejects_compiler_major_mismatch(
    tmp_path: pathlib.Path, requested: int, compiler: int
) -> None:
    nvcc = tmp_path / "nvcc"
    compiled = tmp_path / "compilation-started"
    nvcc.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, sys\n"
        "if sys.argv[1:] == ['--version']:\n"
        f"    print('Cuda compilation tools, release {compiler}.0, V{compiler}.0.0')\n"
        "    sys.exit(0)\n"
        f"pathlib.Path({str(compiled)!r}).touch()\n"
        "sys.exit(86)\n"
    )
    nvcc.chmod(0o755)
    result = _build(
        tmp_path,
        CUGEO_PROJ_BUILD_CUDA="1",
        CUGEO_PROJ_CUDA_MAJOR=str(requested),
        CUGEO_PROJ_CUDA_ARCHS="89",
        CUDACXX=str(nvcc),
        CARGO_TARGET_DIR=str(tmp_path / "cargo"),
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert not compiled.exists(), result.stdout + result.stderr
    assert not (tmp_path / "build/cugeo/proj" / f"libcugeo_proj_cuda{requested}.so").exists()
    assert f"CUGEO_PROJ_CUDA_MAJOR={requested}" in result.stderr
    assert f"CUDA toolkit {compiler}.0" in result.stderr
    assert str(nvcc) in result.stderr


def test_release_assembly_rejects_partial_backend_set(tmp_path: pathlib.Path) -> None:
    fixture = pathlib.Path(__file__).resolve()
    result = _build(
        tmp_path,
        CUGEO_PROJ_PREBUILT_LIBRARY=str(fixture),
        CUGEO_PROJ_PREBUILT_CUDA13_LIBRARY=str(fixture),
    )
    assert result.returncode != 0
    assert "requires both CUDA majors" in result.stderr
    assert "CUGEO_PROJ_PREBUILT_CUDA12_LIBRARY" in result.stderr


def _payloads(tmp_path):
    from elf_payloads import shared_library

    driver = shared_library(tmp_path, "libcuda.so.1")
    host = shared_library(tmp_path, "host.so")
    payloads = {None: host}
    for major in (12, 13):
        runtime = shared_library(tmp_path, f"libcudart.so.{major}")
        payloads[major] = shared_library(tmp_path, f"cuda{major}.so", driver, runtime)
    return payloads


def test_release_assembly_copies_matching_runtime_payloads(tmp_path):
    payloads = _payloads(tmp_path / "inputs")
    result = _build(
        tmp_path,
        CUGEO_PROJ_PREBUILT_LIBRARY=str(payloads[None]),
        CUGEO_PROJ_PREBUILT_CUDA12_LIBRARY=str(payloads[12]),
        CUGEO_PROJ_PREBUILT_CUDA13_LIBRARY=str(payloads[13]),
    )
    assert result.returncode == 0, result.stderr
    for major, source in payloads.items():
        name = "libcugeo_proj.so" if major is None else f"libcugeo_proj_cuda{major}.so"
        assert (tmp_path / "build/cugeo/proj" / name).read_bytes() == source.read_bytes()


def test_release_assembly_rejects_swapped_cuda_majors(tmp_path):
    payloads = _payloads(tmp_path / "inputs")
    result = _build(
        tmp_path,
        CUGEO_PROJ_PREBUILT_LIBRARY=str(payloads[None]),
        CUGEO_PROJ_PREBUILT_CUDA12_LIBRARY=str(payloads[13]),
        CUGEO_PROJ_PREBUILT_CUDA13_LIBRARY=str(payloads[12]),
    )
    assert result.returncode != 0
    assert not list((tmp_path / "build").rglob("*.so"))


def test_host_assembly_rejects_cuda_dependencies(tmp_path):
    payloads = _payloads(tmp_path / "inputs")
    result = _build(tmp_path, CUGEO_PROJ_PREBUILT_LIBRARY=str(payloads[12]))
    assert result.returncode != 0
    assert not list((tmp_path / "build").rglob("*.so"))


def test_host_assembly_rejects_non_elf_input(tmp_path):
    result = _build(tmp_path, CUGEO_PROJ_PREBUILT_LIBRARY=__file__)
    assert result.returncode != 0
    assert not list((tmp_path / "build").rglob("*.so"))



@pytest.mark.parametrize("major", (12, 13))
def test_declared_cuda_lane_copies_host_and_matching_prebuilt(tmp_path, major):
    payloads = _payloads(tmp_path / "inputs")
    result = _build(
        tmp_path,
        CUGEO_PROJ_BUILD_CUDA="1",
        CUGEO_PROJ_CUDA_MAJOR=str(major),
        CUGEO_PROJ_PREBUILT_LIBRARY=str(payloads[None]),
        **{f"CUGEO_PROJ_PREBUILT_CUDA{major}_LIBRARY": str(payloads[major])},
    )
    assert result.returncode == 0, result.stderr
    package = tmp_path / "build/cugeo/proj"
    assert (package / "libcugeo_proj.so").read_bytes() == payloads[None].read_bytes()
    assert (package / f"libcugeo_proj_cuda{major}.so").read_bytes() == payloads[major].read_bytes()
    assert {path.name for path in package.glob("*.so")} == {
        "libcugeo_proj.so", f"libcugeo_proj_cuda{major}.so",
    }


@pytest.mark.parametrize(("major", "other"), ((12, 13), (13, 12)))
def test_declared_cuda_lane_rejects_mismatched_prebuilt(tmp_path, major, other):
    payloads = _payloads(tmp_path / "inputs")
    result = _build(
        tmp_path,
        CUGEO_PROJ_BUILD_CUDA="1",
        CUGEO_PROJ_CUDA_MAJOR=str(major),
        CUGEO_PROJ_PREBUILT_LIBRARY=str(payloads[None]),
        **{f"CUGEO_PROJ_PREBUILT_CUDA{major}_LIBRARY": str(payloads[other])},
    )
    assert result.returncode != 0
    assert not list((tmp_path / "build").rglob("*.so"))


def test_declared_cuda_lane_preserves_host_slot_validation(tmp_path):
    payloads = _payloads(tmp_path / "inputs")
    result = _build(
        tmp_path,
        CUGEO_PROJ_BUILD_CUDA="1",
        CUGEO_PROJ_CUDA_MAJOR="13",
        CUGEO_PROJ_PREBUILT_LIBRARY=str(payloads[12]),
        CUGEO_PROJ_PREBUILT_CUDA13_LIBRARY=str(payloads[13]),
    )
    assert result.returncode != 0
    assert not list((tmp_path / "build").rglob("*.so"))


@pytest.mark.parametrize(("major", "other"), ((12, 13), (13, 12)))
def test_declared_cuda_lane_rejects_other_prebuilt_slot(tmp_path, major, other):
    payloads = _payloads(tmp_path / "inputs")
    result = _build(
        tmp_path,
        CUGEO_PROJ_BUILD_CUDA="1",
        CUGEO_PROJ_CUDA_MAJOR=str(major),
        CUGEO_PROJ_PREBUILT_LIBRARY=str(payloads[None]),
        **{f"CUGEO_PROJ_PREBUILT_CUDA{other}_LIBRARY": str(payloads[other])},
    )
    assert result.returncode != 0
    assert not list((tmp_path / "build").rglob("*.so"))

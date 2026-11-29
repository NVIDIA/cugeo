# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

from setuptools import Command, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build import build
from setuptools.dist import Distribution

ROOT = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
from tools.cugeo_proj_dev.evidence.artifact_inventory import validate_native_payload

CUDA_MAJORS = (12, 13)
NATIVE_PAYLOAD_NAMES = (
    "libcugeo_proj.so",
    *(f"libcugeo_proj_cuda{major}.so" for major in CUDA_MAJORS),
)


def _native_directory(build_lib: str) -> pathlib.Path:
    destination = pathlib.Path(build_lib) / "cugeo" / "proj"
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _clear_native_payloads(destination: pathlib.Path) -> None:
    for name in NATIVE_PAYLOAD_NAMES:
        (destination / name).unlink(missing_ok=True)


def _required_file(value: str, variable: str) -> pathlib.Path:
    path = pathlib.Path(value).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError(f"{variable} does not name a file: {path}")
    return path


def _copy_native_payload(source: pathlib.Path, destination: pathlib.Path) -> None:
    shutil.copy2(source, destination)


def _cargo_executable() -> str:
    candidate = (
        pathlib.Path.home()
        / ".rustup"
        / "toolchains"
        / "1.85.1-x86_64-unknown-linux-gnu"
        / "bin"
        / "cargo"
    )
    return os.environ.get("CARGO") or (
        str(candidate) if candidate.exists() else (shutil.which("cargo") or "cargo")
    )


def _cargo_target_directory(variant: str) -> pathlib.Path:
    base = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    if not base.is_absolute():
        base = ROOT / base
    return base / "python-wheel" / variant


def _run_cargo(cargo: str, *, cuda: bool, variant: str) -> pathlib.Path:
    command = [cargo, "build", "--locked", "--release"]
    if os.environ.get("CUGEO_PROJ_CARGO_OFFLINE") == "1":
        command.append("--offline")
    if cuda:
        command.extend(("--features", "cuda"))
    build_env = os.environ.copy()
    build_env.setdefault("RUSTC", str(pathlib.Path(cargo).with_name("rustc")))
    target = _cargo_target_directory(variant)
    build_env["CARGO_TARGET_DIR"] = str(target)
    subprocess.run(command, cwd=ROOT, env=build_env, check=True)
    return target / "release" / "libcugeo_proj.so"


class NativeBuild(build):
    sub_commands = [*build.sub_commands, ("build_native", None)]


class BuildNative(Command):
    user_options = []
    editable_mode = False

    def initialize_options(self) -> None:
        pass

    def finalize_options(self) -> None:
        pass

    def run(self) -> None:
        if self.editable_mode:
            # A cugeo/proj data directory would mask setuptools' editable
            # finder with a namespace package when importing outside the checkout.
            install = self.get_finalized_command("install")
            editable = self.get_finalized_command("editable_wheel")
            destination = (
                pathlib.Path(install.install_lib)
                / pathlib.Path(editable.dist_info_dir).name
                / "native"
            )
            destination.mkdir(parents=True, exist_ok=True)
        else:
            destination = _native_directory(self.get_finalized_command("build").build_lib)
        _clear_native_payloads(destination)
        prebuilt_value = os.environ.get("CUGEO_PROJ_PREBUILT_LIBRARY")
        cuda_prebuilt_values = {
            major: os.environ.get(f"CUGEO_PROJ_PREBUILT_CUDA{major}_LIBRARY")
            for major in CUDA_MAJORS
        }
        build_cuda = os.environ.get("CUGEO_PROJ_BUILD_CUDA") == "1"
        cuda_major = os.environ.get("CUGEO_PROJ_CUDA_MAJOR")
        if build_cuda and cuda_major not in {str(major) for major in CUDA_MAJORS}:
            raise RuntimeError(
                "CUGEO_PROJ_BUILD_CUDA=1 requires CUGEO_PROJ_CUDA_MAJOR=12 or 13"
            )
        if not build_cuda and cuda_major is not None:
            raise RuntimeError("CUGEO_PROJ_CUDA_MAJOR requires CUGEO_PROJ_BUILD_CUDA=1")
        if any(cuda_prebuilt_values.values()) and not build_cuda:
            if not prebuilt_value:
                raise RuntimeError(
                    "a multi-backend wheel requires CUGEO_PROJ_PREBUILT_LIBRARY "
                    "for its host-only payload"
                )
            missing = [
                f"CUGEO_PROJ_PREBUILT_CUDA{major}_LIBRARY"
                for major in CUDA_MAJORS if not cuda_prebuilt_values[major]
            ]
            if missing:
                raise RuntimeError(
                    "a multi-backend wheel requires both CUDA majors; missing "
                    + ", ".join(missing)
                )
            host = _required_file(prebuilt_value, "CUGEO_PROJ_PREBUILT_LIBRARY")
            cuda_payloads = {
                major: _required_file(
                    cuda_prebuilt_values[major] or "",
                    f"CUGEO_PROJ_PREBUILT_CUDA{major}_LIBRARY",
                )
                for major in CUDA_MAJORS
            }
            validate_native_payload(host, None)
            for major, library in cuda_payloads.items():
                validate_native_payload(library, major)
            _copy_native_payload(host, destination / "libcugeo_proj.so")
            for major, library in cuda_payloads.items():
                _copy_native_payload(library, destination / f"libcugeo_proj_cuda{major}.so")
            return
        if build_cuda and any(
            value for major, value in cuda_prebuilt_values.items() if str(major) != cuda_major
        ):
            raise RuntimeError("prebuilt CUDA payloads must match CUGEO_PROJ_CUDA_MAJOR")
        host = _required_file(prebuilt_value, "CUGEO_PROJ_PREBUILT_LIBRARY") if prebuilt_value else None
        cuda_value = cuda_prebuilt_values[int(cuda_major)] if build_cuda else None
        cuda = _required_file(cuda_value, f"CUGEO_PROJ_PREBUILT_CUDA{cuda_major}_LIBRARY") if cuda_value else None
        if host:
            validate_native_payload(host, None)
        if cuda:
            validate_native_payload(cuda, int(cuda_major))
        if host is None:
            host = _run_cargo(_cargo_executable(), cuda=False, variant="host")
        _copy_native_payload(host, destination / "libcugeo_proj.so")
        if build_cuda:
            if cuda is None:
                cuda = _run_cargo(_cargo_executable(), cuda=True, variant=f"cuda{cuda_major}")
            _copy_native_payload(cuda, destination / f"libcugeo_proj_cuda{cuda_major}.so")


class PlatformWheel(bdist_wheel):
    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        _, _, platform = super().get_tag()
        return "py3", "none", platform


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


setup(
    cmdclass={
        "build": NativeBuild,
        "build_native": BuildNative,
        "bdist_wheel": PlatformWheel,
    },
    distclass=BinaryDistribution,
)

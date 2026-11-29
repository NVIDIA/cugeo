# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the canonical CUDA development build contract."""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
from collections.abc import Mapping

from ..paths import ROOT

PATH = ROOT / "config/cuda-build-contract.json"


def _version(value: str) -> tuple[int, int]:
    parts = value.split(".")
    if len(parts) < 2 or not all(part.isdigit() for part in parts[:2]):
        raise ValueError(f"invalid CUDA toolkit version: {value!r}")
    return int(parts[0]), int(parts[1])


def toolkit_version_from_nvcc_output(output: str) -> tuple[int, int]:
    match = re.search(r"\brelease\s+(\d+\.\d+)", output)
    if match is None:
        raise ValueError("could not find the CUDA toolkit release in nvcc output")
    return _version(match.group(1))


def validate(contract: Mapping[str, object]) -> None:
    if contract.get("schema") != "cugeo.proj.cuda-build-contract.v1":
        raise ValueError("unsupported CUDA build contract schema")
    compiler = contract.get("compiler")
    flags = compiler.get("flags") if isinstance(compiler, Mapping) else None
    if not isinstance(flags, list) or not flags or not all(
        isinstance(flag, str) and flag and not any(c in flag for c in "\n\0")
        for flag in flags
    ):
        raise ValueError("CUDA build contract needs a non-empty compiler flags list")
    architectures = contract.get("architectures")
    if not isinstance(architectures, Mapping):
        raise ValueError("CUDA build contract needs an architectures object")
    sass = architectures.get("default_sass")
    ptx = architectures.get("default_ptx")
    minimums = architectures.get("minimum_toolkit_versions")
    if not isinstance(sass, list) or not sass or not all(
        isinstance(value, str) and value.startswith("sm_") and value[3:].isdigit()
        for value in sass
    ):
        raise ValueError("CUDA build contract default_sass must be a non-empty SASS list")
    if not isinstance(ptx, list) or len(ptx) != 1 or ptx[0] != sass[0].replace("sm_", "compute_", 1):
        raise ValueError(
            "CUDA build contract PTX must match the first default SASS architecture"
        )
    if architectures.get("ptx_policy") != "first configured architecture":
        raise ValueError("CUDA build contract has an unsupported PTX policy")
    if not isinstance(minimums, Mapping) or set(minimums) != set(sass):
        raise ValueError(
            "CUDA build contract needs one minimum toolkit version for each default SASS architecture"
        )
    for architecture, minimum in minimums.items():
        if not isinstance(minimum, str):
            raise ValueError(f"CUDA build contract minimum is not a string for {architecture}")
        _version(minimum)
    if (
        architectures.get("unsupported_default_policy")
        != "omit targets unsupported by the detected CUDA toolkit"
    ):
        raise ValueError("CUDA build contract has an unsupported default target policy")


def load() -> dict:
    contract = json.loads(PATH.read_text())
    validate(contract)
    return contract


def minimum_toolkit_version(contract: Mapping[str, object], architecture: str) -> tuple[int, int]:
    validate(contract)
    minimums = contract["architectures"]["minimum_toolkit_versions"]
    return _version(minimums[architecture])


def supported_default_sass(
    toolkit_version: tuple[int, int], contract: Mapping[str, object] | None = None
) -> list[str]:
    source = contract or load()
    validate(source)
    return [
        architecture
        for architecture in source["architectures"]["default_sass"]
        if toolkit_version >= minimum_toolkit_version(source, architecture)
    ]


def resolve_nvcc(
    contract: dict | None = None, *, environ: Mapping[str, str] | None = None
) -> pathlib.Path:
    source = (contract or load())["compiler"]
    env = os.environ if environ is None else environ
    override = env.get(source["environment_override"])
    if override:
        return pathlib.Path(shutil.which(override, path=env.get("PATH")) or override).resolve()
    for name in source["toolkit_environment_roots"]:
        root = env.get(name)
        if root and (candidate := pathlib.Path(root) / "bin/nvcc").is_file():
            return candidate.resolve()
    if executable := shutil.which(source["path_executable"], path=env.get("PATH")):
        return pathlib.Path(executable).resolve()
    return pathlib.Path(source["fallback"]).resolve()


def cuda_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Resolve the compiler and target SDK; driver stubs are link-only."""
    env = os.environ if environ is None else environ
    nvcc = resolve_nvcc(environ=env)
    if not nvcc.is_file() or not os.access(nvcc, os.X_OK):
        raise FileNotFoundError(f"missing capability: CUDA compiler unavailable: {nvcc}")
    root = nvcc.parent.parent
    targets = [path for path in root.glob("targets/*")
               if (path / "include/cuda_runtime.h").is_file()
               and (path / "lib/libcudart.so").is_file()]
    if len(targets) > 1:
        raise ValueError(f"missing capability: no unambiguous CUDA target SDK under {root}")
    sdk = targets[0] if targets else root
    if not (sdk / "include/cuda_runtime.h").is_file():
        raise ValueError(f"missing capability: CUDA runtime headers unavailable under {sdk}")
    runtime = list(dict.fromkeys(
        path.resolve() for path in (sdk / "lib64", sdk / "lib")
        if (path / "libcudart.so").is_file()
    ))
    if not runtime:
        raise ValueError(f"missing capability: CUDA runtime SDK unavailable under {sdk}")
    link = [*runtime, *(path / "stubs" for path in runtime if (path / "stubs/libcuda.so").is_file())]
    selected = {"CUDACXX": str(nvcc), "CUDA_PATH": str(sdk)}
    for name, paths in (("LIBRARY_PATH", link), ("LD_LIBRARY_PATH", runtime)):
        selected[name] = os.pathsep.join([*(str(path) for path in paths),
                                          *([env[name]] if env.get(name) else [])])
    return selected

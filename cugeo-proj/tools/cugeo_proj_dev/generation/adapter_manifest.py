# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generated OpenUSD adapter CUDA source manifest.

The manifest is integrations/usd/adapter-cuda-manifest.json. It records the
SHA-256 of each adapter source and of the CUDA build contract.
"""

from __future__ import annotations

import json

from ..paths import ROOT
from .cuda_manifests import CUDA_BUILD_CONTRACT_PATH, _CUDA_BUILD_CONTRACT_SOURCE, digest


def adapter_manifest() -> str:
    """Return the manifest JSON of the adapter sources and their CUDA build contract."""
    adapter_sources = sorted(
        {
            *(ROOT / "integrations/usd/src").rglob("*.cpp"),
            *(ROOT / "integrations/usd/src").rglob("*.cu"),
            *(ROOT / "integrations/usd/src").rglob("*.h"),
            *(ROOT / "integrations/usd/include").rglob("*.h"),
            *(
                path
                for path in (ROOT / "integrations/usd").glob("*.json")
                if path.name != "adapter-cuda-manifest.json"
            ),
            ROOT / "integrations/usd/CMakeLists.txt",
            *(ROOT / "integrations/usd/cmake").glob("*.cmake"),
            *(ROOT / "integrations/usd/cmake").glob("*.cmake.in"),
            ROOT / "integrations/usd/VERSION",
            ROOT / "integrations/usd/dependency-lock.json",
            CUDA_BUILD_CONTRACT_PATH,
        },
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )
    default_cmake_architectures = [
        *(f"{value.removeprefix('sm_')}-real" for value in _CUDA_BUILD_CONTRACT_SOURCE["architectures"]["default_sass"]),
        *(f"{value.removeprefix('compute_')}-virtual" for value in _CUDA_BUILD_CONTRACT_SOURCE["architectures"]["default_ptx"]),
    ]
    adapter_dependencies = json.loads(
        (ROOT / "integrations/usd/dependency-lock.json").read_text()
    )
    adapter_manifest = {
        "schema": "cugeo.proj.usd.adapter-cuda-source-manifest.v2",
        "artifact_id": "cugeo-proj-usd-pack-kernels-source-v2",
        "status": "source-only",
        "source_state": {
            "sources": [
                {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
                for path in adapter_sources
            ],
        },
        "build_contract": {
            "path": CUDA_BUILD_CONTRACT_PATH.relative_to(ROOT).as_posix(),
            "sha256": digest(CUDA_BUILD_CONTRACT_PATH),
            "cmake_cuda_architectures": default_cmake_architectures,
        },
        "dependencies": {
            "lock_file": "integrations/usd/dependency-lock.json",
            "usd_exchange": adapter_dependencies["usd_exchange"]["version"],
            "openusd": adapter_dependencies["openusd"]["version"],
        },
    }
    return json.dumps(adapter_manifest, indent=2, sort_keys=True) + "\n"

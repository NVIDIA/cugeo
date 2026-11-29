# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runtime imports, git state and environment identity of the Helmert qualifier."""

from __future__ import annotations

import hashlib
import importlib
import pathlib
import platform
import subprocess
import uuid
from typing import Any

from ..evidence.device_identity import cuda_runtime_lane
from ..paths import ROOT
from .identity import QualificationError


def _sha256(path: pathlib.Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None



def _git(command: list[str]) -> str:
    try:
        return subprocess.run(
            ["git", *command],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise QualificationError(f"git identity unavailable: {error}") from error



def _canonical_device_uuid(cp: Any, device_ordinal: int) -> str:
    getter = getattr(cp.cuda.runtime, "deviceGetUuid", None)
    if getter is not None:
        raw_uuid = getter(device_ordinal)
    else:
        from cuda.bindings import driver

        (result,) = driver.cuInit(0)
        if int(result) != 0:
            raise QualificationError(
                f"cuInit failed while reading device UUID: {result}"
            )
        result, device = driver.cuDeviceGet(device_ordinal)
        if int(result) != 0:
            raise QualificationError(
                f"cuDeviceGet failed while reading device UUID: {result}"
            )
        result, cuda_uuid = driver.cuDeviceGetUuid(device)
        if int(result) != 0:
            raise QualificationError(f"cuDeviceGetUuid failed: {result}")
        raw_uuid = bytes(cuda_uuid.bytes)
    if isinstance(raw_uuid, str):
        try:
            return str(uuid.UUID(raw_uuid.removeprefix("GPU-")))
        except ValueError as error:
            raise QualificationError("CUDA returned an invalid device UUID") from error
    try:
        uuid_bytes = bytes((int(byte) & 0xFF for byte in raw_uuid))
        return str(uuid.UUID(bytes=uuid_bytes))
    except (TypeError, ValueError) as error:
        raise QualificationError("CUDA returned an unreadable device UUID") from error



def _environment_identity(cp: Any, pyproj: Any, cugeo_proj: Any) -> dict[str, Any]:
    device = cp.cuda.Device()
    lane = cuda_runtime_lane(cp)
    database_path = pathlib.Path(pyproj.datadir.get_data_dir()) / "proj.db"
    database_version = pyproj.database.get_database_metadata("EPSG.VERSION")
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cugeo_proj": cugeo_proj.__version__,
        "cupy": cp.__version__,
        "pyproj": pyproj.__version__,
        "proj": {"version": pyproj.proj_version_str, "network_enabled": False},
        "proj_database": {
            "epsg_version": database_version,
            "path": str(database_path.resolve()),
            "sha256": _sha256(database_path),
        },
        "cuda": {
            "device_ordinal": int(device.id),
            "device_uuid": lane["device_uuid"],
            "name": lane["device_name"],
            "compute_capability": lane["compute_capability"],
            "multiprocessors": lane["multiprocessors"],
            "total_global_memory_bytes": lane["total_global_memory_bytes"],
            "driver_version": lane["driver_version"],
            "runtime_version": lane["runtime_version"],
            "stream": "non-blocking non-default caller stream",
        },
    }



def _embedded_runtime_identity(cugeo_proj: Any) -> dict[str, str]:
    transformer = cugeo_proj.Transformer.from_crs(4326, 3857)
    try:
        plan = transformer.explain()
        prepared = transformer.prepared_explain()
    finally:
        transformer.close()
    identity = {
        "cuda_source_sha256": prepared.get("source_digest", ""),
        "registry_sha256": plan.get("semantic_registry_digest", ""),
    }
    if any(
        len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in identity.values()
    ):
        raise QualificationError(
            "loaded library did not expose valid embedded source digests"
        )
    return identity



def _runtime() -> tuple[Any, Any, Any, Any]:
    missing = []
    modules = {}
    for name in ("numpy", "cupy", "pyproj", "cugeo.proj"):
        try:
            modules[name] = importlib.import_module(name)
        except Exception as error:
            missing.append(f"{name}: {type(error).__name__}: {error}")
    if missing:
        raise QualificationError("missing runtime dependencies: " + "; ".join(missing))
    cp = modules["cupy"]
    try:
        cp.cuda.Device().use()
        cp.cuda.runtime.free(0)
    except Exception as error:
        raise QualificationError(
            f"CUDA device unavailable: {type(error).__name__}: {error}"
        ) from error
    return modules["numpy"], cp, modules["pyproj"], modules["cugeo.proj"]

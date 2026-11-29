# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen and working-tree package sides, shape runners and CUDA call counting.

The call counter is a preloaded shim around the CUDA runtime that counts the
calls ``libcugeo_proj`` makes; it is built from ``cuda_call_counter.c``.
"""

from __future__ import annotations

import ctypes as ct
import dataclasses
import hashlib
import importlib.util
import pathlib
import shutil
import subprocess
import sys
from typing import Any, Sequence

from ..paths import ROOT
from .shape_corpus import Shape, ShapeBaselineError


@dataclasses.dataclass
class Side:
    name: str
    package: Any
    library: pathlib.Path



def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()



def _package_digest(package_dir: pathlib.Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(package_dir.rglob("*.py")):
        digest.update(str(path.relative_to(package_dir)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()



def load_side(name: str, package_dir: pathlib.Path, library: pathlib.Path) -> Side:
    """Import a cugeo.proj package copy under ``name`` bound to ``library``."""

    module_name = f"_shape_side_{name}"
    spec = importlib.util.spec_from_file_location(
        module_name,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise ShapeBaselineError(f"cannot import package from {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    library_module = sys.modules[f"{module_name}._ffi.library"]
    library_module._library_path = lambda: library
    library_module._loaded = None
    return Side(name, module, library)



def freeze(output_dir: pathlib.Path, library: pathlib.Path) -> dict[str, Any]:
    """Copy ``library`` and the working-tree package into ``output_dir``."""

    artifact = output_dir / "artifact"
    artifact.mkdir(parents=True, exist_ok=True)
    frozen_library = artifact / "libcugeo_proj.so"
    if library.resolve() != frozen_library.resolve():
        shutil.copy2(library, frozen_library)
    frozen_package = artifact / "cugeo" / "proj"
    if frozen_package.exists():
        shutil.rmtree(frozen_package)
    shutil.copytree(
        ROOT / "cugeo" / "proj",
        frozen_package,
        ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.so.*"),
    )
    return {
        "library": str(frozen_library),
        "library_sha256": _sha256_file(frozen_library),
        "package": str(frozen_package),
        "package_sha256": _package_digest(frozen_package),
    }



def side_identity(side: Side) -> dict[str, Any]:
    package_dir = pathlib.Path(side.package.__file__).parent
    explain = side.package.Transformer.from_crs("EPSG:4326", "EPSG:32631").explain()
    return {
        "library": str(side.library),
        "library_sha256": _sha256_file(side.library),
        "package": str(package_dir),
        "package_sha256": _package_digest(package_dir),
        "proj_version": explain.get("proj_version"),
        "proj_database_version": explain.get("proj_database_version"),
        "cuda_source_digest": explain.get("cuda_source_digest"),
        "host_thread_limit": explain.get("host_thread_limit"),
    }



class Runner:
    """Construct a transformer on one side and enqueue device work."""

    def __init__(self, side: Side, shape: Shape):
        self.side = side
        self.shape = shape
        package = side.package
        if shape.kind == "projection":
            self.transformer = package.Transformer.from_crs(shape.source, shape.target)
        elif shape.kind == "helmert":
            mode = shape.option("epoch_mode")
            kwargs: dict[str, Any] = {"direction": shape.direction}
            if mode == "fixed":
                kwargs["coordinate_epoch"] = 2020.0
            elif mode == "per-row":
                kwargs["per_row_epoch"] = True
            self.transformer = package.HelmertTransformer(shape.profile, **kwargs)
        elif shape.kind == "geocentric":
            self.transformer = package.GeocentricTransformer(shape.source, shape.target)
        elif shape.kind == "frame":
            self.transformer = package.FrameTransformer(shape.source, shape.target)
        else:
            raise ShapeBaselineError(f"unknown shape kind {shape.kind}")

    def explain(self) -> dict[str, Any]:
        transformer = self.transformer
        result: dict[str, Any] = {}
        if hasattr(transformer, "explain"):
            result["plan"] = transformer.explain()
        if hasattr(transformer, "prepared_explain"):
            result["prepared"] = transformer.prepared_explain()
        return result

    def enqueue(self, device: dict[str, Any], *, validity: bool, stream: Any) -> Any:
        valid = device["valid"] if validity else None
        kind = self.shape.kind
        transformer = self.transformer
        if kind == "projection":
            return transformer.enqueue_device(
                device["x"], device["y"], validity=valid, stream=stream
            )
        if kind == "helmert":
            epoch = device["epoch"] if self.shape.option("epoch_mode") == "per-row" else None
            return transformer.transform_device(
                device["x"], device["y"], device["z"], epoch=epoch, validity=valid, stream=stream
            )
        if kind == "geocentric":
            if self.shape.source in ("EPSG:4979", "EPSG:4978"):
                return transformer.transform_device(
                    device["x"], device["y"], device["z"], validity=valid, stream=stream
                )
            return transformer.transform_device(
                device["x"], device["y"], validity=valid, stream=stream
            )
        return transformer.transform_device(
            device["x"], device["y"], device["z"], validity=valid, stream=stream
        )

    def host_transform(self, host: dict[str, Any]) -> Any:
        return self.transformer.transform(host["x"], host["y"], return_status=True)



def _device_inputs(host: dict[str, Any], cp: Any, *, strided: bool) -> dict[str, Any]:
    result = {}
    for key, value in host.items():
        if strided and key in ("x", "y", "z"):
            interleaved = cp.empty(value.size * 2, dtype=cp.float64)
            interleaved[::2] = cp.asarray(value)
            result[key] = interleaved[::2]
        else:
            result[key] = cp.asarray(value)
    cp.cuda.Device().synchronize()
    return result



def _hash_result(result: Sequence[Any], cp: Any) -> str:
    digest = hashlib.sha256()
    for value in result:
        if isinstance(value, cp.ndarray):
            digest.update(str(value.dtype).encode())
            digest.update(cp.ascontiguousarray(value).get().tobytes())
    return digest.hexdigest()



def _run_once(runner: Runner, device: dict[str, Any], *, validity: bool, stream: Any) -> tuple[Any, ...]:
    execution = runner.enqueue(device, validity=validity, stream=stream)
    try:
        return tuple(execution.wait())
    finally:
        execution.close()


COUNTER_SOURCE = pathlib.Path(__file__).with_name("cuda_call_counter.c")
COUNTER_LIBRARY = ROOT / "target/shape-baseline/libcuda_call_counter.so"
COUNTER_NAMES = (
    "kernel_launch",
    "memset",
    "malloc",
    "free",
    "stream_synchronize",
    "event_synchronize",
    "stream_create",
)
_COUNTER_ENVIRONMENT = "CUGEO_PROJ_SHAPE_BASELINE_COUNTER"


def build_counter(cuda_home: pathlib.Path = pathlib.Path("/usr/local/cuda")) -> pathlib.Path:
    if COUNTER_LIBRARY.exists() and COUNTER_LIBRARY.stat().st_mtime >= COUNTER_SOURCE.stat().st_mtime:
        return COUNTER_LIBRARY
    COUNTER_LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cc",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{cuda_home / 'include'}",
            str(COUNTER_SOURCE),
            "-o",
            str(COUNTER_LIBRARY),
            "-ldl",
        ],
        check=True,
    )
    return COUNTER_LIBRARY



class CallCounter:
    """Read the preloaded counter of CUDA runtime calls made by libcugeo_proj."""

    def __init__(self) -> None:
        self._library = ct.CDLL(str(COUNTER_LIBRARY))
        self._library.cuda_call_counter_read.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
        self._library.cuda_call_counter_reset.argtypes = []

    def reset(self) -> None:
        self._library.cuda_call_counter_reset()

    def read(self) -> dict[str, int]:
        values = (ct.c_uint64 * len(COUNTER_NAMES))()
        self._library.cuda_call_counter_read(values, len(COUNTER_NAMES))
        return {name: int(value) for name, value in zip(COUNTER_NAMES, values) if value}



def count_calls(
    runner: Runner, device: dict[str, Any], *, validity: bool, counter: CallCounter, cp: Any
) -> dict[str, Any]:
    """Count libcugeo_proj CUDA runtime calls for one warm enqueue and completion."""

    stream = cp.cuda.Stream(non_blocking=True)
    _run_once(runner, device, validity=validity, stream=stream)
    counter.reset()
    execution = runner.enqueue(device, validity=validity, stream=stream)
    enqueue = counter.read()
    counter.reset()
    execution.wait()
    execution.close()
    return {"enqueue": enqueue, "completion": counter.read()}

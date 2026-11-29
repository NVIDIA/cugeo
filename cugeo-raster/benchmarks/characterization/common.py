# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Identity, schema validation, and atomic-output helpers for benchmarks."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCHEMA_ROOT = pathlib.Path(__file__).with_name("schemas")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_output(*arguments: str, cwd: pathlib.Path = ROOT) -> str | None:
    try:
        completed = subprocess.run(
            arguments,
            cwd=cwd,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def _source_paths() -> list[str]:
    output = command_output("git", "ls-files", "--others", "--exclude-standard")
    if not output:
        return []
    ignored_prefixes = (
        ".planning/",
        "benchmarks/data/generated/",
        "target/",
        "build/",
        "dist/",
    )
    return sorted(
        value
        for value in output.splitlines()
        if value and not value.startswith(ignored_prefixes)
    )


def source_state() -> dict[str, Any]:
    """Hash the complete tracked patch and relevant untracked source files."""

    tracked = subprocess.run(
        ["git", "diff", "--binary", "HEAD"],
        cwd=ROOT,
        check=False,
        stdout=subprocess.PIPE,
    ).stdout
    digest = hashlib.sha256(b"cugeo.raster.dirty-source-v1\0")
    digest.update(tracked)
    untracked = []
    for relative in _source_paths():
        path = ROOT / relative
        if not path.is_file():
            continue
        content = path.read_bytes()
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(content)
        untracked.append(
            {"path": relative, "bytes": len(content), "sha256": sha256_bytes(content)}
        )
    return {
        "sha256": digest.hexdigest(),
        "tracked_patch_bytes": len(tracked),
        "untracked_files": untracked,
    }


def repository_identity(features: Sequence[str] = ()) -> dict[str, Any]:
    state = source_state()
    lock = ROOT / "Cargo.lock"
    revision = command_output("git", "rev-parse", "HEAD")
    status = command_output("git", "status", "--porcelain=v1") or ""
    native_library = _loaded_native_library()
    return {
        "revision": revision,
        "dirty": bool(status),
        "dirty_source_sha256": state["sha256"],
        "dirty_source": state,
        "cargo_lock_sha256": sha256_file(lock) if lock.is_file() else None,
        "native_library_path": str(native_library) if native_library else None,
        "native_library_sha256": (
            sha256_file(native_library) if native_library and native_library.is_file() else None
        ),
        "compiled_sms": (
            sorted(
                value.strip()
                for value in os.environ.get("CUGEO_RASTER_CUDA_ARCHS", "").split(",")
                if value.strip()
            )
            or None
        ),
        "features": sorted(set(features)),
    }


def _loaded_native_library() -> pathlib.Path | None:
    try:
        from cugeo.raster import _core

        name = getattr(_core._lib(), "_name", None)
        return pathlib.Path(name).resolve() if name else None
    except Exception:
        return None


def _first_value(path: pathlib.Path, prefix: str) -> str | None:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        key, separator, value = line.partition(":")
        if separator and key.strip().lower() == prefix.lower():
            return value.strip()
    return None


def _memory_bytes() -> int | None:
    value = _first_value(pathlib.Path("/proc/meminfo"), "MemTotal")
    if not value:
        return None
    try:
        return int(value.split()[0]) * 1024
    except (ValueError, IndexError):
        return None


def _storage_identity(path: pathlib.Path) -> dict[str, Any]:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return {"path": str(path), "available": False}
    filesystem = command_output("findmnt", "-n", "-o", "SOURCE,FSTYPE,TARGET", "--target", str(path))
    return {
        "path": str(path.resolve()),
        "available": True,
        "device_filesystem_mount": filesystem,
        "total_bytes": usage.total,
        "free_bytes": usage.free,
    }


def environment_identity(data_root: pathlib.Path | None = None) -> dict[str, Any]:
    cpu_model = _first_value(pathlib.Path("/proc/cpuinfo"), "model name")
    gpu = command_output(
        "nvidia-smi",
        "--query-gpu=uuid,name,driver_version,pstate,power.draw,clocks.sm,memory.total,memory.used",
        "--format=csv,noheader,nounits",
    )
    toolkit = command_output("nvcc", "--version")
    identity = {
        "host": platform.node(),
        "os": platform.platform(),
        "architecture": platform.machine(),
        "cpu_model": cpu_model or platform.processor() or None,
        "cpu_topology": command_output("lscpu", "--json"),
        "logical_cpu_count": os.cpu_count(),
        "memory_bytes": _memory_bytes(),
        "python": sys.version,
        "rustc": command_output(str(pathlib.Path.home() / ".cargo/bin/rustc"), "-Vv")
        or command_output("rustc", "-Vv"),
        "cargo": command_output(str(pathlib.Path.home() / ".cargo/bin/cargo"), "--version")
        or command_output("cargo", "--version"),
        "cuda_toolkit": toolkit,
        "gpu_probe": gpu,
        "storage": _storage_identity(data_root or ROOT),
        "dependencies": dependency_versions(),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    identity["sha256"] = sha256_bytes(encoded)
    # Keep dynamic observations (free bytes, clocks, power, utilization and
    # used device memory) in the packet without making otherwise comparable
    # scheduled captures look like different machines.
    stable_gpu = None
    if gpu:
        stable_gpu = [
            ",".join(part.strip() for part in line.split(",")[:3])
            for line in gpu.splitlines()
        ]
    stable_storage = identity["storage"].copy()
    stable_storage.pop("free_bytes", None)
    stable = {
        key: identity[key]
        for key in (
            "host",
            "os",
            "architecture",
            "cpu_model",
            "cpu_topology",
            "logical_cpu_count",
            "memory_bytes",
            "python",
            "rustc",
            "cargo",
            "cuda_toolkit",
            "dependencies",
        )
    }
    stable["gpu"] = stable_gpu
    stable["storage"] = stable_storage
    identity["comparison_sha256"] = sha256_bytes(
        json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()
    )
    return identity


def dependency_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for distribution in (
        "numpy",
        "rasterio",
        "GDAL",
        "tifffile",
        "imagecodecs",
        "cuda-python",
        "nvidia-nvtiff-cu13",
        "nvidia-nvimgcodec-cu13",
    ):
        try:
            from importlib.metadata import version

            result[distribution] = version(distribution)
        except Exception:
            result[distribution] = None
    return result


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def timing_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"median": None, "p10": None, "p90": None, "mad": None, "count": 0}
    median = statistics.median(values)
    return {
        "median": median,
        "p10": percentile(values, 0.10),
        "p90": percentile(values, 0.90),
        "mad": statistics.median(abs(value - median) for value in values),
        "count": len(values),
    }


def atomic_write_json(path: pathlib.Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def load_schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMA_ROOT / name).read_text())


class SchemaError(ValueError):
    pass


def validate_schema(document: Any, schema: Mapping[str, Any], path: str = "$") -> None:
    """Validate the JSON-Schema subset used by the checked-in packet schemas."""

    if "$ref" in schema:
        reference = schema["$ref"]
        if not reference.startswith("#/$defs/"):
            raise SchemaError(f"{path}: unsupported schema reference {reference}")
        root = load_schema_document(schema)
        target = dict(root["$defs"][reference[8:]])
        target["__root_schema"] = root
        validate_schema(document, target, path)
        return
    if "const" in schema and document != schema["const"]:
        raise SchemaError(f"{path}: expected {schema['const']!r}, received {document!r}")
    if "enum" in schema and document not in schema["enum"]:
        raise SchemaError(f"{path}: {document!r} is not one of {schema['enum']!r}")
    expected = schema.get("type")
    if expected is not None:
        allowed = expected if isinstance(expected, list) else [expected]
        if not any(_matches_type(document, value) for value in allowed):
            raise SchemaError(f"{path}: expected type {allowed}, received {type(document).__name__}")
    if isinstance(document, dict):
        for name in schema.get("required", []):
            if name not in document:
                raise SchemaError(f"{path}: missing required property {name!r}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extras = set(document) - set(properties)
            if extras:
                raise SchemaError(f"{path}: unexpected properties {sorted(extras)!r}")
        for name, value in document.items():
            if name in properties:
                child = dict(properties[name])
                child["__root_schema"] = schema.get("__root_schema", schema)
                validate_schema(value, child, f"{path}.{name}")
    if isinstance(document, list) and "items" in schema:
        for index, value in enumerate(document):
            child = dict(schema["items"])
            child["__root_schema"] = schema.get("__root_schema", schema)
            validate_schema(value, child, f"{path}[{index}]")
    if isinstance(document, (int, float)) and not isinstance(document, bool):
        if "minimum" in schema and document < schema["minimum"]:
            raise SchemaError(f"{path}: value is below minimum {schema['minimum']}")
    if isinstance(document, str) and "pattern" in schema:
        if re.search(schema["pattern"], document) is None:
            raise SchemaError(
                f"{path}: value does not match pattern {schema['pattern']!r}"
            )


def load_schema_document(schema: Mapping[str, Any]) -> Mapping[str, Any]:
    return schema.get("__root_schema", schema)


def validate_named(document: Any, schema_name: str) -> None:
    schema = load_schema(schema_name)
    schema["__root_schema"] = schema
    validate_schema(document, schema)


def _matches_type(value: Any, expected: str) -> bool:
    return {
        "null": value is None,
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
    }.get(expected, True)

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Versioned orchestration adapter for the experimental fused UTM caller."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


REQUEST_SCHEMA = "cugeo.proj.cpp-device-utm-adapter-request.v1"
RESPONSE_SCHEMA = "cugeo.proj.cpp-device-utm-adapter-response.v1"
SCHEDULE = ["first_call", "warmup", "canonical", "canonical"]


class RequestError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_set_sha256(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RequestError(f"{name} must be an object")
    return value


def require_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise RequestError(f"{name} must be a nonempty string")
    return value


def data_path(spec: Any, name: str, encoding: str) -> Path:
    item = require_object(spec, name)
    if item.get("encoding") != encoding:
        raise RequestError(f"{name}.encoding must be {encoding}")
    return Path(require_string(item.get("path"), f"{name}.path")).resolve()


def parse_request(path: Path) -> dict[str, Any]:
    try:
        request = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RequestError(f"cannot read request: {error}") from error
    request = require_object(request, "request")
    if request.get("schema") != REQUEST_SCHEMA:
        raise RequestError(f"schema must be {REQUEST_SCHEMA}")
    if request.get("schedule") != SCHEDULE:
        raise RequestError("schedule must be the fixed v1 schedule")
    row_count = request.get("row_count")
    if not isinstance(row_count, int) or isinstance(row_count, bool) or row_count < 0:
        raise RequestError("row_count must be a nonnegative integer")
    if request.get("device_ordinal") != 0:
        raise RequestError("v1 supports device_ordinal 0 only")
    operation = require_object(request.get("operation"), "operation")
    if operation.get("kind") != "utm":
        raise RequestError("operation.kind must be utm")
    if operation.get("direction") not in ("forward", "inverse"):
        raise RequestError("operation.direction must be forward or inverse")
    zone = operation.get("zone")
    if not isinstance(zone, int) or isinstance(zone, bool) or not 1 <= zone <= 60:
        raise RequestError("operation.zone must be in [1, 60]")
    if operation.get("hemisphere") not in ("north", "south"):
        raise RequestError("operation.hemisphere must be north or south")
    rebase = require_object(request.get("rebase_origin"), "rebase_origin")
    for axis in ("x", "y"):
        value = rebase.get(axis)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise RequestError(f"rebase_origin.{axis} must be numeric")
    inputs = require_object(request.get("inputs"), "inputs")
    outputs = require_object(request.get("outputs"), "outputs")
    paths = {
        "input_x": data_path(inputs.get("x"), "inputs.x", "raw-f64-le"),
        "input_y": data_path(inputs.get("y"), "inputs.y", "raw-f64-le"),
        "output_x": data_path(outputs.get("x"), "outputs.x", "raw-f32-le"),
        "output_y": data_path(outputs.get("y"), "outputs.y", "raw-f32-le"),
        "output_status": data_path(
            outputs.get("status"), "outputs.status", "raw-u8"
        ),
    }
    if len(set(paths.values())) != len(paths):
        raise RequestError("all input and output paths must be distinct")
    for key in ("input_x", "input_y"):
        try:
            size = paths[key].stat().st_size
        except OSError as error:
            raise RequestError(f"cannot inspect {key}: {error}") from error
        if size != row_count * 8:
            raise RequestError(f"{key} has {size} bytes; expected {row_count * 8}")
    return {"request": request, "paths": paths}


def git_identity(root: Path) -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ).stdout.strip()
        clean = subprocess.run(
            ["git", "diff", "--quiet", "--ignore-submodules", "--"], cwd=root
        ).returncode == 0
    except (OSError, subprocess.CalledProcessError):
        return {"revision": "unavailable", "worktree_clean": False}
    return {"revision": revision, "worktree_clean": clean}


def resource_inspection(runner: Path) -> dict[str, Any]:
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        return {"status": "unavailable"}
    process = subprocess.run(
        [cuobjdump, "--dump-resource-usage", str(runner)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if process.returncode != 0:
        return {"status": "failed", "exit_code": process.returncode}
    text = process.stdout
    kernels: dict[str, str] = {}
    lines = text.splitlines()
    for index, line in enumerate(lines[:-1]):
        if "Function " not in line:
            continue
        if "fused_kernel" in line:
            kernels["fused_kernel"] = lines[index + 1].strip()
        elif "pack_kernel" in line:
            kernels["pack_kernel"] = lines[index + 1].strip()
    return {
        "status": "recorded",
        "tool": str(Path(cuobjdump).resolve()),
        "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "kernels": kernels,
    }


def build_evidence(runner: Path, runtime: dict[str, Any]) -> dict[str, Any]:
    path = runner.parent / "build-evidence.json"
    result = dict(runtime["build"])
    if path.exists():
        evidence = require_object(json.loads(path.read_text(encoding="utf-8")),
                                  "build evidence")
        result.update(evidence)
        result["evidence_sha256"] = sha256(path)
    else:
        result["compile_time_status"] = "unrecorded"
    return result


def main() -> int:
    if len(sys.argv) != 4:
        print(f"usage: {sys.argv[0]} RUNNER REQUEST.json RESPONSE.json", file=sys.stderr)
        return 2
    runner = Path(sys.argv[1]).resolve()
    request_path = Path(sys.argv[2]).resolve()
    response_path = Path(sys.argv[3]).resolve()
    try:
        response_path.unlink(missing_ok=True)
        parsed = parse_request(request_path)
        request = parsed["request"]
        paths = parsed["paths"]
        operation = request["operation"]
        origin = request["rebase_origin"]
        command = [
            str(runner), operation["direction"], str(operation["zone"]),
            operation["hemisphere"], str(request["row_count"]),
            str(paths["input_x"]), str(paths["input_y"]),
            str(paths["output_x"]), str(paths["output_y"]),
            str(paths["output_status"]), str(origin["x"]), str(origin["y"]),
        ]
        process = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE)
        if process.returncode == 77:
            print("CUDA device unavailable: fused adapter lane UNTESTED", file=sys.stderr)
            return 77
        if process.returncode != 0:
            raise RuntimeError(
                f"runner failed with exit code {process.returncode}: {process.stderr.strip()}"
            )
        runtime = json.loads(process.stdout)
        if runtime.get("status") != "ok":
            raise RuntimeError("runner did not return an ok record")

        root = Path(__file__).resolve().parents[2]
        device_headers = list(
            (root / "include/cugeo/proj/experimental/device").rglob("*.cuh")
        ) + [root / "include/cugeo/proj/device_utm_experimental.h"]
        outputs = {
            "x": {
                "path": str(paths["output_x"]), "encoding": "raw-f32-le",
                "byte_count": paths["output_x"].stat().st_size,
                "sha256": sha256(paths["output_x"]),
            },
            "y": {
                "path": str(paths["output_y"]), "encoding": "raw-f32-le",
                "byte_count": paths["output_y"].stat().st_size,
                "sha256": sha256(paths["output_y"]),
            },
            "status": {
                "path": str(paths["output_status"]), "encoding": "raw-u8",
                "byte_count": paths["output_status"].stat().st_size,
                "sha256": sha256(paths["output_status"]),
            },
        }
        response = {
            "schema": RESPONSE_SCHEMA,
            "status": "ok",
            "implementation": "cpp-device-utm-fused-v1",
            "device_api_version": runtime["device_api_version"],
            "source": {
                **git_identity(root),
                "registry_sha256": sha256(root / "registry/operations.json"),
                "device_headers_sha256": source_set_sha256(device_headers, root),
                "caller_source_sha256": sha256(
                    root / "experiments/cpp-device-utm/fused_runner.cu"
                ),
                "runner_binary_sha256": sha256(runner),
            },
            "build": build_evidence(runner, runtime),
            "device": runtime["device"],
            "operation": operation,
            "descriptor_identity": runtime["descriptor_identity"],
            "row_count": request["row_count"],
            "rebase_origin": origin,
            "timing": {
                "owner": "cugeo-proj-cpp-device-utm-adapter",
                "clock": runtime["timing"]["clock"],
                "source_unit": runtime["timing"]["source_unit"],
                "boundary": (
                    "bulk includes the stable transform kernel plus one pack kernel; "
                    "fused includes one direct transform-and-pack kernel; allocation, "
                    "transfer, materialization, and file I/O are excluded"
                ),
                "actions": runtime["timing"]["actions"],
            },
            "comparison": runtime["comparison"],
            "resource_inspection": resource_inspection(runner),
            "outputs": outputs,
        }
        response_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = response_path.with_name(response_path.name + f".tmp-{os.getpid()}")
        temporary.write_text(json.dumps(response, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
        temporary.replace(response_path)
        return 0
    except (RequestError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

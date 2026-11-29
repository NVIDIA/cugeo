#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject recognizable hidden transfer/materialization/fallback patterns.

This is deliberately a focused guard, not proof of zero-copy execution.  It
checks the shipped Python facade plus a few native contract sentinels.  A
legitimate finding may be suppressed only on the same source line with
``cugeo-raster-static-guard: allow[rule] <reason>``.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from build_support.python_sources import python_modules


ROOT = pathlib.Path(__file__).resolve().parents[1]
PYTHON_ROOT = ROOT / "cugeo" / "raster"
ALLOW = re.compile(r"cugeo-raster-static-guard:\s*allow\[([a-z0-9-]+)\]\s+\S")


def call_name(node: ast.Call) -> str:
    parts: list[str] = []
    value: ast.AST = node.func
    while isinstance(value, ast.Attribute):
        parts.append(value.attr)
        value = value.value
    if isinstance(value, ast.Name):
        parts.append(value.id)
    return ".".join(reversed(parts))


def names(node: ast.AST) -> set[str]:
    return {child.id.lower() for child in ast.walk(node) if isinstance(child, ast.Name)}


def is_d2h(call: ast.Call) -> bool:
    name = call_name(call).lower()
    if name.endswith((".asnumpy", ".to_host", ".to_numpy")):
        return True
    if name.endswith(".get"):
        receiver = name.rsplit(".", 1)[0]
        return any(token in receiver for token in ("cuda", "device", "gpu"))
    return ".cpu.numpy" in name


def is_h2d(call: ast.Call) -> bool:
    name = call_name(call).lower()
    return name in {"cupy.asarray", "cp.asarray", "cuda.to_device"} or name.endswith(
        ".to_device"
    )


def is_host_conversion(call: ast.Call) -> bool:
    name = call_name(call).lower()
    if name not in {
        "numpy.array",
        "numpy.asarray",
        "numpy.ascontiguousarray",
        "np.array",
        "np.asarray",
        "np.ascontiguousarray",
    }:
        return False
    return any(
        token in identifier
        for argument in call.args
        for identifier in names(argument)
        for token in ("cuda", "device", "gpu")
    )


def broad_handler(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    if isinstance(handler.type, ast.Name):
        return handler.type.id in {"Exception", "BaseException"}
    return False


def fallback_call(call: ast.Call) -> bool:
    name = call_name(call).lower()
    return name.endswith(("warp_host", "read_host", "host_fallback")) or any(
        marker in name for marker in ("fallback_to_host", "fallback_to_cpu")
    )


def allowed(lines: list[str], line: int, rule: str) -> bool:
    if not 1 <= line <= len(lines):
        return False
    match = ALLOW.search(lines[line - 1])
    return match is not None and match.group(1) == rule


def inspect_python(path: pathlib.Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source, filename=str(path))
    findings: list[str] = []
    relative = path.relative_to(ROOT)

    for function in (
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ):
        calls = sorted(
            (node for node in ast.walk(function) if isinstance(node, ast.Call)),
            key=lambda node: (node.lineno, node.col_offset),
        )
        d2h = [call for call in calls if is_d2h(call)]
        h2d = [call for call in calls if is_h2d(call)]
        for host in d2h:
            device = next((call for call in h2d if call.lineno >= host.lineno), None)
            if device is not None and not allowed(lines, device.lineno, "d2h-h2d"):
                findings.append(
                    f"{relative}:{device.lineno}: d2h-h2d: host round-trip in {function.name}"
                )

        annotation = ast.unparse(function.returns).lower() if function.returns else ""
        if any(token in annotation for token in ("cuda", "device")):
            for host in d2h:
                if not allowed(lines, host.lineno, "device-return-host-materialization"):
                    findings.append(
                        f"{relative}:{host.lineno}: device-return-host-materialization: {function.name}"
                    )

    for loop in (node for node in ast.walk(tree) if isinstance(node, (ast.For, ast.While))):
        for call in (node for node in ast.walk(loop) if isinstance(node, ast.Call)):
            if is_host_conversion(call) and not allowed(lines, call.lineno, "host-conversion-loop"):
                findings.append(
                    f"{relative}:{call.lineno}: host-conversion-loop: device-like value materialized in loop"
                )

    for handler in (node for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler)):
        if broad_handler(handler):
            for call in (node for node in ast.walk(handler) if isinstance(node, ast.Call)):
                if fallback_call(call) and not allowed(lines, call.lineno, "erased-backend-failure"):
                    findings.append(
                        f"{relative}:{call.lineno}: erased-backend-failure: broad handler invokes host fallback"
                    )

    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        if call_name(call) == "asarray" and not allowed(lines, call.lineno, "ambiguous-asarray"):
            findings.append(
                f"{relative}:{call.lineno}: ambiguous-asarray: ownership namespace is not explicit"
            )
    return findings


def require_text(relative: str, required: tuple[str, ...], forbidden: tuple[str, ...] = ()) -> list[str]:
    path = ROOT / relative
    if path.is_dir():
        text = "\n".join(
            source.read_text(encoding="utf-8") for source in sorted(path.rglob("*.rs"))
        )
    else:
        text = path.read_text(encoding="utf-8")
    findings = [
        f"{relative}: contract-sentinel: missing {token!r}"
        for token in required
        if token not in text
    ]
    findings.extend(
        f"{relative}: contract-sentinel: forbidden {token!r}"
        for token in forbidden
        if token in text
    )
    return findings


def main() -> int:
    findings: list[str] = []
    for path in sorted(python_modules(ROOT).values()):
        findings.extend(inspect_python(path))
    findings.extend(
        require_text(
            "src/nvtiff",
            (
                "allocator_bypass_count: None",
                "unknown_foreign_device_bytes: None",
                "unknown_foreign_pinned_bytes: None",
            ),
            (
                "unknown_foreign_device_bytes: Some(0)",
                "unknown_foreign_pinned_bytes: Some(0)",
            ),
        )
    )
    findings.extend(
        require_text(
            "src/device_read",
            (
                "automatic route in the first public contract",
                "chronology_json",
                "does not query CUDA, synchronize",
            ),
        )
    )
    findings.extend(
        require_text(
            "kernels/cuda/warp.cu",
            ("params->invalid_output_policy > 1",),
        )
    )
    findings.extend(
        require_text(
            "cugeo/raster/io/nvtiff.py",
            (
                "cugeo_raster_device_read_execution_chronology_v1",
                "_BackendPolicyV1",
            ),
        )
    )
    if findings:
        print("hidden-transfer/fallback guard failed:", file=sys.stderr)
        for finding in findings:
            print(f"  {finding}", file=sys.stderr)
        return 1
    print("hidden-transfer/fallback guard passed: zero findings and contract sentinels intact")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

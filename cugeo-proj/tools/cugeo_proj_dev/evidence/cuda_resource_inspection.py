#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact static CUDA resource-inspection helpers.

These helpers inspect compiled objects without creating a CUDA context or
launching a kernel.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
import shutil
import subprocess
from collections.abc import Sequence
from typing import Any


class ResourceEvidenceError(RuntimeError):
    """Static CUDA resource evidence is incomplete or ambiguous."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: pathlib.Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _tool(name: str) -> pathlib.Path:
    found = shutil.which(name)
    if found:
        return pathlib.Path(found).resolve()
    fallback = pathlib.Path("/usr/local/cuda/bin") / name
    if fallback.is_file():
        return fallback.resolve()
    raise ResourceEvidenceError(f"CUDA inspection tool is unavailable: {name}")


def _command(command: Sequence[str]) -> str:
    result = subprocess.run(
        list(command),
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise ResourceEvidenceError(
            f"command failed ({result.returncode}): {' '.join(command)}: "
            f"{result.stderr.strip()}"
        )
    return result.stdout


_METRIC = re.compile(r"([A-Z][A-Z0-9_]*(?:\[[0-9]+\])?):([0-9]+)")


def parse_resource_usage(
    output: str, *, allow_no_functions: bool = False
) -> list[dict[str, Any]]:
    """Parse per-architecture functions from cuobjdump resource output."""
    architectures: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    function: dict[str, Any] | None = None
    pending_elf = False
    # A standalone CUBIN omits the Fatbin header and has exactly one resource
    # section.  Its architecture is supplied by the caller after parsing.
    standalone = "Fatbin elf code:" not in output
    if standalone:
        current = {"architecture": None, "functions": []}
        architectures.append(current)
    for raw in output.splitlines():
        line = raw.strip()
        if line == "Fatbin elf code:":
            pending_elf = True
            current = None
            function = None
            continue
        if line.startswith("Fatbin ptx code:"):
            pending_elf = False
            current = None
            function = None
            continue
        if line.startswith("arch = ") and pending_elf:
            current = {
                "architecture": line.split("=", 1)[1].strip(),
                "functions": [],
            }
            architectures.append(current)
            pending_elf = False
            continue
        if current is None:
            continue
        if line.startswith("Function ") and line.endswith(":"):
            function = {
                "name": line[len("Function ") : -1],
                "resources": {},
            }
            current["functions"].append(function)
            continue
        if function is not None:
            function["resources"].update(
                {key: int(value) for key, value in _METRIC.findall(line)}
            )
    if not architectures or (
        not allow_no_functions and any(not item["functions"] for item in architectures)
    ):
        raise ResourceEvidenceError("cuobjdump returned no compiled functions")
    return architectures


_ELF_HEADER = re.compile(r"^64-bit ELF:.*\bsm=([0-9]+)\b")
_SYMBOL_ROW = re.compile(
    r"^\s*(?:0x)?[0-9a-f]+\s+(?:0x)?[0-9a-f]+\s+"
    r"(?:0x)?([0-9a-f]+)\s+(?:0x)?[0-9a-f]+\s+"
    r"(?:0x)?[0-9a-f]+\s+(?:0x)?[0-9a-f]+\s+(\S+)\s*$",
    re.IGNORECASE,
)

_TYPED_SYMBOL_ROW = re.compile(
    r"^\s*(?:0x)?[0-9a-f]+\s+(?:0x)?[0-9a-f]+\s+"
    r"(?:0x)?([0-9a-f]+)\s+FUNC\s+\S+\s+\S+\s+\S+\s+"
    r"(?:0x)?[0-9a-f]+\s+(\S+)\s*$"
)


def parse_elf_code_sizes(output: str) -> dict[str, dict[str, int]]:
    """Return exact ELF symbol sizes keyed by SASS architecture and symbol."""
    result: dict[str, dict[str, int]] = {}
    architecture: str | None = None
    symbol_row: re.Pattern[str] | None = None
    for raw in output.splitlines():
        header = _ELF_HEADER.match(raw)
        if header:
            architecture = f"sm_{header.group(1)}"
            if architecture in result:
                raise ResourceEvidenceError(f"ambiguous ELF architecture: {architecture}")
            result[architecture] = {}
            symbol_row = None
            continue
        columns = raw.split()
        if columns == ["Num", "Value", "Size", "Type", "Bind", "Vis", "Other", "Ndx", "Name"]:
            symbol_row = _TYPED_SYMBOL_ROW
            continue
        if columns == ["index", "value", "size", "info", "other", "shndx", "name"]:
            symbol_row = _SYMBOL_ROW
            continue
        if architecture is None or symbol_row is None:
            continue
        match = symbol_row.match(raw)
        if not match:
            continue
        size = int(match.group(1), 16)
        symbol = match.group(2)
        if not symbol.startswith("."):
            if symbol in result[architecture]:
                raise ResourceEvidenceError(f"ambiguous ELF symbol: {architecture} {symbol}")
            result[architecture][symbol] = size
    return result


_SASS_ARCH = re.compile(r"\bcode for sm_([0-9]+)\b")
_SASS_FUNCTION = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
_LOCAL_ACCESS = re.compile(r"\b(?P<kind>LDL|STL)(?P<suffix>(?:\.[A-Z0-9]+)*)\s")


def parse_sass_local_accesses(output: str) -> dict[str, dict[str, dict[str, int]]]:
    """Count widths of local-memory instructions in each SASS text section.

    A text section can contain compiler-generated callees, so these counts are
    inspection evidence rather than ptxas spill totals.  Exact spill totals are
    taken from the verbose ptxas function-properties record.
    """
    result: dict[str, dict[str, dict[str, int]]] = {}
    architecture: str | None = None
    function: str | None = None
    for raw in output.splitlines():
        arch = _SASS_ARCH.search(raw)
        if arch:
            architecture = f"sm_{arch.group(1)}"
            if architecture in result:
                raise ResourceEvidenceError(f"ambiguous SASS architecture: {architecture}")
            result[architecture] = {}
            function = None
            continue
        found_function = _SASS_FUNCTION.match(raw)
        if found_function and architecture is not None:
            function = found_function.group(1)
            if function in result[architecture]:
                raise ResourceEvidenceError(f"ambiguous SASS function: {architecture} {function}")
            result[architecture][function] = {
                "spill_load_bytes": 0,
                "spill_store_bytes": 0,
            }
            continue
        if architecture is None or function is None:
            continue
        access = _LOCAL_ACCESS.search(raw)
        if not access:
            continue
        widths = [
            int(token) for token in access.group("suffix").split(".") if token.isdigit()
        ]
        byte_width = (widths[-1] if widths else 32) // 8
        key = (
            "spill_load_bytes" if access.group("kind") == "LDL" else "spill_store_bytes"
        )
        result[architecture][function][key] += byte_width
    return result


def enrich_function_resources(
    resources: list[dict[str, Any]], elf_output: str, sass_output: str
) -> list[dict[str, Any]]:
    """Attach exact code and local-memory instruction bytes to each function."""
    sizes = parse_elf_code_sizes(elf_output)
    spills = parse_sass_local_accesses(sass_output)
    seen_architectures: set[str] = set()
    for architecture in resources:
        arch = architecture["architecture"]
        if arch in seen_architectures:
            raise ResourceEvidenceError(f"ambiguous resource architecture: {arch}")
        seen_architectures.add(arch)
        seen_functions: set[str] = set()
        for function in architecture["functions"]:
            name = function["name"]
            if name in seen_functions:
                raise ResourceEvidenceError(f"ambiguous resource function: {arch} {name}")
            seen_functions.add(name)
            try:
                size = sizes[arch][name]
                if size <= 0:
                    raise ResourceEvidenceError(f"nonpositive ELF size for {arch} function {name}")
                function["resources"]["CODE"] = size
                function["resources"]["LOCAL_LOAD_INSTRUCTIONS"] = spills[arch][name][
                    "spill_load_bytes"
                ]
                function["resources"]["LOCAL_STORE_INSTRUCTIONS"] = spills[arch][name][
                    "spill_store_bytes"
                ]
            except KeyError as error:
                raise ResourceEvidenceError(
                    f"missing exact ELF/SASS evidence for {arch} function {name}"
                ) from error
    return resources


def inspect_code_object(
    path: pathlib.Path,
    cuobjdump: pathlib.Path | None = None,
    *,
    allow_no_functions: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Inspect one object or CUBIN without loading it into a CUDA context."""
    tool = (cuobjdump or _tool("cuobjdump")).resolve()
    resource_output = _command((str(tool), "--dump-resource-usage", str(path)))
    elf_output = _command((str(tool), "--dump-elf", str(path)))
    sass_output = _command((str(tool), "--dump-sass", str(path)))
    normalized_sass = "\n".join(
        line
        for line in sass_output.splitlines()
        if not line.strip().startswith("ptxasOptions =")
    )
    parsed = parse_resource_usage(
        resource_output, allow_no_functions=allow_no_functions
    )
    # Standalone CUBIN resource output does not carry an arch header.
    if len(parsed) == 1 and parsed[0]["architecture"] is None:
        sizes = parse_elf_code_sizes(elf_output)
        if len(sizes) != 1:
            raise ResourceEvidenceError("standalone CUBIN architecture is ambiguous")
        parsed[0]["architecture"] = next(iter(sizes))
    return enrich_function_resources(parsed, elf_output, sass_output), {
        "cuobjdump_path": str(tool),
        "cuobjdump_sha256": _sha256_file(tool),
        "resource_output_sha256": _sha256_bytes(resource_output.encode()),
        "elf_output_sha256": _sha256_bytes(elf_output.encode()),
        "sass_output_sha256": _sha256_bytes(sass_output.encode()),
        "sass_code_sha256": _sha256_bytes(normalized_sass.encode()),
    }
_PTXAS_FUNCTION = re.compile(r"Function properties for (\S+)")
_PTXAS_COMPILE = re.compile(
    r"Compiling entry function ['\"](\S+)['\"] for ['\"](sm_[0-9]+)['\"]"
)
_PTXAS_STACK = re.compile(
    r"([0-9]+) bytes stack frame, ([0-9]+) bytes spill stores, "
    r"([0-9]+) bytes spill loads"
)
_PTXAS_REGISTERS = re.compile(r"Used ([0-9]+) registers")
_PTXAS_COMPILE_TIME = re.compile(
    r"^ptxas info\s*: Compile time = [0-9]+(?:\.[0-9]+)? ms\s*$"
)


def stable_ptxas_log(log: str) -> str:
    """Remove ptxas wall-clock timing while retaining its resource evidence."""
    return "\n".join(
        line for line in log.splitlines() if not _PTXAS_COMPILE_TIME.match(line)
    )


def parse_ptxas_verbose(log: str) -> dict[str, dict[str, dict[str, int]]]:
    """Parse ptxas entry-function registers, stack, and spill totals."""
    result: dict[str, dict[str, dict[str, int]]] = {}
    entrypoint: str | None = None
    architecture: str | None = None
    properties_for: str | None = None
    for raw in log.splitlines():
        compiling = _PTXAS_COMPILE.search(raw)
        if compiling:
            entrypoint, architecture = compiling.groups()
            properties_for = None
            result.setdefault(architecture, {}).setdefault(entrypoint, {})
            continue
        function = _PTXAS_FUNCTION.search(raw)
        if function:
            properties_for = function.group(1)
            continue
        if entrypoint is None or architecture is None or properties_for != entrypoint:
            continue
        stack = _PTXAS_STACK.search(raw)
        if stack:
            result[architecture][entrypoint].update(
                {
                    "stack_bytes": int(stack.group(1)),
                    "spill_store_bytes": int(stack.group(2)),
                    "spill_load_bytes": int(stack.group(3)),
                }
            )
            continue
        registers = _PTXAS_REGISTERS.search(raw)
        if registers:
            result[architecture][entrypoint]["registers"] = int(registers.group(1))
    required = {"stack_bytes", "spill_store_bytes", "spill_load_bytes", "registers"}
    for arch, functions in result.items():
        for name, values in functions.items():
            if set(values) != required:
                raise ResourceEvidenceError(
                    f"incomplete ptxas verbose evidence for {arch} function {name}"
                )
    return result

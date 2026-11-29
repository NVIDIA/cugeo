#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify and summarize the production CUDA fatbinary without loading a GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
from typing import Any


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contract(path: pathlib.Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{number}: expected key=value")
        key, value = line.split("=", 1)
        values[key] = value
    return values


def run(cuobjdump: pathlib.Path, argument: str, library: pathlib.Path) -> str:
    result = subprocess.run(
        [str(cuobjdump), argument, str(library)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"{cuobjdump} {argument} failed with status {result.returncode}:\n{result.stdout}"
        )
    return result.stdout


def architectures(output: str, kind: str) -> list[int]:
    pattern = re.compile(
        rf"Fatbin {kind} code:\s*\n=+\s*\narch = sm_(\d+)", re.MULTILINE
    )
    return sorted({int(match) for match in pattern.findall(output)})


def resource_summary(output: str) -> dict[str, dict[str, int]]:
    current_kind: str | None = None
    current_arch: int | None = None
    awaiting_function = False
    summary: dict[int, dict[str, int]] = {}
    fields = re.compile(
        r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)"
    )
    for raw in output.splitlines():
        line = raw.strip()
        if line == "Fatbin elf code:":
            current_kind = "elf"
            current_arch = None
            awaiting_function = False
        elif line == "Fatbin ptx code:":
            current_kind = "ptx"
            current_arch = None
            awaiting_function = False
        elif line.startswith("arch = sm_"):
            current_arch = int(line.removeprefix("arch = sm_"))
            if current_kind == "elf":
                summary.setdefault(
                    current_arch,
                    {
                        "kernel_count": 0,
                        "max_registers": 0,
                        "max_stack_bytes": 0,
                        "max_static_shared_bytes": 0,
                        "max_local_bytes": 0,
                    },
                )
        elif current_kind == "elf" and current_arch is not None and line.startswith("Function "):
            awaiting_function = True
        elif awaiting_function:
            match = fields.search(line)
            if match is not None:
                registers, stack, shared, local = (int(value) for value in match.groups())
                values = summary[current_arch]
                values["kernel_count"] += 1
                values["max_registers"] = max(values["max_registers"], registers)
                values["max_stack_bytes"] = max(values["max_stack_bytes"], stack)
                values["max_static_shared_bytes"] = max(
                    values["max_static_shared_bytes"], shared
                )
                values["max_local_bytes"] = max(values["max_local_bytes"], local)
            awaiting_function = False
    return {str(arch): summary[arch] for arch in sorted(summary)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=pathlib.Path)
    parser.add_argument("--contract", required=True, type=pathlib.Path)
    parser.add_argument("--cuobjdump", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--architectures", help="configured CUDA architecture override used for this build")
    arguments = parser.parse_args()

    library = arguments.library.resolve()
    build_contract = arguments.contract.resolve()
    cuobjdump = arguments.cuobjdump.resolve()
    for path in (library, build_contract, cuobjdump):
        if not path.is_file():
            print(f"required CUDA inspection input is not a file: {path}", file=sys.stderr)
            return 2

    values = contract(build_contract)
    configured = [
        int(value) for value in (arguments.architectures or values["cuda.architectures.default"]).split(",")
    ]
    expected_ptx = [min(configured)] if values["cuda.ptx"] == "lowest-configured" else []
    listed = run(cuobjdump, "--list-elf", library)
    resources = run(cuobjdump, "--dump-resource-usage", library)
    cubins = sorted(
        {
            int(value)
            for value in re.findall(r"\.sm_(\d+)\.cubin(?:\s|$)", listed)
        }
    )
    elf_architectures = architectures(resources, "elf")
    ptx_architectures = architectures(resources, "ptx")
    usage = resource_summary(resources)

    errors: list[str] = []
    if cubins != configured:
        errors.append(f"cubin architectures {cubins} do not match contract {configured}")
    if elf_architectures != configured:
        errors.append(
            f"resource architectures {elf_architectures} do not match contract {configured}"
        )
    if ptx_architectures != expected_ptx:
        errors.append(f"PTX architectures {ptx_architectures} do not match {expected_ptx}")
    for architecture in configured:
        if usage.get(str(architecture), {}).get("kernel_count", 0) == 0:
            errors.append(f"sm_{architecture} has no inspected CUDA kernels")

    packet: dict[str, Any] = {
        "schema": "cugeo.raster.cuda-artifact-inspection-v1",
        "classification": "qualification-result",
        "release_evidence": False,
        "library": {
            "path": str(library),
            "bytes": library.stat().st_size,
            "sha256": sha256(library),
        },
        "contract": {
            "path": str(build_contract),
            "sha256": sha256(build_contract),
            "configured_sass": configured,
            "configured_ptx": expected_ptx,
        },
        "observed": {
            "cubin_architectures": cubins,
            "resource_architectures": elf_architectures,
            "ptx_architectures": ptx_architectures,
            "resources": usage,
            "list_elf_sha256": hashlib.sha256(listed.encode()).hexdigest(),
            "resource_dump_sha256": hashlib.sha256(resources.encode()).hexdigest(),
        },
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
    }
    output = arguments.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(packet, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    counts = ", ".join(
        f"sm_{architecture}={usage[str(architecture)]['kernel_count']} kernels"
        for architecture in configured
    )
    print(
        f"CUDA artifact inspection passed: SASS={configured}, PTX={expected_ptx}, {counts}; {output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

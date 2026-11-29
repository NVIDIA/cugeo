# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static resource inspection of the exact Cargo CUDA archive member objects.

Inspection runs ``cuobjdump`` and a diagnostic ``ptxas`` recompilation; it
creates no CUDA context and launches no kernel.
"""

from __future__ import annotations

import pathlib
import re
import tempfile
from typing import Any

from .. import cuda_resource_inspection as resource_inspection
from .common import EvidenceError, _command, _sha256_bytes, _sha256_file


_METRIC = re.compile(r"([A-Z][A-Z0-9_]*(?:\[[0-9]+\])?):([0-9]+)")


def parse_resource_usage(
    output: str, *, allow_no_functions: bool = False
) -> list[dict[str, Any]]:
    """Parse deterministic fields from ``cuobjdump --dump-resource-usage``."""
    architectures: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    current_function: str | None = None
    pending_elf = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line == "Fatbin elf code:":
            pending_elf = True
            current = None
            current_function = None
            continue
        if line.startswith("Fatbin ptx code:"):
            pending_elf = False
            current = None
            current_function = None
            continue
        if line.startswith("arch = "):
            if pending_elf:
                architecture = line.split("=", 1)[1].strip()
                current = {
                    "architecture": architecture,
                    "common": {},
                    "functions": [],
                }
                architectures.append(current)
                pending_elf = False
            continue
        if current is None:
            continue
        if line == "Common:":
            current_function = None
            continue
        if line.startswith("Function ") and line.endswith(":"):
            current_function = line[len("Function ") : -1]
            current["functions"].append({"name": current_function, "resources": {}})
            continue
        metrics = {key: int(value) for key, value in _METRIC.findall(line)}
        if not metrics:
            continue
        if current_function is None:
            current["common"].update(metrics)
        else:
            current["functions"][-1]["resources"].update(metrics)
    if not architectures:
        raise EvidenceError("cuobjdump reported no embedded ELF architectures")
    for architecture in architectures:
        if not allow_no_functions and not architecture["functions"]:
            raise EvidenceError(
                f"cuobjdump reported no functions for {architecture['architecture']}"
            )
    return architectures



def _listed_images(output: str, kind: str) -> list[str]:
    prefix = f"{kind} file"
    return [
        line.split(":", 1)[1].strip()
        for line in output.splitlines()
        if line.startswith(prefix)
    ]



def _inspect_object(
    object_path: pathlib.Path,
    source: str,
    archive_member_sha256: str,
    cuobjdump: pathlib.Path,
) -> dict[str, Any]:
    host_glue_pairs = {
        "arrow_cuda.o": "kernels/cuda/arrow.cu",
        "device_memory_cuda.o": "kernels/cuda/resources/device_memory.cu",
        "helmert_plan_cuda.o": "kernels/cuda/operations/helmert_plan.cu",
    }
    host_glue = object_path.name in host_glue_pairs or source in host_glue_pairs.values()
    if host_glue and host_glue_pairs.get(object_path.name) != source:
        raise EvidenceError(f"invalid host-glue member/source pair: {object_path.name}, {source}")
    resource_command = [str(cuobjdump), "--dump-resource-usage", str(object_path)]
    resource_output = _command(resource_command).stdout
    elf_output = _command([str(cuobjdump), "--list-elf", str(object_path)]).stdout
    ptx_output = _command([str(cuobjdump), "--list-ptx", str(object_path)]).stdout
    resource_architectures = parse_resource_usage(
        resource_output, allow_no_functions=host_glue
    )
    try:
        architectures, inspection = resource_inspection.inspect_code_object(
            object_path, cuobjdump, allow_no_functions=host_glue
        )
    except resource_inspection.ResourceEvidenceError as error:
        raise EvidenceError(str(error)) from error
    common_by_architecture = {
        architecture["architecture"]: architecture["common"]
        for architecture in resource_architectures
    }
    for architecture in architectures:
        architecture["common"] = common_by_architecture[architecture["architecture"]]
    if host_glue:
        if any(architecture["functions"] for architecture in architectures) or any(
            architecture.get("common") != {"GLOBAL": 0}
            for architecture in architectures
        ):
            raise EvidenceError(
                "CUDA host glue unexpectedly contains device functions or "
                "nonzero device resources"
            )
    return {
        "member": object_path.name,
        "path": str(object_path.resolve()),
        "source": source,
        "device_function_policy": (
            "host-glue-no-device-functions" if host_glue else "required"
        ),
        "sha256": _sha256_file(object_path),
        "archive_member_sha256": archive_member_sha256,
        "size_bytes": object_path.stat().st_size,
        "resource_command": resource_command,
        "resource_output_sha256": _sha256_bytes(resource_output.encode("utf-8")),
        "resource_output": resource_output,
        "elf_output_sha256": inspection["elf_output_sha256"],
        "sass_output_sha256": inspection["sass_output_sha256"],
        "sass_code_sha256": inspection["sass_code_sha256"],
        "elf_images": _listed_images(elf_output, "ELF"),
        "ptx_images": _listed_images(ptx_output, "PTX"),
        "architectures": architectures,
    }



def _attach_ptxas_resources(
    record: dict[str, Any],
    source: pathlib.Path,
    nvcc: pathlib.Path,
    resolved_options: list[str],
    cuobjdump: pathlib.Path,
) -> None:
    """Recompile one exact source with diagnostic-only ptxas verbosity.

    The immutable resource/code fields remain selected from the Cargo build
    object.  This compilation supplies spill totals that are not stored in an
    ELF attribute; matching SASS/resource fields prove that its diagnostics
    describe the same generated functions.
    """
    with tempfile.TemporaryDirectory(prefix="cugeo-proj-ptxas-resource-") as directory:
        diagnostic_object = pathlib.Path(directory) / record["member"]
        command = [
            str(nvcc.resolve()),
            *resolved_options,
            "-Xptxas=-v",
            str(source),
            "-o",
            str(diagnostic_object),
        ]
        output = _command(command).stdout
        try:
            verbose = resource_inspection.parse_ptxas_verbose(output)
            diagnostic, inspection = resource_inspection.inspect_code_object(
                diagnostic_object,
                cuobjdump,
                allow_no_functions=(
                    record["device_function_policy"] == "host-glue-no-device-functions"
                ),
            )
            diagnostic_object_sha256 = _sha256_file(diagnostic_object)
        except resource_inspection.ResourceEvidenceError as error:
            raise EvidenceError(str(error)) from error
    diagnostic_by_key = {
        (architecture["architecture"], function["name"]): function["resources"]
        for architecture in diagnostic
        for function in architecture["functions"]
    }
    if record["sass_code_sha256"] != inspection["sass_code_sha256"]:
        raise EvidenceError(
            f"diagnostic ptxas compilation changed SASS for {record['member']}"
        )
    for architecture in record["architectures"]:
        arch = architecture["architecture"]
        for function in architecture["functions"]:
            key = (arch, function["name"])
            if key not in diagnostic_by_key or function["name"] not in verbose.get(
                arch, {}
            ):
                raise EvidenceError(
                    f"diagnostic ptxas compilation omitted {arch} {function['name']}"
                )
            built = function["resources"]
            rebuilt = diagnostic_by_key[key]
            logged = verbose[arch][function["name"]]
            for metric in ("REG", "STACK", "SHARED", "LOCAL", "CODE"):
                if built.get(metric) != rebuilt.get(metric):
                    raise EvidenceError(
                        f"diagnostic compilation changed {metric} for {arch} "
                        f"{function['name']}: {built.get(metric)} != "
                        f"{rebuilt.get(metric)}"
                    )
            if (
                built["REG"] != logged["registers"]
                or built["STACK"] != logged["stack_bytes"]
            ):
                raise EvidenceError(
                    f"ptxas log disagrees with build object for {arch} "
                    f"{function['name']}"
                )
            built["SPILL_LOAD"] = logged["spill_load_bytes"]
            built["SPILL_STORE"] = logged["spill_store_bytes"]
    record["ptxas_diagnostic"] = {
        "command": [
            "<nvcc>"
            if item == str(nvcc.resolve())
            else "<diagnostic-object>"
            if item == str(diagnostic_object)
            else item
            for item in command
        ],
        "output_sha256": _sha256_bytes(output.encode()),
        "output": output,
        "diagnostic_object_sha256": diagnostic_object_sha256,
        "elf_output_sha256": inspection["elf_output_sha256"],
        "sass_output_sha256": inspection["sass_output_sha256"],
        "sass_code_sha256": inspection["sass_code_sha256"],
    }



def _require_expected_sass_architectures(
    record: dict[str, Any], compiler: dict[str, Any]
) -> None:
    """Reject a compiler contract that cannot describe the build object."""
    observed = sorted(
        architecture["architecture"] for architecture in record["architectures"]
    )
    expected = sorted(compiler["sass_architectures"])
    if observed != expected:
        raise EvidenceError(
            f"{record['member']} embeds SASS architectures {observed}, but the "
            f"resolved compiler contract expects {expected}; set "
            "CUGEO_PROJ_CUDA_ARCHS to the exact value used for this build"
        )

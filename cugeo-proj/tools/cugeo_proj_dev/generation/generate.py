#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write or check every file generated from the registry and the CUDA build contract.

``--check`` writes nothing and exits 1 naming each stale or missing file and
each version that differs from VERSION.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import tomllib

from ..paths import ROOT
from ..registry.operations import implementations as registry_implementations
from .adapter_manifest import adapter_manifest
from .capability_docs import capability_document
from .cuda_manifests import cuda_manifest_outputs, projection_manifests
from .generated_tests import generated_registry_test
from .layouts import cuda_argument_layout_outputs
from .registry_validation import validate_registry
from .utm_coefficients import outputs as utm_coefficient_outputs
from .utm_coefficient_oracle import outputs as utm_coefficient_oracle_outputs
from .rectangle_intervals import outputs as rectangle_interval_outputs
from .utm_primitive_oracle import outputs as utm_primitive_outputs
from ..oracle.utm_retained import header_outputs as utm_retained_outputs


def check_versions() -> list[str]:
    expected = (ROOT / "VERSION").read_text().strip()
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    python = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    core = (ROOT / "cugeo/proj/_core.py").read_text()
    match = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', core, re.MULTILINE)
    observed = {
        "Cargo.toml": cargo,
        "pyproject.toml": python,
        "cugeo/proj/_core.py": match.group(1) if match else None,
    }
    return [
        f"{path} version {value!r} != VERSION {expected!r}"
        for path, value in observed.items()
        if value != expected
    ]


def outputs() -> dict[pathlib.Path, str]:
    registry = json.loads((ROOT / "registry/operations.json").read_text())
    errors = validate_registry(registry)
    if errors:
        raise ValueError("invalid operation registry: " + "; ".join(errors))

    operation = next(
        item for item in registry["operations"] if item["family"] == "tmerc"
    )
    profile = next(item for item in operation["profiles"] if item["id"] == "wgs84-utm")
    generated_outputs = {
        ROOT / "docs/capabilities.md": capability_document(registry, profile),
        **cuda_manifest_outputs(),
        ROOT / "tests/generated_registry.rs": generated_registry_test(
            profile["qualification_cases"]
        ),
        ROOT / "integrations/usd/adapter-cuda-manifest.json": adapter_manifest(),
    }
    generated_outputs.update(cuda_argument_layout_outputs())
    generated_outputs.update(utm_coefficient_outputs())
    generated_outputs.update(utm_coefficient_oracle_outputs())
    generated_outputs.update(rectangle_interval_outputs())
    generated_outputs.update(utm_primitive_outputs())
    generated_outputs.update(utm_retained_outputs())
    generated_outputs.update(projection_manifests())
    return generated_outputs


def validate_native_manifest_inventory(
    registry: dict, generated: dict[pathlib.Path, str]
) -> list[str]:
    implementations = list(registry_implementations(registry))
    required = {
        (implementation["artifact_manifest"], implementation["id"])
        for implementation in implementations
        if implementation["backend"] == "cuda-c"
    }
    produced = {
        (path.relative_to(ROOT).as_posix(), json.loads(content)["artifact_id"])
        for path, content in generated.items()
        if path.parent == ROOT / "artifacts/cuda"
    }
    if not required:
        return ["operation registry declares no native CUDA manifests"]
    errors = []
    if missing := required - produced:
        errors.append(f"missing native CUDA manifests: {sorted(missing)}")
    if unexpected := produced - required:
        errors.append(f"unexpected native CUDA manifests: {sorted(unexpected)}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = check_versions()
    generated = outputs()
    inventory_errors = validate_native_manifest_inventory(
        json.loads((ROOT / "registry/operations.json").read_text()), generated
    )
    if inventory_errors:
        print("; ".join(inventory_errors), file=sys.stderr)
        return 1

    def emit(generated):
        for path, content in generated.items():
            if args.check:
                if not path.exists() or path.read_text() != content:
                    stale.append(str(path.relative_to(ROOT)))
            elif not path.exists() or path.read_text() != content:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)

    emit(generated)
    if stale:
        print("generated files are stale: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

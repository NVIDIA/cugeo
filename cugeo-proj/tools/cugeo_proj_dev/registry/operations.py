# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical operation-registry loading helpers."""

from __future__ import annotations

from .contract import validate_coordinate_contract

import json
import pathlib
from typing import Any, Iterable


SCHEMA_VERSION = 4
SEMANTIC_SCHEMA = "cugeo.proj.operation.v4"


class RegistryError(ValueError):
    """The operation registry violates its structural contract."""


def schema_errors(registry: dict[str, Any]) -> list[str]:
    """Return errors unless the registry declares the supported schema version and semantic schema.

    The version must be the JSON integer ``SCHEMA_VERSION``; a float or boolean is rejected as the
    Rust registry rejects it.
    """
    errors = []
    version = registry.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        errors.append(f"registry schema_version must be {SCHEMA_VERSION}")
    if registry.get("semantic_schema") != SEMANTIC_SCHEMA:
        errors.append(f"registry semantic_schema must be {SEMANTIC_SCHEMA}")
    expected_convergence = {'status': 'implemented', 'oracle': 'runtime PROJ proj_factors', 'input_units': 'longitude/latitude degrees', 'output_units': 'degrees', 'output_range': [-180, 180], 'zones': [1, 60], 'longitude': [-180, 180], 'latitude': [-80, 84], 'maximum_absolute_error_degrees': 1e-07, 'row_statuses': ['OK', 'INVALID_INPUT', 'OUT_OF_DOMAIN']}
    if registry.get("utm_convergence") != expected_convergence:
        errors.append("invalid WGS84 UTM convergence contract")
    return errors


def implementations(registry):
    """Yield implementation records from the canonical projection and coordinate catalog."""
    for operation in registry["operations"] + registry["coordinate_operations"]:
        for profile in operation["profiles"]:
            yield from profile.get("implementations", [])
            if "implementation" in profile:
                yield profile["implementation"]


def load_operations(path: pathlib.Path) -> dict[str, Any]:
    document = json.loads(path.read_text())
    errors = schema_errors(document)
    if errors:
        raise RegistryError("; ".join(errors))
    if not isinstance(document.get("operations"), list):
        raise RegistryError("registry operations must be an array")
    errors = validate_coordinate_contract(document)
    if not errors:
        from ..generation.registry_validation import validate_coordinate_registry
        errors.extend(validate_coordinate_registry(document.get("coordinate_operations")))
    if errors:
        raise RegistryError("; ".join(errors))
    return document


def iter_2d_profiles(
    registry: dict[str, Any], selected: set[str] | None = None
) -> Iterable[tuple[str, dict[str, Any]]]:
    for operation in registry["operations"]:
        family = operation["family"]
        for profile in operation.get("profiles", []):
            if profile.get("dimensions") != 2:
                continue
            if selected is not None and profile.get("id") not in selected:
                continue
            yield family, profile

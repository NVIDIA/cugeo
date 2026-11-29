# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate an artifact-specific capability ledger from declared contracts."""

from __future__ import annotations

import copy
import json
import pathlib
from typing import Any

from .common import (
    atomic_write_json,
    repository_identity,
    utc_now,
    validate_named,
)


MANIFEST = pathlib.Path(__file__).with_name("capabilities.json")
EVIDENCE_RANK = {
    "unmeasured": 0,
    "declared": 1,
    "fixture-qualified": 2,
    "runtime-qualified": 3,
    "performance-characterized": 4,
}
FEATURE_CAPABILITIES = {
    "cuda": "cuda",
    "npp": "npp",
    "nvimagecodec": "nvimagecodec",
    "nvtiff": "nvtiff",
    "orthorect": "orthorect_host",
}


class ContradictionError(RuntimeError):
    """Raised when declarations, the loaded artifact, and evidence disagree."""


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _runtime_capabilities() -> dict[str, Any]:
    from cugeo.raster import diagnostics

    capabilities = diagnostics.capabilities()
    if capabilities.get("schema_version") != 1:
        raise ContradictionError("loaded cugeo.raster capability schema is not version 1")
    return capabilities


def _read_evidence(paths: list[pathlib.Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        document = json.loads(path.read_text())
        if document.get("packet_type") == "performance-packet":
            qualifies = document.get("evidence", {}).get(
                "qualifies_capability", True
            )
            rows.append(
                {
                    "row_id": document["row_id"],
                    "status": (
                        document["status"] if qualifies else "comparator-only"
                    ),
                    "correctness": document["correctness"]["status"],
                    "fallback": document["routes"]["fallback"],
                    "revision": document["identity"].get("revision"),
                    "fixture_sha256": document["fixture"].get("sha256"),
                    "environment_sha256": document["environment"].get("sha256"),
                    "evidence": "performance-characterized",
                    "path": str(path),
                }
            )
        elif document.get("packet_type") == "focused-probes":
            for row in document.get("rows", []):
                rows.append(
                    row
                    | {
                        "revision": document["identity"].get("revision"),
                        "environment_sha256": document["environment"].get("sha256"),
                        "path": str(path),
                    }
                )
        else:
            raise ContradictionError(f"unrecognized evidence packet: {path}")
    return rows


def generate_ledger(
    *,
    output: pathlib.Path,
    features: list[str],
    evidence_paths: list[pathlib.Path],
    data_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text())
    if manifest.get("schema_version") != 1:
        raise ContradictionError("capability manifest schema is not version 1")
    capabilities = _runtime_capabilities()
    for feature in features:
        key = FEATURE_CAPABILITIES.get(feature)
        if key is not None and not capabilities.get(key, False):
            raise ContradictionError(
                f"requested build feature {feature!r} is missing from the loaded artifact ({key}=false)"
            )

    identity = repository_identity(features)
    evidence = _read_evidence(evidence_paths)
    known_ids = {row["id"] for row in manifest["rows"]}
    unknown = sorted({row["row_id"] for row in evidence} - known_ids)
    if unknown:
        raise ContradictionError(f"evidence names unknown capability rows: {unknown}")

    rows = []
    for declared in manifest["rows"]:
        expanded = _merge(manifest["defaults"], declared)
        runtime_key = expanded.pop("runtime_capability", None)
        always_required = bool(expanded.pop("always_required", False))
        maturity_when_available = expanded.pop("maturity_when_available", None)
        available = True if runtime_key is None else bool(capabilities.get(runtime_key, False))
        if runtime_key is not None and runtime_key not in capabilities:
            raise ContradictionError(
                f"manifest row {expanded['id']} references absent runtime key {runtime_key!r}"
            )
        if always_required and not available:
            raise ContradictionError(
                f"required backend {runtime_key!r} for {expanded['id']} is missing from the loaded artifact"
            )
        if runtime_key is not None:
            if available:
                expanded["maturity"] = maturity_when_available or expanded.get("maturity", "supported")
                expanded["availability_reason"] = (
                    f"loaded artifact reports {runtime_key}=true; " + expanded["availability_reason"]
                )
            else:
                expanded["maturity"] = "unsupported"
                expanded["unsupported_reason"] = (
                    f"loaded artifact reports {runtime_key}=false; required features/runtime are unavailable"
                )
                expanded["availability_reason"] = (
                    f"unavailable in this loaded artifact ({runtime_key}=false)"
                )

        expanded.setdefault("maturity", "unsupported")
        matching = [item for item in evidence if item["row_id"] == expanded["id"]]
        last_passing_revision = None
        fixture_sha256 = None
        environment_sha256 = None
        evidence_files = list(expanded["evidence_files"])
        for item in matching:
            passed = item.get("status") == "passed"
            correctness = item.get("correctness", "passed" if passed else "not-run")
            if passed and (expanded["maturity"] == "unsupported" or not available):
                raise ContradictionError(
                    f"{expanded['id']} passed evidence but the loaded artifact row is unsupported"
                )
            if passed and correctness != "passed":
                raise ContradictionError(
                    f"{expanded['id']} has timing evidence without passing correctness"
                )
            if passed and item.get("fallback", False):
                raise ContradictionError(f"{expanded['id']} silently fell back in evidence")
            if not passed:
                continue
            candidate = item.get("evidence", "runtime-qualified")
            if EVIDENCE_RANK[candidate] > EVIDENCE_RANK[expanded["evidence"]]:
                expanded["evidence"] = candidate
            last_passing_revision = item.get("revision")
            fixture_sha256 = item.get("fixture_sha256") or fixture_sha256
            environment_sha256 = item.get("environment_sha256") or environment_sha256
            evidence_files.append(item["path"])
        expanded["last_passing_revision"] = last_passing_revision
        expanded["fixture_sha256"] = fixture_sha256
        expanded["environment_sha256"] = environment_sha256
        expanded["evidence_files"] = sorted(set(evidence_files))
        rows.append(expanded)

    ledger = {
        "schema_version": 1,
        "packet_type": "capability-ledger",
        "generated_at": utc_now(),
        "identity": identity,
        "runtime_capabilities": capabilities,
        "rows": rows,
    }
    validate_named(ledger, "capability-ledger.schema.json")
    atomic_write_json(output, ledger)
    return ledger

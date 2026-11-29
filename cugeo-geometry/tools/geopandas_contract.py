# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline comparison of pinned reference observations and classified semantic rows.

Reads JSON, uv.lock, installed distribution metadata and Python source bytes only. Reference
capture is external; no reference package or geometry engine is imported. A failure identifies its
part, member and field through ContractError. Inventory membership establishes no runtime behavior.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/geopandas-contract"
IDENTITY = ("receiver", "member", "owner", "descriptor", "callable", "signature", "getter", "setter")
KINDS = {"accessor", "class", "classmethod", "staticmethod", "descriptor", "function", "module", "option",
         "property", "value"}
RULE_FIELDS = {"component", "participation", "receiver", "operands", "result", "index", "crs", "missing",
               "empty", "dimension", "errors"}
MODES = {"passenger", "missing-mask", "factorization-key", "elementwise-equality", "ordering-key", "reduction"}
COMPONENTS = {"geopandas": "1.1.4", "pandas": "3.0.3", "shapely": "2.1.2", "pyarrow": "25.0.1"}


class ContractError(ValueError):
    def __init__(self, part: str, member: str = "", field: str = ""):
        self.part, self.member, self.field = part, member, field
        super().__init__(f"{part}: {member} {field}".strip())


def read(path: Path) -> dict:
    def unique(pairs):
        counts = Counter(key for key, _ in pairs)
        if any(count != 1 for count in counts.values()):
            raise ContractError("input", str(path), "duplicate JSON key")
        return dict(pairs)

    try:
        value = json.loads(path.read_text(), object_pairs_hook=unique)
    except (OSError, ValueError) as error:
        raise ContractError("input", str(path)) from error
    if not isinstance(value, dict) or not value:
        raise ContractError("input", str(path))
    return value


def indexed(rows, semantic: bool) -> dict:
    if not isinstance(rows, list) or not rows:
        raise ContractError("members")
    found = {}
    fields = set(IDENTITY) | ({"rule", "differences"} if semantic else set())
    for row in rows:
        if not isinstance(row, dict) or set(row) != fields:
            raise ContractError("row")
        if not all(isinstance(row[field], str) and row[field].strip() for field in ("receiver", "member", "owner")):
            raise ContractError("row")
        key = row["receiver"] + "." + row["member"]
        if key in found:
            raise ContractError("duplicate", key)
        if not isinstance(row["descriptor"], str) or row["descriptor"] not in KINDS:
            raise ContractError("row", key, "descriptor")
        for field in ("callable", "signature", "getter", "setter"):
            if row[field] is not None and (not isinstance(row[field], str) or not row[field].strip()):
                raise ContractError("row", key, field)
        found[key] = row
    return found


def compare(observed: dict, contract: dict, installed: dict) -> int:
    """Compare independent captured identities, classified rows and installed component versions exactly."""
    if not all(isinstance(value, dict) for value in (observed, contract, installed)):
        raise ContractError("identity")
    for value in (observed.get("components"), contract.get("components"), installed):
        if value != COMPONENTS:
            raise ContractError("identity")
    if set(contract) != {"schema", "components", "rules", "approved_differences", "members"} or contract["schema"] != 1:
        raise ContractError("schema")
    rules, differences = contract["rules"], contract["approved_differences"]
    if not isinstance(rules, dict) or not rules or not isinstance(differences, dict):
        raise ContractError("classification")
    for name, rule in rules.items():
        if not isinstance(rule, dict) or set(rule) != RULE_FIELDS:
            raise ContractError("classification", str(name))
        if not all(isinstance(rule[f], str) and rule[f].strip() for f in RULE_FIELDS - {"participation"}):
            raise ContractError("classification", str(name))
        modes = rule["participation"]
        if (not isinstance(modes, list) or not modes or not all(isinstance(m, str) and m in MODES for m in modes)
                or len(set(modes)) != len(modes)):
            raise ContractError("classification", str(name), "participation")
    for name, difference in differences.items():
        if (not isinstance(difference, dict) or set(difference) != {"profile", "rule"}
                or not all(isinstance(v, str) and v.strip() for v in difference.values())):
            raise ContractError("classification", str(name), "difference")
    expected, actual = indexed(observed.get("members"), False), indexed(contract.get("members"), True)
    missing, extra = expected.keys() - actual.keys(), actual.keys() - expected.keys()
    if missing or extra:
        raise ContractError("membership", ", ".join(sorted(missing | extra)))
    for key, row in actual.items():
        for field in IDENTITY:
            if row[field] != expected[key][field]:
                raise ContractError("identity", key, field)
        if not isinstance(row["rule"], str) or row["rule"] not in rules:
            raise ContractError("unclassified", key)
        selected = row["differences"]
        if (not isinstance(selected, list) or not all(isinstance(d, str) and d in differences for d in selected)
                or len(set(selected)) != len(selected)):
            raise ContractError("unclassified", key, "differences")
    return len(actual)


def installed_identity() -> dict:
    try:
        return {name: metadata.version(name) for name in COMPONENTS}
    except metadata.PackageNotFoundError as error:
        raise ContractError("identity", str(error)) from error


def check_sources(observed: dict) -> None:
    """Verify installed Python sources against the separate pinned capture without importing packages."""
    records = observed.get("source_identity")
    if not isinstance(records, dict) or set(records) != set(COMPONENTS):
        raise ContractError("identity", field="source_identity")
    for name, version in COMPONENTS.items():
        record = records[name]
        if not isinstance(record, dict) or record.get("version") != version:
            raise ContractError("identity", name)
        sources = record.get("sources")
        if not isinstance(sources, dict) or not sources:
            raise ContractError("identity", name, "sources")
        try:
            distribution = metadata.distribution(name)
            files = {str(p) for p in distribution.files or () if str(p).startswith(name + "/") and str(p).endswith(".py")}
            if files != sources.keys():
                raise ContractError("identity", name, "sources")
            for path, digest in sources.items():
                if hashlib.sha256(distribution.locate_file(path).read_bytes()).hexdigest() != digest:
                    raise ContractError("identity", name, path)
        except (metadata.PackageNotFoundError, OSError) as error:
            raise ContractError("identity", name, "sources") from error


def audit(observations: Path = FIXTURE / "observations.json", contract: Path = FIXTURE / "contract.json") -> int:
    observed, semantics = read(observations), read(contract)
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    for name, version in COMPONENTS.items():
        if not any(p["name"] == name and p["version"] == version for p in lock["package"]):
            raise ContractError("identity", name, "lock")
    count = compare(observed, semantics, installed_identity())
    check_sources(observed)
    return count

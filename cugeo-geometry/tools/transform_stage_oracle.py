# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ST_Transform stage oracle's owner: backends/cudf/tests/fixtures/transform_oracle.

Kind: fixture owner without a capture mode. The fixture's answers, transform_oracle.inc and
transform_causes.inc for the native stage test and the transform_*.jsonl rows for the installed SQL test, were
captured from the pinned PostGIS outside this repository and are stored data;
its manifest.json records their sha256, the reference identity and their provenance, which
`tools/oracle_manifest.py verify` checks offline, and names this module its `generator`. README.md states
the tables, SQL shapes and cases.

Owns: the fixture directory and the files its manifest lists, `manifest_sets()`, which
`tools/manifest_cases.py` compares with the manifest. Runs nothing and writes nothing.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "backends/cudf/tests/fixtures/transform_oracle"
# The fixture's files that hold no answer.
DOCUMENTATION = ["README.md"]


def manifest_sets() -> dict[Path, dict[str, list[str]]]:
    """The fixture directory and the list its manifest holds: `documentation`."""
    return {FIXTURE: {"documentation": list(DOCUMENTATION)}}

#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline release gates for the native projection program.

This checker deliberately does not run CUDA.  It verifies that the operation
registry and the records it names are internally consistent. Runtime and
numerical claims only pass when the registry links records that explicitly
contain the required results.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Iterable

from ..paths import ROOT
from .matrix.common import CheckResult, STAGES, _load_json
from .matrix.implementation import check_implementation
from .matrix.inventory_contracts import check_contracts, check_inventory
from .matrix.qualification import check_qualification

CHECKERS = {
    "inventory": lambda registry, root: check_inventory(registry),
    "contracts": lambda registry, root: check_contracts(registry),
    "implementation": check_implementation,
    "qualification": check_qualification,
}


def run_checks(registry: Any, root: pathlib.Path, through: str) -> list[CheckResult]:
    """Run deterministic cumulative gates through *through*."""
    limit = STAGES.index(through)
    return [CHECKERS[stage](registry, root) for stage in STAGES[: limit + 1]]


def _format_text(results: Iterable[CheckResult]) -> str:
    lines: list[str] = []
    for result in results:
        lines.append(f"{'PASS' if result.passed else 'FAIL'} {result.stage}")
        lines.extend(f"  {note}" for note in result.notes)
        lines.extend(f"  ERROR: {error}" for error in result.errors)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the cugeo-proj native projection registry and its linked offline evidence.",
        epilog=(
            "Stages are cumulative. The default implementation gate checks the complete "
            "operation inventory and compiled-artifact manifests while allowing profiles "
            "explicitly marked planned. Qualification inspects numerical records; this "
            "command never runs a GPU."
        ),
    )
    parser.add_argument(
        "--registry",
        type=pathlib.Path,
        default=ROOT / "registry/operations.json",
        help="operation registry JSON (default: registry/operations.json)",
    )
    parser.add_argument(
        "--through",
        choices=STAGES,
        default="implementation",
        help="last cumulative QA stage to run (default: implementation)",
    )
    parser.add_argument(
        "--json", action="store_true", help="emit a machine-readable JSON report"
    )
    args = parser.parse_args(argv)

    registry_path = args.registry.resolve()
    registry_errors: list[str] = []
    registry = _load_json(registry_path, registry_errors, "registry")
    if registry_errors:
        results = [CheckResult("inventory", errors=registry_errors)]
    else:
        # References remain relative to the repository, even for an alternate
        # registry fixture.  This prevents a fixture from changing trust roots.
        results = run_checks(registry, ROOT, args.through)
    if args.json:
        report = {
            "passed": all(item.passed for item in results),
            "through": args.through,
            "checks": [
                {
                    "stage": item.stage,
                    "passed": item.passed,
                    "notes": item.notes,
                    "errors": item.errors,
                }
                for item in results
            ],
        }
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_text(results))
    return 0 if all(item.passed for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

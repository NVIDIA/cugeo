#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify that every C ABI symbol used by Python has an explicit ctypes type.

Scans every module of the ``cugeo/raster`` package under ``--root``. Exits 1 on a
violation, and also when the package directory, its modules, the used symbols
or the exported-symbol snapshot are missing or empty.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from build_support.python_sources import python_modules


TYPE_ATTRIBUTES = frozenset({"argtypes", "restype"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1],
        help="repository root",
    )
    return parser.parse_args()


def symbol_under_type_assignment(node: ast.Attribute) -> str | None:
    if node.attr not in TYPE_ATTRIBUTES or not isinstance(node.value, ast.Attribute):
        return None
    symbol = node.value.attr
    return symbol if symbol.startswith("cugeo_raster_") else None


def is_library_symbol_access(node: ast.Attribute) -> bool:
    """Return whether an attribute is read from a known ctypes library handle."""
    owner = node.value
    if isinstance(owner, ast.Name):
        return owner.id in {"lib", "library"}
    if not isinstance(owner, ast.Call):
        return False
    function = owner.func
    if isinstance(function, ast.Name):
        return function.id == "_lib"
    return isinstance(function, ast.Attribute) and function.attr == "_lib"


def python_sources(root: pathlib.Path) -> list[pathlib.Path]:
    package = root / "cugeo" / "raster"
    if not package.is_dir():
        raise SystemExit(f"Python/C boundary verification failed: no package directory {package}")
    sources = sorted(python_modules(root).values())
    if not sources:
        raise SystemExit(f"Python/C boundary verification failed: no Python modules under {package}")
    return sources


def inspect_python(
    root: pathlib.Path,
) -> tuple[dict[str, dict[str, set[str]]], dict[str, set[str]]]:
    configured: dict[str, dict[str, set[str]]] = {}
    used: dict[str, set[str]] = {}
    for path in python_sources(root):
        relative = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            configured_symbol = symbol_under_type_assignment(node)
            if configured_symbol is not None:
                configured.setdefault(configured_symbol, {}).setdefault(node.attr, set()).add(
                    f"{relative}:{node.lineno}"
                )
                continue
            if (
                not node.attr.startswith("cugeo_raster_")
                or not isinstance(node.ctx, ast.Load)
                or not is_library_symbol_access(node)
            ):
                continue
            parent = parents.get(node)
            if (
                isinstance(parent, ast.Attribute)
                and parent.value is node
                and parent.attr in TYPE_ATTRIBUTES
            ):
                continue
            used.setdefault(node.attr, set()).add(f"{relative}:{node.lineno}")
    return configured, used


def load_header_symbols(root: pathlib.Path) -> set[str]:
    snapshot = root / "tests/abi/snapshots/exported-symbols.txt"
    symbols = {
        line.strip()
        for line in snapshot.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if not symbols:
        raise SystemExit(f"Python/C boundary verification failed: {snapshot} lists no symbol")
    return symbols


def main() -> int:
    root = parse_args().root.resolve()
    configured, used = inspect_python(root)
    header_symbols = load_header_symbols(root)
    errors: list[str] = []
    if not used:
        errors.append("no Python module reads a cugeo_raster_ symbol from the library")
    for symbol in sorted(used):
        symbol_configuration = configured.get(symbol, {})
        missing_types = TYPE_ATTRIBUTES - symbol_configuration.keys()
        if missing_types:
            locations = ", ".join(sorted(used[symbol]))
            errors.append(
                f"{symbol}: missing explicit {', '.join(sorted(missing_types))}; used at {locations}"
            )
        if symbol not in header_symbols:
            locations = ", ".join(sorted(used[symbol]))
            errors.append(f"{symbol}: absent from stable C header snapshot; used at {locations}")
        for attribute, locations in sorted(symbol_configuration.items()):
            if len(locations) != 1:
                errors.append(
                    f"{symbol}.{attribute}: configured {len(locations)} times at "
                    f"{', '.join(sorted(locations))}"
                )
    if errors:
        print("Python/C boundary verification failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    configured_unused = sorted(set(configured) - set(used))
    print(
        "Python/C boundary passed: "
        f"{len(used)} used stable symbols have exactly one explicit argtypes/restype; "
        f"{len(configured_unused)} configured optional or currently unused symbols"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

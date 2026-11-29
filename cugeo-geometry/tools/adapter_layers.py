#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check an adapter component's layers, source budgets and dependency boundaries.

A read-only check. It owns the adapter-specific rules on top of
tools/engine_layers.py, which it reuses for layer order, operations, coverage
patterns, forbidden prefixes and size budgets. The component root and its
layer table are inputs; the adapter's layers, engine prefixes and include
namespaces come from them. The table is the root's one `adapter-layers.toml`
(an engine adapter) or `interop-layers.toml` (backends/cudf-interop) unless
--manifest names another.

The table adds to the engine_layers schema:

- `[includes] public_prefixes` (optional): the component's public include
  prefixes when it shares parent directories with other packages;
- `[rules] engine_free_layers` and `engine_free_prefixes`: layers that include
  no header starting with one of the prefixes (engine, cuDF, RMM, CUDA);
- `[rules] process_resource_layers`: the only layers that may call
  `get_current_device_resource_ref()`;
- `[rules] shared_roots` (optional): host-only components, relative to the
  root, that the adapter consumes and that must stay engine-free and within
  the root's budget;
- `[budget] driver_target_lines`: a warning target for `O` layer files;
- `[generated]` (optional): the layer of each header the build generates
  under its path in the root, which an adapter include may name; it is no
  file in the tree.

Every handwritten source under a directory a `[coverage]` pattern names needs
a layer. Only the installed public SDK headers may be included, and nothing
from a sibling checkout or another backend's sources. An adapter root holds no
Rust crate or source: Rust components are crates under `crates/`, such as the
C binding `crates/execution-c`, with their own dependency checks.

    uv run python tools/adapter_layers.py --root backends/velox [--manifest <table>]
    uv run python tools/adapter_layers.py --root backends/cudf-interop

Exits 0 when the root passes and 1 when it fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import sys
from pathlib import Path

import engine_layers

MANIFEST_NAMES = ("adapter-layers.toml", "interop-layers.toml")
SDK_HEADERS = {"cugeo/geometry/cuda/api.h", "cugeo/geometry/cuda/api.hpp", "cugeo/geometry/cuda/cuda_interop.h",
               "cugeo/geometry/cuda/arrow_c_device.h"}
SOURCE_SUFFIXES = engine_layers.SOURCE_SUFFIXES | {".c", ".cc", ".cxx", ".hh", ".ipp", ".inc"}
ADJACENT_PRIVATE = ("cugeo/geometry/cudf/", "backends/cudf/", "../cuda/", "backends/cuda/", "../cudf/", "../rmm/", "../cccl/")
SHARED_FORBIDDEN = ("cugeo/geometry/cuda/", "geos", "cugeo/geometry/cudf/", "backends/cudf/", "../cuda/", "backends/cuda/")


def manifest_path(root: Path) -> Path:
    """The root's layer table: exactly one of MANIFEST_NAMES must exist."""
    found = [root / name for name in MANIFEST_NAMES if (root / name).is_file()]
    if len(found) != 1:
        raise ValueError(f"{root}: expected exactly one of {', '.join(MANIFEST_NAMES)}, found "
                         f"{', '.join(path.name for path in found) or 'none'}")
    return found[0]


def load(root: Path, manifest: Path | None = None) -> dict:
    return engine_layers.load(root, manifest or manifest_path(root))


def namespaces(root: Path, table: dict | None = None) -> tuple[str, ...]:
    """The declared public prefixes, or the include/ directories for a flat namespace."""
    if table is not None and "public_prefixes" in table["includes"]:
        return tuple(table["includes"]["public_prefixes"])
    include = root / "include"
    if not include.is_dir():
        return ()
    return tuple(sorted(f"{path.name}/" for path in include.iterdir() if path.is_dir()))


def coverage_directories(table: dict) -> list[str]:
    """The literal leading directories of the table's coverage patterns.

    A pattern with no literal leading directory covers the whole root (".").
    """
    directories = set()
    for pattern in table.get("coverage", {}).get("patterns", []):
        parts = []
        for part in pattern.split("/")[:-1]:
            if any(character in part for character in "*?["):
                break
            parts.append(part)
        directories.add("/".join(parts) or ".")
    return sorted(directories)


def shared_roots(root: Path, table: dict) -> list[tuple[str, Path]]:
    return [(name, (root / name).resolve()) for name in table.get("rules", {}).get("shared_roots", [])]


def check_no_rust(root: Path, report: engine_layers.Report) -> None:
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part == "target" or part.startswith(".") for part in relative.parts[:-1]):
            continue
        if path.is_file() and (path.name == "Cargo.toml" or path.suffix == ".rs"):
            report.failures.append(f"{relative.as_posix()}: Rust in an adapter root; Rust crates live under crates/")


def check_shared(root: Path, table: dict, report: engine_layers.Report) -> None:
    forbidden = (*table["rules"]["engine_free_prefixes"], *namespaces(root, table), *SHARED_FORBIDDEN)
    for declared, shared in shared_roots(root, table):
        if not shared.is_dir():
            report.failures.append(f"{declared}: declared shared root is missing")
            continue
        published = namespaces(shared)
        for path in sorted(shared.rglob("*")):
            if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
                continue
            name = f"{declared}/{path.relative_to(shared).as_posix()}"
            text = path.read_text()
            lines = engine_layers.line_count(text)
            if lines > table["budget"]["fail_lines"]:
                report.failures.append(f"{name}: exceeds {table['budget']['fail_lines']}-line budget")
            elif lines > table["budget"]["warn_lines"]:
                report.warnings.append(f"{name}: exceeds {table['budget']['warn_lines']}-line target")
            for include, _ in engine_layers.includes(text):
                normalized = posixpath.normpath(include.replace("\\", "/"))
                if any(part in normalized for part in forbidden):
                    report.failures.append(f"{name}: engine/device dependency in shared host component: {include}")
                if ".." in normalized.split("/"):
                    report.failures.append(f"{name}: shared include escapes its component: {include}")
                if normalized.startswith(published) and not (shared / "include" / normalized).is_file():
                    report.failures.append(f"{name}: unresolved shared include {include}")


def check(root: Path, table: dict) -> engine_layers.Report:
    report = engine_layers.check(root, table)
    rules = table["rules"]
    engine_free = set(rules["engine_free_layers"])
    engine_prefixes = tuple(rules["engine_free_prefixes"])
    process_resource = set(rules["process_resource_layers"])
    published = namespaces(root, table)
    ranks = {item["id"]: i for i, item in enumerate(table["layer"])}
    files = {name: engine_layers.parse_assignment(value, ranks)
             for name, value in table["files"].items()}
    generated = {name: engine_layers.parse_assignment(value, ranks)
                 for name, value in table.get("generated", {}).items()}
    for name in sorted(set(generated) & set(files)):
        report.failures.append(f"{name}: both a source file and a generated header")
    for name in sorted(name for name in generated if (root / name).exists()):
        report.failures.append(f"{name}: a generated header is checked in")
    for directory in coverage_directories(table):
        for path in (root / directory).rglob("*"):
            name = path.relative_to(root).as_posix()
            if path.is_file() and path.suffix in SOURCE_SUFFIXES and name not in files:
                report.failures.append(f"{name}: handwritten source has no adapter layer")
    for name, assignment in files.items():
        path = root / name
        if not path.is_file():
            report.failures.append(f"{name}: adapter manifest entry is missing")
            continue
        text = path.read_text()
        if assignment.layer not in process_resource and re.search(
            r"\bget_current_device_resource_ref\s*\(", engine_layers.without_comments(text)
        ):
            report.failures.append(f"{name}: process-default allocation bypasses the engine resource")
        target_lines = table["budget"]["driver_target_lines"]
        if assignment.layer == "O" and engine_layers.line_count(text) > target_lines:
            report.warnings.append(f"{name}: driver exceeds {target_lines}-line target")
        for include, angle in engine_layers.includes(text):
            # Resolve relative escape paths as well as namespace includes. Only
            # installed SDK headers may enter production code, never src/.
            normalized = posixpath.normpath(include.replace("\\", "/"))
            target = engine_layers.resolve(root, name, include.replace("\\", "/"), angle)
            relative = target.relative_to(root.resolve()).as_posix() if target is not None else f"include/{normalized}"
            layers = files if target is not None else generated
            if relative in layers and layers[relative].layer not in table["dependencies"][assignment.layer]:
                report.failures.append(f"{name}: dependency on {relative} outside its module contract")
            if assignment.layer in engine_free and normalized.startswith(engine_prefixes):
                report.failures.append(f"{name}: engine/device dependency in an engine-free layer: {include}")
            if "cugeo/geometry/cuda/" in normalized and normalized not in SDK_HEADERS:
                report.failures.append(f"{name}: non-public SDK header {include}")
            if any(part in normalized for part in ADJACENT_PRIVATE):
                report.failures.append(f"{name}: private or mutable adjacent dependency {include}")
            if normalized.startswith(published) and target is None and relative not in generated:
                report.failures.append(f"{name}: unresolved adapter include {include}")
    check_no_rust(root, report)
    check_shared(root, table, report)
    return report


def size_report(root: Path, table: dict) -> dict:
    """Count the manifest's handwritten sources and the reviewable patch surface."""
    ranks = {item["id"]: i for i, item in enumerate(table["layer"])}
    files, layers, drivers = {}, {}, {}
    for name, value in sorted(table["files"].items()):
        assignment = engine_layers.parse_assignment(value, ranks)
        lines = engine_layers.line_count((root / name).read_text())
        files[name] = {"layer": assignment.layer, "operation": assignment.operation, "lines": lines}
        layers[assignment.layer] = layers.get(assignment.layer, 0) + lines
        if assignment.layer == "O":
            drivers[assignment.operation] = drivers.get(assignment.operation, 0) + lines
    shared = {}
    for declared, shared_root in shared_roots(root, table):
        shared[declared] = {path.relative_to(shared_root).as_posix(): engine_layers.line_count(path.read_text())
                            for path in sorted(shared_root.rglob("*"))
                            if path.is_file() and path.suffix in SOURCE_SUFFIXES}
    patches = {}
    for path in sorted((root / "patches").glob("*.patch")):
        lines = path.read_text().splitlines()
        patches[path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
            "files": sorted({line[6:].split("\t")[0] for line in lines if line.startswith("+++ b/")}),
            "added_lines": sum(line.startswith("+") and not line.startswith("+++") for line in lines),
            "removed_lines": sum(line.startswith("-") and not line.startswith("---") for line in lines),
        }
    test_layers = set(table["rules"]["process_resource_layers"])
    return {"schema": 2, "root": str(root.resolve()), "files": files,
            "layer_lines": layers, "operation_driver_lines": drivers,
            "production_lines": sum(lines for layer, lines in layers.items() if layer not in test_layers),
            "example_test_lines": sum(lines for layer, lines in layers.items() if layer in test_layers),
            "shared_lines": shared,
            "shared_production_lines": {declared: sum(lines for name, lines in counts.items()
                                                      if name.startswith(("include/", "src/")))
                                        for declared, counts in shared.items()},
            "upstream_patches": patches}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, required=True, help="the adapter component directory")
    parser.add_argument("--manifest", type=Path, default=None,
                        help=f"layer table (default: the root's {' or '.join(MANIFEST_NAMES)})")
    parser.add_argument("--size-report", type=Path, help="write a new JSON source/patch size inventory")
    args = parser.parse_args(argv)
    table = load(args.root, args.manifest)
    report = check(args.root, table)
    if args.size_report:
        with args.size_report.open("x") as handle:
            json.dump({**size_report(args.root, table), "architecture_ok": report.ok}, handle, indent=2)
            handle.write("\n")
    for line in report.lines():
        print(line)
    print(f"adapter layers {args.root}: " + ("PASS" if report.ok else "FAIL"))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())

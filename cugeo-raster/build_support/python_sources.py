# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve installed Python modules from the production package mapping."""

from pathlib import Path


def python_modules(root: Path) -> dict[str, Path]:
    root = root.resolve()
    contract = root / "config/production-build.txt"
    mapping = None
    if contract.exists():
        entries = [line.partition("=")[2] for line in contract.read_text().splitlines() if line.startswith("package.python=")]
        if len(entries) != 1:
            raise ValueError("production contract requires one Python package mapping")
        mapping = {}
        for entry in entries[0].split(";"):
            name, separator, source = entry.partition("@")
            if not separator or not name or name in mapping:
                raise ValueError("invalid or duplicate Python package mapping")
            directory = root / source
            current = directory
            while current != root and current != current.parent:
                if current.is_symlink():
                    raise ValueError("symlink Python package source")
                current = current.parent
            directory = directory.resolve()
            if not directory.is_relative_to(root) or not (directory / "__init__.py").is_file():
                raise ValueError("escaping or missing Python package source")
            mapping[name] = directory
    else:
        package = root / "cugeo/raster"
        mapping = {"cugeo.raster": package}
    if contract.exists():
        directories = set(mapping.values())
        if len(directories) != len(mapping):
            raise ValueError("duplicate Python package source")
        roots = {root / "cugeo/raster", *directories}
        roots.update((root / "extensions").glob("*/python"))
        for runtime in sorted(roots):
            current = runtime
            while current != root and current != current.parent:
                if current.is_symlink():
                    raise ValueError("symlink Python runtime source")
                current = current.parent
            if not runtime.resolve().is_relative_to(root):
                raise ValueError("escaping Python runtime source")
            for path in runtime.rglob("*"):
                if path.is_symlink():
                    raise ValueError("symlink Python runtime source")
                if path.is_file() and path.suffix == ".py" and path.parent not in directories:
                    raise ValueError(f"unmapped Python runtime source: {path.relative_to(root)}")
    modules = {}
    for name, directory in mapping.items():
        paths = directory.rglob("*.py") if not contract.exists() else directory.glob("*.py")
        for path in sorted(paths):
            if path.is_symlink():
                raise ValueError("symlink Python module source")
            parts = list(path.relative_to(directory).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            module = ".".join([name, *parts])
            if module in modules:
                raise ValueError(f"ambiguous Python module source: {module}")
            modules[module] = path
    if not modules or "cugeo.raster" not in modules:
        raise ValueError("missing Python package sources")
    return modules

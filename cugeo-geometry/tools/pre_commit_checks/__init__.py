# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pre-commit checks: one module of this package per check, discovered by ``discover``.

A check module ``<stem>.py`` binds ``CHECK``, a ``Check`` whose `name` is the stem with each ``_``
spelled ``-``; it declares nothing else the driver reads. Adding, changing or removing a check
touches only its own module, so two changes that each add a check share no line. ``discover``
returns the checks in name order and raises ``ValueError`` when a module binds no ``Check`` as
``CHECK``, names it otherwise than its stem, is a subpackage, or when the package declares no check.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path


@dataclass(frozen=True)
class Inputs:
    """Project-relative paths that select a check: a path that matches one of `globs` and none
    of `exclude` (``pre_commit.compile_glob`` syntax)."""

    globs: tuple[str, ...]
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class Marker:
    """A generated-file marker: `text` in the first `within_bytes` bytes of a file with one of
    `suffixes`."""

    text: str
    within_bytes: int
    suffixes: tuple[str, ...]


@dataclass(frozen=True)
class Check:
    """A generator check or lint. `command` is the script, relative to the project root, and its
    arguments; it exits 0 when the generated files are current or the lint finds nothing, 1 when
    they are stale or it finds something, and 2 when it cannot run. `regenerate` is the command,
    run in the project root, that rewrites a generator's files, None for a lint. Only a
    `repository_wide` check is selected by a staged path outside the project directory (``../``
    paths). A check with `pass_paths` receives the paths that selected it, project-relative, as the
    last arguments of its command."""

    name: str
    command: tuple[str, ...]
    regenerate: str | None
    inputs: tuple[Inputs, ...]
    content_markers: tuple[Marker, ...] = ()
    repository_wide: bool = False
    pass_paths: bool = False


def discover(package: str = __name__) -> tuple[Check, ...]:
    """The ``CHECK`` of every check module of the importable package `package`, this one unless a
    test names another, in name order."""
    checks = []
    for directory in importlib.import_module(package).__path__:
        for entry in sorted(Path(directory).iterdir()):
            if entry.name.startswith((".", "__")):
                continue
            if entry.is_dir():
                raise ValueError(f"{entry.name}: a check is a module of {package}, not a subpackage")
            if entry.suffix != ".py":
                continue
            if not entry.stem.isidentifier():
                raise ValueError(f"{entry.name}: a check module's name is a Python identifier")
            module = importlib.import_module(f"{package}.{entry.stem}")
            check = getattr(module, "CHECK", None)
            if not isinstance(check, Check):
                raise ValueError(f"{entry.name} binds no Check as CHECK")
            if check.name != entry.stem.replace("_", "-"):
                raise ValueError(f"{entry.name} declares check {check.name!r}; its module is named "
                                 f"{check.name.replace('-', '_')}.py")
            checks.append(check)
    if not checks:
        raise ValueError(f"{package} declares no pre-commit check")
    return tuple(sorted(checks, key=lambda check: check.name))

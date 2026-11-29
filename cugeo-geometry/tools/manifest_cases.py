# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manifest case lists: a generated fixture manifest lists exactly the cases its generator's corpus names.

Kind: a check, run by generators' ``check`` and by the python-qualification suite. Owns: comparing every
top-level list of a generated manifest (``cases``, ``errors``, ``invalid``, ``case_verdicts``, ``tables``,
...) with the directory map from ``manifest_sets()`` of its generator. An entry counts by its
``"name"`` (a JSON object) or by itself (a string); names compare in order, so a missing, extra, renamed
or reordered entry fails, and so
does an empty list. A generator derives ``manifest_sets()`` from its corpus alone, with no reference
database, so the check runs on any CPU. Live tests that run every listed case rely on it for completeness:
each generator's ``check`` runs it first, and ``tests/qualification/test_manifest_cases.py``
runs `audit` in the gate. `audit` finds the manifests from the generators, not from the manifests' contents:
a tracked ``tools/*.py`` declares owned fixture directories and their list names with ``manifest_sets()``.

Does not own: the entries' other fields or the expected rows (each generator's ``check`` compares those
with its model and the reference).
"""
from __future__ import annotations

import importlib
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]


def entry_name(entry: object) -> object:
    """The name an entry counts by: its ``"name"`` when it is a JSON object, else the entry itself."""
    return entry.get("name") if isinstance(entry, dict) else entry


def problems(manifest: dict, names: dict[str, list[str]]) -> list[str]:
    """Every way the lists of `manifest` differ from `names` (list key -> names in order); empty when they
    agree. A list of either side that the other lacks, and an empty list in `names`, are problems too."""
    found = []
    lists = {key for key, value in manifest.items() if isinstance(value, list)}
    for key in sorted(lists - set(names)):
        found.append(f"{key}: the manifest lists it but the generator's corpus names none")
    for key, expected in sorted(names.items()):
        if not expected:
            found.append(f"{key}: the generator's corpus names no entry")
            continue
        if key not in lists:
            found.append(f"{key}: the manifest has no such list")
            continue
        listed = [entry_name(entry) for entry in manifest[key]]
        if listed == list(expected):
            continue
        missing = [name for name in expected if name not in listed]
        extra = [name for name in listed if name not in expected]
        if missing:
            found.append(f"{key}: the manifest lacks {missing}")
        if extra:
            found.append(f"{key}: the manifest lists {extra}, which the corpus does not name")
        if not missing and not extra:
            found.append(f"{key}: the manifest lists the corpus's entries in another order or repeats one")
    return found


def tracked(pattern: str) -> list[str]:
    """The tracked paths matching the git pathspec `pattern`, relative to the project root, sorted."""
    listed = subprocess.run(["git", "ls-files", "--", pattern], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.split()
    return sorted(listed)


def generators() -> list[str]:
    """Every tracked ``tools/*.py`` module that defines ``manifest_sets()`` at top level, as ``tools/x.py``."""
    defines = re.compile(r"^def manifest_sets\(", re.MULTILINE)
    return [path for path in tracked("tools/*.py")
            if Path(path).parent == Path("tools") and defines.search((ROOT / path).read_text())]


def generator(path: str) -> ModuleType:
    """The generator module at `path`, a ``tools/*.py`` path; it defines ``manifest_sets()``."""
    if Path(path).parent != Path("tools") or Path(path).suffix != ".py":
        raise ValueError(f"generator {path!r} is not a tools/*.py module")
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    module = importlib.import_module(Path(path).stem)
    if not hasattr(module, "manifest_sets"):
        raise ValueError(f"{path} defines no manifest_sets()")
    return module


def generator_manifests(path: str) -> dict[Path, dict[str, list[str]]]:
    """Owned fixture directories and nonempty corpus list names of the generator at `path`."""
    declared = generator(path).manifest_sets()
    if not isinstance(declared, dict) or not declared:
        raise ValueError(f"{path}: manifest_sets() must declare a nonempty directory map")
    outputs = {}
    for directory, names in declared.items():
        if not isinstance(directory, Path) or not directory.is_absolute():
            raise ValueError(f"{path}: fixture directory must be an absolute Path")
        directory = directory.resolve()
        if not directory.is_relative_to(ROOT) or directory in outputs:
            raise ValueError(f"{path}: fixture directory is outside the root or repeated")
        if not isinstance(names, dict) or not names:
            raise ValueError(f"{path}: fixture directory must declare nonempty lists")
        for key, entries in names.items():
            if (not isinstance(key, str) or not key or not isinstance(entries, list) or not entries
                    or any(not isinstance(entry, str) or not entry for entry in entries)
                    or len(entries) != len(set(entries))):
                raise ValueError(f"{path}: {key!r}: malformed or empty corpus list")
        outputs[directory] = names
    return outputs


def audit(load: Callable[[str], object] | None = None, manifests: list[str] | None = None) -> list[str]:
    """Every problem of the tracked generated manifests; empty when each lists exactly its corpus.

    Each directory declared by `generators` must have its manifest among `manifests` (default: every tracked
    ``*manifest.json``), name itself in its ``generator`` and pass `problems`. A manifest of `manifests` that
    names a generator that exists in the tree and holds a top-level list, empty or not, must belong to such a
    generator. A stored-only manifest, one whose generator is no longer in the tree, is exempt only when it
    passes `oracle_manifest.verify_manifest` (provenance and stored-file digests). `load` reads a
    manifest by its root-relative path (default: the JSON file in the tree)."""
    load = load or (lambda path: json.loads((ROOT / path).read_text()))
    manifests = tracked("*manifest.json") if manifests is None else manifests
    found = []
    owned = set()
    for path in generators():
        for directory, names in generator_manifests(path).items():
            manifest_file = (directory / "manifest.json").relative_to(ROOT).as_posix()
            if manifest_file in owned:
                found.append(f"{manifest_file}: owned by multiple generators")
            owned.add(manifest_file)
            if manifest_file not in manifests:
                found.append(f"{path}: writes {manifest_file}, which is not tracked")
                continue
            manifest = load(manifest_file)
            if not isinstance(manifest, dict) or manifest.get("generator") != path:
                found.append(f"{manifest_file}: does not name its generator {path}")
                continue
            found.extend(f"{manifest_file}: {problem}" for problem in problems(manifest, names))
    import oracle_manifest  # not at module level: a generator imports this module without tools/ beside it

    files = oracle_manifest.tracked(ROOT)
    fixtures = {PurePosixPath(path).parent for path in manifests if PurePosixPath(path).name == oracle_manifest.MANIFEST}
    for manifest_file in sorted(set(manifests) - owned - oracle_manifest.NOT_ORACLES.keys()):
        manifest = load(manifest_file)
        if not isinstance(manifest, dict) or "generator" not in manifest:
            continue
        if isinstance(manifest["generator"], str) and (ROOT / manifest["generator"]).is_file():
            if any(isinstance(value, list) for value in manifest.values()):
                found.append(f"{manifest_file}: holds a list, but its generator {manifest['generator']} "
                             "defines no manifest_sets()")
            continue
        found.extend(f"{manifest_file}: stored-only manifest: {part}: {detail}" for part, detail in
                     oracle_manifest.verify_manifest(ROOT, manifest_file, manifest, files, fixtures))
    return found


def check(path: Path, names: dict[str, list[str]]) -> None:
    """Exit with every problem when the manifest at `path` does not list exactly `names`."""
    found = problems(json.loads(path.read_text()), names)
    if found:
        raise SystemExit("\n".join(f"{path}: {problem}" for problem in found))

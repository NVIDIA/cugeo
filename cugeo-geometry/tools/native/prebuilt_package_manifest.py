#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write a Phase-0 manifest for a prebuilt libcudf/RMM package install.

Owns: the prebuilt-package form of the cugeo-geometry-cudf Phase-0 dependency
manifest, and the package record it points at.
Does not own: the source-build manifest (backends/cudf/tools/
generate_phase0_manifest.py) or its development rebind
(prepare_native_dev_manifest.py).

A prebuilt package install (for example a conda or pixi environment) has no
libcudf source tree or CMake cache. Its identity is the installed bytes, the
package metadata that installed them, and the libcudf, RMM, CCCL and CUDA
versions it resolves to. cugeo-geometry-cudf's configure step re-hashes every file it
resolves against the inventories written here and requires the resolved
versions to equal the recorded ones.

The package record's ``provenance`` names, for CCCL and for CUDA, the installed
packages that published the files cugeo-geometry-cudf builds with: the CCCL package
configuration, and nvcc, the CUDA runtime library and its header. Those
packages are recorded and checked like libcudf and RMM.

Every installed file of a recorded package must equal the digest that the
package's conda-meta record holds for it (``sha256_in_prefix``, else
``sha256``), or the digest another install record in the same prefix holds for
that path when conda let a later package overwrite it. A patched header or
library therefore fails here, so a manifest that records no applied patches
describes package bytes as published.

With ``--lock`` (a conda explicit lock, as ``tools/build_native.sh lock``
writes: one ``<url>/<name>-<version>-<build>.conda#<sha256>`` line per
package), only install records whose name, version, build and archive sha256
form an entry of the lock count: every recorded package must be one, and only
such records publish provenance files or vouch for a file another package
overwrote. cugeo-geometry-cudf's stock mode requires a manifest generated with a lock.

A prefix staged from wheels (``--python-environment``) has no conda-meta; its
proof is the wheel form under ``wheels``. Each named distribution's dist-info
RECORD in the environment's single ``lib/python3*/site-packages`` lists its
files' sha256 digests; the staging mapping carries a RECORD path into the
runtime root: ``<top>/lib64`` to ``lib``, ``<top>/include`` to ``include`` and
``<name>.libs`` to ``lib``, where ``<top>`` is one top-level site-packages
directory; generation refuses any other layout. Every mapped file under the
runtime root must have its RECORD digest, and the record holds each RECORD
file's own digest. At generation, no site-packages path may be listed by two
wheels' RECORDs (different files of two wheels may stage to one runtime path
with the same digest), every file installed in a source directory of a wheel
must have one digest row in that wheel's RECORD, and a wheel's installed
``<top>/lib64``, ``<top>/include`` or ``<name>.libs`` must have a rule. Each
directory in an installed source maps to a root (``include/<dir>``,
``lib/<dir>``, and ``lib/cmake/<dir>`` for the directories of a
``lib64/cmake``); every file under a root must be a staged file of a listed
wheel, and the RMM and CCCL marker files must be staged files. ``lib``,
``include`` and ``lib/cmake`` themselves are shared with other packages and
unconstrained. Site-packages, dist-info and RECORD resolve inside the
environment, and staged files inside the runtime root. The environment root
and the mapping are recorded. The wheel form requires one staged prefix
(candidate root equal to runtime root), records no conda packages and no
provenance, and stock mode refuses it. The default wheels are
``libcudf-cu<N>`` and ``librmm-cu<N>``, with <N> the CUDA major version.

``config-version FILE`` prints the version that one installed CMake version
file declares (exit 1 and a message on stderr when the file is unreadable or
declares none); it is the one reader of those files.
"""

from __future__ import annotations

import argparse
import base64
import csv
from email.parser import Parser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

try:
    from .source_inventory import (
        MANIFEST_DEFINITIONS, MANIFEST_IDENTITIES, CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED,
        inventory, inventory_digest, sha256,
        evidence_outputs, validate_manifest_schema,
    )
except ImportError:
    from source_inventory import (  # type: ignore[no-redef]
        MANIFEST_DEFINITIONS,
        MANIFEST_IDENTITIES,
        CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED,
        inventory,
        inventory_digest,
        sha256,
        evidence_outputs,
        validate_manifest_schema,
    )


MANIFEST_SCHEMA = MANIFEST_IDENTITIES["phase0"]
MANIFEST_KIND = "spatial-cudf-phase0-candidate-manifest"
CANDIDATE_ORIGIN = "prebuilt-package"
PACKAGE_RECORD_SCHEMA = MANIFEST_IDENTITIES["package"]
PACKAGE_RECORD_KIND = "spatial-cudf-candidate-package-record"
DEFAULT_PACKAGES = ("libcudf", "librmm")
# Package test data that conda installs but neither the build nor the runtime
# reads; some packages ship broken links in it.
CONDA_EXCLUDED = ("etc/conda/test-files",)
_PACKAGE_RECORD_FIELDS = ("name", "version", "build", "channel", "url", "sha256", "md5")
DEFAULT_WHEELS = ("libcudf-cu{major}", "librmm-cu{major}")
_WHEEL_MAPPING_DIRECTORIES = {"lib64": "lib", "include": "include"}
_WHEEL_FIELDS = {"environment", "mapping", "distributions"}
_WHEEL_DISTRIBUTION_FIELDS = {"name", "version", "record", "files"}
# CMake searches <prefix>/lib/cmake/<name>*/ for package configurations, so
# packages other than the wheels share it as they share lib itself.
_SHARED_STAGING_DIRECTORIES = {"lib/cmake"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def config_version(path: Path) -> str:
    """Return the package version a CMake <name>-config-version.cmake declares."""

    text = path.read_text(encoding="utf-8")
    literal = re.search(r'^set\(PACKAGE_VERSION "([^"$]+)"\)', text, re.M)
    if literal:
        return literal.group(1)
    parts = []
    for component in ("MAJOR", "MINOR", "PATCH", "TWEAK"):
        match = re.search(rf"^set\(CCCL_VERSION_{component} (\d+)\)", text, re.M)
        if match is None:
            break
        parts.append(match.group(1))
    _require(len(parts) >= 3, f"no package version in {path}")
    return ".".join(parts)


def nvcc_version(nvcc: Path) -> str:
    output = subprocess.check_output([str(nvcc), "--version"], text=True)
    match = re.search(r"\bV(\d+\.\d+\.\d+)\b", output)
    _require(match is not None, f"cannot read the CUDA version from {nvcc} --version")
    return match.group(1)  # type: ignore[union-attr]


def _recorded_digest(entry: dict[str, Any]) -> str | None:
    return entry.get("sha256_in_prefix") or entry.get("sha256")


LockEntry = tuple[str, str, str, str]
_LOCK_LINE = re.compile(
    r"/([^/#\s]+)-([^-/#\s]+)-([^-/#\s]+)\.(?:conda|tar\.bz2)#([0-9a-f]{64})\s*$")


def lock_entries(path: Path) -> set[LockEntry]:
    """Return the (name, version, build, archive sha256) entries of a conda explicit lock."""

    entries = {
        match.groups()
        for line in path.read_text(encoding="utf-8").splitlines()
        if (match := _LOCK_LINE.search(line)) is not None
    }
    _require(bool(entries), f"{path} has no <url>/<name>-<version>-<build>.conda#<sha256> lines")
    return entries  # type: ignore[return-value]


def _identity(document: dict[str, Any]) -> LockEntry:
    return (document.get("name"), document.get("version"), document.get("build"),
            document.get("sha256"))  # type: ignore[return-value]


def conda_meta(root: Path, lock: set[LockEntry] | None) -> list[tuple[Path, dict[str, Any]]]:
    """The install records under <root>/conda-meta, sorted by path.

    With *lock*, only records whose identity (name, version, build, archive
    sha256) is a lock entry.
    """

    documents = [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted((root / "conda-meta").glob("*.json"))
    ]
    return [(path, document) for path, document in documents
            if lock is None or _identity(document) in lock]


def published_digests(documents: list[tuple[Path, dict[str, Any]]]) -> dict[str, list[tuple[str, str]]]:
    """Map each installed path to the (package name, digest) pairs *documents* record for it."""

    published: dict[str, list[tuple[str, str]]] = {}
    for _, document in documents:
        for entry in document.get("paths_data", {}).get("paths", []):
            digest = _recorded_digest(entry)
            if digest is not None:
                published.setdefault(entry["_path"], []).append((document["name"], digest))
    return published


def _verify_installed_files(
    root: Path, name: str, document: dict[str, Any], owners: dict[str, list[tuple[str, str]]],
    required_files: set[Path] | None = None,
) -> dict[str, Any]:
    """Check each file *document* installed under *root* against its recorded digest.

    Returns the checked files as ``{<path relative to root>: <sha256>}``;
    directories and symbolic links are checked for presence only and are not
    listed. With *required_files*, check only those resolved paths. Raises
    ValueError naming every missing or differing selected file.
    """

    entries = document.get("paths_data", {}).get("paths")
    _require(
        isinstance(entries, list) and entries,
        f"package {name} record lists no installed file digests (paths_data)",
    )
    checked: dict[str, str] = {}
    missing: list[str] = []
    differing: list[str] = []
    for entry in entries:
        relative = entry["_path"]
        path = root / relative
        if required_files is not None and path.resolve() not in required_files:
            continue
        kind = entry.get("path_type", "hardlink")
        if kind == "directory":
            if not path.is_dir():
                missing.append(relative)
            continue
        if kind == "softlink":
            if not path.is_symlink():
                missing.append(relative)
            continue
        if not path.is_file():
            missing.append(relative)
            continue
        expected = _recorded_digest(entry)
        _require(expected is not None, f"package {name} records no digest for {relative}")
        actual = sha256(path)
        if actual != expected and all(digest != actual for _, digest in owners.get(relative, [])):
            differing.append(relative)
            continue
        checked[relative] = actual
    _require(not missing, f"package {name} files are missing under {root}: {', '.join(missing)}")
    _require(
        not differing,
        f"package {name} files differ from the published package under {root}: "
        f"{', '.join(differing)}",
    )
    return dict(sorted(checked.items()))


def package_records(
    roots: list[Path], names: list[str], lock: set[LockEntry] | None = None,
    *, required_files: set[Path] | None = None,
) -> list[dict[str, Any]]:
    """Read and verify the conda package metadata for *names* from each <root>/conda-meta.

    Each record carries ``files``, the package's installed files checked against
    the digests its install record holds (see _verify_installed_files). With
    *lock*, each package's identity must be a lock entry, and only lock entries
    vouch for overwritten files. *required_files* limits file checks without
    changing the package identities that must match.
    """

    found: dict[str, dict[str, Any]] = {}
    for root in dict.fromkeys(roots):
        every = conda_meta(root, None)
        trusted = every if lock is None else [item for item in every if _identity(item[1]) in lock]
        owners = published_digests(trusted)
        for path, document in every:
            name = document.get("name")
            if name not in names:
                continue
            _require(name not in found, f"package {name} has more than one install record")
            _require(lock is None or _identity(document) in lock,
                     f"package {name} {document.get('version')} ({document.get('build')}, "
                     f"archive sha256 {document.get('sha256')}) is not an entry of the lock")
            record = {field: document.get(field) for field in _PACKAGE_RECORD_FIELDS}
            _require(
                isinstance(record["sha256"], str) and len(record["sha256"]) == 64,
                f"package {name} record has no archive sha256: {path}",
            )
            record["record"] = {"path": str(path.resolve()), "sha256": sha256(path)}
            record["files"] = _verify_installed_files(root, name, document, owners, required_files)
            found[name] = record
    missing = sorted(set(names) - set(found))
    _require(not missing, f"packages without conda-meta install records: {', '.join(missing)}")
    return [found[name] for name in names]


def provenance(
    root: Path, markers: dict[str, list[Path]], lock: set[LockEntry] | None = None
) -> dict[str, dict[str, str]]:
    """Name the installed package that published each marker file of each component.

    *markers* maps a component (``cccl``, ``cuda``) to files under *root*. Each
    marker resolves through symbolic links to a file that an install record in
    <root>/conda-meta (with *lock*, a lock entry's) lists with the file's
    current digest; of several such records, the first by name. Returns
    ``{component: {<resolved path relative to root>: <package name>}}``. Raises
    ValueError naming a marker outside *root*, or one no such record published
    with its current bytes.
    """

    published = published_digests(conda_meta(root, lock))
    result: dict[str, dict[str, str]] = {}
    for component, paths in markers.items():
        owners: dict[str, str] = {}
        for marker in paths:
            resolved = marker.resolve()
            _require(resolved.is_file() and resolved.is_relative_to(root),
                     f"{component} file {marker} is not a file under {root}")
            relative = resolved.relative_to(root).as_posix()
            actual = sha256(resolved)
            names = sorted(name for name, digest in published.get(relative, []) if digest == actual)
            _require(bool(names),
                     f"{component} file {relative} was not published by any installed package "
                     f"under {root}")
            owners[relative] = names[0]
        result[component] = dict(sorted(owners.items()))
    return result


def _canonical_distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def site_packages(environment: Path) -> Path:
    """The single ``lib/python3*/site-packages`` directory of a Python environment."""

    found = sorted(environment.glob("lib/python3*/site-packages"))
    _require(len(found) == 1 and found[0].is_dir(),
             f"expected one lib/python3*/site-packages under {environment}, found {len(found)}")
    site = found[0].resolve()
    _require(site.is_relative_to(environment.resolve()),
             f"site-packages {found[0]} resolves outside the environment {environment}")
    return site


def _dist_info(site: Path, name: str) -> tuple[Path, str]:
    """The dist-info directory and version of distribution *name* under *site*."""

    matches = []
    for directory in sorted(site.glob("*.dist-info")):
        metadata = directory / "METADATA"
        if not metadata.is_file():
            continue
        headers = Parser().parsestr(metadata.read_text(encoding="utf-8"), headersonly=True)
        if _canonical_distribution(headers.get("Name", "")) == _canonical_distribution(name):
            matches.append((directory.resolve(), headers.get("Version", "")))
    _require(len(matches) == 1,
             f"wheel {name} needs exactly one dist-info under {site}, found {len(matches)}")
    return matches[0]


def _record_entries(record: Path, name: str) -> dict[str, str]:
    """Map each RECORD path of wheel *name* with a digest to its lowercase hex sha256."""

    entries: dict[str, str] = {}
    listed: set[str] = set()
    for row in csv.reader(record.read_text(encoding="utf-8").splitlines()):
        _require(len(row) == 3, f"wheel {name} RECORD row is not path,hash,size: {row!r}")
        path, digest, _ = row
        _require(path not in listed, f"wheel {name} RECORD lists {path} more than once")
        listed.add(path)
        if not digest:
            continue
        algorithm, _, encoded = digest.partition("=")
        _require(algorithm == "sha256" and bool(encoded),
                 f"wheel {name} RECORD entry {path} has no sha256 digest")
        entries[path] = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).hex()
    _require(bool(entries), f"wheel {name} RECORD lists no file digests")
    return entries


def wheel_mapping(paths) -> list[list[str]]:
    """The staging mapping rules that RECORD *paths* reach.

    ``<dir>/lib64`` and ``<dir>/include`` at their first occurrence below a
    site-packages directory, and a top-level ``<name>.libs``; sorted
    ``[source, target]`` pairs. _validate_wheel_mapping refuses a rule whose
    ``<dir>`` is not one top-level directory.
    """

    rules = set()
    for path in paths:
        parts = path.split("/")
        if parts[0].endswith(".libs") and len(parts) > 1:
            rules.add((parts[0], "lib"))
            continue
        for index, part in enumerate(parts[1:-1], start=1):
            if part in _WHEEL_MAPPING_DIRECTORIES:
                rules.add(("/".join(parts[:index + 1]), _WHEEL_MAPPING_DIRECTORIES[part]))
                break
    return [list(rule) for rule in sorted(rules)]


def _validate_wheel_mapping(mapping: object) -> list[tuple[str, str]]:
    _require(type(mapping) is list and bool(mapping), "wheel staging mapping is empty")
    rules = []
    for rule in mapping:
        _require(type(rule) is list and len(rule) == 2 and all(type(part) is str for part in rule),
                 f"wheel staging rule is not [source, target]: {rule!r}")
        source, target = rule
        parts = source.split("/")
        _require(all(part not in ("", ".", "..") for part in parts),
                 f"wheel staging source is not a canonical relative path: {source!r}")
        _require((len(parts) == 2 and _WHEEL_MAPPING_DIRECTORIES.get(parts[-1]) == target)
                 or (len(parts) == 1 and source.endswith(".libs") and target == "lib"),
                 f"wheel staging rule {source} -> {target} is not <top>/lib64 -> lib, "
                 "<top>/include -> include or <name>.libs -> lib, with <top> one top-level "
                 "site-packages directory")
        rules.append((source, target))
    _require(rules == sorted(set(rules)), "wheel staging mapping is not sorted and unique")
    sources = [source for source, _ in rules]
    _require(not any(other.startswith(source + "/") for source in sources for other in sources),
             "wheel staging sources nest")
    return rules


def _mapped(path: str, rules: list[tuple[str, str]]) -> str | None:
    """The runtime-relative target of RECORD *path*, or None when no rule maps it."""
    for source, target in rules:
        if path.startswith(source + "/"):
            suffix = path[len(source) + 1:]
            _require(all(part not in ("", ".", "..") for part in suffix.split("/")),
                     f"RECORD path {path} is not a canonical path below {source}")
            return f"{target}/{suffix}"
    return None


def _installed_files(directory: Path, site: Path) -> list[str]:
    """Each site-relative file and directory symlink under *directory*, except ``__pycache__/*.pyc``."""
    found = []
    for parent, directories, files in os.walk(directory):
        parent = Path(parent)
        for name in sorted(files) + sorted(entry for entry in directories
                                           if (parent / entry).is_symlink()):
            if parent.name == "__pycache__" and name.endswith(".pyc"):
                continue
            found.append((parent / name).relative_to(site).as_posix())
    return found


def _wheel_sources(
    site: Path, name: str, entries: dict[str, str], rules: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """The staging rules whose installed directory belongs to wheel *name*.

    A wheel owns the ``<top>/lib64`` and ``<top>/include`` of each top-level
    directory its RECORD lists, each top-level ``<name>.libs`` it lists, and
    its ``<name>.libs`` (the wheel file name's distribution component).
    Raises ValueError when an owned directory is installed and no rule stages
    it.
    """
    tops = {path.split("/")[0] for path in entries if "/" in path}
    owned = {f"{top}/{part}" for top in tops if not top.endswith(".dist-info")
             for part in _WHEEL_MAPPING_DIRECTORIES}
    owned |= {top for top in tops if top.endswith(".libs")}
    owned.add(re.sub(r"[-_.]+", "_", name).lower() + ".libs")
    sources = {source for source, _ in rules}
    unstaged = sorted(source for source in owned if (site / source).is_dir() and source not in sources)
    _require(not unstaged, f"wheel {name} installs {', '.join(unstaged)} under {site}, "
                           "which no staging rule stages")
    return [(source, target) for source, target in rules if source in owned]


def _wheel_package_roots(site: Path, sources: list[tuple[str, str]]) -> list[str]:
    """The runtime-relative directories the installed wheel trees stage into.

    Each directory in an installed source maps to a root below the source's
    target, except a shared staging directory (``lib/cmake``), whose
    directories are roots instead. Files directly in a target or shared
    directory are no root.
    """
    roots = set()
    pending = [(site / source, target) for source, target in sources]
    while pending:
        directory, target = pending.pop()
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if entry.name == "__pycache__" or entry.is_symlink() or not entry.is_dir():
                continue
            mapped = f"{target}/{entry.name}"
            if mapped in _SHARED_STAGING_DIRECTORIES:
                pending.append((entry, mapped))
            else:
                roots.add(mapped)
    return sorted(roots)


def _unrecorded_files(root: Path, roots: list[str], staged: set[str]) -> list[str]:
    """Each non-directory entry under *roots* in *root* that is not a staged path."""
    unrecorded = []
    for directory in roots:
        for parent, directories, files in os.walk(root / directory):
            for name in sorted(files) + sorted(entry for entry in directories
                                               if (Path(parent) / entry).is_symlink()):
                relative = (Path(parent) / name).relative_to(root).as_posix()
                if relative not in staged:
                    unrecorded.append(relative)
    return sorted(unrecorded)


def wheel_records(
    environment: Path, names: list[str], root: Path, mapping: list[list[str]] | None = None,
    *, required_files: set[Path] | None = None,
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    """Read and verify the wheel RECORDs of *names* from *environment* against *root*.

    Without *mapping*, derives it from the RECORDs (see wheel_mapping). Each
    distribution's ``files`` maps the root-relative staged path of each mapped
    RECORD entry to its digest, checked against the current bytes; with
    *required_files*, only those resolved paths are checked and listed.
    Without *required_files* (generation), no site-packages path may be listed
    by two wheels' RECORDs, every file installed in a source directory a
    wheel owns (see _wheel_sources) must have a digest row in that
    wheel's RECORD, and every file under each root the installed sources
    stage into (see _wheel_package_roots) must be a staged file of a listed
    wheel. Returns the mapping and
    ``[{name, version, record: {path, sha256}, files}]`` in *names* order.
    Raises ValueError naming a distribution without exactly one dist-info, a
    RECORD path listed twice in one RECORD or by two wheels at generation, a
    site-packages, dist-info, RECORD or staged
    file outside its environment or root, an unknown mapping rule or
    non-canonical mapped path, an owned directory no rule stages, or every
    installed file without a digest row and every missing, differing or
    unrecorded staged file.
    """

    environment = environment.resolve(strict=True)
    root = root.resolve(strict=True)
    site = site_packages(environment)
    found = []
    for name in names:
        dist_info, version = _dist_info(site, name)
        record = dist_info / "RECORD"
        _require(record.is_file(), f"wheel {name} has no RECORD under {dist_info}")
        record = record.resolve()
        _require(dist_info.is_relative_to(environment) and record.is_relative_to(environment),
                 f"wheel {name} RECORD {record} resolves outside the environment {environment}")
        found.append((name, version, record, _record_entries(record, name)))
    if mapping is None:
        mapping = wheel_mapping(path for *_, entries in found for path in entries)
    rules = _validate_wheel_mapping(mapping)
    sources = []
    if required_files is None:
        listers: dict[str, list[str]] = {}
        for name, _, _, entries in found:
            for path in entries:
                listers.setdefault(path, []).append(name)
        shared = [f"{path} ({', '.join(names)})" for path, names in sorted(listers.items()) if len(names) > 1]
        _require(not shared, f"site-packages paths are listed by more than one wheel RECORD: {', '.join(shared)}")
        for name, _, _, entries in found:
            owned = _wheel_sources(site, name, entries, rules)
            unlisted = [path for source, _ in owned for path in _installed_files(site / source, site)
                        if path not in entries]
            _require(not unlisted, f"wheel {name} installs files its RECORD lists without a digest "
                                   f"or not at all: {', '.join(unlisted)}")
            sources.extend(owned)
    distributions = []
    for name, version, record, entries in found:
        files: dict[str, str] = {}
        missing: list[str] = []
        differing: list[str] = []
        staged = 0
        for path, digest in entries.items():
            target = _mapped(path, rules)
            if target is None:
                continue
            staged += 1
            file = root / target
            if required_files is not None and file.resolve() not in required_files:
                continue
            _require(file.resolve().is_relative_to(root),
                     f"wheel {name} staged file {target} resolves outside {root}")
            if not file.is_file():
                missing.append(target)
            elif sha256(file) != digest:
                differing.append(target)
            else:
                files[target] = digest
        _require(staged > 0, f"wheel {name} stages no RECORD file through the mapping")
        _require(not missing, f"wheel {name} staged files are missing under {root}: {', '.join(missing)}")
        _require(not differing,
                 f"wheel {name} staged files differ from its RECORD under {root}: {', '.join(differing)}")
        distributions.append({"name": name, "version": version,
                              "record": {"path": str(record), "sha256": sha256(record)},
                              "files": dict(sorted(files.items()))})
    if required_files is None:
        staged_paths = {path for distribution in distributions for path in distribution["files"]}
        roots = _wheel_package_roots(site, sorted(set(sources)))
        unrecorded = _unrecorded_files(root, roots, staged_paths)
        _require(not unrecorded,
                 f"files under wheel-staged directories of {root} are listed by no wheel RECORD: "
                 f"{', '.join(unrecorded)}")
    return mapping, distributions


def runtime_marker_files(component: str, runtime: Path, rmm_library: Path, cccl_dir: Path) -> list[Path]:
    """The resolved files that prove the *component* (``rmm`` or ``cccl``) runtime release."""
    if component == "rmm":
        return [rmm_library.resolve(strict=True),
                (runtime / "lib/cmake/rmm/rmm-config-version.cmake").resolve(strict=True)]
    return [(cccl_dir / "cccl-config.cmake").resolve(strict=True),
            (cccl_dir / "cccl-config-version.cmake").resolve(strict=True)]


def _artifact(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256(path)}


def verify_runtime_package_origins(
    record: dict[str, Any], origins: dict[str, dict], rmm_library: dict, cccl_dir: Path,
) -> list[Path]:
    """Authenticate runtime releases against current published package proof files.

    The proof is either conda install records (``packages``) or wheel RECORDs
    (``wheels``), exactly one of them. Replays the install-record or RECORD
    identities and the selected RMM/CCCL marker bytes. Files outside these
    runtime proof markers are not checked for currentness.
    """
    validate_manifest_schema(record, "package")
    packages = record["packages"]
    wheels = record["wheels"]
    _require(type(packages) is list, "runtime package proof packages is not a list")
    _require(bool(packages) or wheels is not None,
             "runtime package origins have no package proof: the record lists neither conda "
             "install records nor wheel RECORDs")
    _require(not (packages and wheels is not None),
             "runtime package record lists both conda and wheel proofs")
    if wheels is not None:
        _require(type(wheels) is dict and set(wheels) == _WHEEL_FIELDS,
                 "runtime wheel proof fields differ")
        _require(type(wheels["distributions"]) is list and bool(wheels["distributions"])
                 and all(type(item) is dict and set(item) == _WHEEL_DISTRIBUTION_FIELDS
                         for item in wheels["distributions"]),
                 "runtime package origins have no wheel RECORD proof")
        names = [distribution["name"] for distribution in wheels["distributions"]]
    else:
        names = [package["name"] for package in packages]
    _require(len(set(names)) == len(names), "runtime package proof repeats a package")
    runtime = Path(record["runtime_root"]).resolve(strict=True)
    roots = [Path(record["candidate_root"]).resolve(strict=True), runtime]
    inputs = list(roots)
    lock = record["lock"]
    entries = None
    if wheels is not None:
        _require(lock is None, "runtime wheel proof names a conda lock")
        _require(roots[0] == runtime, "runtime wheel proof requires one staged prefix")
    if lock is not None:
        lock_path = Path(lock["path"])
        _require(sha256(lock_path) == lock["sha256"], "runtime package lock digest differs")
        entries = lock_entries(lock_path)
        inputs.append(lock_path)
    markers = {}
    versions = {}
    if "rmm" in origins:
        library = Path(rmm_library["path"]).resolve(strict=True)
        _require(sha256(library) == rmm_library["sha256"], "runtime RMM artifact digest differs")
        markers["rmm"] = runtime_marker_files("rmm", runtime, library, cccl_dir)
        versions["rmm"] = config_version(markers["rmm"][1])
        _require(origins["rmm"] == {"version": versions["rmm"]}, "runtime RMM package origin differs")
    if "cccl" in origins:
        cccl_dir = cccl_dir.resolve(strict=True)
        markers["cccl"] = runtime_marker_files("cccl", runtime, Path(rmm_library["path"]), cccl_dir)
        versions["cccl"] = config_version(markers["cccl"][1])
        _require(origins["cccl"] == {"version": versions["cccl"], "package": str(cccl_dir)},
                 "runtime CCCL package origin differs")
    required = {path for paths in markers.values() for path in paths}
    _require(all(path.is_relative_to(runtime) for path in required),
             "runtime package proof marker is outside its runtime root")
    if wheels is not None:
        environment = Path(wheels["environment"]).resolve(strict=True)
        _require(str(environment) == wheels["environment"], "runtime wheel environment is not canonical")
        _, current = wheel_records(environment, names, runtime, wheels["mapping"],
                                   required_files=required)
        checked = {}
        for expected, actual in zip(wheels["distributions"], current, strict=True):
            _require(type(expected["record"]) is dict and set(expected["record"]) == {"path", "sha256"}
                     and expected["record"]["path"] == actual["record"]["path"],
                     "runtime wheel RECORD path differs")
            _require(expected["record"]["sha256"] == actual["record"]["sha256"],
                     "runtime wheel RECORD digest differs")
            _require((expected["name"], expected["version"]) == (actual["name"], actual["version"]),
                     "runtime wheel distribution differs")
            _require(type(expected["files"]) is dict, "runtime wheel proof files is not an object")
            for relative, digest in actual["files"].items():
                _require(expected["files"].get(relative) == digest, "runtime wheel staged file differs")
                checked[(runtime / relative).resolve()] = digest
            inputs.append(Path(actual["record"]["path"]))
        inputs.append(environment)
        _require(required <= checked.keys(), "runtime wheel proof does not cover its markers")
        for component, version in versions.items():
            _require(record["versions"][component] == version, "runtime package release differs")
        _require(record["provenance"] == {}, "runtime wheel proof records conda provenance")
        return inputs
    current = package_records(roots, names, entries, required_files=required)
    package_roots = {str(path.resolve()): root for root in dict.fromkeys(roots)
                     for path, _ in conda_meta(root, None)}
    checked = {}
    for expected, actual in zip(packages, current, strict=True):
        _require({key: value for key, value in expected.items() if key != "files"}
                 == {key: value for key, value in actual.items() if key != "files"},
                 "runtime package install record differs")
        _require(type(expected.get("files")) is dict, "runtime package proof files is not an object")
        for relative, digest in actual["files"].items():
            _require(expected["files"].get(relative) == digest, "runtime package published file differs")
            checked[(package_roots[actual["record"]["path"]] / relative).resolve()] = digest
        inputs.append(Path(actual["record"]["path"]))
    _require(required <= checked.keys(), "runtime package proof does not cover its markers")
    for component, version in versions.items():
        _require(record["versions"][component] == version, "runtime package release differs")
    if "cccl" in origins:
        owners = provenance(runtime, {"cccl": markers["cccl"]}, entries)["cccl"]
        _require(record["provenance"].get("cccl") == {"version": versions["cccl"], "files": owners},
                 "runtime CCCL package provenance differs")
    return inputs


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def generate(arguments: argparse.Namespace) -> Path:
    candidate_root = arguments.candidate_root.resolve()
    runtime_root = arguments.runtime_root.resolve()
    spatial_root = arguments.spatial_root.resolve()
    candidate_library = arguments.candidate_library.resolve()
    rmm_library = arguments.rmm_library.resolve()
    cccl_dir = arguments.cccl_dir.resolve()
    cuda_compiler = arguments.cuda_compiler.resolve()
    cxx_compiler = arguments.cxx_compiler.resolve()
    for path in (candidate_root, runtime_root, spatial_root, cccl_dir):
        _require(path.is_dir(), f"directory is missing: {path}")
    for path in (candidate_library, rmm_library, cuda_compiler, cxx_compiler):
        _require(path.is_file(), f"file is missing: {path}")
    _require(
        candidate_library.is_relative_to(candidate_root),
        "the libcudf library must be inside the candidate root",
    )
    _require(
        rmm_library.is_relative_to(runtime_root) and cccl_dir.is_relative_to(runtime_root),
        "the RMM library and the CCCL package must be inside the runtime root",
    )

    versions = {
        "libcudf": config_version(candidate_root / "lib/cmake/cudf/cudf-config-version.cmake"),
        "rmm": config_version(runtime_root / "lib/cmake/rmm/rmm-config-version.cmake"),
        "cccl": config_version(cccl_dir / "cccl-config-version.cmake"),
        "cuda": arguments.cuda_version or nvcc_version(cuda_compiler),
    }
    lock = None
    entries = None
    if arguments.lock is not None:
        lock_path = arguments.lock.resolve()
        entries = lock_entries(lock_path)
        lock = _artifact(lock_path)
    wheels = None
    if arguments.python_environment is not None:
        _require(lock is None, "--lock names a conda lock; the wheel form has none")
        _require(candidate_root == runtime_root,
                 "the wheel form requires one staged prefix: the candidate root must be the runtime root")
        environment = arguments.python_environment.resolve(strict=True)
        major = versions["cuda"].split(".")[0]
        names = list(arguments.package or (name.format(major=major) for name in DEFAULT_WHEELS))
        mapping, distributions = wheel_records(environment, names, runtime_root)
        staged = {(runtime_root / path).resolve() for distribution in distributions
                  for path in distribution["files"]}
        uncovered = [str(path) for component in ("rmm", "cccl")
                     for path in runtime_marker_files(component, runtime_root, rmm_library, cccl_dir)
                     if path not in staged]
        _require(not uncovered, f"the wheel RECORDs do not cover runtime markers: {', '.join(uncovered)}")
        wheels = {"environment": str(environment), "mapping": mapping, "distributions": distributions}
        packages = []
        owners = {}
    else:
        names = list(arguments.package or DEFAULT_PACKAGES)
        packages = package_records([candidate_root, runtime_root], names, entries)
        cuda_headers = sorted(runtime_root.glob("targets/*/include/cuda_runtime.h"))
        _require(len(cuda_headers) == 1,
                 f"expected one targets/<arch>/include/cuda_runtime.h under {runtime_root}, "
                 f"found {len(cuda_headers)}")
        owners = provenance(runtime_root, {
            "cccl": [cccl_dir / "cccl-config.cmake", cccl_dir / "cccl-config-version.cmake"],
            "cuda": [cuda_compiler, arguments.cudart_library, cuda_headers[0]],
        }, entries)
        publishers: list[str] = []
        for component in owners.values():
            publishers += [
                name for name in component.values() if name not in names + publishers
            ]
        packages += package_records([candidate_root, runtime_root], publishers, entries)

    package_record = {
        "schema": PACKAGE_RECORD_SCHEMA,
        "kind": PACKAGE_RECORD_KIND,
        "candidate_root": str(candidate_root),
        "runtime_root": str(runtime_root),
        "packages": packages,
        "wheels": wheels,
        "lock": lock,
        "versions": versions,
        "provenance": {
            component: {"version": versions[component], "files": files}
            for component, files in owners.items()
        },
    }
    _require(set(package_record) == set(MANIFEST_DEFINITIONS["package"]["fields"]),
             "package record fields differ from canonical schema definition")
    protected = [candidate_root, runtime_root, spatial_root, cccl_dir, cxx_compiler]
    if arguments.lock is not None:
        protected.append(arguments.lock.resolve())
    if wheels is not None:
        protected.append(Path(wheels["environment"]))
    evidence, outputs = evidence_outputs(arguments.output_root, (
        "cudf-candidate-package-record.json", "runtime-lock.json",
        "runtime-installation.json", "phase0-candidate-manifest.json"), protected)
    evidence.mkdir(parents=True, exist_ok=True)
    package_record_path = outputs["cudf-candidate-package-record.json"]
    _write_json(package_record_path, package_record)

    candidate_files = inventory(candidate_root, CONDA_EXCLUDED)
    runtime_files = (
        candidate_files
        if runtime_root == candidate_root
        else inventory(runtime_root, CONDA_EXCLUDED)
    )
    spatial_files = inventory(spatial_root, CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED)
    selected = {
        "rmm": _artifact(rmm_library),
        "cuda_compiler": _artifact(cuda_compiler),
        "cxx_compiler": _artifact(cxx_compiler),
    }
    runtime_lock = {
        "schema": MANIFEST_IDENTITIES["runtime-lock"],
        "kind": "spatial-cudf-runtime-lock",
        "cuda": {"version": versions["cuda"], "root": str(runtime_root)},
        "rmm": {"version": versions["rmm"]},
        "cccl": {"version": versions["cccl"], "package": str(cccl_dir)},
        "selected_artifacts": selected,
    }
    runtime_lock_path = outputs["runtime-lock.json"]
    _write_json(runtime_lock_path, runtime_lock)
    runtime_installation = {
        "schema": MANIFEST_IDENTITIES["runtime-installation"],
        "kind": "spatial-cudf-runtime-installation",
        "root": str(runtime_root),
        "file_count": len(runtime_files),
        "inventory_sha256": inventory_digest(runtime_files),
    }
    runtime_installation_path = outputs["runtime-installation.json"]
    _write_json(runtime_installation_path, runtime_installation)

    record_sha = sha256(package_record_path)
    library = _artifact(candidate_library)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "kind": MANIFEST_KIND,
        "phase0_status": "complete",
        "candidate_origin": CANDIDATE_ORIGIN,
        "candidate": {
            "library_sha256": library["sha256"],
            "package_record_sha256": record_sha,
        },
        "sources_and_patches": {
            "package_record": {"path": str(package_record_path), "sha256": record_sha},
            "applied_patches": [],
        },
        "build_and_install": {
            "candidate_library": library,
            "candidate_install": {"root": str(candidate_root), "files": candidate_files},
        },
        "dependencies": {
            "runtime_and_transitive": {
                "installed_prefix": {"root": str(runtime_root), "files": runtime_files},
                "lock": _artifact(runtime_lock_path),
                "installation": _artifact(runtime_installation_path),
            }
        },
        "cugeo_geometry_cuda_sdk": {"root": str(spatial_root), "files": spatial_files},
        "toolchain": {
            "cmake_cache_values": {
                "CCCL_DIR": str(cccl_dir),
                "CMAKE_CUDA_COMPILER": str(cuda_compiler),
                "CMAKE_CXX_COMPILER": str(cxx_compiler),
            },
            "selected_artifacts": selected,
        },
        "inventory": {
            "candidate_file_count": len(candidate_files),
            "candidate_sha256": inventory_digest(candidate_files),
            "runtime_file_count": len(runtime_files),
            "runtime_sha256": inventory_digest(runtime_files),
            "cugeo_geometry_cuda_file_count": len(spatial_files),
            "cugeo_geometry_cuda_sha256": inventory_digest(spatial_files),
        },
    }
    _require(set(manifest) == set(MANIFEST_DEFINITIONS["phase0"]["fields"]) | set(MANIFEST_DEFINITIONS["phase0"]["optional_fields"]),
             "Phase-0 fields differ from canonical schema definition")
    manifest_path = outputs["phase0-candidate-manifest.json"]
    _write_json(manifest_path, manifest)
    return manifest_path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    result.add_argument("--output-root", type=Path, required=True,
                        help="directory that receives evidence/*.json")
    result.add_argument("--candidate-root", type=Path, required=True,
                        help="install prefix that provides libcudf")
    result.add_argument("--runtime-root", type=Path,
                        help="prefix providing RMM, CCCL and CUDA (default: candidate root)")
    result.add_argument("--spatial-root", type=Path, required=True,
                        help="installed cugeo-geometry-cuda SDK")
    result.add_argument("--candidate-library", type=Path,
                        help="default: <candidate-root>/lib/libcudf.so")
    result.add_argument("--rmm-library", type=Path,
                        help="default: <runtime-root>/lib/librmm.so")
    result.add_argument("--cccl-dir", type=Path,
                        help="CCCL CMake package directory (default: "
                             "<runtime-root>/lib/rapids/cmake/cccl)")
    result.add_argument("--cuda-compiler", type=Path,
                        help="default: <runtime-root>/bin/nvcc")
    result.add_argument("--cxx-compiler", type=Path, required=True)
    result.add_argument("--cudart-library", type=Path,
                        help="CUDA runtime library (default: <runtime-root>/lib/libcudart.so)")
    result.add_argument("--cuda-version", help="default: read from nvcc --version")
    result.add_argument("--package", action="append",
                        help="conda package or, with --python-environment, wheel distribution "
                             "to record (repeatable; default: libcudf, librmm, or "
                             "libcudf-cu<N>, librmm-cu<N> for CUDA major <N>); the conda CCCL "
                             "and CUDA provenance packages are always added")
    result.add_argument("--python-environment", type=Path,
                        help="Python environment whose wheel RECORDs prove a prefix staged from "
                             "its wheels; records the wheel form instead of conda-meta records")
    result.add_argument("--lock", type=Path,
                        help="conda explicit lock of the environment "
                             "(<url>/<name>-<version>-<build>.conda#<sha256> lines); every "
                             "recorded package must be one of its entries, and only its "
                             "entries publish provenance files or vouch for overwritten "
                             "files")
    return result


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["config-version"]:
        if len(argv) != 2:
            print("usage: prebuilt_package_manifest.py config-version FILE", file=sys.stderr)
            return 2
        try:
            print(config_version(Path(argv[1])))
        except (ValueError, OSError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        return 0
    arguments = parser().parse_args(argv)
    if arguments.runtime_root is None:
        arguments.runtime_root = arguments.candidate_root
    runtime = arguments.runtime_root
    arguments.candidate_library = (
        arguments.candidate_library or arguments.candidate_root / "lib/libcudf.so"
    )
    arguments.rmm_library = arguments.rmm_library or runtime / "lib/librmm.so"
    arguments.cccl_dir = arguments.cccl_dir or runtime / "lib/rapids/cmake/cccl"
    arguments.cuda_compiler = arguments.cuda_compiler or runtime / "bin/nvcc"
    arguments.cudart_library = arguments.cudart_library or runtime / "lib/libcudart.so"
    try:
        print(generate(arguments))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

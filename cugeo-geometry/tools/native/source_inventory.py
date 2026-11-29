#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical source inventory and candidate-manifest replay.

Field sets and value-meaning definitions own each schema identity. A change to
normalization or value source must update that definition with its writer and
verifier; changing implementation alone does not change the declared format.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any


SOURCE_MANIFEST_KIND = "spatial-cudf-candidate-source-manifest"
VCS_CONTROL_NAMES = frozenset({".git", ".hg", ".svn"})
INVENTORY_POLICY = {
    "vcs_control_entries": "excluded",
    "excluded_names": sorted(VCS_CONTROL_NAMES),
    "symlinks": "follow-internal-files-and-acyclic-directories",
}
# The SDK's test-support directory, which only an SDK built with BUILD_TESTING
# installs (backends/cuda/cmake/TestSupportTargets.cmake): inventories
# of an installed SDK leave it out, so they do not depend on BUILD_TESTING.
CUGEO_GEOMETRY_CUDA_SDK_EXCLUDED = ("share/cugeo-geometry-cuda/test-support",)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
SOURCE_MANIFEST_KEYS = {
    "schema",
    "kind",
    "inventory_policy",
    "source_root",
    "origin",
    "files",
    "file_count",
    "inventory_sha256",
    "patches",
}
PHASE0_KEYS = {
    "schema",
    "kind",
    "phase0_status",
    "candidate",
    "sources_and_patches",
    "build_and_install",
    "dependencies",
    "cugeo_geometry_cuda_sdk",
    "toolchain",
    "inventory",
}
PACKAGE_RECORD_KEYS = {"schema", "kind", "candidate_root", "runtime_root", "packages", "wheels", "lock", "versions", "provenance"}

PATCH_RECORD_KEYS = {"id", "order", "path", "sha256"}
PATCH_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_.-]*")
PATCH_SET_INDEX = "patch-ids.json"
PATCH_SET_KIND = "spatial-cudf-libcudf-patch-ids"
# Canonical definitions bind field interpretation as well as document shape.
MANIFEST_DEFINITIONS = {
    "source": {
        "kind": SOURCE_MANIFEST_KIND,
        "fields": sorted(SOURCE_MANIFEST_KEYS),
        "inventory_policy": INVENTORY_POLICY,
        "origin": {"path": "canonical-absolute-path", "commit": "git-sha1", "describe": "nonempty-utf8",
                   "snapshot": "optional exact original snapshots record and base-inventory file references; replay actual bytes through inventory and Velox preparation"},
        "files": "canonical-relative-path to lowercase-sha256; replay exact source bytes",
        "inventory": "sha256(sorted path=digest\\n); count equals files",
        "patches": "ordered unique id, one-based order, path, sha256 OR velox-cudf authority/prepared_identity path+sha256, base commit/base_patch_ids/base_inventory_sha256, ordered name/sha256; replay through prepare-velox load/check_cudf",
    },
    "phase0": {
        "kind": "spatial-cudf-phase0-candidate-manifest",
        "fields": sorted(PHASE0_KEYS),
        "optional_fields": ["candidate_origin"],
        "candidate_origin": "source-build when absent; prebuilt-package otherwise",
        "source-build": "candidate.library_sha256,source_manifest_sha256; sources_and_patches.candidate={path,sha256}; build_and_install.cmake_cache={path,sha256}",
        "prebuilt-package": "candidate.library_sha256,package_record_sha256; sources_and_patches.package_record={path,sha256}",
        "phase0_status": "complete",
        "artifacts": "canonical absolute paths; lowercase SHA256 of exact file bytes",
        "inventories": "candidate/runtime/cugeo-geometry-cuda root,files; count and sorted path=digest hash; SDK test support excluded",
        "patches": "sources_and_patches.applied_patches: source patches definition; Velox authority selected explicitly, exact content equal to source provenance",
        "toolchain": "cmake_cache_values: CCCL_DIR,CMAKE_CUDA_COMPILER,CMAKE_CXX_COMPILER; selected_artifacts: rmm,cuda_compiler,cxx_compiler",
    },
    "package": {
        "kind": "spatial-cudf-candidate-package-record",
        "fields": sorted(PACKAGE_RECORD_KEYS),
        "packages": "name,version,build,channel,url,sha256,md5; installed files checked against conda install records; lock matches name,version,build,archive SHA256",
        "wheels": "null, or environment canonical absolute path; mapping sorted unique [source,target] of <pkg>/lib64->lib, <pkg>/include->include, <name>.libs->lib; distributions name,version,record path/SHA256 of the dist-info RECORD in the environment's site-packages, files runtime-relative path to RECORD sha256 of staged bytes; exclusive with nonempty packages",
        "versions": "libcudf,rmm,cccl,cuda resolved releases",
        "provenance": "cccl/cuda version and publishing-package files; exact installed-byte SHA256",
    },
    "runtime-lock": {
        "kind": "spatial-cudf-runtime-lock",
        "fields": ["schema", "kind", "cuda", "rmm", "cccl", "selected_artifacts"],
        "meaning": "CUDA version/root; RMM/CCCL own-Git origin, authenticated snapshot origin or resolved package release; selected rmm,cuda_compiler,cxx_compiler path/SHA256",
    },
    "runtime-installation": {
        "kind": "spatial-cudf-runtime-installation",
        "fields": ["schema", "kind", "root", "file_count", "inventory_sha256"],
        "meaning": "canonical installed root; file count; SHA256 of sorted path=digest\\n inventory",
    },
    "patch-index": {
        "kind": PATCH_SET_KIND,
        "fields": ["kind", "schema", "patches"],
        "patches": "id,file; every regular *.patch exactly once; ID may name multiple release-specific files",
    },
}
MANIFEST_IDENTITIES = {
    name: hashlib.sha256(json.dumps(definition, sort_keys=True, separators=(",", ":"),
                                  ensure_ascii=True).encode("ascii")).hexdigest()
    for name, definition in MANIFEST_DEFINITIONS.items()
}
SOURCE_MANIFEST_SCHEMA = MANIFEST_IDENTITIES["source"]
PATCH_SET_SCHEMA = MANIFEST_IDENTITIES["patch-index"]


def validate_manifest_schema(document: object, name: str) -> None:
    if (type(document) is not dict
            or document.get("schema") != MANIFEST_IDENTITIES[name]
            or document.get("kind") != MANIFEST_DEFINITIONS[name]["kind"]):
        raise ValueError(f"{name} schema identity is missing, unknown or mismatched")


# The cugeo-geometry directory, and cugeo-geometry-cudf's libcudf patch set within it.
CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY_RELATIVE = PurePosixPath("backends/cudf/patches")
LIBRARY_ROOT = Path(__file__).resolve().parents[2]
CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY = LIBRARY_ROOT / CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY_RELATIVE
VELOX_PATCH_MANIFEST = LIBRARY_ROOT / "backends/velox/patches/manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(root: Path, excluded: tuple[str, ...] = ()) -> dict[str, str]:
    """Hash files under *root*, following acyclic directory links.

    VCS control entries are skipped by basename whether they are directories,
    regular files, or symlinks. Entries whose root-relative POSIX path is in
    *excluded* are skipped with everything under them. Internal file and
    acyclic directory links are followed; broken links, external escapes, and
    cycles fail closed.
    """

    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"source root is missing or not a directory: {root}")
    files: dict[str, str] = {}

    def visit(directory: Path, real_ancestors: frozenset[Path]) -> None:
        for entry in sorted(os.scandir(directory), key=lambda item: item.name):
            if entry.name in VCS_CONTROL_NAMES:
                continue
            path = Path(entry.path)
            if path.relative_to(root).as_posix() in excluded:
                continue
            if path.is_symlink():
                try:
                    resolved = path.resolve(strict=True)
                    relative_target = resolved.relative_to(root)
                except (OSError, RuntimeError, ValueError) as error:
                    raise ValueError(
                        f"source inventory symlink escapes its root or is broken: {path}"
                    ) from error
                if any(part in VCS_CONTROL_NAMES for part in relative_target.parts):
                    raise ValueError(
                        "source inventory symlink targets excluded VCS control "
                        f"metadata: {path}"
                    )
                if resolved.is_dir():
                    if resolved in real_ancestors:
                        raise ValueError(
                            f"source inventory directory symlink cycles: {path}"
                        )
                    visit(path, real_ancestors | {resolved})
                elif resolved.is_file():
                    files[path.relative_to(root).as_posix()] = sha256(path)
                else:
                    raise ValueError(
                        f"source inventory symlink target is unsupported: {path}"
                    )
                continue
            if path.is_dir():
                resolved = path.resolve()
                if resolved not in real_ancestors:
                    visit(path, real_ancestors | {resolved})
            elif path.is_file():
                files[path.relative_to(root).as_posix()] = sha256(path)

    visit(root, frozenset({root}))
    return files


def inventory_digest(files: dict[str, str]) -> str:
    material = "".join(f"{path}={digest}\n" for path, digest in sorted(files.items()))
    return hashlib.sha256(material.encode()).hexdigest()


def source_manifest(
    source_root: Path,
    *,
    origin: dict[str, str],
    patches: list[dict[str, Any]] | dict[str, Any],
) -> dict[str, Any]:
    files = inventory(source_root)
    policy = {**INVENTORY_POLICY, "excluded_names": list(INVENTORY_POLICY["excluded_names"])}
    return {
        "schema": SOURCE_MANIFEST_SCHEMA,
        "kind": SOURCE_MANIFEST_KIND,
        "inventory_policy": policy,
        "source_root": str(source_root.resolve()),
        "origin": origin,
        "files": files,
        "file_count": len(files),
        "inventory_sha256": inventory_digest(files),
        "patches": patches,
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def require_disjoint_output(output: Path, protected_directories) -> None:
    """Reject overlapping paths and files sharing a protected input's inode."""
    output = output.resolve()
    roots = [root.resolve() for root in protected_directories]
    for root in roots:
        _require(not output.is_relative_to(root),
                 f"output directory is inside protected retained input: {root}")
        _require(not root.is_relative_to(output),
                 f"output directory contains protected retained input: {root}")
    try:
        output_stat = output.stat()
    except FileNotFoundError:  # fail-open-ok: an absent output has no inode to alias
        return
    if not stat.S_ISREG(output_stat.st_mode):
        return
    output_identity = (output_stat.st_dev, output_stat.st_ino)
    pending = list(roots)
    visited = set()
    while pending:
        path = pending.pop()
        try:
            entry = path.stat()
        except FileNotFoundError:  # fail-open-ok: an absent input entry has no inode to alias
            continue
        identity = (entry.st_dev, entry.st_ino)
        _require(identity != output_identity, f"output file shares protected retained input: {path}")
        if stat.S_ISDIR(entry.st_mode) and identity not in visited:
            visited.add(identity)
            with os.scandir(path) as entries:
                pending.extend(Path(item.path) for item in entries)


def evidence_outputs(closure: Path, names: tuple[str, ...], protected_inputs) -> tuple[Path, dict[str, Path]]:
    """Resolve and protect every publication target before creating directories."""
    evidence = (closure / "evidence").resolve()
    outputs = {name: (evidence / name).resolve() for name in names}
    for output in (evidence, *outputs.values()):
        require_disjoint_output(output, protected_inputs)
    return evidence, outputs


def _canonical_relative_path(value: object, subject: str = "source manifest path") -> str:
    _require(type(value) is str and bool(value), f"{subject} is invalid")
    path = PurePosixPath(value)
    _require(
        not path.is_absolute()
        and value == path.as_posix()
        and "\\" not in value
        and not any(character in value for character in ("\0", "\r", "\n", "="))
        and all(part not in {"", ".", ".."} for part in path.parts),
        f"{subject} is non-canonical: {value!r}",
    )
    _require(
        not any(part in VCS_CONTROL_NAMES for part in path.parts),
        f"{subject} names excluded VCS control metadata: {value!r}",
    )
    return value


def _external_absolute_path(value: object, subject: str) -> str:
    """Validate an external identity path without dereferencing mutable state."""

    _require(type(value) is str and bool(value), f"{subject} is invalid")
    _require(
        Path(value).is_absolute()
        and value == os.path.normpath(value)
        and "\\" not in value
        and not any(character in value for character in ("\0", "\r", "\n", "=")),
        f"{subject} is not canonical",
    )
    return value


def validate_patch_records(records: object, label: str) -> list[dict[str, Any]]:
    """Validate an ordered list of applied-patch records.

    Each record is ``{"id", "order", "path", "sha256"}``: a unique ID, its
    one-based position, the patch file's SHA-256, and ``path``, where the
    writer found the file: a canonical absolute path in retained closures, or
    a path relative to the cugeo-geometry directory. ``path`` is never
    resolved; a patch is found by ID and digest (``resolve_patch``).
    """

    _require(type(records) is list, f"{label} is not an array")
    identities: set[str] = set()
    for index, record in enumerate(records, 1):
        _require(
            type(record) is dict and set(record) == PATCH_RECORD_KEYS,
            f"{label} entry {index} fields differ",
        )
        identifier = record.get("id")
        _require(
            type(identifier) is str
            and PATCH_ID_PATTERN.fullmatch(identifier) is not None
            and type(record.get("order")) is int
            and record.get("order") == index,
            f"{label} entry {index} identity or order differs",
        )
        _require(identifier not in identities, f"{label} entry {index} id is duplicated")
        identities.add(identifier)
        path = record.get("path")
        if type(path) is str and PurePosixPath(path).is_absolute():
            _external_absolute_path(path, f"{label} entry {index} path")
        else:
            _canonical_relative_path(path, f"{label} entry {index} path")
        _require(
            type(record.get("sha256")) is str
            and SHA256_PATTERN.fullmatch(record["sha256"]) is not None,
            f"{label} entry {index} digest is invalid",
        )
    return records


def load_patch_set(directory: Path) -> dict[str, tuple[Path, ...]]:
    """The patch files of *directory* by ID, read from its ``patch-ids.json``.

    The index is ``{"kind", "schema", "patches": [{"id", "file"}, ...]}`` and
    lists every ``*.patch`` file of *directory* exactly once, by bare file
    name. One ID may name several files, one per cuDF release it applies to.
    Raises ValueError when the index is unreadable or malformed, names a
    missing file, or leaves out a ``*.patch`` file of the directory.
    """

    directory = directory.resolve()
    index_path = directory / PATCH_SET_INDEX
    try:
        document = json.loads(index_path.read_bytes(), object_pairs_hook=_unique_object)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"patch set index is unreadable: {index_path}") from error
    _require(
        type(document) is dict
        and set(document) == {"kind", "schema", "patches"}
        and document.get("kind") == PATCH_SET_KIND
        and document.get("schema") == PATCH_SET_SCHEMA
        and type(document.get("patches")) is list,
        f"patch set index {index_path} has mismatched schema identity for "
        f"{PATCH_SET_KIND} document",
    )
    patch_set: dict[str, list[Path]] = {}
    listed: set[str] = set()
    for entry in document["patches"]:
        _require(
            type(entry) is dict
            and set(entry) == {"id", "file"}
            and type(entry.get("id")) is str
            and PATCH_ID_PATTERN.fullmatch(entry["id"]) is not None
            and type(entry.get("file")) is str,
            f"patch set index entry is invalid: {entry!r}",
        )
        name = entry["file"]
        _require(
            name.endswith(".patch") and PurePosixPath(name).name == name,
            f"patch set index file is not a patch file name: {name!r}",
        )
        _require(name not in listed, f"patch set index lists {name} twice")
        listed.add(name)
        path = directory / name
        _require(
            path.is_file() or path.is_symlink(),
            f"patch set index names a missing patch file: {path}",
        )
        _require(
            path.is_file() and not path.is_symlink(),
            f"patch set index file {name} is not a regular file",
        )
        patch_set.setdefault(entry["id"], []).append(path)
    unlisted = sorted(
        path.name for path in directory.glob("*.patch") if path.name not in listed
    )
    _require(not unlisted, f"patch set index leaves out {', '.join(unlisted)}")
    return {identifier: tuple(paths) for identifier, paths in patch_set.items()}


def resolve_patch(
    patch_set: dict[str, tuple[Path, ...]], identifier: str, digest: str
) -> Path:
    """The file of *patch_set* with ID *identifier* whose SHA-256 is *digest*.

    Raises ValueError when no file has the ID, when the digest matches no
    file with the ID, or when it matches more than one.
    """

    candidates = patch_set.get(identifier)
    _require(bool(candidates), f"patch {identifier} is not in the patch set")
    digests = {path: sha256(path) for path in candidates}
    matches = [path for path, actual in digests.items() if actual == digest]
    _require(
        bool(matches),
        f"patch {identifier} digest {digest} differs from "
        + ", ".join(f"{path} ({actual})" for path, actual in digests.items()),
    )
    _require(
        len(matches) == 1,
        f"patch {identifier} digest {digest} is the content of more than one "
        "file listed under that ID: " + ", ".join(str(path) for path in matches),
    )
    return matches[0]


def resolve_applied_patches(
    records: object, directory: Path, label: str
) -> list[Path]:
    """Validate *records* and resolve each by ID and digest in *directory*.

    Raises ValueError naming every recorded ID the patch set does not hold,
    before any digest is compared.
    """

    patch_set = load_patch_set(directory)
    records = validate_patch_records(records, label)
    unknown = [record["id"] for record in records if record["id"] not in patch_set]
    _require(
        not unknown,
        f"{label} name patch IDs that the patch set of {directory} does not "
        f"hold: {', '.join(unknown)}; rebuild the dependency closure from the "
        "current patch set",
    )
    return [resolve_patch(patch_set, record["id"], record["sha256"]) for record in records]


def patch_record(identifier: str, order: int, path: Path, directory: Path) -> dict[str, Any]:
    """The applied-patch record of *path*, which *directory* lists as *identifier*.

    ``path`` is recorded relative to the cugeo-geometry directory when
    *directory* lies inside it, and as its canonical absolute path otherwise.
    Raises ValueError unless *path* is a file of *directory* listed under
    *identifier*.
    """

    path = path.resolve()
    _require(
        path in load_patch_set(directory).get(identifier, ()),
        f"patch {identifier} is not {path} in the patch set of {directory}",
    )
    try:
        recorded = path.relative_to(LIBRARY_ROOT).as_posix()
    except ValueError:
        recorded = str(path)
    return {"id": identifier, "order": order, "path": recorded, "sha256": sha256(path)}


def _velox_validator():
    path = LIBRARY_ROOT / "backends/velox/tools/prepare-velox.py"
    spec = importlib.util.spec_from_file_location("prepare_velox", path)
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    return validator


def source_origin(
    root: Path, name: str, records: Path | None = None,
    base_inventory: Path | None = None, provenance: dict | None = None,
    *, protected_inputs: list[Path] | None = None,
) -> dict[str, Any]:
    """Authenticate own-Git origins or original snapshot inventories.

    A patched cuDF snapshot replays the selected Velox series on the recorded
    base inventory. Original receipts and source trees are read-only inputs.
    The optional collector receives authenticated roots and records, including
    resolved own-Git metadata and common directories.
    """
    root = root.resolve(strict=True)
    if records is None:
        _require((root / ".git").exists() or (root / "HEAD").is_file(),
                 f"{name} source has no own Git metadata; supply original snapshot records")
        environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
        git_dir = Path(subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--absolute-git-dir"],
            text=True, env=environment).strip()).resolve(strict=True)
        if git_dir != root:
            top = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                text=True, env=environment).strip()
            _require(Path(top).resolve() == root,
                     f"{name} source inherited an enclosing Git identity")
        common = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
            text=True, env=environment).strip()
        common_dir = (root / common).resolve(strict=True)
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, env=environment).strip()
        describe = subprocess.check_output(
            ["git", "-C", str(root), "describe", "--always", "--dirty"],
            text=True, env=environment).strip()
        if protected_inputs is not None:
            protected_inputs.extend((root, git_dir, common_dir))
        return {"path": str(root), "commit": commit, "describe": describe}
    records = records.resolve(strict=True)
    document = json.loads(records.read_bytes(), object_pairs_hook=_unique_object)
    _require(type(document) is dict and type(document.get("snapshots")) is list,
             "original source records have no snapshots array")
    matches = [entry for entry in document["snapshots"]
               if type(entry) is dict and entry.get("name") == name]
    _require(len(matches) == 1, f"original source records must name {name} exactly once")
    entry = matches[0]
    for field, pattern in (("commit", COMMIT_PATTERN), ("tree", COMMIT_PATTERN),
                           ("inventory_sha256", SHA256_PATTERN), ("archive_sha256", SHA256_PATTERN)):
        _require(type(entry.get(field)) is str and pattern.fullmatch(entry[field]),
                 f"{name} original source {field} is invalid")
    _require(type(entry.get("file_count")) is int and entry["file_count"] > 0,
             f"{name} original source file count is invalid")
    _external_absolute_path(entry.get("source"), f"{name} original source")
    snapshot = {"records": {"path": str(records), "sha256": sha256(records)},
                "name": name, "source_root": str(root)}
    actual = inventory(root)
    if provenance is not None:
        _require(base_inventory is not None, "patched cuDF requires its original base inventory")
        _require(entry["commit"] == provenance["base"]["commit"],
                 "cuDF origin commit differs from Velox base commit")
        base_inventory = base_inventory.resolve(strict=True)
        base = json.loads(base_inventory.read_bytes(), object_pairs_hook=_unique_object)
        _require(type(base) is dict, "cuDF base inventory is not an object")
        _require(base.get("source") == entry["source"] and type(base.get("files")) is dict,
                 "cuDF base inventory source or files differ from original record")
        base_files = inventory(Path(base["source"]))
        _require(bool(base_files) and type(base.get("file_count")) is int
                 and base_files == base["files"] and len(base_files) == base["file_count"]
                 and inventory_digest(base_files) == base.get("inventory_sha256")
                 == provenance["base"]["base_inventory_sha256"],
                 "cuDF original base inventory differs")
        validator = _velox_validator()
        authority = Path(provenance["authority"]["path"]).resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix="cudf-origin-") as directory:
            prepared = Path(directory) / "source"
            shutil.copytree(base["source"], prepared, ignore=shutil.ignore_patterns(*VCS_CONTROL_NAMES))
            try:
                manifest = validator.load(authority.parent)
                validator.apply_series(prepared, manifest["cudf"]["patches"], authority.parent)
            except validator.ManifestError as error:
                raise ValueError(f"cuDF prepared origin rejected: {error}") from error
            _require(inventory(prepared) == actual, "cuDF snapshot bytes differ from prepared origin")
        snapshot["base_inventory"] = {"path": str(base_inventory), "sha256": sha256(base_inventory)}
    else:
        _require(type(entry.get("file_count")) is int and len(actual) == entry["file_count"]
                 and inventory_digest(actual) == entry.get("inventory_sha256"),
                 f"{name} snapshot bytes differ from original inventory")
    if protected_inputs is not None:
        protected_inputs.append(records)
        if "base_inventory" in snapshot:
            protected_inputs.append(base_inventory)
        protected_inputs.extend((root, Path(entry["source"])))
    return {"path": entry["source"], "commit": entry["commit"],
            "describe": entry["commit"], "snapshot": snapshot}


def validate_snapshot_origin(
    origin: dict, provenance: dict | None = None, velox_manifest: Path = VELOX_PATCH_MANIFEST,
) -> list[Path]:
    """Authenticate a captured source origin; return its protected inputs."""
    _require(type(origin) is dict, "source origin is not an object")
    inputs: list[Path] = []
    if "snapshot" not in origin:
        _require(set(origin) == {"path", "commit", "describe"}, "source origin proof is missing")
        _external_absolute_path(origin["path"], "source origin path")
        try:
            expected = source_origin(Path(origin["path"]), "source", protected_inputs=inputs)
        except subprocess.CalledProcessError as error:
            raise ValueError(f"source own-Git origin rejected: {error}") from error
        _require(origin == expected, "source own-Git origin differs")
        return inputs
    snapshot = origin["snapshot"]
    _require(type(snapshot) is dict and set(snapshot) in (
        {"records", "name", "source_root"}, {"records", "name", "source_root", "base_inventory"}),
        "snapshot origin fields differ")
    for key in ("records", "base_inventory"):
        if key in snapshot:
            record = snapshot[key]
            _require(type(record) is dict and set(record) == {"path", "sha256"},
                     "snapshot input reference fields differ")
            _external_absolute_path(record["path"], "snapshot input")
            path = Path(record["path"])
            _require(sha256(path) == record["sha256"], "snapshot input digest differs")
    if provenance is not None:
        provenance = {**provenance, "authority": {**provenance["authority"], "path": str(velox_manifest)}}
    expected = source_origin(Path(snapshot["source_root"]), snapshot["name"],
                             Path(snapshot["records"]["path"]),
                             Path(snapshot["base_inventory"]["path"]) if "base_inventory" in snapshot else None,
                             provenance, protected_inputs=inputs)
    _require(origin == expected, "snapshot origin record differs")
    return inputs


def verify_runtime_origins(path: Path, phase0_manifest: Path | None = None) -> list[Path]:
    """Authenticate runtime origins and return their protected inputs.

    Package releases require the Phase-0 manifest's hash-bound package proof.
    """
    document = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    validate_manifest_schema(document, "runtime-lock")
    inputs = []
    package_origins = {}
    for key in ("rmm", "cccl"):
        origin = document[key]
        if type(origin) is dict and set(origin) == ({"version"} if key == "rmm" else {"version", "package"}):
            package_origins[key] = origin
        else:
            if type(origin) is dict and "snapshot" in origin:
                _require(type(origin["snapshot"]) is dict
                         and origin["snapshot"].get("name") == key, "runtime origin component differs")
            inputs.extend(validate_snapshot_origin(origin))
    if package_origins:
        _require(phase0_manifest is not None, "runtime package origins require Phase-0 package proof")
        phase0 = json.loads(phase0_manifest.read_bytes(), object_pairs_hook=_unique_object)
        validate_manifest_schema(phase0, "phase0")
        runtime = phase0["dependencies"]["runtime_and_transitive"]
        _require(Path(runtime["lock"]["path"]).resolve() == path.resolve()
                 and runtime["lock"]["sha256"] == sha256(path), "runtime origin lock differs from Phase-0")
        selected = phase0["toolchain"]["selected_artifacts"]
        _require(document["selected_artifacts"] == selected, "runtime origin selected artifacts differ")
        reference = phase0["sources_and_patches"].get("package_record")
        _require(type(reference) is dict and set(reference) == {"path", "sha256"},
                 "runtime package origins have no package record")
        record_path = Path(_external_absolute_path(reference["path"], "runtime package record"))
        _require(sha256(record_path) == reference["sha256"]
                 == phase0["candidate"]["package_record_sha256"], "runtime package record digest differs")
        record = json.loads(record_path.read_bytes(), object_pairs_hook=_unique_object)
        validate_manifest_schema(record, "package")
        _require(record["runtime_root"] == runtime["installed_prefix"]["root"] == document["cuda"]["root"],
                 "runtime package root differs")
        try:
            from .prebuilt_package_manifest import verify_runtime_package_origins
        except ImportError:
            from prebuilt_package_manifest import verify_runtime_package_origins
        inputs.extend(verify_runtime_package_origins(
            record, package_origins, selected["rmm"],
            Path(phase0["toolchain"]["cmake_cache_values"]["CCCL_DIR"])))
        inputs.append(record_path)
    return inputs


def velox_provenance(manifest: Path, identity: Path) -> dict[str, Any]:
    """Capture the selected Velox authority and its checked prepared cuDF identity.

    Base identifiers and ordered patch names retain the Velox owner's spelling.
    They are not Phase-0 IDs and grant no ID-based resource capabilities.
    """

    validator = _velox_validator()
    manifest, identity = manifest.resolve(strict=True), identity.resolve(strict=True)
    _require(manifest.name == "manifest.json", "Velox authority must be manifest.json")
    try:
        authority = validator.load(manifest.parent)
        validator.check_cudf(identity, authority)
    except (validator.ManifestError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Velox cuDF provenance rejected: {error}") from error
    return {
        "kind": "velox-cudf",
        "authority": {"path": str(manifest), "sha256": sha256(manifest)},
        "prepared_identity": {"path": str(identity), "sha256": sha256(identity)},
        "base": {key: authority["cudf"][key] for key in
                 ("commit", "base_patch_ids", "base_inventory_sha256")},
        "patches": [{"name": entry["file"], "sha256": entry["sha256"]}
                    for entry in authority["cudf"]["patches"]],
    }


def validate_patch_provenance(
    records: object, label: str, velox_manifest: Path = VELOX_PATCH_MANIFEST,
) -> list[dict[str, Any]] | dict[str, Any]:
    """Check ID record shape, or replay a Velox record against the selected authority."""

    if type(records) is list:
        return validate_patch_records(records, label)
    _require(type(records) is dict and set(records) == {
        "kind", "authority", "prepared_identity", "base", "patches"},
        f"{label} provenance fields differ")
    for key in ("authority", "prepared_identity"):
        record = records[key]
        _require(type(record) is dict and set(record) == {"path", "sha256"},
                 f"{label} {key} fields differ")
        _external_absolute_path(record["path"], f"{label} {key} path")
    try:
        expected = velox_provenance(velox_manifest, Path(records["prepared_identity"]["path"]))
        _require(records["authority"]["sha256"] == expected["authority"]["sha256"],
                 f"{label} selected Velox authority differs")
        # Authority paths can move between checkouts; its exact bytes cannot.
        expected["authority"]["path"] = records["authority"]["path"]
        _require(records == expected, f"{label} Velox provenance differs")
    except OSError as error:
        raise ValueError(f"{label} Velox input is unreadable: {error}") from error
    return records


def resolve_manifest_patches(
    manifest: Path, directory: Path, velox_manifest: Path = VELOX_PATCH_MANIFEST,
) -> list[dict[str, Any]]:
    """Resolve the applied patches of a Phase-0 candidate manifest.

    Returns ordered ID or name, order, SHA-256 and resolved file. A source-built
    closure's source and Phase-0 provenance must agree, including empty lists.
    """

    try:
        document = json.loads(manifest.read_bytes(), object_pairs_hook=_unique_object)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Phase-0 manifest is unreadable: {manifest}") from error
    validate_manifest_schema(document, "phase0")
    _require(
        type(document) is dict
        and type(document.get("sources_and_patches")) is dict
        and "applied_patches" in document["sources_and_patches"],
        "Phase-0 manifest has no sources_and_patches.applied_patches",
    )
    records = document["sources_and_patches"]["applied_patches"]
    validate_patch_provenance(records, "Phase-0 applied patches", velox_manifest)
    files = (resolve_applied_patches(records, directory, "Phase-0 applied patches")
             if type(records) is list else None)
    if type(records) is dict or "candidate" in document["sources_and_patches"]:
        try:
            source_record = document["sources_and_patches"]["candidate"]
            source_path = Path(source_record["path"])
            _require(sha256(source_path) == source_record["sha256"]
                     == document["candidate"]["source_manifest_sha256"],
                     "candidate source manifest digests disagree")
        except (KeyError, TypeError, OSError) as error:
            raise ValueError(f"candidate source manifest is unavailable: {error}") from error
        source, _ = load_and_validate_candidate_source_manifest(source_path, velox_manifest)
        _require(source["patches"] == records, "candidate source and Phase-0 patch records differ")
    if type(records) is dict:
        return [{"name": record["name"], "order": order, "sha256": record["sha256"],
                 "file": str(velox_manifest.resolve().parent / record["name"])}
                for order, record in enumerate(records["patches"], 1)]
    return [
        {
            "id": record["id"],
            "order": record["order"],
            "sha256": record["sha256"],
            "file": str(path),
        }
        for record, path in zip(records, files)
    ]


def validate_candidate_source_manifest(
    document: object, velox_manifest: Path = VELOX_PATCH_MANIFEST,
    *, protected_inputs: list[Path] | None = None,
) -> dict[str, Any]:
    _require(type(document) is dict, "candidate source manifest is not an object")
    _require(
        document.get("schema") == SOURCE_MANIFEST_SCHEMA,
        f"candidate source manifest schema must be {SOURCE_MANIFEST_SCHEMA}",
    )
    _require(
        set(document) == SOURCE_MANIFEST_KEYS,
        "candidate source manifest top-level fields differ",
    )
    _require(
        document.get("kind") == SOURCE_MANIFEST_KIND,
        "candidate source manifest kind differs",
    )
    policy = document.get("inventory_policy")
    _require(
        type(policy) is dict
        and set(policy) == set(INVENTORY_POLICY)
        and policy.get("vcs_control_entries")
        == INVENTORY_POLICY["vcs_control_entries"]
        and type(policy.get("excluded_names")) is list
        and policy["excluded_names"] == INVENTORY_POLICY["excluded_names"]
        and policy.get("symlinks") == INVENTORY_POLICY["symlinks"],
        "candidate source manifest inventory policy differs",
    )
    origin = document.get("origin")
    _require(
        type(origin) is dict and set(origin) in ({"path", "commit", "describe"},
                                               {"path", "commit", "describe", "snapshot"}),
        "candidate source manifest origin fields differ",
    )
    _external_absolute_path(origin.get("path"), "candidate source manifest origin path")
    _require(
        type(origin.get("commit")) is str
        and COMMIT_PATTERN.fullmatch(origin["commit"]) is not None,
        "candidate source manifest origin commit is invalid",
    )
    _require(
        type(origin.get("describe")) is str and bool(origin["describe"]),
        "candidate source manifest origin describe is invalid",
    )
    patches = validate_patch_provenance(
        document.get("patches"), "candidate source manifest patches", velox_manifest)
    if type(patches) is dict:
        _require(origin["commit"] == patches["base"]["commit"],
                 "candidate source origin differs from Velox base commit")
    origin_inputs = validate_snapshot_origin(origin, patches if type(patches) is dict else None, velox_manifest)
    if "snapshot" in origin:
        _require(origin["snapshot"]["name"] == "cudf"
                 and origin["snapshot"]["source_root"] == document.get("source_root"),
                 "snapshot origin names another source root")
    declared_files = document.get("files")
    _require(
        type(declared_files) is dict, "candidate source manifest files is not an object"
    )
    canonical_files: dict[str, str] = {}
    for raw_path, raw_digest in declared_files.items():
        path = _canonical_relative_path(raw_path)
        _require(
            type(raw_digest) is str
            and SHA256_PATTERN.fullmatch(raw_digest) is not None,
            f"candidate source manifest digest is invalid for {path!r}",
        )
        canonical_files[path] = raw_digest
    declared_count = document.get("file_count")
    _require(
        type(declared_count) is int and declared_count >= 0,
        "candidate source manifest file_count is invalid",
    )
    _require(
        declared_count == len(canonical_files),
        "candidate source manifest file_count differs from files",
    )
    declared_inventory = document.get("inventory_sha256")
    _require(
        type(declared_inventory) is str
        and SHA256_PATTERN.fullmatch(declared_inventory) is not None,
        "candidate source manifest inventory_sha256 is invalid",
    )
    _require(
        inventory_digest(canonical_files) == declared_inventory,
        "candidate source manifest inventory_sha256 differs from files",
    )
    source_root_value = document.get("source_root")
    _require(
        type(source_root_value) is str and Path(source_root_value).is_absolute(),
        "candidate source manifest source_root is not absolute",
    )
    source_root = Path(source_root_value)
    _require(
        str(source_root.resolve()) == source_root_value,
        "candidate source manifest source_root is not canonical",
    )
    actual_files = inventory(source_root)
    _require(
        actual_files == canonical_files,
        "candidate source manifest files differ from source replay",
    )
    if protected_inputs is not None:
        protected_inputs.extend(origin_inputs)
    return {
        "source_root": str(source_root.resolve()),
        "file_count": declared_count,
        "inventory_sha256": declared_inventory,
    }


def verify_manifest(path: Path, velox_manifest: Path = VELOX_PATCH_MANIFEST) -> dict[str, Any]:
    _, result = load_and_validate_candidate_source_manifest(path, velox_manifest)
    return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"candidate source manifest has duplicate key: {key!r}")
        result[key] = value
    return result


def load_and_validate_candidate_source_manifest(
    path: Path, velox_manifest: Path = VELOX_PATCH_MANIFEST,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        document = json.loads(path.read_bytes(), object_pairs_hook=_unique_object)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("candidate source manifest is unreadable") from error
    result = validate_candidate_source_manifest(document, velox_manifest)
    return document, result


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    schema = subparsers.add_parser("verify-schema")
    schema.add_argument("--manifest", type=Path, required=True)
    schema.add_argument("--kind", choices=tuple(MANIFEST_IDENTITIES), required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--velox-manifest", type=Path, default=VELOX_PATCH_MANIFEST)
    patches = subparsers.add_parser("resolve-patches")
    patches.add_argument("--manifest", type=Path, required=True)
    patches.add_argument("--patch-dir", type=Path, required=True)
    patches.add_argument("--velox-manifest", type=Path, default=VELOX_PATCH_MANIFEST)
    origins = subparsers.add_parser("verify-origins")
    origins.add_argument("--runtime-lock", type=Path, required=True)
    origins.add_argument("--phase0-manifest", type=Path,
                         help="hash-bound package proof for runtime package-origin records")
    args = parser.parse_args()
    if args.command == "verify-origins":
        try:
            verify_runtime_origins(args.runtime_lock, args.phase0_manifest)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"runtime source origins rejected: {error}", file=sys.stderr)
            raise SystemExit(1) from error
    elif args.command == "verify-schema":
        document = json.loads(args.manifest.read_bytes(), object_pairs_hook=_unique_object)
        validate_manifest_schema(document, args.kind)
    elif args.command == "verify":
        try:
            result = verify_manifest(args.manifest.resolve(), args.velox_manifest)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"candidate source manifest rejected: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        print(json.dumps(result, sort_keys=True))
    elif args.command == "resolve-patches":
        try:
            resolved = resolve_manifest_patches(args.manifest.resolve(), args.patch_dir, args.velox_manifest)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"applied patches rejected: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        print(json.dumps({"patches": resolved}, sort_keys=True))


if __name__ == "__main__":
    main()

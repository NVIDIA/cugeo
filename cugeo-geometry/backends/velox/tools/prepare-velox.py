#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply the cugeo-geometry-velox patch series from patches/manifest.json.

`velox` materializes a patched Velox snapshot at the manifest's commit from a
clean clone, without editing the clone, and writes `<output>.identity.json`
with the commit, the patch hashes and the inventory digest of the patched tree.
`refresh` recomputes the manifest's patch hashes from its listed files.
`cudf` checks that a cuDF source tree's inventory digest equals the manifest's
`base_inventory_sha256` (cuDF commit plus cugeo-geometry-cudf base patches), applies
the cuDF series to it in place and writes `<source>.identity.json`. `check`
compares a snapshot's identity file and its current inventory, a patched cuDF's
identity file, or both, with the manifest. `verify` checks the manifest
only.

Every command refuses before writing anything when the manifest lists a patch
twice (exit 3), a patch file in patches/ is unlisted (4), a listed patch is
missing (5) or a hash differs (6). `cudf` exits 7 on a base mismatch. A series
that does not apply exits 8 and leaves the tree as it was. `check` exits 9 when
the snapshot's identity file is missing or names another commit or patch
series, 10 when the snapshot's files differ from the inventory its identity
recorded, and 11 when the cuDF identity file is missing or names another base
or patch series.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

PATCHES = Path(__file__).resolve().parents[1] / "patches"
INVENTORY = Path(__file__).resolve().parents[3] / "tools" / "native" / "source_inventory.py"


class ManifestError(Exception):
    exit_code = 2


class DuplicatePatch(ManifestError):
    exit_code = 3


class UnlistedPatch(ManifestError):
    exit_code = 4


class MissingPatch(ManifestError):
    exit_code = 5


class HashMismatch(ManifestError):
    exit_code = 6


class BaseMismatch(ManifestError):
    exit_code = 7


class SeriesDoesNotApply(ManifestError):
    exit_code = 8


class VeloxIdentityMismatch(ManifestError):
    exit_code = 9


class SnapshotModified(ManifestError):
    exit_code = 10


class CudfIdentityMismatch(ManifestError):
    exit_code = 11


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load(patches: Path = PATCHES, *, check_hashes: bool = True) -> dict:
    """Return the manifest after checking its listing and, when requested, every patch hash."""
    manifest = json.loads((patches / "manifest.json").read_text())
    try:
        cudf = manifest["cudf"]
        base_ids = cudf["base_patch_ids"]
        valid = (re.fullmatch(r"[0-9a-f]{40}", cudf["commit"])
                 and re.fullmatch(r"[0-9a-f]{64}", cudf["base_inventory_sha256"])
                 and type(base_ids) is list and bool(base_ids)
                 and all(type(identifier) is str and identifier for identifier in base_ids)
                 and len(set(base_ids)) == len(base_ids)
                 and bool(cudf["patches"]))
        for group in ("velox", "cudf"):
            for entry in manifest[group]["patches"]:
                name = entry["file"]
                valid = (valid and type(name) is str and name.endswith(".patch")
                         and Path(name).name == name and "\\" not in name
                         and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]))
    except (KeyError, TypeError):
        valid = False
    if not valid:
        raise ManifestError("manifest has invalid cuDF base or patch records")
    listed = [entry["file"] for group in ("velox", "cudf") for entry in manifest[group]["patches"]]
    if len(set(listed)) != len(listed):
        raise DuplicatePatch("manifest lists a patch more than once")
    unlisted = sorted({path.name for path in patches.glob("*.patch")} - set(listed))
    if unlisted:
        raise UnlistedPatch(f"patch files not in the manifest: {', '.join(unlisted)}")
    for group in ("velox", "cudf"):
        for entry in manifest[group]["patches"]:
            path = patches / entry["file"]
            if not path.is_file():
                raise MissingPatch(f"{entry['file']}: listed in the manifest but missing")
            actual = sha256(path.read_bytes())
            if check_hashes and actual != entry["sha256"]:
                raise HashMismatch(f"{entry['file']}: sha256 {actual} differs from manifest {entry['sha256']}")
    return manifest


def refresh(patches: Path = PATCHES) -> None:
    manifest = load(patches, check_hashes=False)
    for group in ("velox", "cudf"):
        for entry in manifest[group]["patches"]:
            entry["sha256"] = sha256((patches / entry["file"]).read_bytes())
    (patches / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def touched_paths(patch: Path) -> set[str]:
    paths = set()
    for line in patch.read_text().splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            paths.add(line[6:].split("\t")[0])
    return paths


def apply_series(tree: Path, entries: list[dict], patches: Path) -> list[dict]:
    """Apply entries in order to tree, all or nothing.

    The series runs in order on a scratch copy of the files it touches; only a
    fully applied series is copied back. A later patch may depend on an earlier
    one in the same file, which a single multi-patch `git apply` refuses.
    """
    series = [patches / entry["file"] for entry in entries]
    paths = sorted(set().union(*(touched_paths(patch) for patch in series)))
    with tempfile.TemporaryDirectory() as directory:
        scratch = Path(directory) / "tree"
        scratch.mkdir()
        for path in paths:
            if (tree / path).is_file():
                (scratch / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tree / path, scratch / path)
        # A throwaway repository with a discovery ceiling: otherwise git apply
        # under this checkout resolves the enclosing repository and silently
        # skips every patch path.
        environment = dict(os.environ, GIT_CEILING_DIRECTORIES=directory)
        subprocess.run(["git", "init", "--quiet", str(scratch)], check=True, env=environment)
        for patch in series:
            if subprocess.run(["git", "apply", str(patch)], cwd=scratch, env=environment).returncode:
                raise SeriesDoesNotApply(f"{tree}: {patch.name} does not apply; the tree is unchanged")
        for path in paths:
            if (scratch / path).is_file():
                (tree / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(scratch / path, tree / path)
            elif (tree / path).exists():
                (tree / path).unlink()
    return [{"name": entry["file"], "sha256": entry["sha256"]} for entry in entries]


def inventory_sha256(tree: Path) -> str:
    spec = importlib.util.spec_from_file_location("source_inventory", INVENTORY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.inventory_digest(module.inventory(tree))


def velox(args: argparse.Namespace, manifest: dict) -> None:
    if args.output.exists():
        sys.exit("output already exists; do not overwrite an existing source snapshot")
    if subprocess.check_output(["git", "-C", str(args.source), "status", "--porcelain"]):
        sys.exit("Velox source must be clean to record an exact snapshot")
    commit = manifest["velox"]["commit"]
    archive = subprocess.check_output(["git", "-C", str(args.source), "archive", commit])
    args.output.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as handle:
        handle.extractall(args.output, filter="data")
    patches = apply_series(args.output, manifest["velox"]["patches"], PATCHES)
    args.output.with_name(args.output.name + ".identity.json").write_text(json.dumps(
        {"source": str(args.source.resolve()), "commit": commit,
         "archive_sha256": sha256(archive), "patches": patches,
         "inventory_sha256": inventory_sha256(args.output)}, indent=2) + "\n")


def cudf(args: argparse.Namespace, manifest: dict) -> None:
    base = {key: manifest["cudf"][key] for key in ("commit", "base_patch_ids", "base_inventory_sha256")}
    try:
        actual = inventory_sha256(args.source)
    except ValueError as error:
        raise BaseMismatch(f"{args.source}: {error}") from error
    if actual != base["base_inventory_sha256"]:
        raise BaseMismatch(f"{args.source}: inventory sha256 {actual} is not the manifest base "
                           f"{base['base_inventory_sha256']}")
    patches = apply_series(args.source, manifest["cudf"]["patches"], PATCHES)
    args.source.with_name(args.source.name + ".identity.json").write_text(
        json.dumps({**base, "patches": patches}, indent=2) + "\n")


def read_identity(path: Path) -> dict:
    """The JSON object in `path`, or an empty one when it is missing or unreadable."""
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def check(args: argparse.Namespace, manifest: dict) -> None:
    if args.velox_source is not None:
        check_velox(args.velox_source, manifest)
    if args.cudf_identity is not None:
        check_cudf(args.cudf_identity, manifest)
    print("; ".join([f"{args.velox_source}: the manifest's patched Velox"] * (args.velox_source is not None) +
                    [f"{args.cudf_identity}: the manifest's patched cuDF"] * (args.cudf_identity is not None)))


def recorded_patches(identity: dict) -> list | None:
    """The [name, sha256] pairs of an identity file's `patches`, or None when it is not a list of objects."""
    patches = identity.get("patches")
    if not isinstance(patches, list) or not all(isinstance(patch, dict) for patch in patches):
        return None
    return [[patch.get("name"), patch.get("sha256")] for patch in patches]


def check_velox(source: Path, manifest: dict) -> None:
    path = source.with_name(source.name + ".identity.json")
    identity = read_identity(path)
    expected = [manifest["velox"]["commit"], [[p["file"], p["sha256"]] for p in manifest["velox"]["patches"]]]
    actual = [identity.get("commit"), recorded_patches(identity)]
    if actual != expected:
        raise VeloxIdentityMismatch(f"{path}: missing, or not the manifest's Velox commit and patch series; "
                                    f"prepare a new snapshot with prepare-velox.py velox")
    recorded = identity.get("inventory_sha256")
    try:
        current = inventory_sha256(source)
    except ValueError as error:
        raise SnapshotModified(f"{source}: {error}") from error
    if not recorded or current != recorded:
        raise SnapshotModified(f"{source}: inventory sha256 {current} differs from {recorded or 'nothing'} "
                               f"recorded in {path}; the snapshot was edited after it was prepared")


def check_cudf(path: Path, manifest: dict) -> None:
    cudf = read_identity(path)
    keys = ("commit", "base_patch_ids", "base_inventory_sha256")
    expected = [manifest["cudf"][key] for key in keys] + [
        [[p["file"], p["sha256"]] for p in manifest["cudf"]["patches"]]]
    actual = [cudf.get(key) for key in keys] + [recorded_patches(cudf)]
    if actual != expected:
        raise CudfIdentityMismatch(f"{path}: missing, or not the manifest's cuDF base and patch series; "
                                   f"build the closure with build-cudf.sh")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("velox", help="patched Velox snapshot at the manifest commit")
    command.add_argument("--source", type=Path, required=True, help="clean Velox clone holding the commit")
    command.add_argument("--output", type=Path, required=True, help="new snapshot directory")
    command = commands.add_parser("cudf", help="apply the cuDF series to a base source tree in place")
    command.add_argument("--source", type=Path, required=True,
                         help="cuDF base tree: the manifest's cuDF commit with its base patches applied")
    command = commands.add_parser("check", help="compare a snapshot (and a patched cuDF) with the manifest")
    command.add_argument("--velox-source", type=Path, help="snapshot from the velox command")
    command.add_argument("--cudf-identity", type=Path, help="cudf.identity.json of the patched cuDF")
    commands.add_parser("verify", help="check the manifest listing and hashes")
    commands.add_parser("refresh", help="recompute hashes of listed patches in the manifest")
    args = parser.parse_args()
    try:
        if args.command == "refresh":
            refresh()
            print("patches/manifest.json: refreshed")
            return
        manifest = load()
        if args.command == "velox":
            velox(args, manifest)
        elif args.command == "cudf":
            cudf(args, manifest)
        elif args.command == "check":
            if args.velox_source is None and args.cudf_identity is None:
                parser.error("check needs --velox-source, --cudf-identity or both")
            check(args, manifest)
        else:
            print("patches/manifest.json: verified")
    except ManifestError as error:
        print(f"prepare-velox: {error}", file=sys.stderr)
        sys.exit(error.exit_code)


if __name__ == "__main__":
    main()

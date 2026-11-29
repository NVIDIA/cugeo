# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builds the snapshot of the git index that the pre-commit driver runs from, then runs it.

    python .githooks/bootstrap.py <repository root> <project directory>

The project directory (cugeo-geometry), relative to the repository root, holds the driver
<project>/tools/pre_commit.py, which runs with the project directory of the snapshot as its working
directory. Standard library only. It is the one Python file of the hook that is the worktree's own
copy; everything else, the driver and its check table included, runs from the snapshot, so an
unstaged edit to them changes nothing.

The snapshot holds every entry of the index as a raw blob: `git ls-files --stage` lists the
entries, including skip-worktree and sparse ones, and `git cat-file --batch` reads their blobs,
so no checkout conversion (smudge filter, eol, ident, attributes) alters content. Mode 100755 is
kept executable and mode 120000 becomes a symlink. A gitlink (mode 160000) is refused by name,
because its content is not in the index. The snapshot also holds a git repository whose index
lists the same entries, with no hooks and no objects, so a check that asks git for the tracked
files sees the inventory of a checkout. It is a temporary directory that every exit path removes.

Exit status: the driver's, or 2 when the snapshot cannot be built.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

CHUNK = 400


def git(repo: Path, *args: str, stdin: bytes | None = None, env: dict | None = None) -> bytes:
    result = subprocess.run(
        ["git", *args], cwd=repo, input=stdin, capture_output=True, check=False, env=env
    )
    if result.returncode != 0:
        raise OSError(f"git {' '.join(args)} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def index_entries(repo: Path) -> list[tuple[str, str, str]]:
    """The index as `(mode, object id, path)`, in index order."""
    entries = []
    for record in git(repo, "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        meta, _, path = record.partition(b"\t")
        mode, oid, stage = meta.decode().split(" ")
        if stage != "0":
            raise OSError(f"{os.fsdecode(path)} has an unresolved merge entry")
        entries.append((mode, oid, os.fsdecode(path)))
    return entries


def read_blobs(repo: Path, oids: list[str]) -> dict[str, bytes]:
    """Raw content of each object id, through `git cat-file --batch`."""
    blobs: dict[str, bytes] = {}
    output = git(repo, "cat-file", "--batch", stdin="".join(f"{oid}\n" for oid in oids).encode())
    offset = 0
    for oid in oids:
        end = output.index(b"\n", offset)
        header = output[offset:end].split(b" ")
        if len(header) != 3 or header[1] != b"blob":
            raise OSError(f"object {oid} is not readable as a blob: {output[offset:end].decode()}")
        size = int(header[2])
        blobs[oid] = output[end + 1 : end + 1 + size]
        offset = end + 1 + size + 1
    return blobs


def snapshot(repo: Path, destination: Path) -> int:
    """Write every index entry of `repo` under `destination` and give it a git index of the
    same entries. Returns the entry count."""
    entries = index_entries(repo)
    for mode, _oid, path in entries:
        if mode == "160000":
            raise OSError(f"{path} is a gitlink (submodule); the pre-commit snapshot cannot hold it")
    destination.mkdir(parents=True)
    for start in range(0, len(entries), CHUNK):
        chunk = entries[start : start + CHUNK]
        blobs = read_blobs(repo, sorted({oid for _mode, oid, _path in chunk}))
        for mode, oid, path in chunk:
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if mode == "120000":
                os.symlink(os.fsdecode(blobs[oid]), target)
            else:
                target.write_bytes(blobs[oid])
                target.chmod(0o755 if mode == "100755" else 0o644)
    plain = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    git(destination, "init", "-q", "--template=", env=plain)
    lines = b"".join(f"{mode} {oid}\t".encode() + os.fsencode(path) + b"\0" for mode, oid, path in entries)
    git(destination, "update-index", "--add", "-z", "--index-info", stdin=lines, env=plain)
    return len(entries)


def main(argv: list[str]) -> int:
    repo, project = Path(argv[1]), argv[2]
    work = Path(tempfile.mkdtemp(prefix="cugeo-pre-commit-"))

    def terminate(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(signum, terminate)
    try:
        tree = work / "tree"
        try:
            snapshot(repo, tree)
        except OSError as error:
            print(f"pre-commit: error: cannot snapshot the index: {error}", file=sys.stderr)
            return 2
        driver = tree / project / "tools/pre_commit.py"
        if not driver.is_file():
            print(f"pre-commit: error: the index has no {project}/tools/pre_commit.py", file=sys.stderr)
            return 2
        return subprocess.run(
            [sys.executable, "-B", str(driver), "--repo", str(repo / project)], cwd=tree / project, check=False
        ).returncode
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))

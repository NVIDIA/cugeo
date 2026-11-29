# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read files of one cuDF commit from a cuDF git checkout, read-only.

The commit is the cuDF base of the patch series, ``cudf.commit`` in
``backends/velox/patches/manifest.json``; cugeo-geometry-cudf's CMake passes it to every
contract check that reads the cuDF checkout beside the repository. Reads go through
``git cat-file`` only: the checkout's HEAD, index, work tree and refs are neither read
nor written, so moving the checkout changes no result. Replacement refs are ignored
(``--no-replace-objects``), so the bytes are the commit's own, and a partial clone
never fetches a missing object (``GIT_NO_LAZY_FETCH``, honoured from git 2.43): the
read fails instead and the object store is not written.

``PinnedSourceError`` is raised when the checkout is no git repository, the commit is
not a full SHA-1 or not in it, or a path does not exist at the commit. A caller that
skips when the checkout is absent checks for that first.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path


class PinnedSourceError(Exception):
    pass


def _git(checkout: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "--no-replace-objects", "-C", str(checkout), *args], capture_output=True,
                          env=os.environ | {"GIT_NO_REPLACE_OBJECTS": "1", "GIT_NO_LAZY_FETCH": "1"})


def require_commit(checkout: Path, commit: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise PinnedSourceError(f"pinned cuDF commit {commit!r} is not a full SHA-1")
    found = _git(checkout, "cat-file", "-e", f"{commit}^{{commit}}")
    if found.returncode:
        raise PinnedSourceError(
            f"pinned cuDF commit {commit} (cudf.commit in backends/velox/patches/manifest.json) is not in "
            f"{checkout}; fetch it into that checkout by hand, since this check never fetches: "
            f"{found.stderr.decode(errors='replace').strip()}")


def read_bytes(checkout: Path, commit: str, path: str) -> bytes:
    shown = _git(checkout, "cat-file", "blob", f"{commit}:{path}")
    if shown.returncode:
        raise PinnedSourceError(f"{path} is not a file at cuDF {commit} in {checkout}: "
                                f"{shown.stderr.decode(errors='replace').strip()}")
    return shown.stdout


def read_text(checkout: Path, commit: str, path: str) -> str:
    return read_bytes(checkout, commit, path).decode("utf-8")


def materialize(checkout: Path, commit: str, paths, destination: Path) -> None:
    """Writes each of `paths` at `commit` under `destination`, which the caller owns."""
    for path in paths:
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(read_bytes(checkout, commit, path))

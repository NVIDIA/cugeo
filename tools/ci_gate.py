# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by tools/docs_examples.py and cugeo-raster/tools/run-merge-gpu.py.

The project's CI gate defines these; the public tree carries only the definitions that these tools use.
"""

from __future__ import annotations

import fcntl
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

CLEAN_ENV = ("env", "-u", "CUDACXX", "-u", "CUDAHOSTCXX", "-u", "CMAKE_PREFIX_PATH")


def caller_env(environ: Mapping[str, str], prefix: str = sys.prefix) -> dict[str, str]:
    """`environ` without the environment `uv run` gives this script: when VIRTUAL_ENV is `prefix`, VIRTUAL_ENV and
    its bin directory on PATH are dropped, so the commands the gate runs find the runner's Python, as from the
    job's shell."""
    env = dict(environ)
    if env.get("VIRTUAL_ENV") and os.path.realpath(env["VIRTUAL_ENV"]) == os.path.realpath(prefix):
        own = os.path.join(env.pop("VIRTUAL_ENV"), "bin")
        env["PATH"] = os.pathsep.join(part for part in env.get("PATH", "").split(os.pathsep) if part != own)
    return env


def ci_root(environ: Mapping[str, str]) -> Path:
    if environ.get("CUGEO_CI_ROOT"):
        return Path(environ["CUGEO_CI_ROOT"])
    return Path(environ.get("XDG_CACHE_HOME") or Path(environ.get("HOME", "~")).expanduser() / ".cache") / "cugeo-ci"


@contextmanager
def locked(lock: Path) -> Iterator[None]:
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

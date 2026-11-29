# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The project directory and its place in a git checkout: the one way a tool finds its project.

Kind: a shared helper of the tools; it owns no check. `ROOT` is the project directory, the parent of
this file's `tools/`, found from this file's location and never from the working directory, so a tool
reads the same files wherever it runs from. `checkout_prefix(directory)` is the path of `directory`
inside the git work tree that holds it, as `git rev-parse --show-prefix` prints it: "" at the top of
the work tree, otherwise ending in "/" ("cugeo-geometry/" for this project). It is None when git finds
no work tree holding `directory`; git skips a `.git` that is not a repository on its way up, and a
`.git` it cannot read is no work tree either. Git finds the work tree from `directory` alone: the
caller's `GIT_*` variables, such as the `GIT_DIR` a hook in a linked worktree inherits, which would
make git take the working directory for the top of the work tree, are dropped.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def checkout_prefix(directory: Path) -> str | None:
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    found = subprocess.run(["git", "-C", str(directory), "rev-parse", "--show-prefix"], capture_output=True,
                           text=True, check=False, env=environment)
    if found.returncode != 0:
        return None
    return found.stdout.rstrip("\n")

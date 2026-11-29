#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# warm-uv-cache.sh PROJECT [SYNC-OPTION...]: fills the uv cache from the project in PROJECT (its pyproject.toml, its
# uv.lock and, when present, its tools/pylibcudf): every locked package `uv sync --locked --no-install-project
# SYNC-OPTION...` installs, and the project's build backend (its build-system requires), so a checkout's offline
# `uv sync` and an offline `uv build` of the project install from the cache. The scratch environment does not stay.
# Local path sources need their metadata staged at their project-relative paths.
set -eu
project=$(cd "$1" && pwd)
shift
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export UV_PROJECT_ENVIRONMENT="$work/venv"
cd "$project"
uv sync -q --locked --no-install-project "$@"
uv run -q --no-project python -c '
import sys, tomllib
requires = tomllib.load(open("pyproject.toml", "rb"))["build-system"]["requires"]
sys.exit("no build-system requires") if not requires else print("\n".join(requires))' >"$work/requires.txt"
uv pip install -q --target "$work/backend" -r "$work/requires.txt"

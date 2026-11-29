#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python3}
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-api-surface.XXXXXX")
trap 'rm -rf "$temporary_dir"' EXIT

cd "$repo_dir"

PYTHONDONTWRITEBYTECODE=1 "$python_bin" -m unittest \
  tests.api.test_inspect_public_api

PYTHONDONTWRITEBYTECODE=1 "$python_bin" \
  tools/check-jpeg2000-prepared-contract.py

PYTHONDONTWRITEBYTECODE=1 "$python_bin" tools/check-python-c-boundary.py

"$python_bin" tests/api/inspect_public_api.py rust \
  >"$temporary_dir/rust-public-api.txt"
diff -u tests/api/snapshots/rust-public-api.txt \
  "$temporary_dir/rust-public-api.txt"

"$python_bin" tests/api/inspect_public_api.py python \
  >"$temporary_dir/python-exports.txt"
diff -u tests/api/snapshots/python-exports.txt \
  "$temporary_dir/python-exports.txt"

echo "Public API snapshots passed: Rust modules/re-exports/items/members, Python __all__/__version__, and Python/C ctypes coverage"

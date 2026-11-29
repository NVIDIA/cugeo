#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-gds-cleanup.XXXXXX")
trap 'rm -rf "$temporary_dir"' EXIT

cd "$repo_dir"
${CXX:-c++} -std=c++17 -pedantic-errors -Wall -Wextra -Werror \
  -I. tests/cufile_cleanup.cpp -o "$temporary_dir/cufile-cleanup"
"$temporary_dir/cufile-cleanup"
echo "cuFile cleanup fail-closed tests passed"

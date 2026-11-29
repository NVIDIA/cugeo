#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
python_bin=${PYTHON:-$repo_dir/.venv/bin/python}

cd "$repo_dir/experiments/cutile"
CUDA_TILE_CACHE_DIR=${CUDA_TILE_CACHE_DIR:-/tmp/cugeo-raster-cutile-cache} \
  "$python_bin" runtime.py "$@"

#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
if [[ ${1:-} == --consumers ]]; then
  shift
  consumer="$repo_dir/tools/test-sentinel2-physical-consumers.py"
  if [[ ${1:-} == run ]]; then
    common_dir=$(git -C "$repo_dir" rev-parse --path-format=absolute --git-common-dir)
    canonical_root=$(cd "$common_dir/.." && pwd)
    exec "$canonical_root/cugeo-geometry/tools/gpu_run" --exclusive --timeout 1800 -- \
      uv run --project "$repo_dir" --no-sync --offline python "$consumer" "$@"
  fi
  exec uv run --project "$repo_dir" --no-sync --offline python "$consumer" "$@"
fi
controls=0
if [[ ${1:-} == --controls ]]; then
  controls=1
  shift
fi
if [[ $# == 0 ]]; then
  echo "SKIP physical qualification requires an externally supplied authentic manifest"
  exit 77
fi
if [[ $controls == 1 ]]; then
  export CUGEO_RASTER_PHYSICAL_MANIFEST=$1
  exec "$repo_dir/../cugeo-geometry/tools/gpu_run" --timeout 1800 -- \
    uv run --project "$repo_dir" --no-sync --offline \
    python -m unittest python_tests.test_sentinel2_physical_gpu -v
fi
"$repo_dir/../cugeo-geometry/tools/gpu_run" --timeout 1800 -- \
  uv run --project "$repo_dir" --no-sync --offline \
  python "$repo_dir/tools/qualify-sentinel2-physical.py" "$@"

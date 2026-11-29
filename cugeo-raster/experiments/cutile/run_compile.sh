#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
python_bin=${CUGEO_RASTER_CUTILE_PYTHON:-"${repo_dir}/.venv/bin/python"}
artifact_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-cutile.XXXXXX")
trap 'rm -rf "$artifact_dir"' EXIT

"$python_bin" -c 'import importlib.metadata; assert importlib.metadata.version("cuda-tile") == "1.6.0"'
for kernel in nearest bilinear layout; do
  tileir="$artifact_dir/$kernel.tileir"
  "$python_bin" "${repo_dir}/experiments/cutile/compile_tileir.py" \
    --kernel "$kernel" "$tileir"
  test -s "$tileir"
  for architecture in sm_80 sm_90; do
    cubin="$artifact_dir/$kernel-$architecture.cubin"
    "$python_bin" "${repo_dir}/experiments/cutile/compile_tileir.py" \
      --kernel "$kernel" --format cubin --gpu-code "$architecture" "$cubin"
    test -s "$cubin"
  done
done

echo "cugeo-raster cuTile portable, sm_80, and sm_90 artifacts compiled"

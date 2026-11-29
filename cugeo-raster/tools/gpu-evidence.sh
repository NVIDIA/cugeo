#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Nightly retains and grades the same commands the standalone qualifiers run.
run_qualification() {
  if [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then
    "${PYTHON:-python3}" "$repo_dir/tools/run-merge-gpu.py" --run "$CUGEO_RASTER_GPU_RECORDS" "$@"
  else
    "$@"
  fi
}

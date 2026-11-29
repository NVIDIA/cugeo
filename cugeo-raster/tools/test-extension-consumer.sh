#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
exec "${PYTHON:-python3}" "$repo_dir/examples/extension/validate.py" \
  --sentinel-fixture "$repo_dir/tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE" \
  --tiff-fixture "$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif" "$@"

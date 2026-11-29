#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Cache the merge and nightly delegates' locked SDK and Python closure for the system GDAL interpreter.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
uv export --project /opt/cugeo/inputs/cugeo-raster --locked --extra nvimagecodec --extra test --extra cuda \
  --no-default-groups --no-dev --no-emit-project --prune numpy --prune cugeo-proj --output-file "$work/raster.txt"
uv export --project /opt/cugeo/inputs/cugeo-proj --locked --extra cu13 \
  --no-default-groups --no-dev --no-emit-project --prune numpy --prune cuda-pathfinder --output-file "$work/cupy.txt"
uv pip install --python /usr/bin/python3 --target "$work/packages" --no-deps --require-hashes \
  -r "$work/raster.txt" -r "$work/cupy.txt"

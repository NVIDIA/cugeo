#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
: "${CUGEO_RASTER_NATIVE_PYTHON:?native NumPy interpreter required}"
: "${CUGEO_RASTER_LIBRARY:?matching own native library required}"
: "${CUGEO_PROJ_LIBRARY:?matching own PROJ library required}"
: "${CUGEO_GDAL_REFERENCE_PYTHON:?GDAL3.8.4 interpreter required}"
: "${CUGEO_RASTER_RASTERIO_PYTHON:?Rasterio1.4.4 interpreter required}"
export PYTHONPATH="$PWD:$PWD/../cugeo-proj"
uv run --no-project --python "$CUGEO_RASTER_NATIVE_PYTHON" python -m unittest python_tests.test_writer_masks -v

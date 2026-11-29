#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
uv run --no-project python ../cugeo-geometry/tools/gpu_run --held
: "${CUGEO_RASTER_PUBLIC_MASK_PYTHON:?coherent existing CuPy interpreter required}"
: "${CUGEO_RASTER_LIBRARY:?own canonical CUDA library required}"
: "${CUGEO_PROJ_LIBRARY:?own matching PROJ library required}"
: "${CUGEO_GDAL_REFERENCE_PYTHON:?GDAL3.8.4 interpreter required}"
: "${CUGEO_RASTER_RASTERIO_PYTHON:?Rasterio1.4.4 interpreter required}"
: "${CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER:?own real dependency/allocation observer required}"
export LD_PRELOAD="$CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER${LD_PRELOAD:+:$LD_PRELOAD}"
export CUGEO_RASTER_RUN_WRITER_MASKS_CUDA=1
export PYTHONPATH="$PWD:$PWD/../cugeo-proj"
export CUGEO_RASTER_MASK_SOURCE_ROOT="$PWD"
export CUGEO_PROJ_MASK_SOURCE_ROOT="$PWD/../cugeo-proj"
runner=()
case "${CUGEO_RASTER_WRITER_MASKS_SANITIZER:-}" in
  '') ;;
  memcheck|initcheck) runner=(compute-sanitizer --tool "$CUGEO_RASTER_WRITER_MASKS_SANITIZER" --target-processes all --error-exitcode 99) ;;
  *) echo 'unsupported public writer-mask sanitizer' >&2; exit 2 ;;
esac
"${runner[@]}" uv run --no-project --python "$CUGEO_RASTER_PUBLIC_MASK_PYTHON" python -m python_tests.test_writer_masks_gpu

#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
raster_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$raster_dir"
uv run --no-project python ../cugeo-geometry/tools/gpu_run --held
: "${CUGEO_RASTER_WRITER_MASKS_TEST_BINARY:?native CUDA test binary required}"
: "${CUGEO_RASTER_LIBRARY:?matching own CUDA library required}"
: "${CUGEO_RASTER_MASK_WAIT_OBSERVER:?real wait/copy observer required}"
: "${CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER:?real workspace allocation observer required}"
: "${PYTHON:?GDAL3.8.4 interpreter required}"
: "${CUGEO_RASTER_RASTERIO_PYTHON:?separate Rasterio1.4.4 interpreter required}"
: "${CUGEO_RASTER_NATIVE_PYTHON:?existing native NumPy reader interpreter required}"
for artifact in "$CUGEO_RASTER_WRITER_MASKS_TEST_BINARY" "$CUGEO_RASTER_LIBRARY" "$CUGEO_RASTER_MASK_WAIT_OBSERVER" "$CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER"; do
  test -f "$artifact"
done
export PYTHONPATH="$raster_dir:$raster_dir/../cugeo-proj${PYTHONPATH:+:$PYTHONPATH}"
export LD_PRELOAD="$CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER:$CUGEO_RASTER_MASK_WAIT_OBSERVER${LD_PRELOAD:+:$LD_PRELOAD}"
"$CUGEO_RASTER_WRITER_MASKS_TEST_BINARY" --list | awk '
  /^tiff::writer_masks::tests::gpu::encoded_cuda_.*: test$/ { found = 1 }
  END { if (!found) exit 1 }
'
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
sha256sum "$CUGEO_RASTER_LIBRARY" "$CUGEO_RASTER_WRITER_MASKS_TEST_BINARY" "$CUGEO_RASTER_MASK_WAIT_OBSERVER" "$CUGEO_RASTER_WRITER_MASK_WORKSPACE_OBSERVER"
runner=()
case "${CUGEO_RASTER_WRITER_MASKS_SANITIZER:-}" in
  '') ;;
  memcheck|initcheck) runner=(compute-sanitizer --tool "$CUGEO_RASTER_WRITER_MASKS_SANITIZER" --error-exitcode 99) ;;
  *) echo 'unsupported writer-mask sanitizer' >&2; exit 2 ;;
esac
"${runner[@]}" "$CUGEO_RASTER_WRITER_MASKS_TEST_BINARY" tiff::writer_masks::tests::gpu::encoded_cuda_ \
  --include-ignored --nocapture --test-threads=1

#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Gate adapter: run cugeo-raster's host delegate and grade its lane summary,
# then run cugeo-proj's host delegate and grade its exit.
# Usage: tools/raster_host_suite.sh <build-dir> <log-dir>
set -euo pipefail

geometry=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ "$#" -eq 2 ] || { echo "usage: $0 <build-dir> <log-dir>" >&2; exit 2; }
build=$(realpath -m -- "$1")
logs=$(realpath -m -- "$2")
evidence=$logs/raster-host-evidence
rm -rf -- "$evidence"

mkdir -p "$evidence"
reference_python=$(command -v "${CUGEO_RASTER_RASTERIO_PYTHON:?raster gate requires its source-built Rasterio reference}")
reference_prefix=$("$reference_python" -I -c 'import sys; print(sys.prefix)')
"$reference_python" -I "$geometry/tools/ci_image/raster-reference.py" check \
  "$geometry/tools/ci_image/raster-reference.json" "$reference_prefix" \
  "$geometry/../cugeo-raster/docs/qualification-contract.md" \
  >"$evidence/python-rasterio-reference.json"
CUGEO_RASTER_RASTERIO_PYTHON=$reference_python
export CUGEO_RASTER_RASTERIO_PYTHON

set +e
bash "$geometry/../cugeo-raster/tools/test-merge-host.sh" "$build" "$logs"
lane_status=$?
bash "$geometry/../cugeo-proj/tools/test-merge-host.sh" "$build" "$logs"
proj_status=$?
set -e

shopt -s nullglob
summaries=("$evidence"/runs/*.tsv)
shopt -u nullglob
if [ "${#summaries[@]}" -ne 1 ] || [ ! -s "${summaries[0]:-}" ]; then
  echo "raster host summary missing or ambiguous" >&2
  exit 1
fi
if ! awk -F '\t' '
  NF != 3 || $3 == "" { exit 1 }
  $1 == "host-format" && $2 == "PASS" && !format++ { next }
  $1 == "host-native" && $2 == "PASS" && !native++ { next }
  $1 == "host-extensions" && $2 == "PASS" && !extensions++ { next }
  { exit 1 }
  END { if (NR != 3 || format != 1 || native != 1 || extensions != 1) exit 1 }
' "${summaries[0]}"; then
  echo "raster host summary is incomplete or contains a failure: ${summaries[0]}" >&2
  exit 1
fi
if [ "$lane_status" -ne 0 ]; then
  echo "raster host lane exited $lane_status" >&2
  exit 1
fi
if [ "$proj_status" -ne 0 ]; then
  echo "proj host lane exited $proj_status" >&2
  exit 1
fi

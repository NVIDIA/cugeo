#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
readonly SOURCE="${REPO_ROOT}/tests/data/sentinel2_bgr_10m_1001x1001.tif"
readonly EXPECTED_SOURCE_SHA256="90e611b06752b44ddafd0259d12becd685ce10d0676bd533e4ede93bb7b655ce"
readonly IMMUTABLE_SOURCE_URL="https://raw.githubusercontent.com/mommermi/geotiff_sample/52e65c3e5529d3c5bc51788cec60dc94ba92b80a/sample.tif"
readonly OUTPUT_DIR="${CUGEO_RASTER_BENCHMARK_DATA_DIR:-${REPO_ROOT}/benchmarks/data/generated}"
readonly DEFAULT_SIZES=(2048 4096 8192 10980)

usage() {
    cat <<'EOF'
Usage: scripts/generate_benchmark_data.sh [SIZE ...]

Generate tiled, uncompressed UInt16 BGR GeoTIFF benchmark inputs from the
vendored Sentinel-2-derived seed. SIZE values are square pixel dimensions;
the defaults are 2048, 4096, 8192, and 10980.

Environment:
  CUGEO_RASTER_BENCHMARK_DATA_DIR  Override the generated-data directory.
EOF
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

if [[ ${1:-} == "--help" || ${1:-} == "-h" ]]; then
    usage
    exit 0
fi

command -v gdal_translate >/dev/null 2>&1 || die "gdal_translate is required"
command -v gdalinfo >/dev/null 2>&1 || die "gdalinfo is required"
command -v sha256sum >/dev/null 2>&1 || die "sha256sum is required"

[[ -f "${SOURCE}" ]] || die "vendored source is missing: ${SOURCE}"

actual_sha256="$(sha256sum "${SOURCE}")"
actual_sha256="${actual_sha256%% *}"
[[ "${actual_sha256}" == "${EXPECTED_SOURCE_SHA256}" ]] ||
    die "source checksum mismatch: expected ${EXPECTED_SOURCE_SHA256}, got ${actual_sha256}"

if (( $# > 0 )); then
    sizes=("$@")
else
    sizes=("${DEFAULT_SIZES[@]}")
fi

for size in "${sizes[@]}"; do
    [[ "${size}" =~ ^[1-9][0-9]*$ ]] || die "invalid SIZE: ${size}"
done

mkdir -p -- "${OUTPUT_DIR}"

temporary_output=""
cleanup() {
    if [[ -n "${temporary_output}" && -f "${temporary_output}" ]]; then
        rm -f -- "${temporary_output}"
    fi
}
trap cleanup EXIT

for size in "${sizes[@]}"; do
    output="${OUTPUT_DIR}/sentinel2_bgr_u16_${size}x${size}_tiled_uncompressed.tif"
    temporary_output="$(mktemp "${OUTPUT_DIR}/.sentinel2-${size}.XXXXXX")"

    printf 'Generating %sx%s: %s\n' "${size}" "${size}" "${output}"
    gdal_translate \
        -of GTiff \
        -outsize "${size}" "${size}" \
        -r bilinear \
        -colorinterp blue,green,red \
        -mo "SOURCE_NOTICE=Contains modified Copernicus Sentinel data 2020" \
        -mo "SOURCE_URL=${IMMUTABLE_SOURCE_URL}" \
        -mo "SOURCE_SHA256=${EXPECTED_SOURCE_SHA256}" \
        -co TILED=YES \
        -co BLOCKXSIZE=512 \
        -co BLOCKYSIZE=512 \
        -co INTERLEAVE=PIXEL \
        -co COMPRESS=NONE \
        -co BIGTIFF=IF_SAFER \
        "${SOURCE}" "${temporary_output}"

    gdalinfo "${temporary_output}" >/dev/null
    mv -f -- "${temporary_output}" "${output}"
    temporary_output=""
done

printf 'Generated %s fixture(s) in %s\n' "${#sizes[@]}" "${OUTPUT_DIR}"

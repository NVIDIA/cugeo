#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
mode=${1:-}
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != --memcheck && "$mode" != --initcheck ) ]]; then
  echo "usage: $0 [--memcheck|--initcheck]" >&2
  exit 2
fi
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
python_bin=${PYTHON:-python3}
cargo_bin=${CARGO:-cargo}
cuda_root=${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}
nvcc=${CUDACXX:-$cuda_root/bin/nvcc}
sanitizer=${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}
if [[ ! -x "$nvcc" || ! -f "${NVJPEG2K_ROOT:-}/include/nvjpeg2k.h" ]]; then
  echo "SKIP requires CUDA compiler and NVJPEG2K_ROOT with supported nvJPEG2000 headers"
  exit 77
fi
if [[ -n "$mode" && ! -x "$sanitizer" ]]; then
  echo "SKIP Compute Sanitizer unavailable: $sanitizer"
  exit 77
fi
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
build_dir="$target_dir/jpeg2000-mask-sources"
mkdir -p "$build_dir"
"$python_bin" tools/check-build-contract.py --json > "$build_dir/contract.json"
sha256sum kernels/cuda/masks.cu tests/data/jpeg2000_masks/SOURCE_MANIFEST.json
host=$(${RUSTC:-rustc} -vV | sed -n 's/^host: //p')
test -n "$host"
"$cargo_bin" test --target "$host" --locked --offline --features nvjpeg2k \
  --lib jpeg2000::mask_runtime_tests --no-run --message-format=json \
  > "$build_dir/build.jsonl"
test_binary=$("$python_bin" - "$build_dir/build.jsonl" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
binaries = [row['executable'] for row in rows if row.get('executable') and row.get('profile', {}).get('test')]
assert len(binaries) == 1, binaries
print(binaries[0])
PY
)
export LD_LIBRARY_PATH="$NVJPEG2K_ROOT/lib:$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUGEO_RASTER_JP2_MASK_NATIVE_EVIDENCE=${CUGEO_RASTER_JP2_MASK_NATIVE_EVIDENCE:-$build_dir/evidence.json}
command=("$test_binary" jpeg2000::mask_runtime_tests --ignored --nocapture --test-threads=1)
if [[ -n "$mode" ]]; then
  command=("$sanitizer" --tool "${mode#--}" --target-processes all --error-exitcode 93 "${command[@]}")
fi
"$python_bin" ../cugeo-geometry/tools/gpu_run --timeout 300 -- "${command[@]}" | tee "$build_dir/run${mode}.log"
rg -q '^test result: ok\. 2 passed; 0 failed; 0 ignored;' "$build_dir/run${mode}.log"
command=("$test_binary" --exact jpeg2000::native_stream_tests::source_pixel_map_accepts_default_and_caller_streams --ignored --nocapture --test-threads=1)
if [[ -n "$mode" ]]; then
  command=("$sanitizer" --tool "${mode#--}" --target-processes all --error-exitcode 93 "${command[@]}")
fi
"$python_bin" ../cugeo-geometry/tools/gpu_run --timeout 120 -- "${command[@]}" | tee "$build_dir/streams${mode}.log"
rg -q '^test result: ok\. 1 passed; 0 failed; 0 ignored;' "$build_dir/streams${mode}.log"

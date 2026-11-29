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
cuda_root=${CUDA_HOME:-/usr/local/cuda}
sanitizer=${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}
gpu_run=${CUGEO_RASTER_GPU_RUN:-$repo_dir/../cugeo-geometry/tools/gpu_run}
"$python_bin" - <<'PY'
import sys
try:
    import cupy
except (ImportError, OSError) as error:
    print(f'SKIP RPC CUDA qualification requires CuPy: {error}')
    sys.exit(77)
PY
if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "SKIP RPC CUDA qualification requires an accessible NVIDIA driver/device"
  exit 77
fi
if [[ -z ${CUGEO_GPU_HELD:-} ]]; then
  exec "$python_bin" "$gpu_run" \
    --exclusive --timeout 900 -- bash "$0" "$@"
fi
"$python_bin" "$gpu_run" --held
"$python_bin" - <<'PY'
import cupy as cp
import sys
try:
    count = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError as error:
    if error.status not in (35,100):
        raise
    print(f'SKIP RPC CUDA device unavailable: {error}')
    sys.exit(77)
if count == 0:
    print('SKIP RPC CUDA qualification requires a visible CUDA device')
    sys.exit(77)
PY
nvtiff_root=${NVTIFF_ROOT:?set NVTIFF_ROOT for the native ordering observer}
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
evidence_dir=${CUGEO_RASTER_RPC_EVIDENCE_DIR:-$target_dir/rpc-reproject}
mkdir -p "$evidence_dir"
export CUGEO_RASTER_RPC_CUDA_TESTS=1
"$python_bin" scripts/generate_rpc_reproject.py --check
"$python_bin" - <<'PY'
import hashlib,os
from pathlib import Path
import cugeo.raster
from cugeo.raster._ffi.facade import library
assert Path(cugeo.raster.__file__).resolve() == Path('cugeo/raster/__init__.py').resolve()
library()
maps=Path('/proc/self/maps').read_text().splitlines()
for name,variable in [('libcugeo_raster.so','CUGEO_RASTER_LIBRARY'),('libcugeo_proj.so','CUGEO_PROJ_LIBRARY')]:
    selected=Path(os.environ[variable]).resolve()
    actual={Path(line.split()[-1]).resolve() for line in maps if name in line}
    assert actual == {selected},(name,selected,actual)
    print(name,selected,hashlib.sha256(selected.read_bytes()).hexdigest(),flush=True)
PY
observer="$evidence_dir/ordering-trace.so"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC \
  -I"$cuda_root/include" -I"$nvtiff_root/include" tests/nvtiff_ordering_trace.cpp -ldl \
  -L"$cuda_root/lib64" -L"$nvtiff_root/lib" -Wl,--no-as-needed -lcudart \
  -l:libnvtiff.so.0 -o "$observer"
export CUGEO_RASTER_NVTIFF_ORDER_TRACE="$observer"
tests=(python_tests.test_rpc_reproject_gpu.RpcReprojectCuda
       python_tests.test_rpc_reproject_oracle_gpu.RpcWarpDeviceOracle)
qualify='import sys,unittest
suite=unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
selected=suite.countTestCases()
if not selected:
    raise SystemExit("empty required RPC CUDA population")
result=unittest.TextTestRunner(verbosity=2).run(suite)
print(f"RPC CUDA qualification: selected={selected}, executed={result.testsRun}, skipped={len(result.skipped)}",flush=True)
sys.exit(0 if result.wasSuccessful() and result.testsRun==selected and not result.skipped else 1)'
if [[ -z "$mode" ]]; then
  tests+=(python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle)
  exec "$python_bin" -c "$qualify" "${tests[@]}"
fi
[[ -x "$sanitizer" ]] || { echo "SKIP Compute Sanitizer unavailable: $sanitizer"; exit 77; }
tests+=(
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_direct_mapping_defaults_and_sensor_failure_pixels
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_coordinate_failure_and_unused_no_dem_scale
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_scattered_native_file_uses_smaller_complete_waves
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_scattered_native_file_minimum_capacity_refuses_before_submission
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_known_whole_output_backing_is_charged_before_mutation
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_native_prepared_one_in_flight_close_and_context
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_native_file_early_close_retention_and_unused_validity_bits
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_native_decode_failure_preserves_completed_waves_and_drains
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_submitted_zero_and_tail_failures_drain_both_routes
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_retirement_publication_failure_drains_both_routes
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_native_close_retry_preserves_primary_error_and_pixels
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_partial_publication_failure_drains_array_and_file
  python_tests.test_rpc_reproject_lifecycle_gpu.RpcWarpLifecycle.test_causal_producer_event_dependencies_and_negative_control
)
log=$(mktemp "$evidence_dir/${mode#--}.XXXXXX.log")
"$sanitizer" --tool "${mode#--}" --error-exitcode 93 --log-file "$log" \
  "$python_bin" -c "$qualify" "${tests[@]}"
cat "$log"
"$python_bin" - "$log" <<'PY'
from pathlib import Path
import re,sys
text=Path(sys.argv[1]).read_text()
summaries=re.findall(r'^========= ERROR SUMMARY: (.+)$',text,re.M)
if summaries != ['0 errors']:
    raise SystemExit(f'expected exactly one zero-error sanitizer summary, got {summaries!r}')
print('RPC sanitizer summary passed:',sys.argv[1])
PY

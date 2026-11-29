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
uv_python=(uv run --offline --no-sync --project "$repo_dir" python)
gpu_run=${CUGEO_RASTER_GPU_RUN:-$repo_dir/../cugeo-geometry/tools/gpu_run}
if [[ -z ${CUGEO_GPU_HELD:-} ]]; then
  exec timeout 1800 "${uv_python[@]}" "$gpu_run" --exclusive --timeout 1500 -- bash "$0" "$@"
fi
"${uv_python[@]}" "$gpu_run" --held
cd "$repo_dir"
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
evidence_dir=${CUGEO_RASTER_UNCERTAINTY_EVIDENCE_DIR:-$target_dir/rpc-uncertainty}
mkdir -p "$evidence_dir"
cuda_root=${CUDA_HOME:-/usr/local/cuda}
export CUGEO_RASTER_RPC_UNCERTAINTY_CUDA=1
export PYTHONFAULTHANDLER=1
failure_library="$evidence_dir/failure.so"
"${CC:-cc}" -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared \
  -I"$cuda_root/include" tests/rpc_uncertainty_failure.c -ldl -o "$failure_library"
export CUGEO_RASTER_UNCERTAINTY_FAILURE_LIBRARY="$failure_library"
export LD_PRELOAD="$failure_library${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$(dirname -- "$CUGEO_RASTER_LIBRARY")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
native="$evidence_dir/native-cpp"
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -pedantic-errors \
  -DCUGEO_RASTER_TEST_RPC_UNCERTAINTY_CUDA -Iinclude -I"$cuda_root/include" \
  tests/cpp/rpc_uncertainty.cpp -L"$(dirname -- "$CUGEO_RASTER_LIBRARY")" -lcugeo_raster \
  -L"$cuda_root/lib64" -lcudart -lcuda -o "$native"
"${CARGO:-cargo}" test --offline --locked --features cuda --test rpc_uncertainty \
  --no-run --message-format=json >"$evidence_dir/rust-build.jsonl"
rust_test=$("${uv_python[@]}" - "$evidence_dir/rust-build.jsonl" <<'PY'
import json,sys
from pathlib import Path
artifacts=[json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
paths={item['executable'] for item in artifacts if item.get('reason')=='compiler-artifact' and item.get('executable')}
if len(paths)!=1:raise SystemExit(f'expected one native uncertainty test executable: {paths}')
print(paths.pop())
PY
)
rust_case=device_footprint_stencil_and_owned_completion
"$rust_test" --list --ignored | grep -Fx "$rust_case: test"
rust_arguments=(--ignored --exact "$rust_case" --nocapture --test-threads=1)
consumer=(env "LD_PRELOAD=$LD_PRELOAD${CUGEO_RASTER_UNCERTAINTY_IDENTITY_LIBRARY:+:$CUGEO_RASTER_UNCERTAINTY_IDENTITY_LIBRARY}")
qualify='import hashlib,os,sys,unittest
from pathlib import Path
import cugeo.raster
from cugeo.raster._ffi.library import _lib
_lib()
maps=Path("/proc/self/maps").read_text().splitlines()
for name,variable in (("libcugeo_raster.so","CUGEO_RASTER_LIBRARY"),("libcugeo_proj.so","CUGEO_PROJ_LIBRARY")):
    expected=Path(os.environ[variable]).resolve()
    actual={Path(line.split()[-1]).resolve() for line in maps if name in line}
    if actual!={expected}:raise SystemExit(f"wrong loaded {name}: {actual}")
    print(name,expected,hashlib.sha256(expected.read_bytes()).hexdigest(),flush=True)
print("product module",cugeo.raster.__file__,flush=True)
loader=unittest.defaultTestLoader
names=loader.getTestCaseNames(__import__("python_tests.test_rpc_uncertainty_gpu",fromlist=["RpcUncertaintyCuda"]).RpcUncertaintyCuda)
if os.environ.get("CUGEO_RASTER_UNCERTAINTY_SANITIZER")=="1":
    for name in ("test_completed_retirement_releases_owners","test_no_runtime_reference_or_python_solver"):
        names.remove(name)
suite=loader.loadTestsFromNames(["python_tests.test_rpc_uncertainty_gpu.RpcUncertaintyCuda."+name for name in names])
selected=suite.countTestCases()
if not selected:raise SystemExit("empty RPC uncertainty CUDA selection")
result=unittest.TextTestRunner(verbosity=2).run(suite)
print(f"RPC uncertainty CUDA: selected={selected}, executed={result.testsRun}, skipped={len(result.skipped)}",flush=True)
sys.exit(0 if result.wasSuccessful() and result.testsRun==selected and not result.skipped else 1)'
if [[ -z "$mode" ]]; then
  LD_DEBUG=libs "${consumer[@]}" "$native" 2>"$evidence_dir/native-cpp-loader.log"
  LD_DEBUG=libs "${consumer[@]}" "$rust_test" "${rust_arguments[@]}" 2>"$evidence_dir/native-rust-loader.log"
  exec "${consumer[@]}" "${uv_python[@]}" -c "$qualify"
fi
export CUGEO_RASTER_UNCERTAINTY_SANITIZER=1
sanitizer=${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}
[[ -x "$sanitizer" ]] || { echo "SKIP Compute Sanitizer unavailable: $sanitizer";exit 77; }
python_executable=$("${uv_python[@]}" -c 'import sys;print(sys.executable)')
log="$evidence_dir/${mode#--}.log"
native_log="$evidence_dir/${mode#--}-native.log"
rust_log="$evidence_dir/${mode#--}-rust.log"
"${consumer[@]}" "$sanitizer" --tool "${mode#--}" --error-exitcode 93 --log-file "$native_log" "$native"
"${consumer[@]}" "$sanitizer" --tool "${mode#--}" --error-exitcode 93 --log-file "$rust_log" "$rust_test" "${rust_arguments[@]}"
uv run --offline --no-sync --project "$repo_dir" "${consumer[@]}" "$sanitizer" --tool "${mode#--}" \
  --error-exitcode 93 --log-file "$log" "$python_executable" -c "$qualify"
cat "$native_log" "$rust_log" "$log"
"${uv_python[@]}" - "$native_log" "$rust_log" "$log" <<'PY'
from pathlib import Path
import re,sys
for name in sys.argv[1:]:
    text=Path(name).read_text()
    summaries=re.findall(r'^========= ERROR SUMMARY: (\d+) errors?$',text,re.MULTILINE)
    if summaries!=['0']:raise SystemExit(f'incomplete or nonzero sanitizer summaries in {name}: {summaries}')
PY

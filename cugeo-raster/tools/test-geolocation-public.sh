#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
mode=${1:-}
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != --memcheck && "$mode" != --initcheck && "$mode" != --racecheck && "$mode" != --synccheck ) ]]; then
  echo "usage: $0 [--memcheck|--initcheck|--racecheck|--synccheck]" >&2
  exit 2
fi
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON:-python3}
cuda_root=${CUDA_HOME:-/usr/local/cuda}
nvcc=${CUDACXX:-$cuda_root/bin/nvcc}
include_dir=${CUGEO_RASTER_GEOLOCATION_INCLUDE_DIR:-$repo_dir/include}
library=${CUGEO_RASTER_LIBRARY:-}
rust_test=${CUGEO_RASTER_GEOLOCATION_PUBLIC_TEST_BINARY:-}
sanitizer=${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}
for input in "$library" "$rust_test" "${CUGEO_GDAL_REFERENCE_PYTHON:-}" "${CUGEO_RASTER_RASTERIO_PYTHON:-}" "${CUGEO_RASTER_GPU_FIXTURE:-$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif}"; do
  if [[ "$input" != /* || ! -f "$input" ]]; then
    echo "SKIP explicit matching raster library, public Rust test binary and pinned reference interpreters are required: $input"
    exit 77
  fi
done
if [[ ! -f "$include_dir/cugeo/raster/geolocation.hpp" || ! -f "$cuda_root/include/cuda_runtime_api.h" || ! -x "$nvcc" ]]; then
  echo "SKIP native raster/CUDA SDK headers unavailable"
  exit 77
fi
if [[ -n "$mode" && ! -x "$sanitizer" ]]; then
  echo "SKIP Compute Sanitizer unavailable: $sanitizer"
  exit 77
fi
evidence=${CUGEO_RASTER_GEOLOCATION_EVIDENCE_DIR:-$repo_dir/.local-evidence/geolocation-public}
evidence=$(realpath -m -- "$evidence")
mkdir -p "$evidence"
run_dir=$(mktemp -d "$evidence/run.XXXXXX")
"$CUGEO_GDAL_REFERENCE_PYTHON" -c 'from osgeo import gdal; assert gdal.VersionInfo("RELEASE_NAME")=="3.8.4"; print("GDAL",gdal.VersionInfo("RELEASE_NAME"))' | tee "$run_dir/gdal.txt"
"$CUGEO_RASTER_RASTERIO_PYTHON" -c 'import rasterio; assert rasterio.__version__=="1.4.4"; print("Rasterio",rasterio.__version__,"linked GDAL",rasterio.__gdal_version__)' | tee "$run_dir/rasterio.txt"
"$rust_test" --list > "$run_dir/rust-inventory.txt"
for test in public_geometry_suggestion_matches_pinned_gdal_grid registered_and_pair_sample_through_public_rust_owner; do
  grep -Fxq "$test: test" "$run_dir/rust-inventory.txt"
done
for language in c cpp; do
  compiler=${CC:-cc}
  flags=(-std=c11)
  if [[ $language == cpp ]]; then compiler=${CXX:-c++}; flags=(-std=c++20 -x c++); fi
  "$compiler" "${flags[@]}" -Wall -Wextra -Werror -fmax-errors=8 -I"$include_dir" -I"$cuda_root/include" \
    -c "$repo_dir/tests/geolocation_public.c" -o "$run_dir/$language.o"
  "$compiler" "$run_dir/$language.o" "$library" -L"$cuda_root/lib64" -lcudart -lcuda -o "$run_dir/$language.bin"
done
observer="$run_dir/ordering.so"
archs=${CUGEO_RASTER_CUDA_ARCHS:-75}
"$nvcc" -std=c++17 -O2 -arch="sm_${archs%%,*}" -Xcompiler=-Wall,-Wextra,-Werror,-fmax-errors=8,-fPIC \
  -c "$repo_dir/tests/geolocation_producer.cu" -o "$run_dir/producer.o"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -fmax-errors=8 -fPIC -shared \
  -I"$cuda_root/include" "$repo_dir/tests/geolocation_ordering_trace.cpp" "$run_dir/producer.o" \
  -L"$cuda_root/lib64" -lcudart -ldl -pthread -o "$observer"
export CUGEO_RASTER_RUN_GEOLOCATION_GPU=1
export CUGEO_RASTER_GEOLOCATION_ORDER_OBSERVER="$observer"
export CUGEO_RASTER_LIBRARY="$library"
export LD_LIBRARY_PATH="$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$python_bin" - "$repo_dir" "$run_dir" "$library" "$rust_test" <<'PY'
import hashlib,json,pathlib,subprocess,sys
root,out,library,rust=map(pathlib.Path,sys.argv[1:])
paths=[pathlib.Path(library),pathlib.Path(rust),out/'c.bin',out/'cpp.bin',out/'ordering.so']
source=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','src','kernels','include','cugeo','tests','python_tests','scripts','config','tools/test-geolocation-public.sh','tools/test-gpu.sh','build.rs','Cargo.toml','Cargo.lock'],cwd=root,text=True).splitlines()
paths.extend(root/p for p in source if (root/p).is_file())
identity={}
for p in paths:
 with p.open('rb') as stream: identity[str(p.resolve())]=hashlib.file_digest(stream,'sha256').hexdigest()
(out/'inputs.json').write_text(json.dumps({'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'sha256':identity},indent=2)+'\n')
PY
run() {
  local name=$1
  shift
  local command=("$@")
  if [[ -n "$mode" ]]; then
    command=("$sanitizer" --tool "${mode#--}" --error-exitcode=99 --report-api-errors all --log-file "$run_dir/$name.sanitizer.log" -- "${command[@]}")
  fi
  local status=0
  "$python_bin" "$repo_dir/../cugeo-geometry/tools/gpu_run" --exclusive --timeout 1800 -- \
    env LD_PRELOAD="$observer${LD_PRELOAD:+:$LD_PRELOAD}" "${command[@]}" > "$run_dir/$name.log" 2>&1 || status=$?
  echo "$status" > "$run_dir/$name.exit"
  cat "$run_dir/$name.log"
  if [[ $status -ne 0 ]]; then return "$status"; fi
  if [[ -n "$mode" ]]; then
    bash "$repo_dir/tools/test-gpu.sh" --check-sanitizer-log "$run_dir/$name.sanitizer.log" "${mode#--}"
  fi
}
cd "$run_dir"
run rust "$rust_test" --ignored --test-threads=1 --nocapture
grep -Eq '^test result: ok\. [1-9][0-9]* passed; 0 failed;' "$run_dir/rust.log"
run c "$run_dir/c.bin"
run cpp "$run_dir/cpp.bin"
for language in c cpp; do grep -Eq '^Public native consumer: [1-9][0-9]* exact image values plus all guards/statuses$' "$run_dir/$language.log"; done
python_selection=()
if [[ -n "$mode" ]]; then python_selection=(GeolocationCuda); fi
run python "$python_bin" "$repo_dir/python_tests/test_geolocation_gpu.py" "${python_selection[@]}" -v
grep -Eq '^Ran [1-9][0-9]* tests in ' "$run_dir/python.log"
grep -Fxq 'OK' "$run_dir/python.log"
if grep -Eiq 'skipped|^SKIP ' "$run_dir/python.log"; then echo "required public CUDA cases skipped" >&2; exit 1; fi
run python-file "$python_bin" -m unittest python_tests.test_geolocation_file_gpu -v
grep -Eq '^Ran [1-9][0-9]* tests in ' "$run_dir/python-file.log"
grep -Fxq 'OK' "$run_dir/python-file.log"
if grep -Eiq 'skipped|^SKIP ' "$run_dir/python-file.log"; then echo "required file CUDA cases skipped" >&2; exit 1; fi
printf 'Public geolocation qualification: %s\n' "$run_dir"

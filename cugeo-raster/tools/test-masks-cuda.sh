#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
source "$repo_dir/tools/gpu-evidence.sh"
library=${CUGEO_RASTER_LIBRARY:-}
native_tests=${CUGEO_RASTER_MASKS_TEST_BINARY:-}
fill_reference=${CUGEO_RASTERIO_FILL_PYTHON:-}
nvcc=${CUDACXX:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}
if [[ ! -f "$library" || ! -x "$nvcc" || ! -x "$native_tests" || ! -x "$fill_reference" ]]; then
  echo 'SKIP CUDA mask qualification requires CUGEO_RASTER_LIBRARY, CUGEO_RASTER_MASKS_TEST_BINARY, CUGEO_RASTERIO_FILL_PYTHON and nvcc'
  exit 77
fi
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-masks.XXXXXX")
trap 'rm -rf "$temporary_dir"' EXIT
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-$temporary_dir/cupy-kernels}"
library=$(realpath "$library")
library_dir=$(dirname "$library")
export CUGEO_RASTER_LIBRARY="$library" CUGEO_RASTER_RUN_MASKS_CUDA=1
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
"${PYTHON:-python3}" - <<'PY'
import importlib.util
import sys
from cugeo.raster import _core
if importlib.util.find_spec("cupy") is None:
    print("SKIP CUDA mask qualification requires CuPy")
    sys.exit(77)
facts = _core.capabilities()
if not facts["cuda"] or not facts["nvtiff"]:
    print("SKIP CUDA mask qualification requires a CUDA/nvTIFF native build")
    sys.exit(77)
PY
printf 'mask native library: %s\n' "$library"
sha256sum "$library"
"$nvcc" -std=c++20 -O2 -Iinclude tests/masks_cuda_runtime.cu \
  "$library" -lcuda -lcudart -Xlinker -rpath -Xlinker "$library_dir" \
  -o "$temporary_dir/masks-cuda-runtime"
run_qualification "$temporary_dir/masks-cuda-runtime"
"${CXX:-c++}" -std=c++20 -shared -fPIC -Wall -Wextra -Werror tests/masks_wait_observer.cpp \
  -Iinclude -I"${CUDA_HOME:-/usr/local/cuda}/include" "$library" \
  -Wl,-rpath,"$library_dir" -ldl -L"${CUDA_HOME:-/usr/local/cuda}/lib64" \
  -Wl,--no-as-needed -lcudart -o "$temporary_dir/wait-observer.so"
failure_library=${CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY:-}
if [[ ! -f "$failure_library" && -z ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then
  echo 'SKIP mask fault qualification requires CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY built from tests/jpeg2000_failure_boundary.cpp'
  exit 77
fi
if [[ ! -f "$failure_library" ]]; then
  source "$repo_dir/tools/jpeg2000-environment.sh"
  configure_nvjpeg2k_root "$repo_dir"
  failure_library="$temporary_dir/jpeg2000-failure.so"
  build_jpeg2000_failure_boundary "$failure_library"
fi
export CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY="$failure_library"
"${CXX:-c++}" -std=c++20 -shared -fPIC -Wall -Wextra -Werror \
  tests/nvtiff_sampling_failure_boundary.cpp -I"${CUDA_HOME:-/usr/local/cuda}/include" \
  -ldl -o "$temporary_dir/nvtiff-sampling-failure.so"
nvtiff_root=${NVTIFF_ROOT:-}
if [[ ! -f "$nvtiff_root/include/nvtiff.h" ]]; then
  echo 'SKIP mask SDK failure qualification requires NVTIFF_ROOT with the matching nvTIFF headers'
  exit 77
fi
"${CXX:-c++}" -std=c++20 -shared -fPIC -Wall -Wextra -Werror \
  tests/masks_nvtiff_failure.cpp -I"$nvtiff_root/include" -I"${CUDA_HOME:-/usr/local/cuda}/include" \
  -ldl -o "$temporary_dir/masks-nvtiff-failure.so"
export CUGEO_RASTER_MASK_NVTIFF_FAILURE_LIBRARY="$temporary_dir/masks-nvtiff-failure.so"
export CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY="$temporary_dir/nvtiff-sampling-failure.so"
export CUGEO_RASTER_MASK_WAIT_OBSERVER="$temporary_dir/wait-observer.so"
export LD_PRELOAD="$CUGEO_RASTER_MASK_NVTIFF_FAILURE_LIBRARY:$CUGEO_RASTER_MASK_WAIT_OBSERVER:$failure_library:$CUGEO_RASTER_NVTIFF_WINDOW_FAILURE_LIBRARY${LD_PRELOAD:+:$LD_PRELOAD}"
run_qualification "${PYTHON:-python3}" -m unittest python_tests.test_masks_cuda \
  python_tests.test_masks_cuda_pack python_tests.test_masks_cuda_waits \
  python_tests.test_masks_tiff_source_cuda python_tests.test_masks_cuda_preflight \
  python_tests.test_pixels_cuda \
  python_tests.test_masks_tiff_selected_source_cuda python_tests.test_nodata_shadow_cuda -v

printf 'mask native test binary: %s\n' "$native_tests"
sha256sum "$native_tests"
"$native_tests" io::masks::cuda_compute::mask_cuda_tests --list >"$temporary_dir/native-tests.txt"
if ! grep -Eq '^io::masks::cuda_compute::mask_cuda_tests::.*: test$' "$temporary_dir/native-tests.txt"; then
  echo 'mask native test binary contains no mask qualification tests' >&2
  exit 1
fi
run_qualification "$native_tests" io::masks::cuda_compute::mask_cuda_tests --include-ignored --nocapture --test-threads=1

"$native_tests" ffi::io::masks::cuda_bridge::host_cost_tests --list >"$temporary_dir/cost-tests.txt"
if ! grep -Eq '^ffi::io::masks::cuda_bridge::host_cost_tests::.*: test$' "$temporary_dir/cost-tests.txt"; then
  echo 'mask native test binary contains no primitive host-cost qualification tests' >&2
  exit 1
fi
run_qualification "$native_tests" ffi::io::masks::cuda_bridge::host_cost_tests --include-ignored --nocapture --test-threads=1

"$native_tests" ffi::io::masks::cuda_bridge::borrowed_pack_tests --list >"$temporary_dir/borrowed-tests.txt"
if ! grep -Eq '^ffi::io::masks::cuda_bridge::borrowed_pack_tests::.*: test$' "$temporary_dir/borrowed-tests.txt"; then
  echo 'mask native test binary contains no borrowed staging qualification tests' >&2
  exit 1
fi
run_qualification "$native_tests" ffi::io::masks::cuda_bridge::borrowed_pack_tests --include-ignored --nocapture --test-threads=1

"$native_tests" memory_resource::resource::control_size_tests --list >"$temporary_dir/control-size-tests.txt"
if ! grep -Eq '^memory_resource::resource::control_size_tests::.*: test$' "$temporary_dir/control-size-tests.txt"; then
  echo 'mask native test binary contains no resource control-size qualification test' >&2
  exit 1
fi
run_qualification env CUDA_VISIBLE_DEVICES=-1 "$native_tests" memory_resource::resource::control_size_tests --include-ignored --nocapture --test-threads=1

"$native_tests" ffi::io::masks::cuda_bridge::host_query_tests --list >"$temporary_dir/query-tests.txt"
if ! grep -Eq '^ffi::io::masks::cuda_bridge::host_query_tests::.*: test$' "$temporary_dir/query-tests.txt"; then
  echo 'mask native test binary contains no preflight query qualification tests' >&2
  exit 1
fi
run_qualification env CUDA_VISIBLE_DEVICES=-1 "$native_tests" ffi::io::masks::cuda_bridge::host_query_tests --include-ignored --nocapture --test-threads=1

for query in \
  ffi::codecs::nvtiff_window::record_cost_tests \
  nvtiff::record_cost_tests::disposable_scalar_record_query_never_initializes_cuda \
  nvtiff::record_cost_tests::scalar_record_underquote_preserves_output_and_exact_quote_matches_gdal \
  nvtiff::record_cost_tests::variable_batch_descriptors_preserve_gdal_samples_and_padding \
  nvtiff::record_cost_tests::record_cost_total_overflow_is_a_resource_refusal; do
  "$native_tests" "$query" --list >"$temporary_dir/tiff-cost-tests.txt"
  if ! rg -q ': test$' "$temporary_dir/tiff-cost-tests.txt"; then
    echo "mask native test binary contains no TIFF record-cost qualification: $query" >&2
    exit 1
  fi
  "$native_tests" "$query" --include-ignored --nocapture --test-threads=1
done

"$native_tests" ffi::io::masks::cuda_plan_tests --list >"$temporary_dir/plan-tests.txt"
if ! rg -q '^ffi::io::masks::cuda_plan_tests::.*: test$' "$temporary_dir/plan-tests.txt"; then
  echo 'mask native test binary contains no retained mask-plan qualification' >&2
  exit 1
fi
run_qualification env CUDA_VISIBLE_DEVICES=-1 "$native_tests" ffi::io::masks::cuda_plan_tests::disposable_retained_plan_storage_quotes_never_initialize_cuda --include-ignored --nocapture --test-threads=1
run_qualification "$native_tests" ffi::io::masks::cuda_plan_tests::retained_storage_exact_budget_original_source_and_full_canaries --include-ignored --nocapture --test-threads=1

#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

check_sanitizer_log() {
  local log=$1
  local expected='========= ERROR SUMMARY: 0 errors'
  case ${2:-memcheck} in
    memcheck|initcheck|synccheck) ;;
    racecheck)
      expected='========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'
      ;;
    *) echo "unrecognized Compute Sanitizer tool" >&2; return 1 ;;
  esac
  local summaries
  if [[ ! -f "$log" ]]; then
    echo "Compute Sanitizer did not create a log: $log" >&2
    if [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then nightly_failed=1; return 0; fi
    return 1
  fi
  summaries=$(grep -Eic '(^|[^[:alnum:]_])summary([^[:alnum:]_]|$)' "$log" || :)
  if [[ $summaries -ne 1 ]] || ! grep -Fqx "$expected" "$log"; then
    echo "Compute Sanitizer did not record exactly one zero-error summary: $log" >&2
    if [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then nightly_failed=1; return 0; fi
    return 1
  fi
}

if [[ ${1:-} == --check-sanitizer-log && $# -eq 3 ]]; then
  CUGEO_RASTER_GPU_RECORDS= check_sanitizer_log "$2" "$3"
  exit $?
fi
repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --geolocation-public-only && $# -eq 1 ]]; then
  exec "$repo_dir/tools/test-geolocation-public.sh"
fi

if [[ ${1:-} == --allocating-reproject-only && $# -eq 1 ]]; then
  exec "${PYTHON:-python3}" "$repo_dir/../cugeo-geometry/tools/gpu_run" --exclusive --timeout 180 -- \
    env -u PYTHONPATH -u CUGEO_RASTER_LIBRARY -u CUGEO_PROJ_LIBRARY -u LD_LIBRARY_PATH \
    "${PYTHON:-python3}" "$repo_dir/tools/test-allocating-reproject.py" --gpu
fi
cargo_bin=${CARGO:-cargo}
cuda_root=${CUDA_HOME:-/usr/local/cuda}
nvcc_bin=${CUDACXX:-$cuda_root/bin/nvcc}
cuobjdump_bin=${CUOBJDUMP:-$cuda_root/bin/cuobjdump}
nvtiff_root=${NVTIFF_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvtiff}
fixture=${CUGEO_RASTER_GPU_FIXTURE:-$repo_dir/tests/data/sentinel2_bgr_10m_1001x1001.tif}
runtime_timeout=${CUGEO_RASTER_GPU_RUNTIME_TIMEOUT:-120}
target_dir=${CUGEO_RASTER_GPU_TARGET_DIR:-$repo_dir/target/gpu-qualification}
cuda_inspection_output=${CUGEO_RASTER_CUDA_INSPECTION_OUTPUT:-$repo_dir/.local-evidence/architecture/cuda-artifacts.json}
merge=0
compile_only=0
skip_nvimagecodec=0
skip_gdal_oracle=0
skip_sanitizer=0
with_rmm=0
allocation_only=0
source_pixel_map_only=0
geolocation_only=0
geolocation_sanitizer=""
optional_gpu_status=0
nightly_failed=0

usage() {
  echo "usage: $0 --merge | --geolocation-public-only | --allocating-reproject-only | [--geolocation-only|--geolocation-sanitizer=TOOL|--source-pixel-map-only|--allocation-only] [--compile-only] [--skip-nvimagecodec] [--skip-gdal-oracle] [--skip-sanitizer] [--with-rmm]" >&2
}

cugeo_proj_cuda_capable() {
  ! LC_ALL=C grep -a -q 'library was built without the cuda feature' "$1"
}

configure_nvcomp() {
  local nvcomp_root=${NVCOMP_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/libnvcomp}
  local nvcomp_lib=""
  local candidate
  for candidate in "$nvcomp_root/lib64" "$nvcomp_root/lib"; do
    if [[ -f "$candidate/libnvcomp.so.6" ]]; then
      nvcomp_lib=$candidate
      break
    fi
  done
  if [[ -z "$nvcomp_lib" || ! -f "$nvcomp_root/include/nvcomp.h" ]]; then
    echo "NVCOMP_ROOT is invalid: $nvcomp_root" >&2
    return 2
  fi
  features+=(nvcomp)
  cargo_environment+=("NVCOMP_ROOT=$nvcomp_root")
  runtime_library_dirs+=("$nvcomp_lib")
}

for argument in "$@"; do
  case "$argument" in
    --merge) merge=1; skip_nvimagecodec=1; skip_sanitizer=1 ;;
    --compile-only) compile_only=1 ;;
    --skip-nvimagecodec) skip_nvimagecodec=1 ;;
    --skip-gdal-oracle) skip_gdal_oracle=1 ;;
    --skip-sanitizer) skip_sanitizer=1 ;;
    --with-rmm) with_rmm=1 ;;
    --allocation-only) allocation_only=1 ;;
    --source-pixel-map-only) source_pixel_map_only=1 ;;
    --geolocation-only) geolocation_only=1 ;;
    --geolocation-sanitizer=*)
      geolocation_only=1
      geolocation_sanitizer=${argument#*=}
      case "$geolocation_sanitizer" in
        memcheck|initcheck|racecheck|synccheck) ;;
        *) usage; exit 2 ;;
      esac
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

if [[ -n $geolocation_sanitizer && ( $skip_sanitizer -eq 1 || $compile_only -eq 1 ) ]]; then
  echo "--geolocation-sanitizer requires runtime sanitization" >&2
  exit 2
fi
if [[ $geolocation_only -eq 1 && ( $source_pixel_map_only -eq 1 || $allocation_only -eq 1 || $with_rmm -eq 1 ) ]]; then
  echo "--geolocation-only requires plain CUDA" >&2
  exit 2
fi
if [[ $geolocation_only -eq 1 ]]; then
  runtime_timeout=${CUGEO_RASTER_GPU_RUNTIME_TIMEOUT:-1800}
  if [[ -z ${CUGEO_PROJ_LIBRARY:-} || ! -f "$CUGEO_PROJ_LIBRARY" ]] || ! cugeo_proj_cuda_capable "$CUGEO_PROJ_LIBRARY"; then
    echo "--geolocation-only requires an explicit CUDA-enabled CUGEO_PROJ_LIBRARY" >&2
    exit 2
  fi
fi
if [[ $source_pixel_map_only -eq 1 && ( $allocation_only -eq 1 || $with_rmm -eq 1 ) ]]; then
  echo "--source-pixel-map-only requires plain CUDA" >&2
  exit 2
fi
if [[ $allocation_only -eq 1 && $with_rmm -eq 1 ]]; then
  echo "--with-rmm is unsupported with --allocation-only" >&2
  exit 2
fi
if [[ $merge -eq 1 ]]; then
  [[ $# -eq 1 && -n ${CUGEO_RASTER_MERGE_LOG_DIR:-} ]] || { usage; exit 2; }
  "${PYTHON:-python3}" "$repo_dir/../cugeo-geometry/tools/gpu_run" --held
  : >"$CUGEO_RASTER_MERGE_LOG_DIR/commands.jsonl"
fi
cuda_archs=${CUGEO_RASTER_CUDA_ARCHS:-75,89}

if [[ $allocation_only -eq 1 || $source_pixel_map_only -eq 1 || $geolocation_only -eq 1 ]]; then
  features=(cuda)
  cargo_environment=(
    "CARGO_TARGET_DIR=$target_dir"
    "CUDA_HOME=$cuda_root"
    "CUGEO_RASTER_CUDA_ARCHS=$cuda_archs"
  )
  runtime_library_dirs=("$target_dir/debug")
  if [[ $geolocation_only -eq 1 ]]; then
    runtime_library_dirs+=("$(dirname "$CUGEO_PROJ_LIBRARY")")
  fi
  if [[ $source_pixel_map_only -eq 0 && $geolocation_only -eq 0 && ${CUGEO_RASTER_RUN_NVCOMP_GPU:-0} == 1 ]]; then
    configure_nvcomp || exit $?
  fi
else
if [[ -n ${CUGEO_PROJ_LIBRARY:-} && -n ${CUGEO_PROJ_ROOT:-} ]]; then
  echo "set exactly one of CUGEO_PROJ_LIBRARY or CUGEO_PROJ_ROOT" >&2
  exit 2
fi
if [[ -n ${CUGEO_PROJ_LIBRARY:-} ]]; then
  if [[ ! -f "$CUGEO_PROJ_LIBRARY" ]]; then
    echo "CUGEO_PROJ_LIBRARY is not a file: $CUGEO_PROJ_LIBRARY" >&2
    exit 2
  fi
  cugeo_proj_library=$(cd "$(dirname "$CUGEO_PROJ_LIBRARY")" && pwd)/$(basename "$CUGEO_PROJ_LIBRARY")
  if ! cugeo_proj_cuda_capable "$cugeo_proj_library"; then
    echo "CUGEO_PROJ_LIBRARY is a host-only build: $cugeo_proj_library" >&2
    exit 2
  fi
  cugeo_proj_environment=("CUGEO_PROJ_LIBRARY=$cugeo_proj_library")
  cugeo_proj_runtime_dir=$(dirname "$cugeo_proj_library")
elif [[ -n ${CUGEO_PROJ_ROOT:-} ]]; then
  if [[ ! -d "$CUGEO_PROJ_ROOT" ]]; then
    echo "CUGEO_PROJ_ROOT is not a directory: $CUGEO_PROJ_ROOT" >&2
    exit 2
  fi
  cugeo_proj_root=$(cd "$CUGEO_PROJ_ROOT" && pwd)
  cugeo_proj_environment=("CUGEO_PROJ_ROOT=$cugeo_proj_root")
  cugeo_proj_runtime_dir=""
  for profile in release debug; do
    candidate=$cugeo_proj_root/target/$profile/libcugeo_proj.so
    if [[ -f "$candidate" ]] && cugeo_proj_cuda_capable "$candidate"; then
      cugeo_proj_runtime_dir=$(dirname "$candidate")
      break
    fi
  done
  if [[ -z "$cugeo_proj_runtime_dir" ]]; then
    echo "CUGEO_PROJ_ROOT has no CUDA-enabled target/{release,debug}/libcugeo_proj.so: $cugeo_proj_root" >&2
    exit 2
  fi
else
  echo "set exactly one of CUGEO_PROJ_LIBRARY or CUGEO_PROJ_ROOT for the cugeo-proj GPU rail" >&2
  exit 2
fi

if [[ ! -f "$nvtiff_root/lib/libnvtiff.so.0" ||
      ! -f "$nvtiff_root/include/nvtiff.h" ]]; then
  echo "NVTIFF_ROOT is invalid: $nvtiff_root" >&2
  exit 2
fi

features=(cuda nvtiff orthorect extension-sentinel2)
cargo_environment=(
  "CARGO_TARGET_DIR=$target_dir"
  "CUDA_HOME=$cuda_root"
  "CUGEO_RASTER_CUDA_ARCHS=$cuda_archs"
  "NVTIFF_ROOT=$nvtiff_root"
  "${cugeo_proj_environment[@]}"
)
runtime_library_dirs=("$target_dir/debug" "$nvtiff_root/lib" "$cugeo_proj_runtime_dir")

if [[ $skip_nvimagecodec -eq 0 ]]; then
  nvimagecodec_root=${NVIMGCODEC_ROOT:-$repo_dir/.venv/lib/python3.12/site-packages/nvidia/nvimgcodec}
  if [[ ! -f "$nvimagecodec_root/libnvimgcodec.so.0" ||
        ! -f "$nvimagecodec_root/include/nvimgcodec.h" ]]; then
    echo "NVIMGCODEC_ROOT is invalid: $nvimagecodec_root" >&2
    exit 2
  fi
  features+=(nvimagecodec)
  cargo_environment+=("NVIMGCODEC_ROOT=$nvimagecodec_root")
  runtime_library_dirs+=("$nvimagecodec_root")
fi

if [[ ${CUGEO_RASTER_RUN_NVCOMP_GPU:-0} == 1 ]]; then
  configure_nvcomp || exit $?
fi

if [[ $with_rmm -eq 1 ]]; then
  if [[ -z ${RMM_ROOT:-} ]]; then
    echo "--with-rmm requires an explicit RMM_ROOT" >&2
    exit 2
  fi
  if [[ ! -d "$RMM_ROOT/librmm" || ! -d "$RMM_ROOT/rapids_logger" ]]; then
    echo "RMM_ROOT must contain librmm/ and rapids_logger/: $RMM_ROOT" >&2
    exit 2
  fi
  rmm_root=$(cd "$RMM_ROOT" && pwd)
  features+=(rmm)
  cargo_environment+=("RMM_ROOT=$rmm_root")
  runtime_library_dirs+=("$rmm_root/librmm/lib64" "$rmm_root/rapids_logger/lib64")
elif [[ -n ${RMM_ROOT:-} ]]; then
  echo "note: RMM_ROOT is set but RMM remains disabled without --with-rmm" >&2
fi
fi

feature_csv=$(IFS=,; echo "${features[*]}")
runtime_library_path=""
linker_search_arguments=()
for directory in "${runtime_library_dirs[@]}"; do
  [[ -n "$directory" ]] || continue
  runtime_library_path+="${runtime_library_path:+:}$directory"
  linker_search_arguments+=(-Xlinker -rpath-link -Xlinker "$directory")
done
runtime_library_path+="${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

run_cargo() {
  env "${cargo_environment[@]}" "$cargo_bin" "$@"
}

source "$repo_dir/tools/gpu-evidence.sh"

run_runtime() {
  if [[ $merge -eq 1 ]]; then
    "${PYTHON:-python3}" tools/run-merge-gpu.py --append "$CUGEO_RASTER_MERGE_LOG_DIR/commands.jsonl" "$@"
    return
  fi
  if [[ $1 == *host-pool-access-log-probe ]]; then
    timeout --signal=TERM --kill-after=5s "${runtime_timeout}s" "$@"
  elif [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then
    local status=0
    run_qualification "$@" || status=$?
    if [[ $status -ne 0 ]]; then nightly_failed=1; fi
    return 0
  else
    timeout --signal=TERM --kill-after=5s "${runtime_timeout}s" "$@"
  fi
}

run_stream_contract() {
  if [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then
    python3 ../cugeo-geometry/tools/gpu_run --held --exclusive
    run_runtime "$@"
  elif [[ $merge -eq 1 ]]; then
    run_runtime "$@"
  else
    python3 ../cugeo-geometry/tools/gpu_run --exclusive --timeout "$runtime_timeout" -- "$@"
  fi
}

# Runs `count` exactly named tests and fails unless libtest
# reports that every one of them passed, so a renamed test cannot pass by
# matching nothing. `--optional` records a skip with its reason and lets other
# checks run; the final status is 77 only if those checks pass. Extra arguments
# before `--` prefix the command (a sanitizer).
run_named_gpu_tests() {
  local count=$1
  local binary=$2
  shift 2
  local optional=0
  if [[ ${1:-} == --optional ]]; then
    optional=1
    shift
  fi
  local prefix=()
  while [[ $1 != -- ]]; do
    prefix+=("$1")
    shift
  done
  shift
  if [[ $count -eq 0 || $# -ne $count ]]; then
    echo "GPU library selection is empty or has the wrong case count" >&2
    return 1
  fi
  if [[ $merge -eq 1 ]]; then
    run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
      CUGEO_RASTER_GPU_RUNTIME_TIMEOUT="$runtime_timeout" \
      "${prefix[@]}" "$binary" --include-ignored --exact --test-threads=1 "$@"
    return
  fi
  local output
  output=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-library-gpu.XXXXXX")
  local status=0
  run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
    "${prefix[@]}" "$binary" --include-ignored --exact --test-threads=1 "$@" \
    2>&1 | tee "$output" || status=$?
  if [[ $optional -eq 1 && $status -eq 77 ]]; then
    if ! grep -Eq '^SKIP .+' "$output"; then
      echo "optional GPU tests exited 77 without a skip reason: $*" >&2
      rm -f "$output"
      return 1
    fi
    optional_gpu_status=77
    rm -f "$output"
    return 0
  fi
  if [[ $status -ne 0 ]] || ! grep -q "^test result: ok. $count passed;" "$output"; then
    echo "expected $count passing GPU library tests: $*" >&2
    rm -f "$output"
    if [[ -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then nightly_failed=1; return 0; fi
    return 1
  fi
  rm -f "$output"
}

run_library_gpu_tests() {
  local count=$1
  shift
  run_named_gpu_tests "$count" "$library_test" "$@"
}


# The first argument of the two runners below is the --report-api-errors level.
# Compute Sanitizer's default, extended, reports every CUDA call that returned
# an error and every error entry the driver writes to its log; explicit reports
# the failed calls only. Every step runs at extended except the selections that
# create a pinned-host async pool, which run at the level
# select_pinned_host_pool_api_errors decides.
#
# Workaround for a driver defect: on an integrated device with the Tegra r595
# driver (CUDA 13.2), cudaMemPoolSetAccess granting the device read-write access
# to a host pool returns cudaSuccess, cudaMemPoolGetAccess then reads back
# read-write and allocations are mapped for the device, yet the driver logs the
# error "HOST/HOST_NUMA pools are always read-write accessible on the HOST".
# No upstream driver report is filed yet; tests/host_pool_access_log_probe.cu is
# its minimal reproducer. Remove the workaround once that reproducer logs no
# error and passes Compute Sanitizer at extended on the affected configuration.
select_pinned_host_pool_api_errors() {
  local probe="$target_dir/host-pool-access-log-probe"
  local status=0
  "$nvcc_bin" -std=c++17 -O2 -Xcompiler=-Wall,-Wextra,-Werror \
    tests/host_pool_access_log_probe.cu -lcuda -o "$probe"
  run_runtime "$probe" || status=$?
  case $status in
    0) pinned_host_pool_api_errors=extended ;;
    3) pinned_host_pool_api_errors=explicit ;;
    *)
      echo "the pinned-host pool access probe did not classify the device (exit $status)" >&2
      return 1
      ;;
  esac
  echo "pinned-host pool selections run at --report-api-errors $pinned_host_pool_api_errors"
}

run_sanitized_named_gpu_tests() {
  local api_errors=$1
  local name=$2
  local count=$3
  local binary=$4
  shift 4
  local log="$sanitizer_output/$name.log"
  rm -f "$log"
  run_named_gpu_tests "$count" "$binary" \
    "$compute_sanitizer_bin" --tool memcheck --error-exitcode=99 \
    --report-api-errors "$api_errors" --log-file "$log" -- "$@"
  check_sanitizer_log "$log"
}

run_sanitized() {
  local api_errors=$1
  local name=$2
  shift 2
  local log="$sanitizer_output/$name.log"
  rm -f "$log"
  run_runtime "$compute_sanitizer_bin" --tool memcheck --error-exitcode=99 \
    --report-api-errors "$api_errors" --log-file "$log" "$@"
  check_sanitizer_log "$log"
}

memory_resource_gpu_tests=(
  memory_resource::tests::pinned_host_memory_is_mapped_for_the_device_or_refused
  memory_resource::tests::backing_allocation_status_preserves_resource_class_and_accounting
  memory_resource::tests::cuda_pool_enforces_four_unit_cap_and_context_safe_close
  memory_resource::tests::event_record_failure_quarantines_free_and_rejected_cleanup
  memory_resource::tests::construction_rejects_context_drift_with_a_known_live_stream
  memory_resource::tests::operation_streams_preserve_allocation_list_charges_and_completed_event_ownership
  memory_resource::tests::pinned_callback_is_host_ready_and_native_pid_cannot_be_adopted
  memory_resource::tests::pinned_readiness_and_failure_drains_allow_independent_resource_progress
  memory_resource::tests::pinned_preallocated_reuse_is_host_ready_without_draining_operation_stream
)

source_pixel_map_memory_tests=(
  cuda::affine::source_pixel_map_tests::source_pixel_map_admission_and_context
  cuda::affine::source_pixel_map_tests::source_pixel_map_exact_oracle_streams_tiles_and_release
)
source_pixel_map_gpu_tests=(
  "${source_pixel_map_memory_tests[@]}"
  cuda::affine::source_pixel_map_tests::native_affine_enqueue_failure_cleanup
)

run_source_pixel_map_sanitizers() {
  local tool log
  for tool in memcheck initcheck; do
    log="$sanitizer_output/source-pixel-map-$tool.log"
    rm -f "$log"
    run_named_gpu_tests "${#source_pixel_map_memory_tests[@]}" "$library_test" \
      "$compute_sanitizer_bin" --tool "$tool" --error-exitcode=99 --log-file "$log" \
      -- "${source_pixel_map_memory_tests[@]}"
    check_sanitizer_log "$log"
  done
}
if [[ $with_rmm -eq 1 ]]; then
  memory_resource_gpu_tests+=(memory_resource::tests::rmm_pool_is_correct_provenanced_and_never_admits_a_fifth_unit)
fi
allocation_translation_gpu_tests=(
  ffi::tests::layout_cuda::cuda_bip_allocation_c_reports_backing_exhaustion_without_output
  cuda::runtime::tests::opaque_status_numeral_does_not_claim_raw_allocation_exhaustion
  nvjpeg2k_error::tests::raw_cuda_allocation_errors_keep_scalar_and_batch_resource_classification
)
geolocation_bounds_gpu_tests=(
  geolocation::cuda::bounds_tests::encoded_boxes_cuda
  geolocation::cuda::bounds_tests::arithmetic_controls_cuda
  geolocation::cuda::bounds_tests::live_admission_cuda
)
geolocation_reference_tests=(
  geolocation::planning_cuda::tests::reference_forward_fields_and_failed_extents
  geolocation::planning_cuda::tests::reference_inverse_fields_and_reconstruction
)
geolocation_native_gpu_tests=(
  geolocation::cuda_native::tests::translated_fields_preserve_source_certificates
  geolocation::planning_cuda::tests::producer::metadata_waits_on_independent_producer
  "${geolocation_reference_tests[@]}"
  geolocation::planning_cuda::tests::bounded_workspace_metadata_and_completion
  geolocation::cuda_native::tests::exact_completion_corpus_cuda
  geolocation::cuda_native::tests::singleton_materialization_through_shared_cuda_sampler
  geolocation::file_cuda::file_tests::cancellation_between_completed_registered_waves
  geolocation::file_cuda::file_tests::partial_bitmap_rectangles_preserve_other_bits
  geolocation::cuda_native::tests::image::whole_images_types_strides_nodata_and_gdal
  geolocation::cuda_native::tests::image::nonidentity_crs_coordinates_and_complete_samples
  geolocation::cuda_native::tests::lifecycle::context_reuse_failure_retirement_and_minimum_workspace
  geolocation::cuda_native::tests::producer::independent_producer_event_with_equal_default_tags
)
build_geolocation_budget_test() {
  local archs=${CUGEO_RASTER_CUDA_ARCHS:-75}
  "$nvcc_bin" -std=c++17 -O2 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
    -arch="sm_${archs%%,*}" -I"$repo_dir/kernels/cuda" -I"$repo_dir/include" \
    "$repo_dir/tests/geolocation_cuda_budget.cu" -o "$target_dir/geolocation-budget"
}
run_geolocation_budget_test() {
  local log="$target_dir/geolocation-budget-runtime.log"
  "$@" "$target_dir/geolocation-budget" | tee "$log"
  grep -Fxq 'geolocation branch budget: 3 checkpoints, arithmetic retry and WorkLimit' "$log"
  grep -Fxq 'geolocation coordinate origin: exact source and singleton certificates' "$log"
  grep -Fxq 'geolocation complete candidates: two independently known roots remain ambiguous' "$log"
  grep -Fxq 'geolocation geometry endpoints: three independent dyadic roots' "$log"
  grep -Fxq 'geolocation seed edges: negative fractions retain truncation and closeness' "$log"
  grep -Eq '^geolocation lattice traversal: [1-9][0-9]* independent host/device ranges$' "$log"
  grep -Fxq 'geolocation underflow execution: excluded degenerate cells, shared-edge identity and subnormal registration' "$log"
}
build_geolocation_ordering_observer() {
  local observer_dir="$target_dir/geolocation-ordering"
  local observer="$observer_dir/geolocation-ordering.so"
  local archs=${CUGEO_RASTER_CUDA_ARCHS:-75}
  mkdir -p "$observer_dir"
  "$nvcc_bin" -std=c++17 -O2 -arch="sm_${archs%%,*}" -Xcompiler=-Wall,-Wextra,-Werror,-fmax-errors=8,-fPIC \
    -c "$repo_dir/tests/geolocation_producer.cu" -o "$target_dir/geolocation-producer.o"
  "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -fmax-errors=8 -shared -fPIC \
    -I"$cuda_root/include" "$repo_dir/tests/geolocation_ordering_trace.cpp" "$target_dir/geolocation-producer.o" \
    -L"$cuda_root/lib64" -lcudart -ldl -pthread -o "$observer"
  runtime_library_path="$observer_dir${runtime_library_path:+:$runtime_library_path}"
  export LD_LIBRARY_PATH="$runtime_library_path"
  export LD_PRELOAD="geolocation-ordering.so${LD_PRELOAD:+:$LD_PRELOAD}"
}
run_geolocation_runtime_tests() {
  build_geolocation_ordering_observer
  build_geolocation_budget_test
  local runtime_timeout=${CUGEO_RASTER_GPU_RUNTIME_TIMEOUT:-1800}
  local cargo_environment=("${cargo_environment[@]}" "LD_PRELOAD=$LD_PRELOAD")
  local tests=() test
  for test in "${geolocation_native_gpu_tests[@]}"; do
    if [[ $merge -eq 0 || ! " ${geolocation_reference_tests[*]} " == *" $test "* ]]; then
      tests+=("$test")
    fi
  done
  tests+=(geolocation::planning_cuda::tests::producer::optional_seed_resource_failure_reconstructs_and_retires)
  run_library_gpu_tests "${#tests[@]}" -- "${tests[@]}"
  if [[ $merge -eq 1 ]]; then
    # Cases 0:24 reach every outcome the complete corpus checks: reconstruction
    # (full-pair), a reference defect (x-hole), a failed suggested grid
    # (geographic-seam-planning), and failed planning (y-unmarked-nonfinite,
    # all-x-nodata, collapsed). The nightly tier runs the complete corpus.
    cargo_environment+=(CUGEO_RASTER_GEOLOCATION_CASE_RANGE=0:24)
    for test in "${geolocation_reference_tests[@]}"; do
      run_library_gpu_tests 1 -- "$test"
    done
  fi
  run_geolocation_budget_test
}
run_geolocation_sanitizers() {
  build_geolocation_ordering_observer
  build_geolocation_budget_test
  local tool log
  local runtime_timeout=${CUGEO_RASTER_GPU_RUNTIME_TIMEOUT:-1800}
  local tools=(memcheck initcheck racecheck synccheck)
  if [[ -n $geolocation_sanitizer ]]; then
    tools=("$geolocation_sanitizer")
  fi
  for tool in "${tools[@]}"; do
    log="$sanitizer_output/geolocation-$tool.log"
    rm -f "$log"
    CUGEO_RASTER_GEOLOCATION_SANITIZER=1 run_named_gpu_tests "${#geolocation_native_gpu_tests[@]}" "$library_test" \
      "$compute_sanitizer_bin" --tool "$tool" --error-exitcode=99 --log-file "$log" \
      -- "${geolocation_native_gpu_tests[@]}"
    check_sanitizer_log "$log" "$tool"
    local budget_log="$sanitizer_output/geolocation-budget-$tool.log"
    rm -f "$budget_log"
    run_geolocation_budget_test "$compute_sanitizer_bin" --tool "$tool" --error-exitcode=99 --log-file "$budget_log"
    check_sanitizer_log "$budget_log" "$tool"
  done
}
context_identity_gpu_tests=(
  cuda::context_identity::runtime_tests::current_context_unavailability_uses_existing_authority
  cuda::context_identity::runtime_tests::real_context_lifetimes_and_restoration
)
nvcomp_allocation_gpu_tests=(
  nvcomp_deflate::tests::raw_scratch_allocation_failure_preserves_error_class_and_empty_owner
)
nvcomp_pinned_resource_gpu_tests=(
  nvcomp_deflate::tests::gpu::every_pinned_resource_kind_keeps_submission_asynchronous
  nvcomp_deflate::tests::gpu::a_resource_closes_once_the_reader_and_its_last_batch_are_dropped
  nvcomp_deflate::tests::gpu::closed_and_foreign_context_resources_are_invalid_arguments
)
nvcomp_deflate_gpu_tests=(
  "${nvcomp_allocation_gpu_tests[@]}"
  "${nvcomp_pinned_resource_gpu_tests[@]}"
)

find_test_binary() {
  local prefix=$1
  if [[ $merge -eq 1 && $# -eq 1 ]]; then
    find_test_binary "$prefix" "$CUGEO_RASTER_MERGE_LOG_DIR/cargo-artifacts.jsonl" "$feature_csv"
    return
  fi
  if [[ $# -eq 3 ]]; then
    "${PYTHON:-python3}" - "$2" "$prefix" "$3" <<'PYTHON'
import json
import os
from pathlib import Path
import sys

try:
    with open(sys.argv[1]) as stream:
        records = [json.loads(line) for line in stream]
    reasons = {"compiler-artifact", "compiler-message", "build-script-executed", "build-finished"}
    if not records or any(not isinstance(r, dict) or r.get("reason") not in reasons for r in records):
        raise ValueError("missing or unrecognized Cargo output")
    finished = [r for r in records if r["reason"] == "build-finished"]
    if len(finished) != 1 or records[-1] != finished[0] or finished[0].get("success") is not True:
        raise ValueError("Cargo build did not finish successfully")
    executables = [r["executable"] for r in records
                   if r["reason"] == "compiler-artifact"
                   and r["target"]["name"] == sys.argv[2]
                   and r["profile"]["test"] is True
                   and set(r.get("features", [])) == set(sys.argv[3].split(","))
                   and r.get("executable")]
    if len(executables) != 1:
        raise ValueError("expected one Cargo-reported library test executable")
    executable = Path(executables[0])
    if not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("Cargo test executable is missing or not executable")
except (OSError, ValueError, KeyError, TypeError) as error:
    sys.exit(f"invalid Cargo test artifacts: {error}")
print(executable)
PYTHON
    return
  fi
  local candidate
  local newest=""
  for candidate in "$target_dir"/debug/deps/"$prefix"-*; do
    [[ -f "$candidate" && -x "$candidate" ]] || continue
    if [[ -z "$newest" || "$candidate" -nt "$newest" ]]; then
      newest=$candidate
    fi
  done
  if [[ -z "$newest" ]]; then
    echo "compiled test binary is missing for $prefix" >&2
    return 1
  fi
  printf '%s\n' "$newest"
}

cd "$repo_dir"
run_cargo build --locked --no-default-features --features "$feature_csv" --lib
if [[ $source_pixel_map_only -eq 1 || $geolocation_only -eq 1 ]]; then
  artifacts=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-sampler-artifacts.XXXXXX")
  run_cargo test --locked --no-default-features --features cuda --lib --no-run \
    --message-format=json >"$artifacts" || { status=$?; rm -f "$artifacts"; exit "$status"; }
  library_test=$(find_test_binary cugeo_raster "$artifacts" cuda) || { rm -f "$artifacts"; exit 1; }
  rm -f "$artifacts"
  echo "plain-CUDA test executable: $library_test"
  if [[ $compile_only -eq 1 ]]; then
    echo "plain-CUDA compile-only passed"
    exit 0
  fi
  if [[ -z $geolocation_sanitizer ]]; then
    if [[ $geolocation_only -eq 1 ]]; then
      run_library_gpu_tests "${#geolocation_bounds_gpu_tests[@]}" -- "${geolocation_bounds_gpu_tests[@]}"
      run_geolocation_runtime_tests
    fi
    run_library_gpu_tests "${#source_pixel_map_gpu_tests[@]}" -- "${source_pixel_map_gpu_tests[@]}"
  fi
  if [[ $skip_sanitizer -eq 0 ]]; then
    compute_sanitizer_bin=${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}
    if [[ ! -x "$compute_sanitizer_bin" ]]; then
      echo "SKIP compute-sanitizer is unavailable" >&2
      exit 77
    fi
    sanitizer_output=${CUGEO_RASTER_COMPUTE_SANITIZER_OUTPUT:-$repo_dir/.local-evidence/architecture/compute-sanitizer}
    mkdir -p "$sanitizer_output"
    if [[ -z $geolocation_sanitizer ]]; then
      run_source_pixel_map_sanitizers
    fi
    if [[ $geolocation_only -eq 1 ]]; then
      run_geolocation_sanitizers
    fi
  else
    echo "plain-CUDA Compute Sanitizer UNTESTED (--skip-sanitizer)"
  fi
  exit 0
fi
if [[ $allocation_only -eq 1 ]]; then
  run_cargo test --locked --no-default-features --features "$feature_csv" --lib --no-run
  run_cargo test --locked --no-default-features --features "$feature_csv" --test layout_cuda_runtime --no-run
  if [[ $compile_only -eq 1 ]]; then
    echo "cugeo-raster backing allocation GPU compile-only passed (features: $feature_csv)"
    exit 0
  fi
  library_test=$(find_test_binary cugeo_raster)
  layout_test=$(find_test_binary layout_cuda_runtime)
  run_library_gpu_tests "${#memory_resource_gpu_tests[@]}" -- "${memory_resource_gpu_tests[@]}"
  run_library_gpu_tests "${#allocation_translation_gpu_tests[@]}" -- "${allocation_translation_gpu_tests[@]}"
  run_named_gpu_tests 1 "$layout_test" -- owned_bip_allocation_preserves_raw_cuda_error_classes
  if [[ ${CUGEO_RASTER_RUN_NVCOMP_GPU:-0} == 1 ]]; then
    run_library_gpu_tests "${#nvcomp_allocation_gpu_tests[@]}" -- "${nvcomp_allocation_gpu_tests[@]}"
  fi
  if [[ $skip_sanitizer -eq 0 ]]; then
    compute_sanitizer_bin=${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}
    if [[ ! -x "$compute_sanitizer_bin" ]]; then
      echo "SKIP compute-sanitizer is unavailable" >&2
      exit 77
    fi
    sanitizer_output=${CUGEO_RASTER_COMPUTE_SANITIZER_OUTPUT:-$repo_dir/.local-evidence/architecture/compute-sanitizer}
    mkdir -p "$sanitizer_output"
    select_pinned_host_pool_api_errors
    run_sanitized_named_gpu_tests "$pinned_host_pool_api_errors" memory-resource \
      "${#memory_resource_gpu_tests[@]}" "$library_test" "${memory_resource_gpu_tests[@]}"
    run_sanitized_named_gpu_tests extended allocation-translation "${#allocation_translation_gpu_tests[@]}" \
      "$library_test" "${allocation_translation_gpu_tests[@]}"
    run_sanitized_named_gpu_tests extended owned-bip-allocation 1 "$layout_test" \
      owned_bip_allocation_preserves_raw_cuda_error_classes
    if [[ ${CUGEO_RASTER_RUN_NVCOMP_GPU:-0} == 1 ]]; then
      run_sanitized_named_gpu_tests extended nvcomp-allocation "${#nvcomp_allocation_gpu_tests[@]}" \
        "$library_test" "${nvcomp_allocation_gpu_tests[@]}"
    fi
  fi
  echo "cugeo-raster backing allocation GPU entry passed"
  exit 0
fi
upload_test_arguments=(--build-dir "$target_dir/reflectance-upload")
if [[ $compile_only -eq 1 ]]; then
  upload_test_arguments+=(--compile-only)
fi
if [[ $merge -eq 1 ]]; then
  run_runtime "${PYTHON:-python3}" tools/test-reflectance-upload.py "${upload_test_arguments[@]}"
else
  run_qualification "${PYTHON:-python3}" tools/test-reflectance-upload.py "${upload_test_arguments[@]}"
fi
if [[ $merge -eq 1 ]]; then
  run_cargo test --locked --no-default-features --features "$feature_csv" \
    --lib --tests --examples --no-run --message-format=json >"$CUGEO_RASTER_MERGE_LOG_DIR/cargo-artifacts.jsonl"
else
  run_cargo test --locked --no-default-features --features "$feature_csv" \
    --lib --tests --examples --no-run
fi

layout_smoke_binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-layout-gpu-smoke.XXXXXX")
nvimagecodec_scalar_binary=""
gpu_smoke_binary=""
output_tiff=""
cleanup() {
  [[ $merge -eq 0 ]] || return 0
  rm -f "$layout_smoke_binary"
  [[ -z "$nvimagecodec_scalar_binary" ]] || rm -f "$nvimagecodec_scalar_binary"
  [[ -z "$gpu_smoke_binary" ]] || rm -f "$gpu_smoke_binary"
  [[ -z "$output_tiff" ]] || rm -f "$output_tiff" "$output_tiff.none.tif"
}
trap cleanup EXIT

"$nvcc_bin" -std=c++20 -O2 -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude examples/layout_cuda_smoke.cu \
  -L"$target_dir/debug" -Xlinker -rpath -Xlinker "$target_dir/debug" \
  "${linker_search_arguments[@]}" \
  -lcugeo_raster -lcuda -o "$layout_smoke_binary"

if [[ $skip_nvimagecodec -eq 0 ]]; then
  nvimagecodec_scalar_binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-nvimagecodec-scalar.XXXXXX")
  "$nvcc_bin" -std=c++17 -O2 -Xcompiler=-Wall,-Wextra,-Werror \
    -Iinclude tests/nvimagecodec_scalar_runtime.cu \
    -L"$target_dir/debug" -Xlinker -rpath -Xlinker "$target_dir/debug" \
    "${linker_search_arguments[@]}" \
    -lcugeo_raster -o "$nvimagecodec_scalar_binary"
fi

if [[ $compile_only -eq 1 ]]; then
  echo "cugeo-raster GPU compile-only matrix passed (features: $feature_csv; GDAL oracle not compiled)"
  exit 0
fi

library_test=$(find_test_binary cugeo_raster)
run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
  "$library_test"

python3 tools/inspect-cuda-artifact.py \
  --library "$target_dir/debug/libcugeo_raster.so" \
  --contract config/production-build.txt \
  --cuobjdump "$cuobjdump_bin" \
  --output "$cuda_inspection_output" --architectures "$cuda_archs"

run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
  "$cargo_bin" test --locked --no-default-features --features "$feature_csv" \
  --test layout_cuda_runtime -- --ignored --test-threads=1
run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
  "$cargo_bin" test --locked --no-default-features --features "$feature_csv" \
  --test sample_minimum_cuda_runtime -- --ignored --test-threads=1
run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
  CUGEO_RASTER_RUN_CUDA_RUNTIME=1 \
  "$cargo_bin" test --locked --no-default-features --features "$feature_csv" \
  --test composite_cuda_runtime -- --ignored --test-threads=1
run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
  "$cargo_bin" test --locked --no-default-features --features "$feature_csv" \
  --test ortho_cuda_runtime -- --ignored --test-threads=1
run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
  "$cargo_bin" test --locked --no-default-features --features "$feature_csv" \
  --lib context_restore_tests -- --ignored --test-threads=1
run_library_gpu_tests "${#context_identity_gpu_tests[@]}" --optional -- "${context_identity_gpu_tests[@]}"
run_library_gpu_tests "${#geolocation_bounds_gpu_tests[@]}" -- "${geolocation_bounds_gpu_tests[@]}"
run_geolocation_runtime_tests
run_runtime env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
  "$cargo_bin" test --locked --no-default-features --features "$feature_csv" \
  --lib cuda_layout_live_c_callbacks_sentinels_and_retryable_cleanup -- \
  --ignored --test-threads=1
run_library_gpu_tests "${#memory_resource_gpu_tests[@]}" -- "${memory_resource_gpu_tests[@]}"
run_library_gpu_tests "${#source_pixel_map_gpu_tests[@]}" -- "${source_pixel_map_gpu_tests[@]}"
run_library_gpu_tests "${#allocation_translation_gpu_tests[@]}" -- "${allocation_translation_gpu_tests[@]}"
run_runtime env \
  LD_LIBRARY_PATH="$runtime_library_path" \
  CUGEO_RASTER_RUN_CUDA_LAYOUT_PYTHON=1 \
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
  PYTHONPATH="$repo_dir" \
  python3 -m unittest python_tests.test_layout_cuda_runtime
run_runtime env \
  LD_LIBRARY_PATH="$runtime_library_path" \
  CUGEO_RASTER_RUN_SURFACE_REFLECTANCE=1 \
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
  PYTHONPATH="$repo_dir" \
  python3 -m unittest python_tests.test_surface_reflectance \
    python_tests.test_surface_reflectance_lut \
    python_tests.test_surface_reflectance_visibility \
    python_tests.test_surface_reflectance_pipeline \
    python_tests.test_surface_reflectance_correction \
    python_tests.test_surface_geometry
run_runtime env \
  LD_LIBRARY_PATH="$runtime_library_path" \
  CUGEO_RASTER_RUN_CUDA_REPROJECT=1 \
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
  PYTHONPATH="$repo_dir" \
  python3 -m python_tests.test_reproject_cuda_runtime
run_runtime env \
  LD_LIBRARY_PATH="$runtime_library_path" \
  CUGEO_RASTER_RUN_ORDINARY_WARP_GPU=1 \
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
  PYTHONPATH="$repo_dir" \
  python3 -m unittest -v python_tests.test_ordinary_warp_gpu
rpc_points=(env LD_LIBRARY_PATH="$runtime_library_path" CUGEO_RASTER_RPC_CUDA_TESTS=1
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir"
  python3 -m unittest -v python_tests.test_rpc_transform_gpu.RpcDeviceTests
  python_tests.test_rpc_correction_gpu.CorrectedRpcDeviceTests)
if [[ $merge -eq 1 || -n ${CUGEO_RASTER_GPU_RECORDS:-} ]]; then
  run_runtime "${rpc_points[@]}"
else
  run_runtime python3 tools/run-merge-gpu.py --run "$target_dir/rpc-points" "${rpc_points[@]}"
fi
if [[ $skip_gdal_oracle -eq 1 ]]; then
  echo "raster stream contract UNTESTED (--skip-gdal-oracle)"
elif python3 -c \
  'import cupy; from osgeo import gdal; assert gdal.VersionInfo() == "3080400"'; then
  ordering_observer="$target_dir/nvtiff-ordering-trace.so"
  "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC \
    -I"$cuda_root/include" -I"$nvtiff_root/include" \
    tests/nvtiff_ordering_trace.cpp -ldl \
    -L"$cuda_root/lib64" -L"$nvtiff_root/lib" \
    -Wl,--no-as-needed -lcudart -l:libnvtiff.so.0 -o "$ordering_observer"
  nvcomp_stream_tests=()
  if [[ ${CUGEO_RASTER_RUN_NVCOMP_GPU:-0} == 1 ]]; then
    nvcomp_stream_tests+=(python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_allocating_tiff_batch_with_current_and_explicit_default_streams)
  else
    echo "nvCOMP stream batch UNTESTED (CUGEO_RASTER_RUN_NVCOMP_GPU is not 1)"
  fi
  run_stream_contract env \
    LD_LIBRARY_PATH="$runtime_library_path" LD_PRELOAD="$ordering_observer" \
    CUGEO_RASTER_NVTIFF_ORDER_TRACE="$ordering_observer" \
    CUGEO_RASTER_RUN_ARRAY_CONTRACT_GPU=1 \
    CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
    python3 -m unittest -v \
      python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_current_default_explicit_stream_and_reader_closure \
      "${nvcomp_stream_tests[@]}" \
      python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_singleton_channel_writer \
      python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_writer_mutations_join_producers_before_native_consumption \
      python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_nvtiff_prepared_inheritance_and_override_keep_source_alive \
      python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_retirement_start_failure_drains_and_reader_recovers \
      python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_default_composition_publishes_and_closes_on_another_thread \
      python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_selected_stream_orders_both_sides_of_native_decode \
      python_tests.test_array_contract_gpu.ArrayContractGpuTests.test_ordering_observer_rejects_a_removed_native_dependency
else
  echo "SKIP raster stream contract requires CuPy and the enabled GDAL 3.8.4 oracle"
  optional_gpu_status=77
fi
run_runtime env \
  LD_LIBRARY_PATH="$runtime_library_path" \
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
  PYTHONPATH="$repo_dir" \
  python3 -m python_tests.validity_cuda_faults
run_runtime env LD_LIBRARY_PATH="$runtime_library_path" "$layout_smoke_binary"

if [[ $merge -eq 1 || ${CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU:-0} == 1 ]]; then
  run_runtime env \
    LD_LIBRARY_PATH="$runtime_library_path" \
    CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU=1 \
    CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
    PYTHONPATH="$repo_dir" \
    python3 -m unittest -v python_tests.test_device_read_gpu \
      python_tests.test_nvtiff_c1_gpu
fi

if [[ ${CUGEO_RASTER_RUN_NVCOMP_GPU:-0} == 1 ]]; then
  run_runtime env \
    LD_LIBRARY_PATH="$runtime_library_path" \
    CUGEO_RASTER_RUN_NVCOMP_GPU=1 \
    CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
    PYTHONPATH="$repo_dir" \
    python3 -m unittest -v python_tests.test_nvcomp_deflate_gpu
  run_library_gpu_tests "${#nvcomp_deflate_gpu_tests[@]}" -- "${nvcomp_deflate_gpu_tests[@]}"
fi

if [[ $skip_sanitizer -eq 0 ]]; then
  compute_sanitizer_bin=${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}
  if [[ ! -x "$compute_sanitizer_bin" ]]; then
    echo "SKIP Compute Sanitizer unavailable (set COMPUTE_SANITIZER or use --skip-sanitizer)" >&2
    skip_sanitizer=1
    optional_gpu_status=77
  fi
fi

if [[ $skip_sanitizer -eq 0 ]]; then
  sanitizer_output=${CUGEO_RASTER_COMPUTE_SANITIZER_OUTPUT:-$repo_dir/.local-evidence/architecture/compute-sanitizer}
  mkdir -p "$sanitizer_output"
  run_source_pixel_map_sanitizers
  select_pinned_host_pool_api_errors

  layout_test=$(find_test_binary layout_cuda_runtime)
  sample_minimum_test=$(find_test_binary sample_minimum_cuda_runtime)
  composite_test=$(find_test_binary composite_cuda_runtime)
  ortho_test=$(find_test_binary ortho_cuda_runtime)

  run_sanitized extended layout env "${cargo_environment[@]}" LD_LIBRARY_PATH="$runtime_library_path" \
    "$layout_test" --ignored --test-threads=1
  run_sanitized extended sample-minimum env "${cargo_environment[@]}" \
    LD_LIBRARY_PATH="$runtime_library_path" \
    "$sample_minimum_test" --ignored --test-threads=1
  run_sanitized extended composite env "${cargo_environment[@]}" \
    LD_LIBRARY_PATH="$runtime_library_path" CUGEO_RASTER_RUN_CUDA_RUNTIME=1 \
    "$composite_test" --ignored --test-threads=1
  run_sanitized extended ortho env "${cargo_environment[@]}" \
    LD_LIBRARY_PATH="$runtime_library_path" \
    "$ortho_test" --ignored --test-threads=1
  run_sanitized extended callbacks env "${cargo_environment[@]}" \
    LD_LIBRARY_PATH="$runtime_library_path" \
    "$library_test" cuda_layout_live_c_callbacks_sentinels_and_retryable_cleanup \
    --ignored --test-threads=1
  run_sanitized_named_gpu_tests extended geolocation-bounds "${#geolocation_bounds_gpu_tests[@]}" \
    "$library_test" "${geolocation_bounds_gpu_tests[@]}"
  run_sanitized_named_gpu_tests "$pinned_host_pool_api_errors" memory-resource \
    "${#memory_resource_gpu_tests[@]}" "$library_test" "${memory_resource_gpu_tests[@]}"
  run_sanitized_named_gpu_tests extended allocation-translation "${#allocation_translation_gpu_tests[@]}" \
    "$library_test" "${allocation_translation_gpu_tests[@]}"
  run_sanitized extended python-layout env LD_LIBRARY_PATH="$runtime_library_path" \
    CUGEO_RASTER_RUN_CUDA_LAYOUT_PYTHON=1 \
    CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
    python3 -m unittest python_tests.test_layout_cuda_runtime
  run_sanitized extended python-surface-reflectance env \
    LD_LIBRARY_PATH="$runtime_library_path" \
    CUGEO_RASTER_RUN_SURFACE_REFLECTANCE=1 \
    CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" \
    PYTHONPATH="$repo_dir" \
    python3 -m unittest python_tests.test_surface_reflectance \
    python_tests.test_surface_reflectance_lut \
    python_tests.test_surface_reflectance_visibility \
    python_tests.test_surface_reflectance_pipeline \
    python_tests.test_surface_reflectance_correction \
    python_tests.test_surface_geometry
  run_sanitized extended python-reproject env LD_LIBRARY_PATH="$runtime_library_path" \
    CUGEO_RASTER_RUN_CUDA_REPROJECT=1 \
    CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
    python3 -m python_tests.test_reproject_cuda_runtime
  log="$sanitizer_output/python-reproject-initcheck.log"
  run_runtime env LD_LIBRARY_PATH="$runtime_library_path" \
    CUGEO_RASTER_RUN_CUDA_REPROJECT=1 \
    CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
    "$compute_sanitizer_bin" --tool initcheck --error-exitcode=99 \
    --report-api-errors extended --log-file "$log" \
    python3 -m python_tests.test_reproject_cuda_runtime
  check_sanitizer_log "$log"
  log="$sanitizer_output/python-warp-validity-initcheck.log"
  run_runtime env LD_LIBRARY_PATH="$runtime_library_path" \
    CUGEO_RASTER_RUN_ORDINARY_WARP_GPU=1 \
    CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
    "$compute_sanitizer_bin" --tool initcheck --error-exitcode=99 \
    --report-api-errors extended --log-file "$log" \
    python3 -m unittest -v \
    python_tests.test_ordinary_warp_gpu.OrdinaryWarpCuda.test_prepared_validity_complete_bytes_tails_and_canaries
  check_sanitizer_log "$log"
  log="$sanitizer_output/ortho-file-validity-initcheck.log"
  run_named_gpu_tests 3 "$(find_test_binary ortho_pipeline)" \
    "$compute_sanitizer_bin" --tool initcheck --error-exitcode=99 \
    --report-api-errors extended --log-file "$log" -- \
    cuda::prepared_native_staged_cuda_file_executor_matches_u16_c1_host_oracle \
    cuda::prepared_cuda_file_executor_matches_host_for_exact_u16_c3_rois \
    cuda::device_source_and_diagnostic_retention_refuses_before_next_write_and_retries
  check_sanitizer_log "$log"
  if [[ ${CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU:-0} == 1 ]]; then
    run_sanitized "$pinned_host_pool_api_errors" python-device-read env LD_LIBRARY_PATH="$runtime_library_path" \
      CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU=1 \
      CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
      python3 -m unittest -v python_tests.test_device_read_gpu
    run_sanitized extended python-nvtiff-c1 env LD_LIBRARY_PATH="$runtime_library_path" \
      CUGEO_RASTER_RUN_NVTIFF_DEVICE_READ_GPU=1 \
      CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
      python3 -m unittest -v python_tests.test_nvtiff_c1_gpu
  fi
  if [[ ${CUGEO_RASTER_RUN_NVCOMP_GPU:-0} == 1 ]]; then
    run_sanitized extended python-nvcomp-deflate env LD_LIBRARY_PATH="$runtime_library_path" \
      CUGEO_RASTER_RUN_NVCOMP_GPU=1 \
      CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
      python3 -m unittest -v python_tests.test_nvcomp_deflate_gpu.NvcompDeflateTiffGpuTests
    run_sanitized "$pinned_host_pool_api_errors" python-nvcomp-deflate-pinned-resource env \
      LD_LIBRARY_PATH="$runtime_library_path" CUGEO_RASTER_RUN_NVCOMP_GPU=1 \
      CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$repo_dir" \
      python3 -m unittest -v python_tests.test_nvcomp_deflate_gpu.NvcompDeflatePinnedResourceGpuTests
    run_sanitized_named_gpu_tests extended nvcomp-allocation "${#nvcomp_allocation_gpu_tests[@]}" \
      "$library_test" "${nvcomp_allocation_gpu_tests[@]}"
    run_sanitized_named_gpu_tests "$pinned_host_pool_api_errors" nvcomp-pinned-resource \
      "${#nvcomp_pinned_resource_gpu_tests[@]}" "$library_test" "${nvcomp_pinned_resource_gpu_tests[@]}"
  fi
  run_geolocation_sanitizers
  if [[ $nightly_failed -eq 0 ]]; then
    echo "Compute Sanitizer passed with zero errors for required live GPU paths"
  else
    echo "GPU qualification has failures; see retained sanitizer and command outcomes"
  fi
else
  echo "Compute Sanitizer UNTESTED (--skip-sanitizer)"
fi

if [[ $skip_nvimagecodec -eq 0 ]]; then
  run_runtime env LD_LIBRARY_PATH="$runtime_library_path" \
    "$nvimagecodec_scalar_binary" "$fixture" --default
fi

if [[ $skip_gdal_oracle -eq 1 ]]; then
  echo "cugeo-raster GPU runtime checks completed; GDAL oracle smoke UNTESTED (--skip-gdal-oracle)"
  [[ $nightly_failed -eq 0 ]] || exit 1
  exit "$optional_gpu_status"
fi
if ! command -v gdal-config >/dev/null 2>&1; then
  echo "core GPU runtime passed; GDAL oracle smoke UNTESTED (gdal-config unavailable)" >&2
  exit 2
fi
read -r -a gdal_cflags <<<"$(gdal-config --cflags)"
read -r -a gdal_libs <<<"$(gdal-config --libs)"
gpu_smoke_binary=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-gpu-smoke.XXXXXX")
output_tiff=$(mktemp "${TMPDIR:-/tmp}/cugeo-raster-gpu-output.XXXXXX.tif")
rm -f "$output_tiff"
"$nvcc_bin" -std=c++17 -O2 -Xcompiler=-Wall,-Wextra,-Werror \
  -Iinclude -Itests "${gdal_cflags[@]}" examples/gpu_smoke.cu \
  -L"$target_dir/debug" -Xlinker -rpath -Xlinker "$target_dir/debug" \
  "${linker_search_arguments[@]}" \
  -lcugeo_raster -lcuda "${gdal_libs[@]}" \
  -o "$gpu_smoke_binary"

if [[ $skip_nvimagecodec -eq 1 ]]; then
  run_runtime env LD_LIBRARY_PATH="$runtime_library_path" \
    "$gpu_smoke_binary" "$fixture" "" "$output_tiff" --skip-nvimagecodec
else
  run_runtime env LD_LIBRARY_PATH="$runtime_library_path" \
    "$gpu_smoke_binary" "$fixture" "$nvimagecodec_root/extensions" "$output_tiff"
fi
if [[ $merge -eq 1 ]]; then
  sha256sum "$CUGEO_RASTER_MERGE_LOG_DIR/commands.jsonl" | cut -d ' ' -f 1 >"$CUGEO_RASTER_MERGE_LOG_DIR/commands.sha256"
fi
[[ $nightly_failed -eq 0 ]] || exit 1
exit "$optional_gpu_status"

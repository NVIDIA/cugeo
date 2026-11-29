#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

cd "$(dirname "$0")/.."
compile_only=0
if [[ "${1:-}" == "--compile-only" ]]; then
  compile_only=1
elif [[ $# -ne 0 ]]; then
  echo "usage: $0 [--compile-only]" >&2
  exit 2
fi

nvjpeg2k_root="${NVJPEG2K_ROOT:-}"
if [[ -z "$nvjpeg2k_root" ]]; then
  for candidate in .venv/lib/python*/site-packages/nvidia/nvjpeg2k; do
    if [[ -f "$candidate/include/nvjpeg2k.h" ]]; then
      nvjpeg2k_root="$candidate"
      break
    fi
  done
fi
if [[ ! -f "$nvjpeg2k_root/include/nvjpeg2k.h" || ! -f "$nvjpeg2k_root/lib/libnvjpeg2k.so.0" ]]; then
  echo "set NVJPEG2K_ROOT to the pinned nvidia.nvjpeg2k package root" >&2
  exit 2
fi

export NVJPEG2K_ROOT="$nvjpeg2k_root"
target_dir="${CARGO_TARGET_DIR:-target}"
if [[ "$target_dir" != /* ]]; then
  target_dir="$PWD/$target_dir"
fi
nvcc="${CUDACXX:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}"
cuda_root=$(cd "$(dirname "$(command -v "$nvcc")")/.." && pwd)
if [[ ${CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU:-0} == 1 && "$compile_only" -eq 0 ]]; then
  compute_sanitizer="${COMPUTE_SANITIZER:-$cuda_root/bin/compute-sanitizer}"
  if ! command -v "$compute_sanitizer" >/dev/null; then
    echo "batch GPU coverage requires compute-sanitizer: $compute_sanitizer" >&2
    exit 2
  fi
fi
python3 scripts/generate_jpeg2000_product_oracles.py --check-contract
cargo build --locked --no-default-features --features nvjpeg2k
cargo test --locked --no-default-features --features nvjpeg2k --lib --tests --no-run \
  --message-format=json > "$target_dir/debug/jpeg2000-test-artifacts.jsonl"
"$nvcc" -std=c++17 -O2 -c -Xcompiler -fPIC kernels/cuda/memory_resource.cu \
  -o "$target_dir/debug/jpeg2000-memory-resource.o"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -pthread -ffunction-sections -fdata-sections \
  -I"$cuda_root/include" -I"$nvjpeg2k_root/include" tests/jpeg2000_adapter_host.cpp "$target_dir/debug/jpeg2000-memory-resource.o" \
  -L"$cuda_root/lib64" -L"$nvjpeg2k_root/lib" -lcudart -lcuda -l:libnvjpeg2k.so.0 \
  -Wl,--gc-sections -Wl,-rpath,"$cuda_root/lib64" -Wl,-rpath,"$nvjpeg2k_root/lib" \
  -o "$target_dir/debug/jpeg2000-adapter-host"
"$target_dir/debug/jpeg2000-adapter-host"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  -I"$cuda_root/include" -I"$nvjpeg2k_root/include" tests/jpeg2000_allocator_runtime.cpp "$target_dir/debug/jpeg2000-memory-resource.o" \
  -L"$cuda_root/lib64" -L"$nvjpeg2k_root/lib" -lcudart -lcuda -l:libnvjpeg2k.so.0 \
  -Wl,-rpath,"$cuda_root/lib64" -Wl,-rpath,"$nvjpeg2k_root/lib" \
  -o "$target_dir/debug/jpeg2000-allocator-runtime"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  -I"$cuda_root/include" -I"$nvjpeg2k_root/include" tests/jpeg2000_resource_runtime.cpp "$target_dir/debug/jpeg2000-memory-resource.o" \
  -Wl,--wrap=cudaEventSynchronize -L"$cuda_root/lib64" -L"$nvjpeg2k_root/lib" -lcudart -lcuda -l:libnvjpeg2k.so.0 \
  -Wl,-rpath,"$cuda_root/lib64" -Wl,-rpath,"$nvjpeg2k_root/lib" \
  -o "$target_dir/debug/jpeg2000-resource-runtime"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -pthread \
  -I"$cuda_root/include" -I"$nvjpeg2k_root/include" tests/jpeg2000_binding_runtime.cpp "$target_dir/debug/jpeg2000-memory-resource.o" \
  -L"$cuda_root/lib64" -L"$nvjpeg2k_root/lib" -lcudart -lcuda -l:libnvjpeg2k.so.0 \
  -Wl,-rpath,"$cuda_root/lib64" -Wl,-rpath,"$nvjpeg2k_root/lib" \
  -o "$target_dir/debug/jpeg2000-binding-runtime"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -ffunction-sections -fdata-sections \
  -I"$cuda_root/include" -I"$nvjpeg2k_root/include" tests/jpeg2000_encode_failure_runtime.cpp \
  -L"$cuda_root/lib64" -L"$nvjpeg2k_root/lib" -lcudart -lcuda -l:libnvjpeg2k.so.0 \
  -Wl,--gc-sections \
  -Wl,-rpath,"$cuda_root/lib64" -Wl,-rpath,"$nvjpeg2k_root/lib" \
  -o "$target_dir/debug/jpeg2000-encode-failure-runtime"
"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -I"$cuda_root/include" -I"$nvjpeg2k_root/include" \
  tests/jpeg2000_failure_boundary.cpp -ldl -L"$cuda_root/lib64" -lcudart -L"$nvjpeg2k_root/lib" -Wl,--no-as-needed -l:libnvjpeg2k.so.0 \
  -Wl,-rpath,"$nvjpeg2k_root/lib" -o "$target_dir/debug/jpeg2000-failure-boundary.so"
"$nvcc" -std=c++17 -O2 -Iinclude tests/jpeg2000_direct_runtime.cu \
  -L"$target_dir/debug" -lcugeo_raster -lcuda -lcudart \
  -Xlinker -rpath -Xlinker "$target_dir/debug" \
  -Xlinker -rpath -Xlinker "$nvjpeg2k_root/lib" \
  -o "$target_dir/debug/jpeg2000-direct-runtime"

"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude -I"$cuda_root/include" \
  tests/jpeg2000_pool_runtime.cpp -L"$target_dir/debug" -lcugeo_raster \
  -L"$cuda_root/lib64" -lcuda -lcudart -Wl,-rpath,"$target_dir/debug" \
  -Wl,-rpath,"$cuda_root/lib64" -o "$target_dir/debug/jpeg2000-pool-runtime"

"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude -I"$cuda_root/include" \
  tests/jpeg2000_safe_tci_runtime.cpp -L"$target_dir/debug" -lcugeo_raster \
  -L"$cuda_root/lib64" -lcuda -lcudart -Wl,-rpath,"$target_dir/debug" \
  -Wl,-rpath,"$cuda_root/lib64" -o "$target_dir/debug/jpeg2000-safe-tci-runtime"

# grep reads saved output, never a pipe: with pipefail, its early exit makes the
# writer's SIGPIPE fail or pass the pipeline by scheduling.
dynamic=$(readelf -d "$target_dir/debug/libcugeo_raster.so")
if ! grep -q 'libnvjpeg2k.so.0' <<<"$dynamic"; then
  echo "direct nvJPEG2000 feature libcugeo_raster.so does not link libnvjpeg2k.so.0" >&2
  exit 1
fi
if grep -Eqi 'gdal|openjp|nvimgcodec' <<<"$dynamic"; then
  echo "direct nvJPEG2000 feature linked a forbidden fallback/comparator" >&2
  exit 1
fi
if [[ "$compile_only" -eq 1 ]]; then
  echo "direct nvJPEG2000 product compile rail passed"
  exit 0
fi

export LD_LIBRARY_PATH="$target_dir/debug:$nvjpeg2k_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo test --locked --no-default-features --features nvjpeg2k --lib
timeout 120 "$target_dir/debug/jpeg2000-direct-runtime"
timeout 120 "$target_dir/debug/jpeg2000-pool-runtime"
"${PYTHON:-python3}" tools/test-jpeg2000-components.py "$target_dir/debug/jpeg2000-direct-runtime"
cargo test --locked --no-default-features --features nvjpeg2k --test jpeg2000_components \
  -- --ignored --nocapture
CUGEO_RASTER_RUN_COMPONENTS_GPU=1 CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$PWD" \
  timeout 180 "${PYTHON:-python3}" -m unittest -v python_tests.test_jpeg2000_components_gpu
timeout 120 "$target_dir/debug/jpeg2000-allocator-runtime"
timeout 120 "$target_dir/debug/jpeg2000-resource-runtime"
timeout 120 "$target_dir/debug/jpeg2000-binding-runtime"
timeout 120 "$target_dir/debug/jpeg2000-encode-failure-runtime"
"${PYTHON:-python3}" - "$target_dir/debug/jpeg2000-binding-runtime" "$target_dir/debug/jpeg2000-encode-failure-runtime" <<'PYTHON'
import resource
import signal
import subprocess
import sys

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
for mode, marker in (("--fail-binding-close", "injected binding cleanup failure"),
                     ("--fail-stream-close", "injected lane stream cleanup failure"),
                     ("--fail-rebind-candidate-close", "injected binding cleanup failure"),
                     ("--fail-lane-params-close", "injected lane parameter cleanup failure"),
                     ("--fail-scalar-partial-drain", "injected slot synchronization failure")):
    result = subprocess.run([sys.argv[1], mode], capture_output=True, text=True, timeout=60)
    if result.returncode != -signal.SIGABRT or marker not in result.stderr:
        sys.exit(f"unsafe cleanup did not fail-stop: {mode}: {result.returncode}: {result.stderr}")
    print(f"PASS native fail-stop {mode}")
for delivery in ("--host", "--device"):
    for fault in ("--fail-drain", "--fail-wait"):
        result = subprocess.run([sys.argv[2], delivery, fault], capture_output=True, text=True, timeout=60)
        if result.returncode != -signal.SIGABRT or "injected encoder synchronization failure" not in result.stderr:
            sys.exit(f"unsafe encoder cleanup did not fail-stop: {delivery} {fault}: {result.returncode}: {result.stderr}")
        print(f"PASS encoder fail-stop {delivery} {fault}")
PYTHON

if CUGEO_RASTER_RUN_JPEG2000_RESOURCES_GPU=1 \
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$PWD" \
  "${PYTHON:-python3}" -m python_tests.test_jpeg2000_resources_gpu; then
  :
else
  status=$?
  if [[ "$status" -eq 77 ]]; then
    echo "SKIP Python JPEG2000 resource pools: pinned-host pool capability unavailable"
  else
    exit "$status"
  fi
fi

if [[ ${CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU:-0} == 1 ]]; then
  timeout 120 "$target_dir/debug/jpeg2000-safe-tci-runtime"
  "${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude -isystem "$cuda_root/include" \
    tests/cpp/safe_numeric_groups_device.cpp -L"$target_dir/debug" -L"$cuda_root/lib64" \
    -lcugeo_raster -lcudart -lcuda -Wl,-rpath,"$target_dir/debug" -Wl,-rpath,"$cuda_root/lib64" \
    -o "$target_dir/debug/safe-numeric-groups-device"
  timeout 120 "$target_dir/debug/safe-numeric-groups-device"
  library_test=$("${PYTHON:-python3}" - "$target_dir/debug/jpeg2000-test-artifacts.jsonl" <<'PYTHON'
import json
import sys

with open(sys.argv[1]) as stream:
    artifacts = [json.loads(line) for line in stream]
executables = [item["executable"] for item in artifacts
               if item.get("reason") == "compiler-artifact"
               and item["target"]["name"] == "cugeo_raster"
               and item["profile"]["test"] and item.get("executable")]
if len(executables) != 1:
    sys.exit("expected one Cargo-reported raster library test executable")
print(executables[0])
PYTHON
  )
  native_test=jpeg2000_batch::tests::trim_retires_warmed_cache_before_return_and_preserves_leases
  run_native_case() {
    local output=$1
    shift
    timeout 120 "$@" "$library_test" --ignored --exact --test-threads=1 "$native_test" \
      | tee "$output"
    if ! grep -q '^test result: ok\. 1 passed; 0 failed; 0 ignored;' "$output"; then
      echo "expected one passing native test: $native_test" >&2
      return 1
    fi
  }
  run_native_case "$target_dir/debug/jpeg2000-trim-native.log"
  native_test=nvjpeg2k::tests::execution_scratch_caps_are_resources_and_retry_without_a_busy_claim
  run_native_case "$target_dir/debug/jpeg2000-scalar-cap-native.log"
  native_test=nvjpeg2k::tests::selected_completion_observes_gather_before_close
  run_native_case "$target_dir/debug/jpeg2000-selected-completion-native.log"
  native_test=sentinel2::subdatasets::tests::l2a_typed_group_reads_repeated_classification_after_close
  run_native_case "$target_dir/debug/safe-l2a-typed-reader.log"
  native_test=jpeg2000_affine::tests::safe_tci_native_preparation_rejects_grid_changes
  run_native_case "$target_dir/debug/jpeg2000-safe-tci-native-grid.log"
  native_test=jpeg2000_affine::tests::selected_affine_checks_scratch_drains_failure_and_observes_gather
  run_native_case "$target_dir/debug/jpeg2000-selected-affine-completion-native.log"
  native_test=jpeg2000_batch::tests::transaction_busy_query_and_reuse_preserve_banks_and_pixels
  run_native_case "$target_dir/debug/jpeg2000-transaction-native.log"
  native_test=jpeg2000_batch::tests::resources::shared_pool_admission_rebinding_and_shutdown
  run_native_case "$target_dir/debug/jpeg2000-shared-pool-native.log"
  native_test=jpeg2000_batch::tests::resources::completion_observation_allows_other_stream_progress_and_shutdown
  run_native_case "$target_dir/debug/jpeg2000-independent-progress-native.log"
  native_test=jpeg2000_batch::tests::resources::caller_stream_gate_allows_independent_completion
  run_native_case "$target_dir/debug/jpeg2000-caller-gated-progress-native.log"
  for native_test in \
    memory_resource::tests::codec_pools_share_admission_across_live_record_growth_and_refusal \
    jpeg2000_batch::tests::resources::query_completed_consumers_retire_on_allocation_streams \
    jpeg2000_batch::tests::resources::consumer_edges_survive_partial_failure_waves_and_bank_reuse \
    jpeg2000_batch::tests::resources::lane_observation_allows_pool_info_shutdown_and_availability \
    sentinel2::tests::common_grid_device_batch_matches_distinct_gdal_sources_and_repeated_planes \
    jpeg2000_batch::tests::safe_composite_widens_byte_sources_in_the_native_gather; do
    consumer_test=${native_test##*::}
    run_native_case "$target_dir/debug/jpeg2000-$consumer_test-native.log"
    memcheck_log="$target_dir/debug/jpeg2000-$consumer_test-memcheck.log"
    rm -f "$memcheck_log"
    run_native_case "$target_dir/debug/jpeg2000-$consumer_test-sanitized.log" \
      "$compute_sanitizer" --tool memcheck --track-stream-ordered-races all \
      --error-exitcode=99 --log-file "$memcheck_log"
    if [[ $(grep '^========= ERROR SUMMARY:' "$memcheck_log") != '========= ERROR SUMMARY: 0 errors' ]]; then
      echo "consumer retirement memcheck requires one zero-error summary: $memcheck_log" >&2
      exit 1
    fi
  done
  for case in rust_pool_validation_errors_preserve_last_owner_for_retry configured_publication_is_lazy_retryable_and_immutable factory_error_publishes_nothing_and_configuration_can_retry concurrent_first_lookup_uses_one_reservation_and_shutdown_owner configure_racing_first_lookup_never_replaces_a_published_owner independent_lifetimes_and_shutdown_before_first_use_remain_distinct shutdown_failure_is_terminal_and_retains_owner_for_retry retained_pending_and_availability_survive_terminal_registry_shutdown automatic_publication_is_lazy_shared_and_terminal configure_racing_automatic_lookup_selects_one_immutable_owner shutdown_racing_automatic_lookup_is_terminal; do
    native_test=jpeg2000_pool::defaults::tests::$case
    run_native_case "$target_dir/debug/jpeg2000-registry-$case.log"
  done
  for case in initialization_controls_wake_on_publication_replacement_and_shutdown \
    impossible_initialization_is_resource_only_for_waiting_reader; do
    native_test="jpeg2000_pool::defaults::initialization_tests::$case"
    run_native_case "$target_dir/debug/jpeg2000-$case.log"
  done
  native_test=jpeg2000_pool::defaults::tests::recycled_context_handle_has_fresh_default_after_terminal_shutdown
  recycle_log="$target_dir/debug/jpeg2000-context-recycling.log"
  if timeout 120 "$library_test" --ignored --exact --test-threads=1 --nocapture "$native_test" >"$recycle_log" 2>&1; then
    cat "$recycle_log"
    grep -q '^test result: ok\. 1 passed; 0 failed; 0 ignored;' "$recycle_log"
  else
    status=$?
    cat "$recycle_log"
    if [[ "$status" -ne 77 ]]; then exit "$status"; fi
    echo "SKIP actual CUDA context handle recycling: no reused handle in bounded attempts"
  fi
  native_test=jpeg2000_batch::tests::trim_retires_warmed_cache_before_return_and_preserves_leases
  memcheck_log="$target_dir/debug/jpeg2000-trim-memcheck.log"
  rm -f "$memcheck_log"
  run_native_case "$target_dir/debug/jpeg2000-trim-sanitized.log" \
    "$compute_sanitizer" --tool memcheck --error-exitcode=99 --log-file "$memcheck_log"
  if [[ $(grep '^========= ERROR SUMMARY:' "$memcheck_log") != '========= ERROR SUMMARY: 0 errors' ]]; then
    echo "native trim memcheck requires one zero-error summary: $memcheck_log" >&2
    exit 1
  fi
  timeout 120 "$compute_sanitizer" --tool memcheck --leak-check full --error-exitcode=99 \
    "$target_dir/debug/jpeg2000-allocator-runtime" --capacity-only
  LD_PRELOAD="$target_dir/debug/jpeg2000-failure-boundary.so${LD_PRELOAD:+:$LD_PRELOAD}" \
    CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY="$target_dir/debug/jpeg2000-failure-boundary.so" \
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$PWD" \
    timeout 120 "${PYTHON:-python3}" -m unittest -v python_tests.test_jpeg2000_batch_gpu python_tests.test_jpeg2000_prepared_pool_gpu python_tests.test_jpeg2000_iterator_budget \
      python_tests.test_sentinel2_safe.Sentinel2ProductTests.test_l2a_standalone_tci_reads_each_stored_grid \
      python_tests.test_sentinel2_safe.Sentinel2ProductTests.test_standalone_tci_pixel_and_mask_geometry \
      python_tests.test_sentinel2_safe.Sentinel2ProductTests.test_common_grid_reader_returns_gdal_pixels_for_repeated_bands_and_windows \
      python_tests.test_sentinel2_safe.Sentinel2ProductTests.test_subdatasets_read_full_indexed_and_windowed_gdal_pixels \
      python_tests.test_sentinel2_safe.Sentinel2ProductTests.test_subdataset_reopens_selected_sources_for_each_read \
      python_tests.test_sentinel2_safe.Sentinel2ProductTests.test_l2a_groups_keep_scl_samples_without_scene_classes \
      python_tests.test_sentinel2_safe.Sentinel2ProductTests.test_l2a_auxiliary_raw_pixels_match_gdal_group_planes
fi

if [[ ${CUGEO_RASTER_RUN_JPEG2000_NATIVE_CAP_GPU:-0} == 1 ]]; then
  CUGEO_RASTER_LIBRARY="$target_dir/debug/libcugeo_raster.so" PYTHONPATH="$PWD" \
    timeout 120 "${PYTHON:-python3}" -m unittest -v python_tests.test_jpeg2000_native_cap_gpu
fi

if [[ -n "${CUGEO_RASTER_SENTINEL2_B02:-}" ]]; then
  oracle_dir=$(mktemp -d "${TMPDIR:-/tmp}/cugeo-raster-sentinel2-b02-oracles.XXXXXX")
  trap 'rm -rf "$oracle_dir"' EXIT
  echo "nvJPEG2000 package identity:"
  "${PYTHON:-python3}" -c \
    'import importlib.metadata as m, os, pathlib; root=pathlib.Path(os.environ["NVJPEG2K_ROOT"]); print(next(d.version for d in m.distributions(path=[str(root.parents[1])]) if d.metadata["Name"] == "nvidia-nvjpeg2k-cu13"))'
  sha256sum "$nvjpeg2k_root/lib/libnvjpeg2k.so.0"
  "$nvcc" --version
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total \
    --format=csv,noheader
  "${PYTHON:-python3}" scripts/generate_jpeg2000_product_oracles.py \
    "$CUGEO_RASTER_SENTINEL2_B02" "$oracle_dir"
  timeout 600 "$target_dir/debug/jpeg2000-direct-runtime" \
    --sentinel "$CUGEO_RASTER_SENTINEL2_B02" "$oracle_dir"
else
  echo "synthetic contract runtime passed; set CUGEO_RASTER_SENTINEL2_B02 for product qualification"
fi

if [[ ${CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU:-0} == 1 ]]; then
  native_test=jpeg2000_batch::tests::resources::completion_observation_allows_other_stream_progress_and_shutdown
  memcheck_log="$target_dir/debug/jpeg2000-independent-progress-memcheck.log"
  rm -f "$memcheck_log"
  run_native_case "$target_dir/debug/jpeg2000-independent-progress-sanitized.log" \
    "$compute_sanitizer" --tool memcheck --track-stream-ordered-races all \
    --error-exitcode=99 --log-file "$memcheck_log"
  if [[ $(grep '^========= ERROR SUMMARY:' "$memcheck_log") != '========= ERROR SUMMARY: 0 errors' ]]; then
    echo "independent progress memcheck requires one zero-error summary: $memcheck_log" >&2
    exit 1
  fi
fi

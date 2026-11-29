#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds the library and the harnesses for the local GPU's architecture unless
# CUGEO_PROJ_CUDA_ARCHS is set; the cargo build and the Rust device tests use
# the same value.
# CUGEO_PROJ_GPU_LOG_DIR optionally records the executable selection, completed
# exit statuses and per-executable raw logs for the merge delegate.
# Exit status: 0 all cases passed, 1 a harness or a Rust device test failed,
# or a listed Rust device test did not run, 77 no usable CUDA device, 78 every
# run case passed but some cases were UNTESTED.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
contract_flags_text="$(python3 - <<'PY'
from tools.cugeo_proj_dev.build.contract import load
print("\n".join(flag for flag in load()["compiler"]["flags"] if flag != "-c"))
PY
)"
mapfile -t contract_flags <<< "$contract_flags_text"
build_dir="${CARGO_TARGET_DIR:-$repo_dir/target}/debug"
rustc_bin="${RUSTC:-rustc}"
cargo_bin="${CARGO:-cargo}"
cuda_env="$(python3 - <<'PY'
import shlex
from tools.cugeo_proj_dev.build.contract import cuda_environment
for name, value in cuda_environment().items():
    print(f"export {name}={shlex.quote(value)}")
PY
)"
eval "$cuda_env"
nvcc_bin="$CUDACXX"
# The local device's architecture, queried once. The harness kernels and, unless
# the caller set CUGEO_PROJ_CUDA_ARCHS, the library build use it, so a driver
# older than the toolkit never has to JIT newer PTX.
harness_arch=()
if compute_capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1)" \
  && [[ "$compute_capability" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
  local_arch="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
  harness_arch=(-arch="sm_$local_arch")
  if [[ -z ${CUGEO_PROJ_CUDA_ARCHS:-} ]]; then
    export CUGEO_PROJ_CUDA_ARCHS="$local_arch"
  fi
elif [[ -z ${CUGEO_PROJ_CUDA_ARCHS:-} ]]; then
  echo "nvidia-smi gave no compute capability: building the default architectures"
fi
harnesses=(
  "convergence_runtime:cugeo_proj_convergence_gpu_tests"
  "utm_numerics:cugeo_proj_utm_numerics"
  "utm_domain:cugeo_proj_utm_domain"
  "cuda_runtime:cugeo_proj_gpu_tests"
  "cuda_cylindrical_runtime:cugeo_proj_cylindrical_gpu_tests"
  "cuda_specialized_runtime:cugeo_proj_specialized_gpu_tests"
  "cuda_projection_surface_runtime:cugeo_proj_projection_surface_gpu_tests"
  "cuda_equal_area_regressions_runtime:cugeo_proj_equal_area_regressions_gpu_tests"
  "cuda_world_regressions_runtime:cugeo_proj_world_regressions_gpu_tests"
  "cuda_azimuthal_repair_regressions_runtime:cugeo_proj_azimuthal_repair_regressions_gpu_tests"
  "arrow_device_runtime:cugeo_proj_arrow_gpu_tests"
  "cuda_helmert_runtime:cugeo_proj_helmert_gpu_tests"
  "cuda_frame_runtime:cugeo_proj_frame_gpu_tests"
  "cuda_geocentric_runtime:cugeo_proj_geocentric_gpu_tests"
  "cuda_route_runtime:cugeo_proj_route_gpu_tests"
  "cuda_failure_causes_runtime:cugeo_proj_failure_causes_gpu_tests"
  "cuda_device_resource_runtime:cugeo_proj_device_resource_gpu_tests"
  "cpp/route_wrapper_runtime:cugeo_proj_cpp_route_gpu_tests"
  "cpp/device_resource_wrapper_runtime:cugeo_proj_cpp_device_resource_gpu_tests"
)
rust_gpu_tests=(
  "cuda::launch::tests::preparation_rejects_every_tampered_plan_before_launch"
  "ffi::route::device_tests::device_rows_run_the_candidate_the_host_choice_picks"
  "ffi::route::device_tests::device_rows_on_entry_box_edges_run_the_candidate_the_host_choice_picks"
)
if [[ -n ${CUGEO_PROJ_GPU_LOG_DIR:-} ]]; then
  mkdir -p "$CUGEO_PROJ_GPU_LOG_DIR"
  : > "$CUGEO_PROJ_GPU_LOG_DIR/results.tsv"
  : > "$CUGEO_PROJ_GPU_LOG_DIR/expected.txt"
  for entry in "${harnesses[@]}"; do
    echo "${entry##*:}" >> "$CUGEO_PROJ_GPU_LOG_DIR/expected.txt"
  done
  printf '%s\n' "${rust_gpu_tests[@]}" >> "$CUGEO_PROJ_GPU_LOG_DIR/expected.txt"
fi
CUDACXX="$nvcc_bin" RUSTC="$rustc_bin" "$cargo_bin" build --locked --features cuda

save_result() {
  if [[ -n ${CUGEO_PROJ_GPU_LOG_DIR:-} ]]; then
    cp "$log" "$CUGEO_PROJ_GPU_LOG_DIR/$1.log"
    printf '%s\t%s\n' "$1" "$2" >> "$CUGEO_PROJ_GPU_LOG_DIR/results.tsv"
  fi
}
for entry in "${harnesses[@]}"; do
  standard=c++17
  [[ $entry == cpp/* || $entry == utm_domain:* ]] && standard=c++20
  oracle_flags=()
  numerical_flags=()
  runtime_flags=()
  # Interposes the shared CUDA runtime's cudaMalloc, cudaFree and
  # cudaFuncGetAttributes.
  [[ $entry == cuda_device_resource_runtime:* ]] && runtime_flags=(--cudart shared -ldl)
  # Interposes cugeo_proj_device_resource_create and _release.
  [[ $entry == cpp/device_resource_wrapper_runtime:* ]] && runtime_flags=(-ldl)
  if [[ $entry == utm_numerics:* || $entry == utm_domain:* || $entry == convergence_runtime:* || $entry == cuda_geocentric_runtime:* ]]; then
    numerical_flags=("${contract_flags[@]}")
    oracle_build_flags="$(pkg-config --cflags --libs proj)"
    read -r -a oracle_flags <<< "$oracle_build_flags"
    if [[ -n ${PROJ_LIB_DIR:-} ]]; then
      oracle_flags=(-L"$PROJ_LIB_DIR" -Xlinker -rpath -Xlinker "$PROJ_LIB_DIR" "${oracle_flags[@]}")
    fi
  fi
  "$nvcc_bin" "${numerical_flags[@]}" -std="$standard" "${harness_arch[@]}" -I"$repo_dir/include" \
    "$repo_dir/tests/${entry%%:*}.cu" \
    -L"$build_dir" -Xlinker -rpath -Xlinker "$build_dir" \
    -lcugeo_proj -lcuda -lcudart "${runtime_flags[@]}" "${oracle_flags[@]}" -o "$build_dir/${entry##*:}"
done
# The memcheck lane's deliberate-violation controls; the routine run does not
# execute them.
"$nvcc_bin" -std=c++17 "${harness_arch[@]}" "$repo_dir/tests/sanitizer_controls.cu" \
  -lcuda -lcudart -o "$build_dir/cugeo_proj_sanitizer_controls"

log="$(mktemp /tmp/cugeo-proj-gpu-tests.XXXXXX)"
trap 'rm -f "$log"' EXIT
failed=0
unavailable=0
for entry in "${harnesses[@]}"; do
  binary="${entry##*:}"
  set +e
  "$build_dir/$binary" 2>&1 | tee "$log"
  result=${PIPESTATUS[0]}
  set -e
  save_result "$binary" "$result"
  if [[ $result -eq 77 ]]; then
    unavailable=1
  elif [[ $result -ne 0 ]]; then
    echo "GPU FAILURE: $binary exited $result"
    failed=1
  fi
  untested=$(grep -c '^UNTESTED:' "$log" || true)
  total_untested=$(( ${total_untested:-0} + untested ))
done

# Rust tests that need a device are ignored by a plain `cargo test`; run them
# here once a harness has shown that a device is usable.
if [[ $unavailable -eq 0 ]]; then
  for test_name in "${rust_gpu_tests[@]}"; do
    set +e
    CUDACXX="$nvcc_bin" RUSTC="$rustc_bin" "$cargo_bin" test --locked --features cuda --lib \
      -- --ignored --exact --nocapture "$test_name" 2>&1 | tee "$log"
    result=${PIPESTATUS[0]}
    set -e
    save_result "$test_name" "$result"
    if [[ $result -ne 0 ]] || ! grep -q '^test result: ok\. 1 passed' "$log"; then
      echo "GPU FAILURE: $test_name exited $result"
      failed=1
    fi
    untested=$(grep -c '^UNTESTED:' "$log" || true)
    total_untested=$(( ${total_untested:-0} + untested ))
  done
fi

if [[ $failed -ne 0 ]]; then
  echo "GPU RESULT: FAILED"
  exit 1
fi
if [[ $unavailable -ne 0 ]]; then
  echo "GPU RESULT: UNTESTED"
  exit 77
fi
if [[ ${total_untested:-0} -ne 0 ]]; then
  echo "GPU RESULT: PARTIAL (${total_untested} UNTESTED lines)"
  exit 78
fi
echo "GPU RESULT: PASSED"

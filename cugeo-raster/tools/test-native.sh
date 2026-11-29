#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
trap 'echo "test-native.sh: line $LINENO exited $?: $BASH_COMMAND" >&2' ERR

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cargo_bin=${CARGO:-cargo}
python_bin=${PYTHON:-python3}

if [ "${1:-}" = --geolocation-planning ] && [ "$#" -eq 1 ]; then
  cd "$repo_dir"
  "$python_bin" -c 'import unittest
suite = unittest.TestLoader().loadTestsFromName("python_tests.test_geolocation_planning")
if not suite.countTestCases():
    raise SystemExit("geolocation planning: empty test discovery")'
  "$python_bin" -m scripts.generate_geolocation_planning --check
  exec "$python_bin" -m unittest python_tests.test_geolocation_planning -v
fi

if [ "${1:-}" = --allocating-oracle ] && [ "$#" -eq 1 ]; then
  cd "$repo_dir"
  "$python_bin" -c 'import unittest
suite = unittest.TestLoader().loadTestsFromName("python_tests.test_allocating_reproject")
if not suite.countTestCases():
    raise SystemExit("allocating oracle: empty test discovery")'
  "$python_bin" -m scripts.generate_allocating_reproject --check
  exec "$python_bin" -m unittest python_tests.test_allocating_reproject -v
fi
if [ "${1:-}" = --geolocation-oracle ] && [ "$#" -eq 1 ]; then
  cd "$repo_dir"
  "$python_bin" -c 'import unittest
for name in ("oracle", "encoded"):
    suite = unittest.TestLoader().discover("python_tests", pattern=f"test_geolocation_{name}.py")
    if not suite.countTestCases():
        raise SystemExit(f"geolocation {name}: empty test discovery")'
  "$python_bin" -m scripts.generate_geolocation_encoded --check
  "$python_bin" -m unittest discover -s python_tests -p test_geolocation_encoded.py -v
  exec "$python_bin" -m unittest discover -s python_tests -p test_geolocation_oracle.py -v
fi
if [ "${1:-}" = --geolocation-native ] && [ "$#" -eq 1 ]; then
  cd "$repo_dir"
  "$python_bin" -m scripts.generate_geolocation_execution --check
  "$python_bin" -m scripts.generate_geolocation_numeric --check
  "$python_bin" -m scripts.generate_geolocation_encoded --check
  "$python_bin" -m unittest -v \
    python_tests.test_geolocation_oracle.GeolocationOracleTests.test_regenerate_exact_pins_manifest_and_gdal_observations \
    python_tests.test_geolocation_oracle.GeolocationOracleTests.test_wrong_root_set_controls \
    python_tests.test_geolocation_encoded.EncodedGeolocationTests.test_numerical_wrong_outcome_controls \
    python_tests.test_geolocation_encoded.EncodedGeolocationTests.test_closed_form_changed_root_and_discriminant \
    python_tests.test_geolocation_encoded.EncodedGeolocationTests.test_nonfinite_precedence_and_closed_domains \
    python_tests.test_geolocation_encoded.EncodedGeolocationTests.test_focused_runner_requires_both_suites
  inventory=$("$cargo_bin" test --locked --lib geolocation -- --list)
  if ! grep -q '^geolocation::inverse::completion::completion_tests::decoded_descriptor_completion_and_fixed_sampler_bounds: test$' <<<"$inventory"; then
    echo "missing native inverse corpus comparisons" >&2
    exit 1
  fi
  materialization_tests=$("$cargo_bin" test --locked --test geolocation_materialization -- --list)
  for case in singleton_certificate_controls_public_sample exact_encoded_roots_bound_native_to_public_sampling exact_interior_node_materializes_the_registered_source_point zero_recovery_declines_do_not_become_absence; do
    if ! grep -q "^$case: test$" <<<"$materialization_tests"; then
      echo "missing native materialization comparison: $case" >&2
      exit 1
    fi
  done
  workspace_tests=$("$cargo_bin" test --locked --test geolocation_host_workspace -- --list)
  if ! grep -q '^workspace_accounts_for_all_requested_storage_and_reuses_it: test$' <<<"$workspace_tests"; then
    echo "missing host inverse workspace allocation comparison" >&2
    exit 1
  fi
  "$cargo_bin" test --locked --lib geolocation -- --nocapture
  exec "$cargo_bin" test --locked --test geolocation_native --test geolocation_materialization --test geolocation_cuda_admission --test geolocation_host_underflow --test geolocation_host_workspace
fi
if [ "$#" -ne 0 ]; then
  echo "usage: $0 [--allocating-oracle|--geolocation-oracle|--geolocation-native|--geolocation-planning]" >&2
  exit 2
fi

if ! "$python_bin" -c "import packaging"; then
  echo "test-native.sh requires Python with packaging: $python_bin" >&2
  exit 1
fi

python_bin=$("$python_bin" -c 'import sys; print(sys.executable)')
export PYTHON="$python_bin"
export CUGEO_GDAL_REFERENCE_PYTHON="${CUGEO_GDAL_REFERENCE_PYTHON-$python_bin}"
export CUGEO_RASTER_NATIVE_PYTHON="${CUGEO_RASTER_NATIVE_PYTHON-$python_bin}"

cd "$repo_dir"
if [[ -n ${CUGEO_PROJ_LIBRARY:-} ]]; then
  export LD_LIBRARY_PATH="$(dirname -- "$CUGEO_PROJ_LIBRARY")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
target_dir=$(realpath -m -- "${CARGO_TARGET_DIR:-target}")
source "$repo_dir/tools/native-test-environment.sh"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
"$cargo_bin" build --locked
select_raster_test_library "$target_dir/debug/libcugeo_raster.so"
"$python_bin" "$repo_dir/tools/check-no-hidden-transfers.py"
"$repo_dir/tools/test-api-surface.sh"
"$python_bin" "$repo_dir/tests/build_linking/run.py"
native_tests=$("$cargo_bin" test --locked --lib -- --list)
for module in jpeg2000_batch_accounting nvjpeg2k_error; do
  if ! grep -Eq "^${module}::tests::[^[:space:]]+: test$" <<<"$native_tests"; then
    echo "missing host tests for $module in Cargo's lib-test inventory" >&2
    exit 1
  fi
done
geolocation_doctests=$("$cargo_bin" test --locked --doc geolocation -- --list)
if ! grep -Eq '^src/geolocation\.rs - geolocation::CoordinateView.*::from_slice \(line [0-9]+\): test$' <<<"$geolocation_doctests"; then
  echo "missing geolocation borrow/type contracts in Cargo's doctest inventory" >&2
  exit 1
fi
"$cargo_bin" test --locked --all-targets
"$cargo_bin" test --locked --doc geolocation
"$cargo_bin" test --locked --features orthorect --lib ortho
"$cargo_bin" test --locked --features orthorect --test reproject --test composite_pipeline
env -u CLIPPY_CONF_DIR CARGO_ENCODED_RUSTFLAGS= \
  "$cargo_bin" clippy --all-targets -- -D warnings
"$python_bin" -m unittest python_tests.test_ordinary_warp -v
CARGO="$cargo_bin" "$repo_dir/tools/test-rust-package.sh"
CUGEO_RASTER_ABI_SKIP_BUILD=1 "$repo_dir/tools/test-abi.sh"
CUGEO_RASTER_REQUIRE_GDAL_ORACLE=1 \
  "$python_bin" -m unittest discover -s python_tests -v
"$repo_dir/tools/test-c.sh"
CARGO="$cargo_bin" "$repo_dir/tools/test-cpp.sh"
"$python_bin" -c 'import unittest
for name in ("grid_boundary", "allocating_reproject", "point_sampling"):
    suite = unittest.TestLoader().discover("python_tests", pattern=f"test_{name}.py")
    if not suite.countTestCases():
        raise SystemExit(f"{name}: empty test discovery")
    print(f"{name}: nonempty merge-tier suite")'

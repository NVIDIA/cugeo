#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Configure an isolated installed closure; do not source unrelated query env.
# Python3_EXECUTABLE is the uv project's <checkout>/.venv/bin/python, whose
# groups hold what the configure checks and the ctests import, whatever
# VIRTUAL_ENV or PATH the caller has.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
scratch=$(realpath -m "${1:?usage: configure-cudf.sh SCRATCH RAPIDS_ROOT SDK_PREFIX ARCH}")
rapids=$(realpath "${2:?installed RAPIDS root with cudf-install/, runtime/ and cudf.identity.json}")
sdk=$(realpath "${3:?installed cugeo-geometry-cuda SDK}")
arch=${4:?CUDA target architecture}
python=$repo/.venv/bin/python
[ -x "$python" ] || { echo "configure-cudf.sh: no $python, which runs the adapter's configure checks and ctests; run uv sync --all-groups" >&2; exit 1; }
export PATH="$HOME/.cargo/bin:$repo/.venv/bin:$PATH"
export BOOST_ROOT="$scratch/deps/usr"
export PKG_CONFIG_PATH="$scratch/deps/usr/lib/$(gcc -dumpmachine)/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LD_LIBRARY_PATH="$scratch/deps/usr/lib/$(gcc -dumpmachine):$rapids/cudf-install/lib:$rapids/runtime/lib:$rapids/runtime/lib64:$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$repo/.venv/bin/cmake" -S "$repo/backends/velox" -B "$scratch/adapter-build" -G Ninja \
  -DVELOX_SOURCE_DIR="$scratch/velox-source" \
  -DCUGEO_VELOX_RAPIDS_PREFIX="$rapids/cudf-install" \
  -DCUGEO_VELOX_CUDF_IDENTITY="$rapids/cudf.identity.json" \
  -DCUGEO_GEOMETRY_CUDA_PREFIX="$sdk" \
  -DPython3_EXECUTABLE="$python" \
  -DCMAKE_PREFIX_PATH="$scratch/deps/usr;$rapids/runtime" \
  -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY=ON \
  -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES="$arch" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE='-O2 -DNDEBUG' \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 "${@:5}"

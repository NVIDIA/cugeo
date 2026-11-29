#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo "RunUsdcheckerIfPresent.sh requires checker, asset, library path, plugin path, result path, and CMake" >&2
  exit 2
fi

usdchecker=$1
asset=$2
usd_library_path=$3
usd_plugin_path=$4
result_path=$5
cmake_command=$6

if [[ ! -f "$asset" ]]; then
  echo "UNTESTED: CUDA export asset was not produced"
  exit 77
fi

exec "$cmake_command" \
  "-DUSDCHECKER=$usdchecker" \
  "-DASSET=$asset" \
  "-DUSD_LIBRARY_PATH=$usd_library_path" \
  "-DUSD_PLUGIN_PATH=$usd_plugin_path" \
  "-DRESULT_PATH=$result_path" \
  -P "$(dirname "$0")/RunUsdchecker.cmake"

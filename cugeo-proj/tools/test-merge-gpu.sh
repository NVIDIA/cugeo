#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Required merge GPU checks; the caller holds tools/gpu_run admission.
# Usage: tools/test-merge-gpu.sh <build-dir> <log-dir>
set -euo pipefail
proj=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ "$#" -eq 2 || ( "$#" -eq 3 && "$3" == --nightly ) ]] || { echo "usage: $0 <build-dir> <log-dir>" >&2; exit 2; }
build=$(realpath -m -- "$1")
logs=$(realpath -m -- "$2")
cd "$proj"
exec uv run --no-project python -m tools.cugeo_proj_dev.qa.merge_gpu "$build" "$logs" "${@:3}"

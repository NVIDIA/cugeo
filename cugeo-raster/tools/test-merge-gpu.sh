#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Required merge GPU checks; the caller holds cugeo-geometry/tools/gpu_run admission.
set -euo pipefail
raster=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# -eq 2 || ( $# -eq 3 && $3 == --nightly ) ]] || { echo "usage: $0 <build-dir> <log-dir>" >&2; exit 2; }
caller_python=${PYTHON:-python3}
if selected=$(command -v "$caller_python"); then
  caller_python=$(realpath -sm -- "$selected")
fi
export PYTHON=$caller_python
exec uv run --no-project python "$raster/tools/run-merge-gpu.py" "$(realpath -m -- "$1")" "$(realpath -m -- "$2")" "${@:3}"

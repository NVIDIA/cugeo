#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The pylibcudf owner-release wheel of tools/pylibcudf ($1), built with $2 jobs by its build.py against the image's
# env, as uv builds it for a checkout: architecture CUGEO_PYLIBCUDF_ARCH, default 89 (tools/pylibcudf/backend.py).
# The wheel goes to /opt/cugeo/wheels; the build's work directory does not stay.
set -eu
work=$(mktemp -d)
UV_PYTHON_DOWNLOADS=automatic uv run -q --no-project python "$1/build.py" --native-env /opt/cugeo/env \
  --work-dir "$work/build" --wheel-dir /opt/cugeo/wheels --arch "${CUGEO_PYLIBCUDF_ARCH:-89}" --jobs "$2"
rm -rf "$work"
ls /opt/cugeo/wheels/pylibcudf_cu13-*.whl

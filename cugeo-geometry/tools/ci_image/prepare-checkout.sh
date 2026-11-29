#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# prepare-checkout CHECKOUT: make a run's cugeo-geometry checkout use this image's prebuilt inputs, offline.
# Links CHECKOUT/build/native/env and env.lock-sha256 to the image's toolchain env and its stamp (build_native.sh's
# `env` step then reuses the env, or removes the links and fails when the checkout's lock differs), links
# CHECKOUT/build/native/source-archives to the image's archives, syncs CHECKOUT/.venv from the image's uv cache with
# every group, building the project, and installs the image's pylibcudf wheel in place of the checkout's path source,
# which every later `uv run` keeps (UV_NO_SYNC); syncs CHECKOUT/build/native/python-api-venv, the python-api suite's
# environment (tools/run_all_suites.sh), the same way with the test group on the toolchain env's interpreter; and
# copies the image's cugeo-raster fixture into the checkout's cugeo-raster/tests/data, where fetch_test_fixture.sh finds
# it verified. Exit status is the first failing step's.
set -eu
checkout=$(cd "$1" && pwd)
prefix=$checkout/build/native
mkdir -p "$prefix"
for pair in env:/opt/cugeo/env env.lock-sha256:/opt/cugeo/env.lock-sha256 source-archives:/opt/cugeo/source-archives; do
  link=$prefix/${pair%%:*}
  rm -rf "$link"
  ln -s "${pair#*:}" "$link"
done
cd "$checkout"
env -u UV_NO_SYNC uv sync -q --offline --locked --all-groups --no-install-package pylibcudf-cu13
uv pip install -q --offline --no-deps --python .venv/bin/python /opt/cugeo/wheels/pylibcudf_cu13-*.whl
env -u UV_NO_SYNC UV_PYTHON="$prefix/env/bin/python" UV_PROJECT_ENVIRONMENT="$prefix/python-api-venv" \
  uv sync -q --offline --locked --group test --no-install-package pylibcudf-cu13
uv pip install -q --offline --no-deps --python "$prefix/python-api-venv/bin/python" /opt/cugeo/wheels/pylibcudf_cu13-*.whl
cp /opt/cugeo/fixtures/cugeo-raster/sentinel2_bgr_10m_1001x1001.tif "$checkout/../cugeo-raster/tests/data/"

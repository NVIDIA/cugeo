#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# sedona-spatialbench at the commit below with the uv environment of cugeo-geometry/tools/spatialbench_generalization/sedona-env ($1), DuckDB's spatial
# extension in $HOME/.duckdb, where the tier-2 reference worker loads it, and SpatialBench SF0.1 and SF1 at the
# dataset revision below: what the gate's tier-2 suites read, at /opt/cugeo/sedona-spatialbench.
set -eu
env_dir=$1
commit=2c88536a24b3c34c13cc93a465e9e7c199128833
revision=b623fb7d7d9d9f5a0f35dd1f25197b51b7864c6b
root=/opt/cugeo/sedona-spatialbench
git init -q "$root"
git -C "$root" fetch -q --depth 1 https://github.com/apache/sedona-spatialbench "$commit"
git -C "$root" checkout -q --detach FETCH_HEAD
[ "$(git -C "$root" rev-parse HEAD)" = "$commit" ]
for name in pyproject.toml uv.lock .python-version; do cp "$env_dir/$name" "$root/$name"; done
cd "$root"
UV_PYTHON_DOWNLOADS=automatic env -u UV_PYTHON uv sync -q --frozen --group all-engines
env -u UV_PYTHON uv run -q --frozen --no-sync python -c 'import duckdb; duckdb.connect().execute("INSTALL spatial")'
for scale in sf0.1 sf1; do
  env -u UV_PYTHON uv run -q --frozen --no-sync hf download apache-sedona/spatialbench --repo-type dataset \
    --revision "$revision" --include "v0.1.0/$scale/**" --local-dir spatialbench-data >/dev/null
  touch "spatialbench-data/v0.1.0/$scale/.complete"
done
rm -rf spatialbench-data/.cache

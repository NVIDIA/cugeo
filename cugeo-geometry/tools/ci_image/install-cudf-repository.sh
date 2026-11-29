#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The cuDF repository holding commit $1, the one cugeo-geometry-velox's patch manifest pins, at /opt/cugeo/cudf: cugeo-geometry-cudf's
# cuDF contract tests read that commit through git from <run>/cudf, which the gate links here.
set -eu
commit=$1
case $commit in *[!0-9a-f]* | "") echo "install-cudf-repository: not a commit: '$commit'" >&2; exit 2 ;; esac
git init -q /opt/cugeo/cudf
git -C /opt/cugeo/cudf fetch -q --depth 1 https://github.com/rapidsai/cudf "$commit"
git -C /opt/cugeo/cudf cat-file -e "$commit^{commit}"

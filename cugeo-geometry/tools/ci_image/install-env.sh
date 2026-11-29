#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The toolchain env of build_native.sh's `env` step, created from this platform's lock in $1 at /opt/cugeo/env, and
# /opt/cugeo/env.lock-sha256, the stamp that step writes, so a run's build prefix that links both reuses the env.
set -eu
case $(uname -m) in
  x86_64) platform=linux-64 ;;
  aarch64) platform=linux-aarch64 ;;
  *) echo "install-env: unsupported machine $(uname -m)" >&2; exit 2 ;;
esac
lock=$1/stock-libcudf-$platform.lock
MAMBA_ROOT_PREFIX=/opt/cugeo/mamba micromamba create -y -q -p /opt/cugeo/env --file "$lock"
MAMBA_ROOT_PREFIX=/opt/cugeo/mamba micromamba install -y -q -p /opt/cugeo/env \
  --file "$(dirname "$0")/cuda-inspection-$platform.lock"
/opt/cugeo/env/bin/cuobjdump --version
/opt/cugeo/env/bin/nvdisasm --version
[ -d /opt/cugeo/env/lib/rapids/cmake/cccl ] || { echo "install-env: the env has no RAPIDS CCCL package" >&2; exit 1; }
sha256sum "$lock" | cut -d' ' -f1 >/opt/cugeo/env.lock-sha256
rm -rf /opt/cugeo/mamba/pkgs

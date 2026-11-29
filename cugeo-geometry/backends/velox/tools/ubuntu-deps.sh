#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Download/extract into a private prefix. No sudo, apt install, or system changes.
set -euo pipefail
scratch=$(realpath -m "${1:?usage: ubuntu-deps.sh SCRATCH_DIR}")
mkdir -p "$scratch/debs" "$scratch/deps"
cd "$scratch/debs"
apt-get download \
  libgflags-dev libgflags2.2 libgoogle-glog-dev libgoogle-glog0v6t64 \
  libunwind-dev libunwind8 libevent-dev libdouble-conversion-dev libdouble-conversion3 libfl-dev \
  libfmt-dev libfmt9 libre2-dev libre2-10 liblz4-dev libsnappy-dev libsnappy1v5 \
  libelf-dev libdwarf-dev libdwarf1 liblzma-dev liblzma5 \
  libboost1.83-dev libboost-atomic1.83-dev libboost-atomic1.83.0 \
  libboost-context1.83-dev libboost-context1.83.0 \
  libboost-date-time1.83-dev libboost-date-time1.83.0 \
  libboost-filesystem1.83-dev libboost-filesystem1.83.0 \
  libboost-program-options1.83-dev libboost-program-options1.83.0 \
  libboost-regex1.83-dev libboost-regex1.83.0 \
  libboost-thread1.83-dev libboost-thread1.83.0 \
  libboost-system1.83-dev libboost-system1.83.0 \
  libboost-chrono1.83-dev libboost-chrono1.83.0t64 \
  libboost-serialization1.83-dev libboost-serialization1.83.0
for package in ./*.deb; do dpkg-deb -x "$package" "$scratch/deps"; done
# Snappy's Ubuntu CMake export hardcodes /usr; relocate only this extracted
# copy. Leave system packages and other development prefixes untouched.
uv run --no-project python - "$scratch/deps/usr" <<'PY'
from pathlib import Path
import sys
prefix = Path(sys.argv[1])
for path in prefix.glob("lib/*/cmake/Snappy/*.cmake"):
    path.write_text(path.read_text().replace('"/usr', '"' + str(prefix)))
PY

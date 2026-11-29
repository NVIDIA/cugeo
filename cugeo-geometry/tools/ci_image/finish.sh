#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The image's last layer: a run's steps run as the runner's user, which must create entries in, and take the locks of,
# uv's cache, cargo's and rustup's homes and $HOME, and rewrite the marker files uv keeps at the top of its cache.
# Every directory there is made writable by any user, and every lock file and uv's marker files too; no other file
# changes, since a changed mode copies the file into this layer. /etc/passwd is made writable for cugeo-ci-step
# (step.sh). The inputs and these scripts do not stay.
set -eu
rm -rf /opt/cugeo/setup /opt/cugeo/inputs
for dir in /opt/cugeo/uv-cache /opt/cugeo/cargo /opt/cugeo/rustup /opt/cugeo/home; do
  find "$dir" -type d ! -perm -0777 -exec chmod a+rwx {} +
  find "$dir" -type f ! -perm -0666 \( -name '.lock' -o -name '*.lock' -o -name '.package-cache*' \
    -o -name '.global-cache*' \) -exec chmod a+rw {} +
done
find /opt/cugeo/uv-cache -maxdepth 2 -type f ! -perm -0666 -exec chmod a+rw {} +
chmod a+w /etc/passwd

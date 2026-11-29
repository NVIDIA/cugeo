#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cugeo-ci-step COMMAND...: runs one gate step, COMMAND, in this image (tools/ci_image_run.py). The step runs as the
# runner's user, whose uid the image cannot know; when /etc/passwd has no entry for it, one is added (finish.sh makes
# the file writable, and the container ends with the step), so getpwuid and `~` resolve for it as on the host.
set -eu
uid=$(id -u)
if ! getent passwd "$uid" >/dev/null; then
  printf 'cugeo-ci:x:%s:%s:cugeo CI step:%s:/bin/sh\n' "$uid" "$(id -g)" "$HOME" >>/etc/passwd
fi
exec "$@"

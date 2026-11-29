#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Every archive of cugeo-geometry-cudf's source-archives.lock ($1), checked against its SHA-256, at
# /opt/cugeo/source-archives under its URL's file name, as cmake/SourceArchives.cmake looks for it.
set -eu
out=/opt/cugeo/source-archives
mkdir -p "$out"
grep -v '^#' "$1" | while read -r name version url sha; do
  [ -n "$name" ] || continue
  file=$out/${url##*/}
  curl -fsSL --retry 5 -o "$file" "$url"
  echo "$sha  $file" | sha256sum -c -
done
[ -n "$(ls "$out")" ] || { echo "fetch-source-archives: $1 named no archive" >&2; exit 1; }

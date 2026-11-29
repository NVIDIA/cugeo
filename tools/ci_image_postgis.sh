#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ROOT defaults to /. Print excluded extension files/libraries/programs/package records.
# Exit 1 for any match, incomplete traversal, unreadable package status or no files;
# otherwise print the scanned file count and exit 0.
set -u
root=${1:-/}
fail() {
  echo "FAIL PostGIS check: $*"
  exit 1
}
scan() {
  find "$root" -xdev \( -path "${root%/}/proc" -o -path "${root%/}/sys" -o -path "${root%/}/dev" \) -prune -o "$@" \
    -print
}
incomplete() {
  fail "find exited $1 under $root, so the scan is incomplete"
}
files=$(scan -type f) || incomplete $?
[ -n "$files" ] || fail "scanned no file"
extension=$(scan \( -type f -o -type l \) \( -name 'postgis*.control' -o -name 'postgis*.so' -o -name 'postgis*.so.*' \
  -o -name 'postgis*--*.sql' -o -name 'liblwgeom*' \)) || incomplete $?
programs=$(scan \( -type f -o -type l \) \( -path '*/bin/postgis' -o -path '*/bin/postgis-*' -o -path '*/bin/shp2pgsql' \
  -o -path '*/bin/pgsql2shp' -o -path '*/bin/raster2pgsql' -o -path '*/bin/pgtopo_export' \
  -o -path '*/bin/pgtopo_import' \)) || incomplete $?
conda=$(scan -type f -path '*/conda-meta/postgis-*.json') || incomplete $?
packages=
status=${root%/}/var/lib/dpkg/status
if [ -e "$status" ] || [ -L "$status" ]; then
  packages=$(sed -n -e 's/^Package: \(postgis.*\)$/dpkg package \1/p' \
    -e 's/^Package: \(postgresql-.*-postgis.*\)$/dpkg package \1/p' "$status") ||
    fail "sed exited $? reading $status, so the scan is incomplete"
fi
# The decision reads the scans themselves; the pipeline only formats the list, and exit 1 holds whatever its status.
if [ -n "$extension$programs$conda$packages" ]; then
  printf '%s\n' "$extension" "$programs" "$conda" "$packages" | sed -e '/^$/d' -e 's/^/FAIL PostGIS in the image: /' |
    sort -u
  exit 1
fi
echo "PostGIS check: $(printf '%s\n' "$files" | wc -l) files scanned, no PostGIS"

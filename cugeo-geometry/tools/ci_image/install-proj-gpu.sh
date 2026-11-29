#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Isolated runtime for PROJ GPU profiles; raster's distribution PROJ stays separate.
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -fL --retry 3 https://codeload.github.com/OSGeo/PROJ/tar.gz/refs/tags/9.9.0 -o "$work/proj.tar.gz"
echo "45a27f617f5665d29a6ea59332ec8beaf73bee35196800554385b09b336e2333  $work/proj.tar.gz" | sha256sum -c -
tar -xzf "$work/proj.tar.gz" -C "$work"
cmake -S "$work/PROJ-9.9.0" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/opt/cugeo/proj-gpu -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_TESTING=OFF \
  -DENABLE_CURL=ON -DENABLE_TIFF=ON \
  -DCURL_NO_CURL_CMAKE=ON -DCURL_LIBRARY_RELEASE=/opt/cugeo/env/lib/libcurl.so \
  -DCURL_INCLUDE_DIR=/opt/cugeo/env/include \
  -DCMAKE_INSTALL_RPATH=/opt/cugeo/env/lib
cmake --build "$work/build" --parallel "${1:-8}"
cmake --install "$work/build"
cat >"$work/probe.c" <<'C'
#include <proj.h>
#include <stdio.h>
#include <string.h>
int main(void) {
  PJ_CONTEXT *context = proj_context_create();
  if (!context || strcmp(proj_info().version, "9.9.0")) return 1;
  proj_context_set_enable_network(context, 1);
  if (!proj_context_is_network_enabled(context)) return 2;
  PJ *operation = proj_create_crs_to_crs(context, "EPSG:4326", "EPSG:32631", NULL);
  if (!operation) return 3;
  proj_destroy(operation);
  proj_context_destroy(context);
  puts("PROJ SDK link/runtime closure PASS: 9.9.0, CURL enabled, CRS operation resolved");
  return 0;
}
C
cc "$work/probe.c" -I/opt/cugeo/proj-gpu/include -L/opt/cugeo/proj-gpu/lib \
  -L/opt/cugeo/env/lib -Wl,-rpath,/opt/cugeo/proj-gpu/lib -lproj -o "$work/probe"
LD_LIBRARY_PATH=/opt/cugeo/env/lib "$work/probe"

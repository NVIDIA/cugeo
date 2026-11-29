#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The image's system packages: what the build and test steps call from PATH besides the toolchain env (git, ccache,
# patch, archivers, rsync, ripgrep, cmake and ctest, pkg-config, the system python3); the system C and C++ compilers
# (cc, c++, g++-13), which cargo's build scripts and the cugeo-geometry-velox step compile with; libclang, which bindgen loads;
# cuda-gdb, from the base image's CUDA repository, which run_compute_sanitizer.sh prints a crashed sanitizer target's
# backtrace with; the time zone database; and what Raster qualification builds and checks against: PROJ and libtiff,
# which cugeo-proj links, GDAL's headers and command-line tools, Python headers, jsonschema and packaging. Raster
# builds GDAL's bindings against the selected NumPy for the system python3, which its host lane runs.
# Every CUDA library a build or test loads is the toolchain env's, and libcuda is the host driver's, which the NVIDIA
# runtime mounts: the base image's CUDA runtime and its forward-compatible libcuda, which the NVIDIA container
# toolkit would put ahead of the host driver's where it is newer, are removed, with the packages that name
# /usr/local/cuda and the toolkit's library directories to the loader, and the base image's own loader entry for
# /usr/local/cuda/lib64. A gate step mounts the host's compute-sanitizer toolkit at its own path, which can be
# /usr/local/cuda-13.5 (tools/ci_gate.py), so cuda-gdb's tree, which apt installs there, moves to
# /opt/cugeo/cuda-gdb.
set -eu
apt-get update -q
apt-get install -y -q --no-install-recommends ca-certificates curl git ccache gcc g++ g++-13 gcc-13 libclang-dev \
  make cmake pkg-config patch xz-utils bzip2 unzip zstd file procps rsync ripgrep python3 tzdata libproj-dev \
  libtiff-dev libgdal-dev gdal-bin cuda-gdb-13-5 python3-dev python3-jsonschema python3-packaging sqlite3 libsqlite3-dev libcurl4-openssl-dev
apt-get purge -y -q cuda-compat-13-5 cuda-cudart-13-5 cuda-toolkit-13-5-config-common cuda-toolkit-13-config-common \
  cuda-toolkit-config-common
rm -rf /var/lib/apt/lists/* /etc/ld.so.conf.d/nvidia.conf
ldconfig
git config --system --add safe.directory '*'
mkdir -p /opt/cugeo/bin /opt/cugeo/home
mv /usr/local/cuda-13.5 /opt/cugeo/cuda-gdb

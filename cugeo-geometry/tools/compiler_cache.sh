#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Put cuGeo's native CMake builds behind ccache, shared across worktrees.
#
# Builder helper. Owns: the ccache settings of cuGeo's native builds. It writes
# nothing itself; ccache creates and fills the cache directory, and `stats`
# and `log-stats` read it.
#
#   tools/compiler_cache.sh [--mode MODE] [--base-dir DIR] [--stats-log FILE]
#                           [--cuda-host-compiler FILE] cmake-args
#   tools/compiler_cache.sh [--mode MODE] stats
#   tools/compiler_cache.sh [--mode MODE] log-stats FILE
#
# Modes (default: $CUGEO_COMPILER_CACHE, else none):
#   none    no launcher; `cmake-args` prints nothing and no setting below is
#           read
#   auto    ccache when the cache can run, otherwise none
#   ccache  ccache; exit 1 when the cache cannot run
# The cache can run when ccache 4.8 or newer (which reads KEY=VALUE settings
# on its command line) is on PATH, the cache directory resolves to an
# absolute path whose nearest existing ancestor is a writable directory, and
# none of the compiler environment variables ccache does not hash is set:
# NVCC_APPEND_FLAGS, NVCC_PREPEND_FLAGS, NVCC_CCBIN, GCC_EXEC_PREFIX,
# COMPILER_PATH. Exit 2 is a usage error.
#
# `cmake-args` prints one CMake argument per line, for C, CXX and CUDA:
#   -DCMAKE_<LANG>_COMPILER_LAUNCHER=<ccache>;max_size=<size>;<pinned settings>
# Every setting rides on the launcher command, so a later `cmake --build`
# needs no environment, and command-line settings override CCACHE_* variables,
# <cache_dir>/ccache.conf and /etc/ccache.conf. The launcher pins every
# setting that decides what a hit is or whether ccache runs: no sloppiness,
# compiler_check=mtime, hash_dir=true, direct and preprocessor modes without
# depend mode, no remote storage, no prefix command, no compiler override,
# no ignored options or headers and no extra hashed files (except for CUDA,
# below), no hard links or clones, read-write, caching enabled, and the
# namespace cugeo, which also marks the launcher as cuGeo's. ccache never
# reads the user's ccache.conf nor writes its default cache. Settings left to
# the environment change only logging, compression and temporary files. A
# hand-run `cmake --build` must not set the variables listed above.
#
#   cache_dir  $CUGEO_CCACHE_DIR, default ${XDG_CACHE_HOME:-$HOME/.cache}/cugeo-ccache;
#              one directory serves every worktree and build
#   base_dir   --base-dir, default this checkout's project root. ccache rewrites
#              absolute paths under it to paths relative to the build
#              directory before hashing and compiling, so two worktrees hit
#              each other's entries when each build directory sits at the
#              same place inside its worktree
#   max_size   $CUGEO_CCACHE_MAX_SIZE, default 40G
#   stats_log  --stats-log; ccache appends each compile's outcome to it
#
# --cuda-host-compiler names the C++ compiler CMake passes to nvcc as
# -ccbin=<absolute path>. ccache rewrites no path inside that option, so when
# the compiler lives under base_dir (build_native.sh's conda env) the CUDA
# launcher hashes the compiler file's contents (extra_files_to_hash) in place
# of the option (ignore_options=-ccbin=*), and CUDA compiles hit across
# worktrees. The caller must configure CMAKE_CUDA_HOST_COMPILER to that file;
# build_native.sh checks it after each configure.
#
# The relative paths reach the compiler: `__FILE__` expands to a path relative
# to the build directory, nvcc's internal-linkage symbol names hash the
# relative path, and nvcc's -lineinfo records the absolute directory of the
# build that filled the entry, which on a hit from another worktree names that
# worktree. With hash_dir=true a -g compile hashes its working directory and
# never hits across build directories.
#
# `stats` prints the cache's statistics; `log-stats FILE` summarizes a stats
# log, printing nothing when it records no compile.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
MODE=${CUGEO_COMPILER_CACHE:-none}
BASE_DIR=$REPO
STATS_LOG=
HOST_COMPILER=
COMMAND=
LOG=
while [ $# -gt 0 ]; do
  case $1 in
    --mode) MODE=$2; shift 2 ;;
    --base-dir) BASE_DIR=$2; shift 2 ;;
    --stats-log) STATS_LOG=$2; shift 2 ;;
    --cuda-host-compiler) HOST_COMPILER=$2; shift 2 ;;
    -h|--help) sed -n '2,66p' "$0"; exit 0 ;;
    cmake-args|stats) COMMAND=$1; shift ;;
    log-stats) COMMAND=$1; LOG=${2:?log-stats needs a FILE}; shift 2 ;;
    *) echo "compiler_cache: unknown argument $1" >&2; exit 2 ;;
  esac
done
[ -n "$COMMAND" ] || { echo "compiler_cache: name a command: cmake-args, stats or log-stats" >&2; exit 2; }
case $MODE in
  none|auto|ccache) ;;
  *) echo "compiler_cache: unknown mode $MODE (none, auto or ccache)" >&2; exit 2 ;;
esac

off() {
  if [ "$MODE" = ccache ]; then
    echo "compiler_cache: the cache cannot run: $*" >&2
    exit 1
  fi
  [ "$COMMAND" = cmake-args ] || { echo "compiler_cache: the cache is off (mode $MODE): $*" >&2; exit 1; }
  exit 0
}

[ "$MODE" != none ] || off "mode none"

UNHASHED_ENV=(NVCC_APPEND_FLAGS NVCC_PREPEND_FLAGS NVCC_CCBIN GCC_EXEC_PREFIX COMPILER_PATH)
for name in "${UNHASHED_ENV[@]}"; do
  [ -z "${!name:-}" ] || off "$name is set, and ccache does not hash it"
done

if [ -n "${CUGEO_CCACHE_DIR:-}" ]; then
  CACHE_DIR=$CUGEO_CCACHE_DIR
elif [ -n "${XDG_CACHE_HOME:-}" ]; then
  CACHE_DIR=$XDG_CACHE_HOME/cugeo-ccache
elif [ -n "${HOME:-}" ]; then
  CACHE_DIR=$HOME/.cache/cugeo-ccache
else
  off "set CUGEO_CCACHE_DIR, XDG_CACHE_HOME or HOME"
fi
case $CACHE_DIR in /*) ;; *) echo "compiler_cache: $CACHE_DIR is not an absolute path" >&2; exit 2 ;; esac
MAX_SIZE=${CUGEO_CCACHE_MAX_SIZE:-40G}

ancestor=$CACHE_DIR
while [ ! -e "$ancestor" ]; do ancestor=$(dirname "$ancestor"); done
[ -d "$ancestor" ] && [ -w "$ancestor" ] && [ -x "$ancestor" ] || off "$ancestor is not a writable directory"

# --dir selects <cache_dir>/ccache.conf, so a broken user configuration file
# cannot fail the probe.
TOOL=$(command -v ccache) || off "no ccache on PATH"
banner=$("$TOOL" --dir "$CACHE_DIR" --version 2>/dev/null) || off "$TOOL --version failed"
version=$(sed -n '1s/^ccache version \([0-9]*\)\.\([0-9]*\).*/\1 \2/p' <<<"$banner")
[ -n "$version" ] || off "$TOOL printed no version"
read -r major minor <<<"$version"
[ "$major" -gt 4 ] || { [ "$major" -eq 4 ] && [ "$minor" -ge 8 ]; } || off "$TOOL is older than 4.8"

case $COMMAND in
  cmake-args)
    for path in "$BASE_DIR" ${HOST_COMPILER:+"$HOST_COMPILER"}; do
      case $path in /*) ;; *) echo "compiler_cache: $path is not an absolute path" >&2; exit 2 ;; esac
    done
    # ccache treats argv[1] as itself when its basename starts with "ccache",
    # to support `ccache ccache gcc` (find_compiler and is_ccache_executable in
    # https://github.com/ccache/ccache/blob/v4.9.1/src/ccache.cpp), so
    # cache_dir=/x/ccache first would be dropped. max_size= never holds a path;
    # keep it first while ccache matches argv[1] by basename.
    common="$TOOL;max_size=$MAX_SIZE;cache_dir=$CACHE_DIR;base_dir=$(cd "$BASE_DIR" && pwd)"
    common+=";namespace=cugeo;sloppiness=;compiler_check=mtime;hash_dir=true;compiler=;compiler_type=auto"
    common+=";path=;prefix_command=;prefix_command_cpp=;cpp_extension=;run_second_cpp=true"
    common+=";direct_mode=true;depend_mode=false;ignore_headers_in_manifest=;keep_comments_cpp=false"
    common+=";pch_external_checksum=false;hard_link=false;file_clone=false;remote_storage=;remote_only=false"
    common+=";reshare=false;read_only=false;read_only_direct=false;recache=false;disable=false;stats=true"
    [ -z "$STATS_LOG" ] || common+=";stats_log=$STATS_LOG"
    if [ -n "$HOST_COMPILER" ]; then
      [ -f "$HOST_COMPILER" ] || { echo "compiler_cache: $HOST_COMPILER is not a file" >&2; exit 2; }
      cuda="$common;ignore_options=-ccbin=*;extra_files_to_hash=$HOST_COMPILER"
    else
      cuda="$common;ignore_options=;extra_files_to_hash="
    fi
    echo "-DCMAKE_C_COMPILER_LAUNCHER=$common;ignore_options=;extra_files_to_hash="
    echo "-DCMAKE_CXX_COMPILER_LAUNCHER=$common;ignore_options=;extra_files_to_hash="
    echo "-DCMAKE_CUDA_COMPILER_LAUNCHER=$cuda"
    ;;
  stats)
    "$TOOL" --dir "$CACHE_DIR" --show-stats -v
    ;;
  log-stats)
    CCACHE_STATSLOG=$LOG "$TOOL" --dir "$CACHE_DIR" --show-log-stats
    ;;
esac

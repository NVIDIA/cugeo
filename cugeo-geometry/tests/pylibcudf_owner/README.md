<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Public producer allocation regression

Run [run.py](run.py) through the library's `tools/gpu_run`, with the test group
installed. [The packaging contract](../../tools/pylibcudf/README.md) gives the
build, installation and qualification commands. The runner compiles its small
C++ helpers using `CXX` (default `c++`), CPython development headers and the public
Arrow C ABI header shipped with pyarrow. It requires Linux glibc, a C++17 compiler,
CPython 3.12, the pinned RAPIDS/CUDA packages and a compatible NVIDIA GPU.

`allocwatch.cpp` observes malloc/free identities and supplies positive C++
new/delete controls. `bridge.cpp` moves the producer's public Arrow device
record, wraps public child callbacks, and holds the GIL around the real producer
release. It neither interprets nor frees an external private-data layout.
For unconsumed drops it observes the real capsule callback in place, restores
the producer callback and private pointer, and delegates before the public root
is destroyed. It never reads a freed root. The observed loop cycles Table and
Column exports through unconsumed drop, abandonment, foreign-thread release and
consumer rejection after import, one export per iteration. Four Table warmups
are outside the 8/24 watched exports. Table parents release their one public
int64 child; the flat Column has no children. GIL/release violations share the
zero-required stats[5] counter; stats[6] counts noncleared private pointers.
`repro.py` defaults to zero outstanding wrappers; `--expect stock-leak` is an
explicit baseline mode. Both require `--loops 8` or `--loops 24` and an output
JSON path. Each invocation uses a new child process; observations survive a
failed final expectation in that JSON file.

The runner gives each invocation private temporary CUDA, CuPy and Numba cache
directories. An observation failure returns code 70; it cannot count as a
zero-outstanding result.

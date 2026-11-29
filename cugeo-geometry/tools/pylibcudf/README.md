<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# pylibcudf Arrow owner release

The Linux x86_64 and aarch64 test groups select a local source package for pylibcudf
26.10.2 with a two-line owner-release patch. The producer releases its Python
owner and parent Arrow array, clears release and private_data, then deletes
its own wrapper. libcudf 26.10.02, RMM 26.10 and other runtime pins remain stock.
Other platforms select stock pylibcudf and have no qualification of this repair.
Platform support selects a build recipe; each wheel needs its own qualification.

The local package has version `26.10.2+cugeo.arrowowner`. Its tracked
[pyproject.toml](pyproject.toml) supplies static metadata to uv, so fresh-clone
locked docs/dev operations need neither a staged wheel nor CUDA build settings:

```bash
uv run --project cugeo-geometry --locked --only-group docs python -m sphinx --version
uv sync --project cugeo-geometry --locked --only-group dev
```

## Build and install

Run the following from the repository root. Test-group installation invokes
the existing native environment recipe for the pinned compiler and CUDA toolkit,
then builds the producer. It needs micromamba, mamba or conda on PATH and network
access to the pinned public conda packages and source archives. No SDK or cuDF
backend is built to qualify this Python producer:

```bash
export CARGO_BUILD_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=6 MAX_JOBS=6
export UV_CONCURRENT_BUILDS=6 CTEST_JOBS=6 CUGEO_RUNNER_JOB_CPUS=6
export UV_PROJECT_ENVIRONMENT="$PWD/build/dev/producer-python"
uv sync --project cugeo-geometry --locked --all-groups
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

The default compilation target is 89, the producer build's qualified target;
choose another explicitly with CUGEO_PYLIBCUDF_ARCH and qualify that artifact.
For example, set `CUGEO_PYLIBCUDF_ARCH=103` when qualifying an SM 103 build.
The build itself executes no GPU work. It needs Linux x86_64 or aarch64,
network access for the pinned public sources/packages, CPython development
headers and glibc 2.39 or newer. GPU qualification also needs a CUDA 13 capable
NVIDIA GPU and compatible driver. Use a fresh Python environment and an owned
build root. The default build root is build/dev/pylibcudf-source, with a fresh
producer-* attempt for each build. Set CUGEO_PYLIBCUDF_BUILD_ROOT to another owned
location. To reuse an immutable installed pinned toolchain instead of creating
one, set CUGEO_PYLIBCUDF_NATIVE_ENV to its env directory. A missing selected
prefix fails rather than falling back. A supported platform never selects
stock or skips required tests when a selected producer is missing or broken.

When a group needs the producer, uv invokes [backend.py](backend.py), a standard
library-only PEP 517 adapter. Its wheel hook delegates to [build.py](build.py),
the same owner used by the optional
`build_native.sh pylibcudf` step. Without an installed-prefix selection the
adapter calls the existing `env pylibcudf` steps in its own fresh native prefix;
CUGEO_PYLIBCUDF_WHEEL_DIR directs that step's wheel into the same attempt.
That owner verifies the archive and patch,
builds all modules in a fresh `producer-*` attempt, and records the wheel
hash, source/patch identities, commands and environment in `build-receipt.json`.
It reads the installed native toolchain without modifying it. Its fresh builder
installs [build-requirements.txt](build-requirements.txt) with `--require-hashes`.

uv owns dependency resolution, wheel caching and installation. Normal locked
sync/run operations preserve the local source selection without rewriting the
tracked lock. No host-specific wheel hash or remote artifact channel is required.
The [cache keys](https://docs.astral.sh/uv/concepts/cache/#dynamic-metadata) cover
the build recipe, manifest, patch, build pin and explicit toolchain/architecture/
build-root settings. Keep qualified native prefixes immutable. Each newly built
wheel has its own byte identity and needs qualification; equal source does not
promise bitwise equal wheels or qualify every build. Keep its build receipt and
actual loaded-module hashes with its test results.

The build sets the local version and pinned upstream GIT_COMMIT explicitly.
[manifest.json](manifest.json) owns archive, patch and before/after source hashes.
[wheel_paths.py](wheel_paths.py) normalizes all new wheel modules to $ORIGIN;
auditwheel owns extraction, RECORD regeneration and repacking. Empty module sets,
external runtime paths, source drift and bundled RAPIDS runtime libraries fail.
These operations never repair an installed module or bundle another libcudf/RMM.

## Build dependency pin

[build-requirements.in](build-requirements.in) is the exact approved build
closure, including transitive versions. Regenerate its hashed output from the
repository root with the existing uv compiler:

```bash
uv pip compile cugeo-geometry/tools/pylibcudf/build-requirements.in --generate-hashes --python-version 3.12 --output-file cugeo-geometry/tools/pylibcudf/build-requirements.txt
```

The generated pin installs only these versions. Runtime dependencies belong to
cugeo-geometry/uv.lock. The adapter has no bootstrap package requirements: uv
reads the static PEP 621 metadata directly. All external compilation dependencies
are installed through the hash-checked build pin when a wheel is needed.

## Qualification

Run [the allocation regression](../../tests/pylibcudf_owner/README.md) through
GPU admission after installation:

```bash
cugeo-geometry/tools/gpu_run --timeout 180 -- uv run --project cugeo-geometry --locked --group test python cugeo-geometry/tests/pylibcudf_owner/run.py --loops 8 --output build/producer-8.json
cugeo-geometry/tools/gpu_run --timeout 180 -- uv run --project cugeo-geometry --locked --group test python cugeo-geometry/tests/pylibcudf_owner/run.py --loops 24 --output build/producer-24.json
```

The existing python-api suite registers both cases on Linux x86_64 and aarch64
with GPU testing enabled. Other platforms explicitly skip the
repair regression; explicit stock reproduction remains available with
`--expect stock-leak`. A missing or broken producer on either supported platform fails.

Each observed loop makes one real Table or Column export. Four Table warmups
precede observation. The observed 8/24 exports cycle equally through both
producers and unconsumed capsule drop, consumer abandonment, foreign-thread
release and consumer rejection after import. Allocation identity, public roots,
parent children, Python references and GIL-held callbacks must balance exactly.
The private-data address is only an opaque watch key. Only the producer frees
its wrapper; no external layout is read or freed by cuGeo.

The bridge acquires the GIL around upstream release. The repair itself adds no
GIL guarantee to arbitrary callers. This bounded qualification precedes
interpreter finalization and does not establish full dataframe registration,
stream/resource/device combinations or sanitizer cleanliness. The separate
pinned-host-pool process-exit report is neither repaired nor suppressed here.

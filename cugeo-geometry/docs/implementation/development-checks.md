<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run development checks

Run these checks from `cugeo-geometry/` in a clone when you change the geometry
library. The Python qualification and Rust workspace checks need no GPU. Live
tests also need the native libraries, a GPU and the data named below.

## Check Python and Rust

Install [uv](https://docs.astral.sh/uv/) and the Rust toolchain selected by
[rust-toolchain.toml](../../rust-toolchain.toml). The Python package builds a Rust extension and SQL
parser bindings, so the first `uv sync` also needs a C compiler and libclang.
On Linux x86_64 and aarch64, the test group builds the patched pylibcudf producer from its
tracked local source package. Follow the
[producer bootstrap requirements](../../tools/pylibcudf/README.md) when
installing that group; its build adapter runs the pinned environment bootstrap.
Locked docs/dev-only operations need no staged wheel or
CUDA build settings. Normal sync preserves the local producer selection and
the other stock runtime pins.

Install the project environment, including its test groups:

```bash
uv sync --all-groups
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Run the Python qualification and documentation suites, formatting, lint and
Rust workspace tests:

```bash
uv run --group test --group mutation python -m unittest discover -s tests/qualification -v
uv run --group test python -m unittest discover -s tests/documentation -v
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --all-targets --locked
```

The workspace commands check default features. After changing a
`cugeo-geometry-execution` feature, run its [feature-combination checks](../../crates/execution/README.md#check-every-feature-combination) too.
If the SQL parser build cannot find C compiler headers, see the
[SQL frontend build note](../../crates/sql/README.md).

If qualification fails because the selected Python lacks
`fcntl.F_SEAL_WRITE` or its SQLite rejects `UPDATE ... LIMIT`, select an
installed Python 3.12 before syncing, for example:

```bash
UV_PYTHON=/usr/bin/python3.12 uv sync --all-groups
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## Install the hook

Install the tracked pre-commit hook once per clone; the setting also applies to
its worktrees:

```bash
git config core.hooksPath .githooks
```

A commit first adds NVIDIA's SPDX header to each staged source file that lacks it
and stages the result; a staged file that also has unstaged changes fails the
commit with the command that fixes it. The commit then runs the generator checks
selected by its staged files. Those checks read the Git index, do not rewrite
files and need no GPU or CUDA build. It needs
`uv`, Python 3.12 or newer, and the project's `dev` dependency group. The
[hook contract](../../tools/AGENTS.md#pre-commit-hook) describes its selection
and commands. The merge gate runs the same checks even when a clone has no hook
installed.

## Run live tests

`cargo test` reports tests marked `#[ignore = "live: ..."]` as ignored. To
execute the live Rust tests, build the native libraries as described in the
[cuDF backend build guide](../../backends/cudf/README.md#build-from-a-fresh-clone)
and provide SpatialBench SF1 data. The build directory must contain
`cugeo-geometry-cudf-build` and `cugeo-geometry-cuda-sdk`; `tools/build_native.sh` produces
that layout under `build/native`:

```bash
uv run python tools/live_tests.py --build-dir build/native --sf1 <sf1-dir>
```

Native builds that load libcudf and RMM need CMake 4.0 or newer. The native
build script uses the CMake in its locked environment; the component READMEs
give the requirements for builds by hand.

The runner admits its GPU work through `tools/gpu_run` and reports passes,
failures and skips. Each native component gives its own build and test recipe:
[CUDA SDK](../../backends/cuda/README.md),
[cuDF backend](../../backends/cudf/README.md) and
[spatial metadata](../../common/metadata/README.md).

For any direct GPU command on a shared machine, use
[tools/gpu_run](../../tools/gpu_run) to acquire a device slot. It waits while the requested
slot is occupied. An exclusive benchmark request can be refused while a merge
gate holds the device. The [GPU admission rules](../../tools/AGENTS.md#kinds-of-tool)
cover slots, refusals and the shared lock directory; keep that directory in
place while jobs run.

## Check the stored PostgreSQL and PostGIS answers

The expected values of the oracle fixtures are the answers of the pinned PostgreSQL and PostGIS
environment of [tests/fixtures/reference-environment.json](../../tests/fixtures/reference-environment.json), captured outside the repository and
stored with a manifest. No tool or test runs the service. Check every manifest and each generator's
stored answers with no service, network or Docker:

```bash
uv run python tools/oracle_manifest.py verify
uv run python tools/<generator>.py check
```

`verify` fails when a stored file differs from the sha256 its manifest records or a recorded PostGIS
identity differs from the pin. A generator's `check` also fails when the capture SQL it renders differs
from the manifest. The [stored oracle values](../../tools/AGENTS.md#stored-oracle-values)
describe what a manifest records.

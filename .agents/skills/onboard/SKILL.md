---
name: onboard
description: Interactively build, install and smoke-check selected cuGeo libraries and interfaces for a first-time local user. Use for cuGeo setup and onboarding, including prerequisite diagnosis.
---

# Onboard to cuGeo

Take the user from their intended use to an installed local interface and a
small checked example. Find the repository root from this skill's location.
Run each command from the directory its recipe specifies. Read the root
[AGENTS.md](../../../AGENTS.md) and [README](../../../README.md), then each
selected library's AGENTS.md, README and recipes below. Current library
recipes own versions, flags and supported configurations.

## Choose the installation

Ask only for choices the conversation has not supplied, in small groups:

- What task: vector geometry queries, coordinate transformations, raster
  reading/processing, or a combination?
- Which interfaces: Geometry Python SQL, dataframes, `cugeo-geometry-query` or C/C++ SDK;
  Proj Python, C/C++ or OpenUSD; Raster Python, Rust or C/C++?
- Host or GPU execution where supported? For Raster, ask which formats/codecs,
  GPU reads/writes, reprojection, RPC orthorectification, Sentinel-2 processing
  and optional integrations are needed. Ask about Proj grids and OpenUSD only
  when relevant. Check the actual input profile in the capability matrix.
- Which environment and install location should the application use? Inspect
  existing virtual environments, native-library selections and build trees.
  Offer a fresh private environment/prefix if reuse would change an existing one.

Explain choices in the user's task vocabulary. Geometry queries require a
GPU; its standalone SDK needs neither libcudf nor Python. Proj and Raster
support host builds. Raster requires Proj even on the host; CUDA Raster needs
a CUDA Proj payload. Geometry's stock native builder also builds Proj. Include
these dependencies even when the user named only one package. Proj has no
documented Rust consumer installation/check recipe; explain that gap if asked.

## Inspect the machine

Use read-only probes. An unavailable command or failed probe leaves a fact
unknown; never count it as a passed prerequisite. Inspect the selected route:

- OS, CPU architecture and Linux glibc: `uname -srm`, `ldd --version`.
- GPU visibility, driver, compute capability, free/total memory and current use:
  `nvidia-smi` and
  `nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total,memory.free,utilization.gpu --format=csv`.
  If fields are unsupported, query supported fields and use a documented CUDA
  device probe for the rest. Respect device visibility settings.
- Toolkit/compiler actually selected: `nvcc --version`, `CUDACXX`, `CUDA_HOME`
  and recipe-specific selection. The CUDA version in `nvidia-smi` describes
  driver capability, not an installed toolkit.
- CPU quota, RAM and free disk at build, cache and install destinations:
  `nproc`, `free -h`, `df -h`, and container/cgroup limits where applicable.
  Bound parallelism by available memory and the recipe's resource estimates.
- Relevant tool versions: `uv`, selected Python, rustup and the library-pinned
  Rust/Cargo, C/C++ compiler, `ar`, CMake/Ninja, libclang for Geometry query
  bindings, and conda/mamba for its stock backend.
- PROJ, database and matching libtiff development files for Proj/Raster and
  Geometry's stock builder, including `pkg-config` discovery or the documented
  `PROJ_LIB_DIR` override; chosen CUDA SDK headers, libraries and grids.
  Inspect Python distributions with the chosen interpreter without installing
  into it. Check package/lock availability for the CPU
  architecture and whether downloads are reachable or cached. Never print
  credentials or environment secrets.

Compare findings with the recipes, including driver/toolkit compatibility and
compute targets. Geometry's SDK requires SM 80 or newer; Proj's
[CUDA contract](../../../cugeo-proj/config/cuda-build-contract.json) and
Raster's [production contract](../../../cugeo-raster/config/production-build.txt)
own their targets. Never infer support from a device name. Geometry's stock
builder supplies an isolated toolkit; missing system `nvcc` alone does not
block it. A GPU visible in `nvidia-smi` still needs an execution check.

For each missing/incompatible prerequisite, name the affected interface and
next action: select a compatible installed toolkit, supply a documented
SDK/database path, free disk, reduce jobs, or ask the administrator to provision
a system component. Do not install drivers, change system settings or replace
installations silently. Request approval where the action/environment change
requires it; prior authorization applies. Offer a documented host route when
available, but wait for the user's choice before replacing a requested GPU
route. Without a usable GPU, distinguish compile-only success from unchecked
GPU execution. Continue independent selected host work.

## Build and install

Present interfaces, features, dependencies, destinations, downloads and
resource needs. Point out the selected recipe's external-materials notice
and its license-review responsibility before retrieving those materials. Honor
existing authorization; ask before actions outside it, including changes to
existing environments. The notice does not itself require a separate approval
for every download or build. System-wide driver/toolkit installation and
performance tuning are outside this workflow. Resolve prerequisites before the
affected build. Read and follow the selected sources, using their documented
options and the native-rebuild handling below:

| Selection | Build/install authority | Small check and further reading |
| --- | --- | --- |
| Geometry Python SQL/dataframes | [Installation](../../../cugeo-geometry/docs/site/guide/how-to/install-geometry-for-the-interface-you-use.md), [first SQL join](../../../cugeo-geometry/docs/site/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.md), [first dataframe query](../../../cugeo-geometry/docs/site/guide/tutorial/count-observations-by-region-in-one-deferred-query.md), [stock backend](../../../cugeo-geometry/backends/cudf/README.md) | For SQL, run the tutorial's row and ordering assertions. For dataframes, compare all rows with the tutorial's expected output. [Troubleshooting](../../../cugeo-geometry/docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md) |
| Geometry CLI | Stock backend above, [cugeo-geometry-query](../../../cugeo-geometry/docs/site/guide/how-to/run-sql-with-cugeo-geometry-query.md), [execution README](../../../cugeo-geometry/crates/execution/README.md) | Run the guide's spatial query against included files and verify the documented result. |
| Geometry C/C++ SDK | [SDK README](../../../cugeo-geometry/backends/cuda/README.md), [build guide](../../../cugeo-geometry/docs/site/guide/how-to/build-and-link-the-geometry-sdk.md) | Follow installed-client recipe; select `installed_c11` / `installed_cpp17` for requested languages. |
| Proj Python | [README](../../../cugeo-proj/README.md#build-it), [packaging](../../../cugeo-proj/docs/packaging.md) | Host: `examples/cpu.py`, also assert coordinates/status against runtime PROJ using the comparison in [device.py](../../../cugeo-proj/examples/device.py). GPU: run `examples/device.py`, which asserts PROJ agreement. [First transform](../../../cugeo-proj/docs/guide/tutorial/project-survey-points-onto-a-utm-map.md), [setup errors](../../../cugeo-proj/docs/guide/how-to/install-proj-for-your-cuda-version.md), [refused transforms](../../../cugeo-proj/docs/guide/how-to/diagnose-a-refused-transform-or-failed-coordinate.md) |
| Proj C / C++ | [Contributing](../../../cugeo-proj/CONTRIBUTING.md), [native installation](../../../cugeo-proj/docs/cpp-api.md) | Select a small example/client per interface, compile/link against the installed prefix and check coordinates/status against runtime PROJ. |
| Proj OpenUSD | [Adapter build/examples](../../../cugeo-proj/docs/usd-adapter.md) | Run the smallest installed-adapter example with its USD dependencies. |
| Raster Python | [README](../../../cugeo-raster/README.md#requirements-and-installation), [installation](../../../cugeo-raster/docs/how-to/install.md), production contract above | For a host read, compare the README's portable TIFF window with the corresponding pixels from the [fixture oracle](../../../cugeo-raster/tests/data/portable_tiff/oracle_u16_c3.bip), following the layout in the [portable TIFF tests](../../../cugeo-raster/tests/portable_tiff.rs). For a GPU read, run the [first read tutorial](../../../cugeo-raster/docs/tutorials/first-read.md) or a bounded check from [development checks](../../../cugeo-raster/docs/development.md). [Capabilities](../../../cugeo-raster/docs/capabilities.md), [read guide](../../../cugeo-raster/docs/how-to/read.md) |
| Raster Rust / C / C++ | [Development](../../../cugeo-raster/docs/development.md), [installed C++ client](../../../cugeo-raster/docs/cpp-api.md), [C ABI](../../../cugeo-raster/docs/api-contract.md) | Select a bounded installed example/client per interface; check pixels/status against its stored fixture oracle. |

Preserve environments unless the user chooses to change them. Use fresh,
unused paths for new environments, Cargo targets, CMake trees and install
prefixes; do not delete a directory to make a recipe fit. Geometry offers
`--prefix`; uv supports `UV_PROJECT_ENVIRONMENT` for separate project
environments. Use each recipe's documented overrides. Invoke the selected
interpreter/environment explicitly and record commands. Do not edit shell
startup files automatically; supply exports in the handoff.

For multiple Python packages, resolve compatible Python/CUDA dependencies
before installation. A shared namespace does not require a shared environment:
use separate ones if documented constraints conflict and explain usage.
From the repository root, install Raster's Proj from this checkout and verify it with
`uv run tools/proj_install.py check PYTHON`, following the
[dependent-project recipe](../../../cugeo-proj/docs/packaging.md#build-a-dependent-project-from-the-checkout).
Leave `CUGEO_PROJ_LIBRARY` and `CUGEO_GEOMETRY_CUDF_LIBRARY` unset while building and
running Raster Python so it uses its installed Proj payload. Use per-command
environments or separate shells to preserve exports required by Geometry or
native C/C++ recipes. Verify resolved Python and native-library origins for
each interface.

Python CUDA extras can supply dependencies without enabling native features.
Follow Proj's explicit CUDA build selection and Raster's
`CUGEO_RASTER_BUILD_*` switches and SDK roots. CuPy does not turn a host wheel
into a GPU build. Never silently drop a selected feature after build failure.

When native feature switches, CUDA major, architectures or toolkit selection
change, force a rebuild of each affected local package with
`--reinstall-package cugeo-proj` / `--reinstall-package cugeo-raster` on
`uv sync` or `uv pip install`. For Raster, a fresh environment alone does not prevent uv
from reusing a cached host wheel. Check Proj's `Transformer.explain()` field
`cuda_source_digest` against `"not-built"` and Raster's
`diagnostics.capabilities()` against the requested native features before
smoke execution. A mismatch is a failed installation; rebuild it rather than
calling the GPU check passed or treating a missing compiled feature as a
missing device. These payload checks do not replace execution checks.

## Check and hand off

Run one small representative operation per requested interface and optional
capability, using installed artifacts and their actual interpreter/loader
paths. Avoid source-tree import shadowing. Read the selected example/test
first. Assert results against the existing independent oracle or documented
expected output. Imports and compiled capability flags are not execution
checks. Do not run a full gate, qualification suite or benchmark.

On a shared GPU machine, follow the library's admission instructions and
the [GPU admission guide](../../../cugeo-geometry/docs/implementation/development-checks.md).
Use [`gpu_run`](../../../cugeo-geometry/tools/gpu_run) for direct example runs
that require a slot. A recipe that acquires its own slot should run directly.
If admission, the device, or resources are unavailable, report the affected
check as skipped. Confirm execution on the selected GPU
and synchronize before checking outputs; inspect statuses/receipts where
provided. Proj NumPy input uses the host path; its device example establishes
GPU execution.

Build/assertion failures are failures; unavailable or unrun checks are skips
with reasons. Record nonzero exits and test-reported skips separately even if
the command exits zero. Retain failure logs, give the next diagnostic from the
relevant guide and continue independent checks. Do not report onboarding
complete while any requested interface remains failed or unchecked.

Report source revision; installed libraries/interfaces/features; environment,
interpreter and native paths; relevant device/driver/toolkit/compiler identities;
exact install and smoke commands; and pass/fail/skip with reasons per check.
Provide commands/exports for a fresh shell and links to the selected tutorials
and troubleshooting guides above. State remaining prerequisites, unverified
capabilities and next actions. Never claim GPU success without execution.

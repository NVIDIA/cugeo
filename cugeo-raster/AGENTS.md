# cuGeo raster contributor guide

Read the [repository guide](../AGENTS.md) and the
[README](README.md). cugeo-raster owns raster I/O, raster processing and
terrain.

GDAL defines the reference pixel values, georeferencing, metadata, nodata and
error behavior, not the algorithms. Rasterio defines the familiar shape of
the ordinary Python API. Neither is a runtime fallback. The JPEG 2000 and F1
fixture generators pin GDAL 3.8.4; consult each fixture's manifest for its
oracle and provenance.

## Architecture

The [architecture overview](docs/architecture.md) describes source ownership,
operation lifetimes and route selection. The Rust core owns raster semantics;
the public Rust API exposes it directly. The C ABI in `src/ffi` and
`include/cugeo/raster/raster.h` is the boundary for the C++ facade and Python
bindings. Coordinate operations belong to cugeo-proj and use its C ABI in every build; `src/proj_abi.rs` declares that boundary.

Keep the ordinary Python API Rasterio-familiar and NumPy and CuPy friendly;
the Rust, C and C++ interfaces are explicit and cugeo-raster-specific.
Prefer caller-owned CuPy output and keep pixels on the device through decode,
affine work and orthorectification wherever the path permits. Report hidden
copies, fallbacks, synchronization and unsupported behavior in receipts.
Promote no backend from an isolated microbenchmark.
[Generalize performance](../AGENTS.md#architecture-rules) covers the
[performance baselines](.agents/skills/cugeo-raster-performance-baselining/SKILL.md). See the
[memory layout reference](docs/memory-layout.md) and
[capability matrix](docs/capabilities.md).

`kernels/cuda` holds CUDA kernels and `kernels/io` holds codec and storage
adapters. `tests` and `python_tests` hold tests; ABI and API snapshots are
under `tests/abi` and `tests/api`. `scripts` holds data generators and
fetchers; `tools` holds checks and test runners. Name scripts in snake_case
and tools in verb-prefixed kebab-case. Keep experiments isolated from builds,
tests, manifests, lanes and benchmarks; give each experiment its own runner
and README.

Preserve fixture provenance and third-party notices. A fixture's generator,
where one exists, owns its manifest; follow the
[fixture manifest guide](tests/data/FIXTURE_MANIFEST.md). The JPEG 2000
manifest pins [the fixture licence record](tests/data/README.md), whose
instructions may use retired paths. Use the
[development checks](docs/development.md) for current commands.

## Array interfaces

Follow the [raster array contract](docs/array-contract.md) for imagery axes,
physical storage, file-read allocation, residency, streams, completion, route
restrictions and caller alias obligations. It governs the required behavior;
the memory layout reference describes delivered behavior. Apply the root
[interface-change rule](../AGENTS.md#architecture-rules) to affected interfaces
and callers. Keep runtime references accurate about delivered behavior; the
contract distinguishes its requirements from implementation gaps.

## Skills

The [repository guide](../AGENTS.md#skills) lists the shared skills and
raster extensions. Also use these raster skills when their scope applies:

- [CUDA writing](.agents/skills/cugeo-raster-cuda-writing/SKILL.md) for kernels,
  CUDA-facing Rust and C ABI code, streams, layouts and dispatch.
- [Accelerated I/O](.agents/skills/cugeo-raster-accelerated-io/SKILL.md) for
  codecs, TIFF/COG, JPEG 2000 and GPUDirect Storage.
- [New GPU path](.agents/skills/cugeo-raster-new-gpu-path/SKILL.md) for a new
  GPU operation or backend end to end.
- [GPU optimizer](.agents/skills/cugeo-raster-gpu-optimizer/SKILL.md) for
  profiling and optimization.
- [Performance baselining](.agents/skills/cugeo-raster-performance-baselining/SKILL.md)
  for benchmarks, baselines and performance comparisons.

## Toolchain floor

- Rust 1.85.1; Python 3.11 and NumPy 2; CMake 3.24.
- C11, C++17, the C++20 facade and CUDA C++17. A CUDA toolkit is needed for
  the `cuda` feature; no file pins its version.
- The [production build contract](config/production-build.txt) owns features,
  library placement and default CUDA architectures;
  `tools/check-build-contract.py` checks the build against it. The
  [README](README.md#requirements-and-installation) lists optional NVIDIA
  library requirements.
- The host lane, `tools/test-abi.sh` and `tools/test-api-surface.sh` honor
  `PYTHON`, defaulting to `python3` on `PATH`. Other lanes use `python3` on
  `PATH` where they invoke Python; the lanes do not select a uv environment.
  Direct lane invocations need NumPy, `jsonschema`, `packaging`,
  `affine>=3.0.1,<3.1` and GDAL 3.8.4 Python bindings (`osgeo`). Host
  qualification uses exactly affine 3.0.1. The packaging lane also needs
  setuptools 68, wheel and pip; the namespace-package test needs `uv` on `PATH`.
- `tools/test-merge-host.sh` needs `uv` and a base `PYTHON` with `jsonschema`,
  `packaging` and a usable GDAL 3.8.4/NumPy pair, including `gdal_array`.
  NumPy must satisfy the range in `pyproject.toml`. The runner rebuilds a
  private venv under its build directory and installs the hash-pinned runtime
  closure exported from `uv.lock`, excluding NumPy and the local cugeo-proj
  package. It builds the shared host native service and installs its Python
  package in that private environment. A `.pth` file retains the
  base interpreter's import paths, including packages of a base venv. The
  runner checks unchanged GDAL/NumPy origins and array I/O, and private affine
  3.0.1, before running the host lane. It records both interpreters and the
  exported requirements under `raster-host-evidence`; it installs nothing
  into the base environment.

`tools/test-merge-gpu.sh BUILD LOGS` requires caller-held GPU admission and a
base `PYTHON` with the host GDAL/NumPy prerequisites above. It builds its own
CUDA PROJ and Raster targets and private Python environment. Use a fresh LOGS
path; failed and partial evidence is retained. Compute capability selects the
CUDA target; the merge selection requires nvTIFF, real device work and GDAL.
`CUGEO_RASTER_RASTERIO_PYTHON` selects the source-built reference of the
qualification contract; its CI owner checks the build receipt. Native and
GDAL reopen checks use the delegate's private interpreter.

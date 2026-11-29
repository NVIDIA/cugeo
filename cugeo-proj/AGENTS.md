# cuGeo proj contributor guide

Read the [repository guide](../AGENTS.md) and [README](README.md) with this
guide. Paths below are relative to `cugeo-proj/`.

## Reference and ownership

PROJ selects the host operation and defines the reference results. The linked
runtime PROJ is the oracle for a run. Some profiles require PROJ 9.8.0 or
newer; GPU harnesses report those profiles as `UNTESTED` with an older runtime.

[`registry/operations.json`](registry/operations.json) is the canonical
operation catalog. Read the affected operation's contract before changing it.
The [architecture](docs/architecture.md) describes selection, execution,
parameter layout and module ownership. The optional OpenUSD adapter has a
[separate build](docs/usd-adapter.md) and remains separate from the core package.

## Contracts

- Keep CRS, direction, profile and variant selection explicit. Select CUDA
  kernels by the operation's requirements and hardware. Preserve the selected
  operation and its contract; do not silently substitute another operation or
  fall back to the CPU.
- Native buffers and calculations use FP64. Expected-success rows have a
  maximum horizontal error of one micrometre against the selected runtime PROJ
  operation, except fixed WGS84 UTM forward rows beyond `1e8` metres of
  northing. Respect the operation's acceptance bounds; see
  [coordinate acceptance](docs/operations.md#coordinate-acceptance-and-numerical-agreement).
- Native CUDA enqueue uses the caller's stream and does not allocate, compile,
  transfer coordinates, access files or the network, or synchronize the host.
  Preserve context checks, supported graph capture, workspace exclusivity,
  completion and borrowed lifetimes. The Python convenience adapter may
  allocate and copy before native enqueue; see
  [asynchronous execution](docs/guide/how-to/overlap-transforms-with-other-cuda-work.md).
- Preserve supported strided, sliced, structure-of-arrays, array-of-structures
  and exact in-place layouts, validity bits, row statuses and quiet-NaN failed
  outputs. Test status and validity separately from coordinate tolerance.
- Use typed CUDA parameters and named packers. Generate shared wire definitions
  from [`registry/cuda_argument_layouts.json`](registry/cuda_argument_layouts.json);
  keep the wire layout unchanged in a typing-only refactor.
- Keep one CUDA build contract in
  [`config/cuda-build-contract.json`](config/cuda-build-contract.json). Generate
  capability files from the registry and generator inputs, not by hand.
- [Generalize performance](../AGENTS.md#architecture-rules) covers the
  [performance baselines](.agents/skills/performance-baselining/SKILL.md).

## Toolchain and validation

The toolchain floor is Rust 1.85.1, Python 3.11, PROJ 9.4, and libtiff 4.5.1
or newer matching PROJ's libtiff. Native CMake packaging requires CMake 3.24.
The Python CUDA packaging lanes use CUDA 12 or 13; the `sm_100` target requires
CUDA 12.8 or newer. See [README](README.md) and
[contributing](CONTRIBUTING.md) for setup and overrides.

Run the applicable host, generated-file, Python and native checks in
[contributing](CONTRIBUTING.md#routine-development-checks). Use a clean
out-of-tree Cargo target directory for Rust acceptance tests. For CUDA-sensitive
changes, run the GPU and relevant independent-oracle checks, Compute Sanitizer,
and compiled-resource inspection when hardware is available. For OpenUSD
changes, run the applicable clean CMake, CTest and asset checks when its
dependencies are available. Report unavailable and skipped lanes as untested.

Retain optimizations only after correctness-eligible A/B measurement. Record
the source, device, driver, toolkit, compiler, corpus and output identity for
development evidence. Follow the
[evidence lifecycle](evidence/README.md); a build or local record does not
establish release qualification. Create version bumps, tags, release directories,
release packages or publications only when requested.

## Skills

Load the applicable shared skill and its extension as directed by the
[repository guide](../AGENTS.md#skills):

- [gpu-code-review](.agents/skills/gpu-code-review/SKILL.md)
- [precision-validation](.agents/skills/precision-validation/SKILL.md)
- [cugeo-proj-issue-writing](.agents/skills/cugeo-proj-issue-writing/SKILL.md)

Also use these cugeo-proj skills when their descriptions apply:

- [cuda-writing](.agents/skills/cuda-writing/SKILL.md)
- [cuda-optimizer](.agents/skills/cuda-optimizer/SKILL.md)
- [operation-implementation](.agents/skills/operation-implementation/SKILL.md)
- [performance-baselining](.agents/skills/performance-baselining/SKILL.md)

# spatial-cuda

`spatial-cuda` is the standalone CUDA spatial SDK. It owns the public C ABI
and C++ wrapper, GPU spatial computation, geometry import and export, indexes,
device resources, operation contracts, build identity and Rust SDK binding.
It builds without the parent checkout, Rust, Python, SQL or cuDF.

SQL meaning and planning belong to the Rust crates; relational operators
belong to the host engine and its adapter. A host supplies any process-level
device pool through `scuda_device_allocator`.

Build, install, dependencies, installed clients, identity and image residency
are in the [README](README.md). [Where things go](../../docs/implementation/where-things-go.md#cugeo-geometry-cuda)
maps source, tests, fixtures and tools.

Before changing GPU algorithms, device passes, CCCL calls, memory, streams,
predicates, indexes or constructive geometry, load
[cugeo-geometry-gpu-engineering](../../.agents/skills/cugeo-geometry-gpu-engineering/SKILL.md).

Paths below are relative to this directory unless stated otherwise. Commands
using `tools/` run from `cugeo-geometry/`.

## Rules

- **Contract first.** Write the operation contract in `contracts/` before the
  kernels. State results, row identity and multiplicity, NULL and EMPTY,
  exactness, order, errors and differences from the reference. Contracts
  install with the SDK and enter its identity.
- **Capabilities.** Keep `scuda_capabilities` consistent with its public
  contract and capability tests. Update `contracts/capabilities.json` when its
  described capabilities change.
- **Installed interfaces.** An adapter requires an SDK interface through
  `find_package(spatial_cuda ... COMPONENTS <capability>)`, not by inspecting
  headers. Add a capability and witness to `cmake/InstalledInterface.cmake`,
  its README table row and the adapter requirement together.
- **ABI boundary.** Update headers, `cmake/exports.map`,
  `tests/sdk/abi_contracts.c`, `cmake/abi_probe.c`, the Rust binding, examples
  and affected callers together. The Rust binding's build generates its
  mirror and layout test from the headers; add an entry-point alias to
  `tools/abi_model.py` for a new entry point. An enumeration follows a typedef
  of its narrowest suitable fixed-width carrier, used by its fields and
  parameters; the generator does not check that choice. Update both status
  class tables for a new status.
- **Headers and errors.** The core `include/spatial_cuda/api.h` uses only
  `<stdint.h>`; CUDA types belong in the CUDA interop headers, and public
  headers include no CCCL. Exceptions stop at the C ABI and provider table.
  Report resource limits as `SCUDA_CAPACITY` and capability gaps as
  `SCUDA_UNSUPPORTED`; see [status classes](contracts/status-classes.toml).
  SDK descriptors start with size and use `SCUDA_STRUCT_INIT` or
  `spatial_cuda::descriptor<T>()`. Each compiled owner compares its generated
  `SCUDA_CONTRACT_DIGEST` with `scuda_contract_digest()` before interpreting
  SDK descriptors and passes its expectation to `scuda_context_create`.
- **Validity.** `SCUDA_ASSURANCE_VALID` requires a validity check or a
  declaration the caller owns; decoding or a family check is insufficient.
  See [validity](contracts/validity.md).
- **Streams and lifetime.** Respect the producer-stream ordering and context
  restoration contracts in `include/spatial_cuda/cuda_interop/common.h`.
  Device leases and result pages remain valid past release of their originating
  handles until successful blocking lease release; see
  `include/spatial_cuda/cuda_interop/leases.h`.
- **Allocation.** Geometry, indexes, results, pages and scratch use the
  context allocator path and are charged to it; see
  [allocation accounting](contracts/allocation-accounting.md).
- **Resident images.** Link shared images with `-z nodelete` and load them
  with `RTLD_NODELETE`; see the README's image residency section.
- **Layers.** `src/api/` is the public boundary; `src/providers/` validates,
  sequences and publishes, while kernels live in the device and geometry
  directories. Follow `engine-layers.toml` and the
  [geometry engine architecture](architecture.md):
  engine files include their own or lower layers, operations do not include
  other operations, and the exception list only shrinks. Add or remove an
  engine file's row in the architecture's `Layer | File | Owns` map. After
  an include change or an engine file addition, deletion or move, run
  `uv run python tools/engine_layers.py --write-doc` and commit the generated
  include edges.
- **Architectures.** `SPATIAL_CUDA_ARCHITECTURES` selects compile targets;
  correctness on a target requires running tests on that hardware.

## Tests

Register tests and examples with `spatial_cuda_add_test`
(`cmake/TestRegistration.cmake`), which builds the executable and registers its
entries, sanitizer runs and cases included, with `LABELS` (`gpu` or `host`
first, then the area), `TIMEOUT`, and `RUN_SERIAL` for device-heavy tests.
An SDK test registers in `tests/sdk/<test>.cmake`, named for its source or, for
a source elsewhere, its executable; an SDK example in
`tests/sdk/examples/<example>.cmake`; an index test in `tests/index/<test>.cmake`.
One file holds every call for one executable and runs in a scope of its own.
Other tests register in the matching `cmake/<Area>Targets.cmake`. Configure
fails on a registration file that executes no `spatial_cuda_add_test` call
(`spatial_cuda_registration_skipped` states a platform, or a build outside the
cugeo-geometry project (`SPATIAL_CUDA_GEOMETRY_PROJECT`), that registers nothing)
and on a `.c`, `.cpp` or `.cu` file under `tests/sdk` or `tests/index` (with
tests) or `examples` (with examples) that no target of the build compiles;
`CMakeLists.txt` lists the exempt sources with their reasons. A source list in
`cmake/SdkTargets.cmake` or `cmake/IndexTargets.cmake` has one source per line,
sorted.

Compile SDK sources once in object libraries with the SDK's build properties
(`spatial_cuda_objects()` in `CMakeLists.txt` makes most of them). Tests of
internal entry points link those objects so they exercise shipped code. A test
that builds another copy states why beside its target and grades against no
reference engine or recorded answers. Proof clients of `src/runtime/query.cu`
(`scuda_preparation_query_target` in `cmake/PreparationTargets.cmake`) link
the objects and reach its internals through `src/runtime/query_internal.h`,
or include `query.cu` with `PRIVATE_QUERY_BUILD` where their target states
why, never when a reference grades them.
Test each engine layer against an independent oracle as described in the
geometry engine architecture. Test public examples against the installed
package in `tests/installed/`.

Reuse `SpatialCUDA::test_support` in `tests/support/`: `StreamGate`,
`next_symbol`, `driver_symbol`, `seam_symbol`, `FakeLeases`, `OwnedLease` and
`pair_digest`.
Register late host-to-device write runs with `spatial_cuda_late_h2d_test`,
which installs with the late-write library's source. Extend these helpers
instead of writing local gates, lease fakes, symbol lookups or copy
interposers. Direct `dlsym` is for lookups that may find nothing.

## Validation gate

This gate applies to every device-owning component; each component adds its
own requirements.

- Start performance work from code that passes its GPU oracles. Run the
  smallest falsifying test first, then the matrix of each touched component.
- Run compute-sanitizer with `--error-exitcode` on small focused fixtures:
  - `memcheck` for kernels, streams, allocators, lifetimes or device memory;
    add `--leak-check full` for allocation and ownership changes.
  - Also run `racecheck` and `synccheck` for shared memory, warp collectives
    or divergent reductions.
  - Run `initcheck` for a new device buffer read by a later pass.
  - Review cross-block acquire and release by reading: racecheck does not
    model it.
  - Use `--report-api-errors no` for tests that deliberately provoke CUDA
    API errors under memcheck.

Register lasting sanitizer runs on every host as `<test>_<tool>` ctests
labelled `sanitizer`. Use `${SPATIAL_CUDA_SANITIZER_COMMAND}`, or
`spatial_cuda_sanitizer_command(<var> MIN_VERSION <version>)` when a minimum
version is needed. Below `SPATIAL_CUDA_SANITIZER_FLOOR` every sanitizer ctest
fails with `SANITIZER VERSION REFUSED`. Only the unavailable-sanitizer stub
and an entry that names an external defect get `SKIP_RETURN_CODE 77`; no
runner entry has a skip regular expression. The runner fails closed on unrecognized output and retries
an attach failure once. A run that a signal ended prints the
backtrace of every thread from the core it left (`cuda-gdb`, which the CI image installs from the
apt repository of its base image, `nvcr.io/nvidia/cuda:13.5.0-base-ubuntu24.04`; the core is deleted), or says why it cannot:
a core_pattern that is not a plain file name (empty, piped to a program, or naming a
directory), a core size limit of 0, no `cuda-gdb` on PATH, or a core `cuda-gdb` cannot read. A core is the run's only
when its executable is the sanitizer, an executable of the sanitizer's install (under the
`compute-sanitizer/` directory beside its `bin/`), or the target; any other core in the shared working
directory is named and left in place. A backtrace `cuda-gdb` ran out of time on is marked truncated.

A sanitizer report or failure reproduced by a minimal program without cuGeo
code, kept outside the repository with its description, is an external defect.
Declare its name, tool, the exit statuses it can end with and its output
signatures with `spatial_cuda_sanitizer_external_defect`, and name it on
affected entries (`EXTERNAL_DEFECTS` of `spatial_cuda_add_test`). An entry
skips only when its own status is a declared one, every signature matches,
every diagnostic is covered by a signature, a benign line or a summary, and
its one summary, of its tool's kind, counts exactly the reports it printed. A
clean run passes; remove the waiver
when the defect is known fixed. See
[`cmake/ComputeSanitizer.cmake`](cmake/ComputeSanitizer.cmake),
[`cmake/run_compute_sanitizer.sh`](cmake/run_compute_sanitizer.sh) and
[`tests/membership/skips/`](../../tests/membership/skips) for
registration, runner behavior and permitted skips.

Use mutable build state for focused and integration work. Create an
append-only attempt only when the
[retained-evidence rules](../../tools/AGENTS.md#retained-evidence) require it;
each retained run gets a new attempt.

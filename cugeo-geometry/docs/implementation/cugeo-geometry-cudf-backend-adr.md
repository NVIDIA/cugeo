<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ADR: Optional libcudf composite backend

Status: accepted and implemented. The native backend executes all twelve
SpatialBench SF1 queries through the public local-file path. Release
qualification, production approval and operational enablement remain open.

Date: 2026-09-14

## Context

The canonical plan represents ordinary relational operations and spatial
operations together. General dataframe execution needs projection,
filtering, attribute gather and joins, grouping, aggregation, and device-table
assembly. Reimplementing that surface inside the spatial kernel library would
duplicate libcudf and couple direct spatial users to the RAPIDS toolchain.

The selected boundary must also preserve the semantic authority of the Rust
frontend, the independently usable spatial SDK, explicit CUDA stream ordering, and
one enforceable query memory policy.

## Decision

### Planning and semantic authority

SQL parsing, catalog binding, type inference, PostgreSQL/PostGIS behavior, canonical
operation meanings, row and field identities, error domains, and capability
admission remain in Rust. The Rust physical planner traverses the admitted canonical
graph and seals an immutable, versioned physical program. Native code validates and
executes that program; libcudf does not reinterpret SQL or define canonical
semantics.

### Native package boundary

General GPU dataframe execution belongs to an optional `cugeo-geometry-cudf` composite
backend. It owns libcudf/RMM tables and implements admitted ordinary scalar,
projection, filtering, attribute gather and joins, grouping, aggregation, and
device-result assembly. It calls cugeo-geometry-cuda through its installed C interface.

`cugeo-geometry-cuda` remains an independently buildable and installable spatial SDK. Its
public headers, translation units, exported ABI, and package dependency closure must
contain no libcudf or RMM headers, symbols, or C++ object layouts. Direct users may
use cugeo-geometry-cuda without installing RAPIDS, the Rust planner, or `cugeo-geometry-cudf`.
The installed library is `libcugeo_geometry_cuda.so`. Each compiled caller compares
`cugeo_geometry_cuda_contract_digest()` with its generated `CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST` before its
first descriptor-based SDK call and passes that expectation to
`cugeo_geometry_cuda_context_create`. Public descriptors carry a structure size; the SDK
checks minimum sizes, bounds, reserved fields and zero extensions. Interface
changes follow the repository's [direct-interface rule](../../../AGENTS.md#architecture-rules).
Relational operations that require libcudf ownership use the composite backend.

### Stream, ownership, and lifetime contract

Each composite execution owns a non-default, nonblocking CUDA stream in the selected
cugeo-geometry-cuda primary context. Every admitted libcudf operation receives that stream
and its explicitly selected device resource. Spatial results are borrowed on the
same stream. Input owners, geometry handles, pair batches, libcudf columns, resource
owners, and spatial leases remain alive until all dependent work completes.

A spatial lease is released only after every consumer has been enqueued and the
lease's stream-completion contract is satisfied. Final device results carry an
event/lease and remain device-resident until explicit export. Host synchronization
is limited to explicit export, bounded semantic or error scalars, required resource
retirement, and documented API completion. Executed profiler evidence, rather than
source inspection alone, must prove that the selected path submits no work to a
default stream.

### Device-memory accounting

The first production accounting model is a composite coordinator over separate
allocators. It establishes one query cap, calculates stage liveness, and admits
fixed, disjoint spatial and relational envelopes before execution. The spatial
envelope uses cugeo-geometry-cuda's context reservation and memory telemetry. The
relational envelope uses a pinned, limiting and tracking RMM resource and charges
upstream reservations, including temporary and persistent state, rather than only
requested output bytes.

Admission includes simultaneous live obligations: external inputs, retained spatial
pair batches and leases, libcudf scratch, groupby state, in-flight batches, and final
results. A reservation failure occurs before work that would exceed the composite
cap. A cugeo-geometry-cuda-backed RMM allocator remains a possible later optimization; it
does not enter the first ABI or weaken the single-cap requirement.

The backend never changes the process-global RMM device resource for an individual
query. Unrelated clients and concurrent composite queries keep their own resources
and streams. Diagnostic executables may install an observer resource only within a
process they exclusively own.

### Pinned-host memory policy

Applications choose when to release KvikIO's available CUDA-pinned POSIX
bounce cache through `cugeo_geometry_cudf_io_pinned_cache_trim`, or Rust's
`NativeQueryBootstrap::trim_io_pinned_cache`. The operation frees only cached
buffers under KvikIO's mutex. Borrowers remain valid, can return later, and
later work can refill the process-wide pool. The ordinal supplies a primary
CUDA context for portable host frees, not a device filter. Bytes are published
only after successful context cleanup; errors leave the output zero and may
follow partial frees. Cleanup failures take precedence over a throwing clear,
and failed driver cleanup can prevent context restoration.

Trimming is an explicit shared-cache policy: it blocks get/put during frees
and may impose replacement allocation costs. Query execution, session close
and context destruction do not invoke it. `cugeo-geometry-query` calls it after its query
and output scope, preserving a primary failure and reporting any secondary
trim failure; a trim-only failure fails the command. Direct library callers
choose their batch boundary. The operation supplies no I/O drain, stream fence,
global completion or durable empty-cache guarantee. An application seeking
clean exit must finish its work and return its buffers before trimming while
CUDA is live. Device reserve, libcudf's default pinned pool and other KvikIO
specializations retain their separate policies and leak-check obligations.

Pinned-host resource configuration is an application bootstrap responsibility. An
embedding application may install or configure the process resource once, before
the first libcudf use, and must keep it alive for all users. `cugeo-geometry-cudf` records
the resulting policy and process-level reservation in its backend identity and
memory telemetry; it does not set environment variables or replace the pinned-host
resource per query.

Pinned-host memory is copy staging for libcudf, not a correctness requirement.
Every context creation wraps libcudf's current process pinned resource in the
backend's fallback, unless it already is one of the backend's fallbacks, so
that a failed pinned-host allocation is served from pageable host memory
instead of failing the query; successful allocations are unchanged, and a
pageable block is freed only after its deallocation stream has completed prior
work. Configure libcudf's pinned pool before the first context: wrapping
obtains, and so creates and freezes, the current resource. A process owner
sets the pool's initial size through the backend
(`cugeo_geometry_cudf_pinned_host_pool_size_set`), which the first context creation applies.
If libcudf's first default-pool reservation fails, the backend configures the
default resource without a pool (`cudf::config_default_pinned_memory_resource`
with size 0) and wraps that, for the rest of the process.
`LIBCUDF_PINNED_POOL_SIZE` overrides both sizes, so with it set a failed
reservation leaves no pinned resource, and context creation fails with
`CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`. A request neither pinned nor pageable memory serves fails the call
with `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`, a resource limit (SQLSTATE 53200).
Pageable blocks are usable from kernels only on devices with
`cudaDevAttrPageableMemoryAccess`, and libcudf hands pinned blocks to kernels
in its tdigest aggregation, and elsewhere when its kernel pinned-copy
threshold is nonzero or its integrated-memory optimization is on. So each
failed pinned allocation is decided by its device (the calling context's, else
the thread's current device): with pageable access every caller is served;
without it, only the backend's own calls are, which run no tdigest
aggregation, and those fail with `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED` while either
libcudf setting is on; any other caller gets libcudf's own failure, as without
the fallback. `cugeo_geometry_cudf_pinned_host_staging_get` reports the process's
counters, including the fallbacks served and the failures; the first fallback
is reported once on stderr, and with `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1` a
`pinned_host_fallback` stage reports the counters at context release.

If the application retains libcudf's default pinned pool, its measured
process-lifetime reservation is a declared process envelope and is not presented as
a query allocation. If an embedding cannot supply or account for a compatible host
policy, the composite backend rejects qualification or initialization for that
configuration. The currently observed default-pool behavior is recorded in the
[local pinned-host note](../reviews/libcudf-issues/pinned-host-pool-process-lifetime.md).

The process device pool's free blocks (its reserve) are, by default, returned to
the device once the process has run no execution on a context that allocates
from the pool for an idle interval of 1 s,
by a library thread, and when a context is destroyed, so queries run back to
back reuse the reserve and an idle long-lived embedding returns what was free
when the release ran. Memory freed after that release stays in the reserve
until the next execution's idle release or a context's destruction. Trimming
at each execution's end instead took about 40% of a back-to-back
point-in-polygon query's wall time on an RTX 6000 Ada (10 ms of 25 ms at 2^24
points), and the next query's time was consistent with it mapping the memory
again.
The trim is not free at all: on an SF1 point-in-polygon query it took about
120 ms, more than the driver's own release at process exit. A process
owner may therefore choose `cugeo_geometry_cudf_device_reserve_policy_set(RETAIN)`; the reserve
then stays for later executions and the driver returns it at exit, while
admission, sizing and the device memory limit still count it as free and the
cugeo-geometry-cuda child and streamed reads still trim it when they need the memory.
`cugeo_geometry_cudf_device_reserve_release` returns it on request under either policy, and
`cugeo_geometry_cudf_device_reserve_get` reports it without returning it: the device does not
count it as free, so a caller that sizes context budgets from the device's free
memory adds it (the local-file query entry points do), or a later query of a
retaining process would be budgeted as if the reserve were gone. Those entry
points read the device's free memory itself through `cugeo_geometry_cudf_device_free_get`,
the reading native admission sizes from, so on an integrated device both
count the page cache the kernel would reclaim. The policy is
process-wide. The local-file CLI retains; library and Python embeddings keep the
default.

### Provider compatibility

At context creation, the composite backend checks the installed SDK's ABI
integer, provider, profile, implementation string and
`CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED` qualification class. It requires the SDK to
report exactly the capability set recorded when cugeo-geometry-cudf was built.
Its physical-program validator rejects record, IR, program and compiler version
mismatches. These checks reject mismatched interfaces and serialized artifacts;
they do not make an older interface available. Qualification of one provider
does not qualify another.

### Dependency and release identity

Every composite artifact binds one exact libcudf/RMM release and one spatial
provider. The identity includes libcudf, RMM, CCCL, cugeo-geometry-cuda/provider, CUDA
runtime and driver compatibility, compiler and C++ ABI, architecture targets, build
flags, source hashes, transitive runtime-library hashes, and every local patch in
application order. Headers and the library must come from the same patched build.

The Phase 0 candidate is based on libcudf/RMM 26.08.00 and its reproducibly retained
dependency closure. This selection is an implementation candidate, not production
approval. Any version, patch set, compiler, architecture, or provider change creates
a new identity and requires qualification appropriate to the affected contracts.
Offline acquisition and reconstruction must be possible from the bound package and
source artifacts.

## Consequences

The Rust planner stays CUDA-free and backend-neutral. `cugeo-geometry-cudf` may evolve with
RAPIDS without expanding cugeo-geometry-cuda's public dependency surface, and alternative
spatial providers can be qualified behind the same boundary. The cost is a separate
native package, explicit cross-library lifetime coordination, conservative initial
memory partitioning, and independent qualification for every complete composite
identity.

This ADR settles the architectural and initial accounting choices requested by
Phase 0. The exact closeout in
`build/cugeo-geometry-cudf-filter-routing/candidate-manifest-3/manifest.json` completes the
feasibility gates for canonical CountRows/CountValid. It excludes arbitrary SUM,
generic lowering, production composite-backend implementation, performance, and
default backend selection.

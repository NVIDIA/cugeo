<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Private request metadata stage

Configure with `-DCUGEO_GEOMETRY_CUDA_BUILD_METADATA_STAGE=ON` and build
`cugeo_geometry_cuda_metadata_stage`. `--contracts` runs the positive/negative contracts;
`--samples 200` emits the fixed workload's 200 individual nanosecond samples per
case as JSON. `workload.json` declares every case and request extent before any
measurement. The fixture refuses other sample counts.

The stage calls the same public-envelope helpers as modern blocking calls,
prepared jobs and cursor creation. For prepared requests it also calls the actual
provider `Prepared` builder, including the real hidden prepared-view getter and
CUDA context invariant. Public jobs run envelope checks at submission and the
retained provider checks in the worker; this fixture composes their metadata work
before allocation or dispatch. It does not alter asynchronous error publication.
The context mutex, actual CUDA Scope and diagnostic/stats/output descriptor
checks are inside each sample. Index maps and radius validity are scanned in full
for the declared 0/1/1024/65536 occurrences; radius payload values are not
semantically evaluated by metadata validation.

Context, geometry and index acquisition, preconstructed request storage,
correctness contracts and one warmup per case are outside the measured calls.
Acquisition and contracts are included in the separately reported `setup_ms`;
the per-case warmup follows that setup. Result/job/cursor allocation, budget
admission, GPU strict-NULL/radius/CRS/empty preflight, kernel readiness, dispatch
and cursor iteration are later stages. Other SDK operations are outside this scope.

The executable compiles the actual runtime source list and inherits its compile
properties, with final PIC code generation matching the shared library. It links
those hidden provider routines directly; no mock getter, new public symbol,
installed validator entry point or provider-vtable method is introduced. The
private executable has its own source/build/binary provenance. These samples
must not be attributed to a call inside a different installed SDK library.

The negative contracts include both map bounds, late invalid radius validity,
byte overflow, inactive spans, future descriptor tails, ABI/flags/operation/order,
wrong resource owner, stale geometry and key versions, invalid empty domains,
prepared view readiness and CUDA context mismatch. All current semantic GPU
conformance suites remain separate evidence.

## Private runtime failure control

With `BUILD_TESTING=ON`, `cugeo_geometry_cuda_private_runtime_fault_binding` compiles
that same actual-runtime closure and the existing SDK fence-fault owner.
Run its merge-tier controls under the library's GPU admission:

```bash
tools/gpu_run --timeout 600 -- ctest --test-dir build/cugeo-geometry-cuda \
  --no-tests=error --output-on-failure \
  -R '^private_runtime_fault_binding(_memcheck|_initcheck)?$'
```

The executable calls the fault controls directly. Native linker wrapping
forwards copies, fences, diagnostics and releases to its compiled runtime;
readiness events and consumer fences forward to the real CUDA driver. The
provider's `ContextWorkspace::download`, checked synchronization and outer
`Drain` run against real Context/Buffer storage. Caller-written words and
Geometry row states check forwarding, retry and final accounting.

Normal and memcheck register the exact temporary D2H destination before holding
the stream ahead of the copy. The host-lifetime observer runs before Buffer
unwind, so an implicit Buffer cleanup fence cannot hide early host destruction.
The outer-Drain control catches its failure before destroying caller-owned
Buffers, which makes release without retirement observable. Initcheck's
`--after-copy` mode holds stream work after the copy and establishes only
pending-work retirement. It does not establish a pending D2H destination.

Wrapping applies to unresolved object references. A call resolved within the
runtime's own translation unit can bypass it; exported executable symbols do
not change that rule. This fixture exercises the separate provider-helper
references and retains a native linker map in the build directory. The controls
and native forwarding header remain package-private and are not installed.

## Private areal unary union

`cugeo_geometry_cuda_private_unary_union` compiles the same actual-runtime closure
with the fence-fault binding (`cugeo_geometry_cuda_private_fence_runtime`) and calls
the provider's `derive_unary_union` (`contracts/areal-unary-union.md`) through
a bridge that establishes its caller precondition and publishes the result
through the SDK's resource owner. It runs the retained unary-union corpus,
mixed and WKB-stored columns (a sparse selection reaches the helper as a
row-mapped operand, and a selected error row there is named by its column
row), layouts, the output's lease lifetime, `scratch_bytes` against the
context's high-water and, with every buffer a dedicated host-allocator
allocation, against the allocator's union of live buffers, a column of
one-leaf Polygon and MultiPolygon rows answered without reaching the cascade
(its entry is observed through a link-time wrap), a refusal at each
device allocation, the same refusals with the context stream held at the
refusal (no device release while it is held) and copy and fence faults at
retirement:

```bash
tools/gpu_run --timeout 1200 -- ctest --test-dir build/cugeo-geometry-cuda \
  --no-tests=error --output-on-failure \
  -R '^private_unary_union(_memcheck|_initcheck)?$'
```

The sanitizer entries pass `--sampled`, which refuses every eighth allocation
position instead of each one; initcheck also passes `--after-copy`.

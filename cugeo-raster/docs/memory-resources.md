<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bounded memory resources and admission

cugeo-raster exposes two deliberately separate controls for accelerated work:

- a `MemoryResource` owns one stream-ordered device or pinned-host allocator;
- a `MemoryAdmission` reserves the planned peak-live bytes for one operation.

The separation is important. An admission lease represents work allowed to
start. Allocations made by that work are charged to its memory resource, so
using one shared ledger for both would count the same bytes twice.

## Resource contract

Every resource is permanently bound to one CUDA context, device ordinal,
residency, power-of-two alignment guarantee, logical hard capacity, and
allocation-record capacity. Allocation and free receive the actual operation
stream independently. SDK initialization streams and stream 0 are accepted;
higher-level operations retain their own stream restrictions.

Native calls reject creator-PID and current-context/device drift before taking
the resource lock or calling CUDA. `creator_pid` reports the native creator,
including when a language wrapper adopts an existing resource. Keep the context
alive until every retained user is released. Raw streams must be live in that
context during each call; CUDA queries cannot safely establish arbitrary raw
handle liveness. A stale or foreign raw stream violates the caller contract.
No constructor installs a process-global allocator or falls back to another
resource.

Allocation readiness is ordered on its supplied stream. Before device use on
another stream, the caller establishes a dependency on that allocation. Before
free, the caller orders every last use before the supplied free stream. The
resource also orders free after allocation readiness. Pinned pool and callback
allocations wait for their owned readiness event before returning, so CPU writes
may start immediately. These waits and failure-cleanup stream drains release the
resource's ledger mutex; other threads can inspect accounting and operate on
independent streams. Backing allocator calls remain serialized and may themselves
block. Reuse waits for completion of the prior free. The resource retains
completion events rather than borrowed SDK stream handles; completed operation
streams may be destroyed
while deferred records remain charged.

Three native resource kinds are available:

| Kind | Backing | Ownership |
| --- | --- | --- |
| CUDA async pool | private `cudaMemPool_t` at the selected device or toolkit-supported host location | cugeo-raster owns and destroys the pool |
| preallocated | first-fit suballocation of one caller allocation | mandatory native retain/release callbacks keep the allocation alive |
| callback | C/C++ allocation and free functions receiving owner, context, device, residency, bytes, alignment, and stream | mandatory native retain/release callbacks keep the adapter alive |

For a preallocated arena, the caller supplies valid backing storage and orders
any backing-allocation readiness dependency before use on each operation
stream. For pinned backing, complete its host-readiness dependencies before CPU
access. A pinned preallocated allocation does not drain its operation stream:
its reusable slot is already host-ready after prior-free reconciliation, subject
to the caller's backing-readiness precondition. Retain/release callbacks preserve
storage lifetime; they do not supply producer dependencies.

The optional Cargo `rmm` feature hosts a native RMM 26.8 adapter behind this
unchanged callback shape. It creates a private `rmm::mr::pool_memory_resource`
over a private CUDA upstream; it never reads or installs RMM's process-global
resource. The build requires an explicit `RMM_ROOT` bundle and verifies RMM
26.8.0 at commit `42d059f127b4a2aef21367930a0491de3a01bfc7`,
rapids-logger 0.2.3, and bundled CCCL 3.4.3. A default build neither discovers
nor links any of them.

RMM's retained `pool_size()` is reported by the separate `RmmResourceInfo` /
`cugeo_raster_rmm_resource_info_v1` provenance query. It is not substituted for
the generic resource's exact requested-byte ledger. The generic logical hard
cap is checked before an RMM call, so its capacity rejection and an upstream
RMM allocation failure remain distinguishable. The private RMM retained-pool
maximum is twice the logical hard cap: one full logical-cap is explicit,
bounded slack for RMM growth granularity and fragmentation. Construction
requires the initial pool size to be no greater than the logical hard cap and
rejects overflow while deriving the physical maximum. This slack admits the
pinned four-unit exact-cap case, but no fixed non-moving pool bound can promise
success under every pathological fragmentation history; such a failure remains
a separately classified backing-allocator rejection and never falls back.

`maximum_pool_size_bytes` reports that configured finite retained-pool ceiling,
while `current_pool_size_bytes` is RMM's observed retained-pool size, including
free blocks. Neither value is total physical accounting: allocator metadata,
the upstream resource, driver reservations, and other device usage remain
unknown.

Callback functions return `CUGEO_RASTER_SUCCESS` only after accepting ownership.
An allocation callback must leave its output null on failure. Callback
rejection is tracked as an allocation failure but not mislabeled as exhaustion
of cugeo-raster's logical hard cap. Callbacks must not re-enter their resource.
Python cannot create callback resources.

Pinned-host memory is page-locked host memory mapped for the resource's device,
so stream-ordered copies to and from it do not wait for earlier work. A
pinned-host CUDA async pool grants its device read-write access when it is
created. Pinned-host preallocated memory, such as a `cudaHostAlloc`
allocation, and every pinned-host callback allocation must already be mapped;
anything else is rejected with `CUGEO_RASTER_INVALID_ARGUMENT`, and a rejected
callback allocation is returned through the free callback.

## Exact logical accounting

`MemoryResourceInfo` and `cugeo_raster_memory_resource_info_v1` report requested
bytes rather than CUDA pool reservation granularity:

- `requested_bytes` includes native allocation attempts after process/context
  validation, including size, alignment, capacity and backing rejections;
- `current_bytes` includes active allocations and stream-ordered frees whose
  completion is not proven yet;
- `peak_bytes` is the high-water value of `current_bytes`;
- capacity, tracker, invalid-free, allocation, and free failures are separate;
- `freed_bytes` advances only after event reconciliation proves completion.

The fixed record table is allocated at resource construction. Allocation and
free tracking do not grow a map or vector later. A request exactly equal to the
remaining logical capacity is allowed. A resource configured one byte below
that request rejects it before calling the backing allocator.

`cudaMemPool_t` reserved/used bytes, allocator size classes and metadata,
opaque codec allocations, and process/global memory are outside this requested-
byte ledger. Receipts must not relabel these counters as physical allocation
bytes.

Free validates the exact tracked pointer and byte size and accepts only an
alignment request no stronger than the resource guarantee. The backing free
is issued on the supplied operation stream, then remains charged until its
precreated CUDA event completes. `close` is retryable: another retained owner,
current-context mismatch, live allocations, pending frees, or destroy failure
leaves the handle valid. Final native destruction activates the stored context,
waits on owned completion events and releases the adapter owner before restoring
the previous context. Before final release with active allocations, the caller
must complete every last use. Destruction drains their allocation-readiness
events and frees them on stream 0. A failed drain or context restoration aborts.

If ordering the backing free succeeds but recording its completion event
fails, that record is quarantined and remains fully charged. It is never
queried through a stale precreated event, returned to the fixed record table,
or freed a second time. The failing call synchronizes its supplied stream while
the borrowed handle is live; final cleanup retires the charge. The
same quarantine rule covers cleanup of a rejected callback allocation.
Quarantined records are included in `pending_free_count`; a tracking failure
and, for a caller free, a free failure make the exceptional state visible.

## JPEG2000 scratch and batch storage

Scalar JPEG2000 preparation accepts an existing device/pinned resource pair.
Both resources must belong to the captured context and device with the required
residencies. Their configured byte and record capacities are authoritative.
An explicit operation scratch cap must match its resource's hard capacity;
Unknown preserves the requested-policy receipt and adds no separate limit.

The decoder retains native resource owners through SDK initialization, decode,
failure cleanup and destruction. SDK callback streams pass through unchanged,
including stream 0; pinned callbacks return host-ready memory. Resource-backed
operations never retry with standalone allocation. Execution scratch receipts
report cumulative provider facts, including other users of the same resources.
Ordinary scalar, prepared, partitioned, batch, affine and chip decoding share
the native context-default pool or the caller's supplied pool. Scalar preparation
retains its pool and immutable binding without holding a native state slot.
Executions retain the slot, source, resources and completion owners through safe
cleanup; closing public handles releases references only. Ordinary direct
partitioned reads also retain pool, resource and admission owners between reads
through their source's cached preparations. Close that source or replace its
cached group before explicitly closing its resources. The context remains a
caller-owned borrow throughout; no primary-context retain or external-reset
recovery is supplied by these owners.

The shared pool default lookup atomically creates native CUDA async resources
when no configuration was supplied. Device scratch has no byte ceiling and
can use up to 256 records. Pool info reports this capacity as `SIZE_MAX`.
The device CUDA pool uses a 1 GiB cache release threshold for unused backing.
Pinned limits are 64 MiB and 128 records. Supply existing
finite resources before first publication to override them, including callback
or RMM owners. Resource record tables and completion events initialize eagerly;
byte backing, maps and decoder states initialize on demand. The lane ceiling
is eight per bank; two banks can cache sixteen SDK slots under the same
aggregate limits. Repeated lookup
shares the same ledger and owner. Nonblocking lookup returns `None` when the
configured N lease cannot be acquired. Synchronous reads and preparation wait
natively for changes in that same admission, outside registry, executor and
lifecycle locks. Acquisition, release, publication, replacement of unpublished
configuration and terminal shutdown wake retries. An impossible N larger than B
is resource error 8 for a waiting reader. Default shutdown is terminal for that process
and context lifetime; closing a source or pool reference does not shut it down.

`Jpeg2000Source.read_many_device_into` and `submit_many_device_into` accept
`pool`; ordinary methods accept `jpeg2000_pool`. A supplied resource pair must
be the exact selected pool's pair. Python batches inherit the pool's lane,
arena, and scratch limits. At the native source interface, supplying the
configured resource pair permits an operation arena bound. A positive bound
must fit under a positive configured cap, and omission inherits the cap.
A zero configured cap admits any valid operation bound. Omitted resources
and explicit native pool methods use the pool's arena policy.

Configured batch arenas, both banks' device maps, pinned host maps and SDK
scratch allocate through those same finite resources. The device resource's
hard cap is the immutable native requested-byte bound N; pinned maps and codec
staging share the pinned resource's separate finite cap. Record capacities
come from the supplied resources. An omitted numeric native or scratch limit
adds no second bound; a supplied limit must equal its resource cap. The requested decoder-lane policy/ceiling is captured at pool construction and
is immutable. A conflicting explicit ceiling raises code 1 even while idle;
zero/auto inherits the captured policy. The warmed/useful count is separate:
a small first batch does not prevent safe idle growth up to that ceiling.
Arena bounds still
constrain candidate geometry. Caller output, compressed snapshots, affine
scratch and physical allocator/runtime overhead remain outside N.

Batch decode arenas remain source-sized when destinations change dtype. Native
scatters convert directly into destination storage and report written
`conversion_bytes` separately from source decoded bytes. Chip output reservations
use destination item size and retain each whole backing through its iterator
references, including partial deliveries. Queued scalar conversion retains one
source-typed tile scratch per active slot through completion or drain; its
receipt reports the observed scratch capacity. Unknown SDK or foreign physical
allocation and transfer counters remain unknown.

Idle replacement frees only this cache's eligible storage and waits for those
frees' owned completion events before retrying within the same resources. It
preserves foreign live, pending and quarantined charges. `pool.trim()` retires eligible idle storage without changing the resources
or N. Pending banks prevent bank retirement; live scalar slots remain retained. No provider failure retries with standalone allocation.

Configured asynchronous batch submission returns `None` in Python or success
with a null pending handle in C when banks or selected states are busy. It
submits no work and does not change output. Synchronous reads wait for a bank
to be released. Callers must drain held pending work to make progress; this
includes work held by the thread making the synchronous call. Asynchronous
submission is the nonblocking alternative. Python waits without lifecycle
locks and revalidates the source after waking: a source closed during the wait
raises `ValueError` before another submission. Its availability token owns the
observed wake state independently of the source and resource handles. Native
synchronous callers keep their handles alive for the call.

An explicit pool may capture one actual `MemoryAdmission` at construction. Its
N-byte lease is acquired once and survives through final native cleanup.
The actual admission owner stays associated with the pool for its lifetime.
Each ordinary JPEG2000 iterator has its own output admission. Its
`memory_budget_bytes` defaults to 1 GiB and covers whole backings across
pending submissions and suspended delivery. The pool's native reservation
has its own limit. A caller may retain a yielded array after the iterator
releases its output lease.

Capacity and backing exhaustion return resource error 8;
busy does not select a smaller allocation schedule.

The batch receipt's `accounting_scope` is
`shared-resource-cumulative-through-observation` for this configuration.
Allocation counts, scratch high-water values, native retained bytes and peak
bytes include other users of each provider. They are requested-byte facts,
not per-batch attribution or physical reservations.
`native_capacity_bytes` reports effective N and
`effective_pinned_capacity_bytes` reports the pinned hard cap.

## Nonblocking admission

`MemoryAdmission::try_admit` and `cugeo_raster_memory_admission_try_v1` never wait
for another admission call. They use a fixed lease table and return
`WOULD_BLOCK` when capacity, records, or immediate lock ownership is
unavailable. `WOULD_BLOCK` is a successful control-plane result, not an error;
the C output lease is null. Both the accounting records and the C lease-handle
slots are allocated during admission creation, so an acquired C lease does not
perform a later heap allocation. A lease retains their shared owner even if the
original admission handle is released first.

The C adapter claims its handle slot before attempting the shared admission
ledger and rolls the slot back on every error or `WOULD_BLOCK`. Close publishes
the handle slot while the ledger is still locked, before the underlying record
can become visible. Concurrent close/acquire therefore cannot consume a record
without a handle, return an internal bookkeeping error, or reuse an active slot.

For example, a gate with capacity `4 * unit` and four records accepts four
simultaneously live `unit` leases. A fifth request returns `WOULD_BLOCK`, while
the info record reports `current_bytes == peak_bytes == 4 * unit` and
`requested_bytes == 5 * unit`. Dropping or explicitly closing a lease returns
its bytes.

The scheduler bridge admits `ByteBoundedSchedule.peak_live_bytes` at the
strongest base alignment required by any planned tile. A device-read plan
should retain the admission owner; each submitted execution retains its lease
until completion or cancellation-before-submit cleanup. Capacity exhaustion
and `WOULD_BLOCK` remain distinct from a backend rejection and never trigger a
fallback.

The device-read decoder pool adds a second nonblocking limit: a fixed decoder
slot must be available before that member attempts shared memory admission.
The pool never waits on either limit. Its retained-capacity bound is the exact
sum of every member's device and pinned hard capacities and is checked against
the caller limit before decoder creation. Member resources must be empty and
quiescent at preparation and each member must supply distinct resource owners,
allowing the post-prepare `current_bytes` sum to be
reported as pool-attributable retained bytes. Driver reservations and foreign
allocator bypasses remain outside that exact requested-byte scope.

## Language surfaces

Rust exposes `memory_resource::{MemoryResource, MemoryResourceOptions,
MemoryAdmission, MemoryAdmissionLease}` and their info/result types. C uses the
opaque `cugeo_raster_memory_resource`, `cugeo_raster_memory_admission`, and
`cugeo_raster_memory_lease` owners. The C++ facade supplies move-only
`cugeo::raster::memory_resource`, `cugeo::raster::memory_admission`, and
`cugeo::raster::memory_lease` classes.

Python exposes `cugeo.raster.cuda.MemoryResource.cuda_async_pool`,
`MemoryResource.preallocated`, and, in an RMM-enabled build,
`MemoryResource.rmm`. Constructors take context/device configuration; the
consumer owns operation streams through completion. Preallocated accepts only cugeo-raster's native
`CudaBipAllocation`, whose native owner callbacks can be retained without
entering Python. `cugeo.raster.cuda.MemoryAdmission` exposes the same immediate
lease result. There is intentionally no Python callback-resource constructor
and no Python allocation/free callback can run from an asynchronous native
path.

Without the Cargo `cuda` feature, all resource symbols remain linkable and
validate and zero outputs before returning `CUGEO_RASTER_UNSUPPORTED`. The
RMM symbols are similarly always present and return `CUGEO_RASTER_UNSUPPORTED`
unless the separate `rmm` feature is built. The standalone admission gate
remains usable because it has no CUDA dependency.

## Optional RMM build and evidence boundary

The local evaluation bundle is deliberately caller-supplied rather than
auto-discovered:

```console
RMM_ROOT=/absolute/path/to/site-packages \
  cargo build --locked --features rmm
```

`RMM_ROOT` must contain `librmm/` and `rapids_logger/` with the exact versions
above. `benchmarks/run_rmm.sh "$RMM_ROOT"` validates those pinned files and
refuses to run when `nvidia-smi` reports any active GPU compute PID. It then
compiles the same-boundary private-pool comparison; the benchmark executable
performs its allocation/write/copy correctness check before timing and reports
synchronized allocation/free latency, retained/high-water bytes, a
fragmentation reuse probe, and added DSO bytes. This is experiment evidence,
not a portable packaging qualification.

`tools/test-rmm-wheel.sh "$RMM_ROOT"` makes the narrower local wheel audit
repeatable. It requires a clean committed tree, builds that exact revision from
an isolated source archive with only `CUGEO_RASTER_BUILD_RMM=1`, requires an
exact native platform tag and exact three-DSO package inventory, and compares
both copied RMM libraries byte-for-byte with the caller bundle. It then installs
the wheel in isolation and, with `LD_LIBRARY_PATH` unset, requires `librmm.so`
and `librapids_logger.so` to resolve from beside the installed
`libcugeo_raster.so`. The installed package must report `cuda=true` and
`rmm=true`. When a CUDA GPU is visible, the harness also constructs, inspects,
and closes a tiny RMM resource in an explicit current context; otherwise its retained report records an explicit GPU skip. This
qualifies the local caller-supplied copy/build/install mechanism only. It is
correctness evidence, not timing evidence. There is no portable dependency
resolution or broader release matrix: the packaged RMM CMake configuration
requires CMake 4.0, above cugeo-raster's 3.24 floor.

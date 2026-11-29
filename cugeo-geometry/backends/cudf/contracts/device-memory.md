<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Memory limits and accounting

[Stage contract index](README.md). Paths in code references are relative to
`cugeo-geometry/`; unprefixed `src/` and `tests/` paths are relative to
`backends/cudf/`.

## Device memory limit (every implementation)

`cugeo_geometry_cudf_context_desc.device_memory_limit_bytes` (0: none; otherwise at least
`CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES`, 1 GiB, else
`CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`) caps the device bytes one context holds at once
(`src/device_memory_limit.hpp`, `src/device_memory_router.hpp`). cugeo-geometry-query
sets it with `--device-memory-limit SIZE`.

- **Integrated devices.** On an integrated device
  (`cudaDevAttrIntegrated`), whose memory is the host's, a context has a
  bound read once when it is created: the SDK's `allocatable_bytes` (as
  every free-memory reading below, at most `CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES`)
  less a host reserve of max(`driver_total_bytes` / 8, 2 GiB), the headroom
  the host spill tier keeps (`src/spill_store.hpp`), and at least 1 GiB
  (`integrated_device_limit`, `src/device_memory_limit.hpp`). The bound
  limits the new host memory the context takes: the bytes it holds beyond
  those its upstream's reserve lends it, which include the upstream's
  growth and every byte of an upstream with no reserve. The reserve is the
  process pool's, or what `cugeo_geometry_cudf_allocator::available` reports. A byte the
  reserve lends is charged once: an allocation that would take the bytes in
  use past the bound plus the bytes the reserve has lent the context reads
  the reserve then, and borrows that excess from it, less what the
  context's own allocations lent since that reading could have seen them;
  an allocation within the bound reads nothing, and its bytes count toward
  the bound wherever the upstream finds them. An allocation the reserve
  cannot cover, or past the descriptor's limit, fails as past any limit, so
  the context spills and retries while the host keeps memory for itself
  and the spill tier, where without it the device's allocations take the
  host's last memory. A freed allocation's lent bytes stop counting as
  lent. What the reading leaves open: reserve that something outside the
  context's accounting takes between an allocation's reading and the
  upstream's allocation (another context or allocator on the same
  upstream, a release of the pool's reserve to the device, another process
  using an application allocator) can make a lent byte growth, by at most
  the bytes it takes in that window; and the reserve is what the upstream
  reports, not what it can serve. An upstream can serve a lending
  allocation by growing instead of from its reserve, when the reserve is
  fragmented into blocks too small for the allocation or the allocation
  takes a new growth granule, and the bytes it grows by then pass the
  bound. This holds for the process pool as for an application allocator:
  the context does not read the process pool's size after a lending
  allocation, so it neither refuses nor releases that growth. Every
  free-memory reading below, and the
  cugeo-geometry-cuda child's room reading, sizes work from the reserve it reads;
  the limit in force they read is min(the descriptor's limit, the bound +
  the bytes lent + that reserve).
  `cugeo_geometry_cudf_context_get_device_memory`'s `limit_bytes` is min(the descriptor's
  limit, the bound). A descriptor limit at or below the bound stands; a
  larger one caps the bytes in use while the bound caps the growth. The
  bound bounds no envelope: the context's composite, input and export
  envelopes, and each execution's export envelope, are held to the
  descriptor's limit (`NativeContextState::limited`). A discrete device's
  limit is the descriptor's. Test hook: `CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED=1`
  takes every device as integrated; unset, nothing changes, and any other
  value fails `cugeo_geometry_cudf_context_create` with `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT` naming
  the variable.

- **What counts.** Every byte the context allocates through its resource
  (input tables, Parquet reads, query, scratch and export allocations,
  results), the libcudf temporaries routed to it, and the bytes its
  cugeo-geometry-cuda child owns (with a device allocator, every byte the child
  holds, scratch included). CUDA's own context,
  module and runtime memory and other processes' allocations do not count.
- **Prepared geometry objects.** An object's geometry and its retained
  region index count once, as bytes in use, from the execution that
  prepared the index until the index is evicted or the object and every
  execution using it are released. The context evicts nothing by itself:
  `cugeo_geometry_cudf_prepared_geometry_evict_index` releases an index no execution
  leases. `cugeo-geometry-execution`'s query session counts the retained state no
  query leases as free when it sizes a query without a limit, and releases
  it when an allocation or a cugeo-geometry-cuda child's input needs the room.
  When the query runs out of device memory, before it falls back to
  partitions, it evicts the indexes of objects no running query uses; when
  that releases nothing, it releases those objects (dropping its
  references, so the geometry goes with the object's last release) and runs
  the query again.
- **Where the bytes come from.** The backend allocates everything it owns
  from its context's resource: the process device pool by default, or
  `device_allocator` (a `CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE` `cugeo_geometry_cudf_allocator`) when one
  is given; never from RMM's current device resource. The process device
  pool's maximum size is the device's total memory, not the driver's
  system-dependent default, so it serves whatever the device has free
  (`src/device_memory_pool.cpp`, `tests/device_memory_pool_test.cpp`).
  libcudf allocates its temporaries from RMM's current device resource. The
  first context on a device installs, once, a forwarding router as that
  device's current resource, but only if RMM's initial resource is still
  current. The router passes through every allocation except those made on a
  thread inside a call on a context, which come from that context's resource
  and are charged to it. If an application installed its own resource first,
  the backend leaves it untouched: libcudf temporaries go to that resource and
  are not counted toward the limit, and the context reports
  `libcudf_temporaries_routed = 0`. An application resource installed later
  replaces the router with the same effect. The backend never replaces,
  wraps, restores or re-installs an application's resource, and a resource
  equal to RMM's initial resource counts as no application resource. With
  `device_allocator`, the backend allocates through it and the limit counts
  the bytes it allocates through it. The cugeo-geometry-cuda child then allocates
  every device byte through it too (`cugeo_geometry_cuda_context_options.device_allocator`,
  `backends/cudf/src/spatial_child_allocator.hpp`), charging the
  limit as it allocates and refusing past it with `CUGEO_GEOMETRY_CUDA_CAPACITY`; without
  one the child maps its own memory (VMM) and reports its owned bytes. The
  allocator must stay valid until release is called (null release: nothing
  to release); a quarantined context never calls it. Its refusals run the
  same spill and retry paths as the limit's.
- **Reserving ahead.** The process pool starts empty and grows as
  allocations need it. On an integrated device, where that growth maps host
  memory page by page, the process owner can grow it ahead of a query
  instead: `cugeo_geometry_cudf_device_reserve_grow` (cugeo-geometry-query `--device-reserve`, Python
  `Session(device_reserve=...)`); nothing requests it by default, and nothing
  reserves automatically. The reason, from cugeo-geometry-query processes run paired and
  alternating with processes that reserved nothing: on GB10 (sm_121), amounts
  read at context creation (the limit in force, the driver's free figure,
  that figure less the host reserve) added 3.2 to 3.9 s to the end-to-end
  time of each of the five sf1 SpatialBench cases timed, queries of about
  0.3 s; on Thor (sm_110), in the four sf100 SpatialBench cases timed, no
  process that reserved nothing reclaimed, so no automatic amount was shown
  to save time under reclaim, and a reservation of the case's measured peak
  was at least as fast as the best automatic candidate (the free figure less
  the host reserve, grown at the first growth past a quarter of the limit)
  in each. A sweep of reservations of 25 to 100% of the limit, each in a new
  process that ran no query, timed Thor's growth: about 11 ms/GiB within the
  driver's free figure, 1.5 to 3 s/GiB in reclaim for reservations that
  passed it. An automatic amount's effect under reclaim is not established.
  It acts
  only where the device is integrated (`cudaDevAttrIntegrated`, or
  `CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED=1`) and the context allocates from the
  process pool; a discrete device, a context with `device_allocator` and a
  device without a pool get `NOT_APPLICABLE` and reserve nothing. The target
  is the request capped at the limit in force (`limit_bytes`: the
  descriptor's limit, the integrated bound, the smaller of the two). One
  allocation of the target from the pool on the context's stream, freed and
  synchronized, leaves it in the pool's reserve, uncharged until an
  allocation takes it. A refused allocation, which can leave the pool grown
  by what it mapped before failing, trims the pool back to the bytes it held
  before and reports `REFUSED` with the allocation's CUresult; the call
  succeeds, and the query that follows grows the pool on demand. A failed
  usage reading, before or after the growth, or a failed release,
  synchronization or trim back fails the call with its class, the record
  filled as far as it was read and `REFUSED`. The reservation cancels a
  pending idle release, so the reserve then follows the reserve policy from
  the next end of an execution on a context that allocates from a process
  pool: returned once the process has run no such execution for the idle
  interval after it, or at a context's destruction, under
  `RELEASE`, kept under `RETAIN` (`include/cugeo/geometry/cudf/api.h`,
  `tests/live_device_reserve_test.cpp`, `tests/device_memory_pool_test.cpp`).
- **The reserve between executions.** Under `RELEASE`, the default, the
  process device pools keep their reserve while the process runs executions
  and return it, on every device, once the process has run no execution
  on a context that allocates from a process pool (a pool context) for the
  idle interval, 1 s (`kIdleReleaseInterval`, `src/device_memory_pool.hpp`),
  and before a context's destruction returns. An execution on another
  context, one with a `device_allocator` or on a device without
  stream-ordered pools, neither holds it off nor waits for it, and its end
  arms nothing. An execution's end on a pool context arms the idle release
  when no other execution or reservation is running; an execution or
  reservation that starts before it runs cancels it. One library thread runs
  it, outside every execution on a pool context: such an execution that
  starts while it runs waits
  for it to finish and finds the reserve as it left it. It first synchronizes
  the execution stream of every context that allocates from a process pool,
  since a trim cannot return a block whose stream-ordered free the host has
  not observed: blocks freed after the execution and before the release
  runs, such as a released result's, return too. Memory freed after the
  release has run stays in the reserve until the next execution's idle
  release or a context's destruction: only an execution's end arms one. It
  returns only the pools' free blocks: live allocations, such as tables,
  results and prepared geometry, stay, and so does the free part of a block
  that holds one, which the reserve reading counts and no trim returns.
  While held, the reserve counts as free for admission, sizing and the
  limit, and is lent to a query that needs it, as above; a free-memory
  reading taken while a release runs tolerates it as it does any
  release of the reserve (the sample moves by the pool's reserved bytes, a
  fresh sample that a release crosses is taken again, and every execution
  samples afresh when it starts). At process exit the thread
  finishes a release in flight and starts none; it never waits out the
  interval. `RETAIN` keeps the reserve through both points, and its idle
  release synchronizes no stream;
  `cugeo_geometry_cudf_device_reserve_release` returns it at once under either policy
  (`tests/live_device_reserve_test.cpp`, `tests/device_memory_pool_test.cpp`).
- **Own memory.** Table import accepts memory of the context's CUDA context,
  and memory the driver reports with no CUDA context only when it is the
  context's own: memory of the process device pool, by the pool, or memory
  inside a live allocation the context or its cugeo-geometry-cuda child made
  through `device_allocator`, by the record the limit keeps of them
  (`DeviceMemoryLimit::owned_allocation`). Such an allocation is the
  identity and extent admission charges, whatever range the driver reports
  (a suballocation of an application's pool reports the pool's block). The
  cugeo-geometry-cuda child accepts the same allocations as device spans through
  `cugeo_geometry_cuda_device_allocator.owns`. Memory of any other pool is foreign
  (`CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH`).
- **Every free-memory reading is the limit's.** Wherever these stage contracts say
  "the device's free bytes" or "headroom", a limited context reads
  min(max(limit - bytes in use, 0),
      device free bytes + device pool reserve + reported upstream reserve)
  + what the context's `device_reclaimer` reports reclaimable (a saturating
  sum; `DeviceMemoryLimit::available_bytes`,
  through `LimitedDeviceResource::State::device_room` and `pooled_room`,
  the one accounting owner of the device's free memory). The device free
  bytes are `device_free_bytes`: the SDK's reading
  (`cugeo_geometry_cuda_device_free_memory_get`'s `allocatable_bytes`): the driver's free
  figure, or on an integrated device (`cudaDevAttrIntegrated`), whose free
  figure leaves out the page cache the kernel reclaims for device
  allocations, the larger of that and what `/proc/meminfo` leaves
  allocatable. A reading that fails fails the call with its class
  (`CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED` when the device is out of memory,
  `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE` otherwise); it is never a room of 0.
  `cugeo_geometry_cudf_device_free_get` returns the same reading to a caller
  that sizes context budgets. Such a caller adds the process pool's
  reserve (`cugeo_geometry_cudf_device_reserve_get`) only for a context that allocates
  from a process pool, and reads the two as one sample: the reserve, the
  free figure, then the reserve again, sampled again when the two reserve
  readings differ, since a release moves bytes from the reserve to the
  free figure; when a few samples do not settle, it takes the smallest
  budget they give. For a context with a `device_allocator` it adds the
  allocator's `available` report instead and reads no pool figure
  (cugeo-geometry-query and Python sessions: `crates/execution/src/query_cli.rs`).
  Test hook: `CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES`, a
  decimal byte count read at every reading, caps the SDK's reading at
  min(reading, its value) on every device, discrete or integrated; it never
  raises a reading, reads no device memory itself, and unset it changes
  nothing. Tests use it to give a session a small free figure without
  holding the device's memory. A malformed value (empty, or not a decimal
  count of at most 2^64 - 1) fails `cugeo_geometry_cudf_context_create`,
  `cugeo_geometry_cudf_device_free_get` and every later reading with
  `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT` naming the variable. An application allocator
  can report free reserve through `cugeo_geometry_cudf_allocator::available`;
  `DeviceAllocatorResource::reserve_bytes` returns zero when that callback
  is absent or reports a non-success status. The internal
  `upstream_reserve_bytes` guard also returns zero if its `std::function`
  throws. That guard does not recover an exception from an application's
  callback: `DeviceAllocatorResource::reserve_bytes` is `noexcept`, so an
  exception from the callback terminates the process. The device's free bytes
  there are one sample per context, read again at the start of each
  execution, at every `cugeo_geometry_cudf_context_get_device_memory`, whenever the
  cugeo-geometry-cuda child's owned bytes change, after any failed allocation, after
  any allocation or free through an upstream other than the device pool, and
  at least every 100 ms; in between, the sample moves by the change in the
  device pool's reserved bytes (pool growth comes out of the device's free
  bytes, trims return to them). That moved figure equals a fresh reading
  only while every change since the sample went through this process's
  accounting: memory other processes (or code outside every context) take
  or return is seen at the next sample, so a reading can overstate the
  device by that much for up to 100 ms, and work sized from it fails its
  allocation like any race with another process. A fresh sample reads the
  pool's reserved bytes before and after the free bytes and is kept only
  when the two agree, so a trim or growth during it is counted once; when
  four samples do not agree, the smallest room any of them read is used and
  none is kept. The cugeo-geometry-cuda child
  sizes and admits its work from the same figure
  (`cugeo_geometry_cuda_context_options.owned_device_limit`), and the relational page budget
  of EQUI_JOIN, KNN_JOIN and the point-pair metric is
  min(relational envelope, available bytes). Unlimited contexts keep the
  envelope as their page budget.
- **Passing the limit is running out of memory.** An RMM allocation that
  would pass the limit throws `rmm::out_of_memory`, exactly as real
  exhaustion does, so every stage's spill and retry path runs unchanged; an
  execution with nothing left to spill fails with `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`,
  and the context stays usable. Real exhaustion takes the same paths
  whatever the context allocates from: the device pool's refusal (CCCL
  reports it as `cuda::cuda_error` with `cudaErrorMemoryAllocation`) is
  rethrown as `rmm::out_of_memory`, as `cudaMalloc`'s already is, and the
  cugeo-geometry-cuda child's allocator reports it as `CUGEO_GEOMETRY_CUDA_CAPACITY`. Exhaustion
  can also surface as a CUDA error with `cudaErrorMemoryAllocation`: a
  scratch allocation CUB could not take, or a kernel launch the device could
  not back. The runtime's own CUDA checks raise it as `rmm::out_of_memory`
  (`require_cuda`, `src/cuda_failure.hpp`) or return
  `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` (`cuda_status`, `src/cuda_status.hpp`), and its
  driver-API checks report `CUDA_ERROR_OUT_OF_MEMORY` as
  `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` (`cuda_status_class`, the same header); the
  hash-join calls rethrow libcudf's as `rmm::out_of_memory`
  (`src/cudf_compat.cu`); any other libcudf, Thrust or CCCL call that raises
  it fails the execution with `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` at the API boundary
  (`src/api_boundary.hpp`, `src/cuda_exhaustion.hpp`), without spilling. Any
  other CUDA error (a sticky fault, an invalid value)
  propagates unchanged: the execution fails with `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`
  (the child's allocator with `CUGEO_GEOMETRY_CUDA_DEVICE_ERROR`), without spilling or
  retrying. Two upstreams report other failures as allocation failures:
  `cudaMalloc` (no device pool) throws `rmm::bad_alloc` for its other errors
  (reported as `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`), and every refusal
  of an application allocator counts as out of memory. A cugeo-geometry-cuda allocation the limit refuses is
  `CUGEO_GEOMETRY_CUDA_CAPACITY`, reported as `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED` (4) like any SDK
  capacity refusal; the hull member gather's retry and halving, the finish's
  hull-area halving, the abandoned reductions and the streamed chunk reclaim
  treat it as running out of memory. Bytes are charged when an allocation
  takes them from the device pool and uncharged when it is freed, so the
  pool's free reserve is not charged; a retry also returns that reserve to
  the device (and, with nothing left to spill, earns one more try on its
  own).
- **Reporting.** `cugeo_geometry_cudf_context_get_device_memory` returns the limit, the
  bytes in use, their peak, the available bytes,
  `libcudf_temporaries_routed`: 1 while every call on the context found the
  router current, 0 once one did not (and always with a device allocator),
  and the context's last reservation: its outcome, requested and target
  bytes (`NONE` and 0 without one). The flag never rejects work. Under
  `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1` a reservation prints a `device_reserve` record
  with the requested and target bytes, the reserve before and after, the
  elapsed milliseconds, the outcome and the CUresult, and a context's
  `device_memory` record at its release carries `reservation_target_bytes`
  and `reservation_outcome`. The child reports every change to its owned
  bytes, so both are exact at each allocation. Contexts without a limit
  route and count the libcudf temporaries too.
- **Host staging.** A context with `host_allocator` (a
  `CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST` `cugeo_geometry_cudf_allocator`) takes all of its pinned host
  staging from that allocator, which then replaces libcudf's pinned pool and
  the cugeo-geometry-cuda child's own pinned memory for the context's calls. Its
  blocks are page-locked with a device address in the context's CUDA context
  (`cudaHostAlloc`, or `cudaHostRegister` and mapped); the first block is
  checked, and one that is not goes back to the allocator before the call
  fails with `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED` naming why (the child's
  `CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED`). A check query that fails returns the
  block too. For libcudf's staging the call then fails by the query's
  class: `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED` for `CUDA_ERROR_OUT_OF_MEMORY`, else
  `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`. The cugeo-geometry-cuda child reports every block its
  allocator refuses as `CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED`, so on the child's
  first block the call fails with `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`. While at least one call on such a context
  runs, a router is libcudf's process pinned resource
  (`cudf::set_pinned_memory_resource`) over the resource current when the
  first of them began; when the last returns, normally or with an error, that
  resource is restored. The router never changes libcudf's pinned-allocation
  threshold. When any visible device reads pageable memory through the
  host's page tables, context creation and the start of every call raise it
  to 16 MiB when it is lower, for every context in the process
  (`raise_host_as_pinned_threshold`,
  `backends/cudf/src/pinned_host_fallback.hpp`). The router lends from the allocator on a thread inside a call on
  such a context and passes every other allocation through
  (`backends/cudf/src/pinned_staging_router.hpp`). The Shapefile
  stager's buffers and libcudf's Parquet and host-vector staging take that
  path; the cugeo-geometry-cuda child's control mirrors come from the allocator
  through `cugeo_geometry_cuda_context_options.pinned_allocator`. Blocks are not
  stream-ordered: a block released on a stream goes back to the allocator
  after the work enqueued on that stream before the release completed: an
  event recorded behind the release and waited for by the end of the call, or
  a stream synchronization on a thread outside a call or when the event cannot
  be created or recorded. A staging buffer goes back after the wait on its
  last transfer; when that wait fails the block is kept, the call fails,
  and the allocator is never released. A refusal is the call's
  `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED` (the child's `CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED`);
  neither the Shapefile stager's pageable path nor the pinned staging
  fallback (`cugeo_geometry_cudf_pinned_host_staging_get`) serves it. Host bytes count
  toward no device limit; `cugeo_geometry_cudf_context_get_host_memory` reports them and
  `libcudf_staging_routed`, 0 once the application set libcudf's pinned
  resource during a call, which the contract forbids; that resource stays.
- **Streamed chunks.** Under a limit, cugeo-geometry-query sizes a streamed chunk's
  estimated bytes to at most a quarter of the limit (and the usual 1 GiB
  ceiling), leaving room for its decode temporaries.
- **Nonclaims.** The limit is per context, not per process: two limited
  contexts may together pass the device. The cugeo-geometry-cuda child sizes its
  work from the bytes in use when it starts, so an RMM allocation another
  thread makes on the same context meanwhile can pass the limit by itself;
  calls made one at a time never do. Stages that hold a whole relation on
  the device (see each stage's memory rules) fail at a limit below that
  relation rather than spilling.

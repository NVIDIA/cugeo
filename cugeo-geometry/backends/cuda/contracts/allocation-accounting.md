<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Allocation and memory accounting

The C++ provider shares checked 256-byte Buffer slices among currently live
physical pages in one SDK context. The CUDA allocation granularity is queried.
Requests smaller than a page are eligible; full-page and larger requests use
dedicated allocations. Sixty-four fixed slots bound each page's metadata and
search. Slots never move, overlap or alias simultaneous scratch. These are
private C++ implementation choices, not public ABI or other-provider requirements.

Every page charges its physical bytes once to context owned/current/high-water
totals, including padding and fragmentation. Its complete compiled host descriptor
is charged once to host reservations. Host reservations also include retained
result-export capacity, copied asynchronous request spans and cursor metadata.
Mandatory output reservations precede optional page metadata. When descriptor
headroom cannot fit, the original dedicated path is used. Other host/CUDA errors
are not swallowed. A retained page descriptor can reduce later host headroom;
admission can therefore differ from the dedicated path.

Every reuse still checks the context owned budget. Reuse adds no physical
commitment. Device-wide residency, including other processes, is not an
admission input: external allocations cannot reject reuse or a new page; only
the owned budget or real allocation failure can. There is no idle-page cache or eviction: the last slice immediately
releases the physical allocation, virtual address and descriptor. Existing
stream/job/cursor/lease retirement must finish before any slice can be reused.

A result's owned-device field is the complete physical footprint it pins. Several
resources may pin the same page, so that field is not exclusive ownership and
does not promise how much releasing one result reclaims. Context memory_info
reports the physical union. Stats.retained_bytes is the union pinned by the
operation's retained index/results/cursor; scratch_bytes is the physical union
of simultaneous temporary buffers. These footprints may overlap each other and
existing input pages: never sum them to infer commitment or admission. Primitive
scratch remains the separate logical CUB workspace requirement. A projected
post-temporary context total subtracts only pages wholly unpinned by retirement.

Modern Buffer traversals record planned_peak from entry residency and new
physical reservations before dependent launches. Checked arithmetic runs before
allocation; commitment/observer updates cannot throw. Rolled-back successful
reservations remain part of that plan. observed_peak keeps its separate sampled
CUDA residency meaning. Dedicated preparation and traversal report their own
reservation plans; cursor statistics expose only the fields their public
contracts specify.

The private provider runtime in `src/runtime/runtime.h` owns the `cugeo_geometry_cuda_rt_*`
descriptors and call lifetimes; it is neither installed nor exported.
Its memory caps bound only the calling operation's own device
memory: its new arena plus, for an execution, the prepared session it extends.
runtime_baseline and observed_peak are device-wide telemetry and never refuse
work, so planned_peak minus runtime_baseline is the admitted own-memory amount.
runtime_baseline is sampled at every call's entry. Within that call, the C++
provider reuses its last sample for observed_peak while the context has not
allocated, released, trimmed its pool or run private runtime work since, nor,
on an integrated device, pinned or freed page-locked host memory: only those
change residency through the context, and concurrent work elsewhere is
unordered with any sample. Free device memory is needed for sizing and new
physical VMM allocations. A known-size Buffer through a caller allocator checks
its owned budget and allocation plan, then asks the allocator; real physical
exhaustion is the allocator's decision, independent of an optional available
report. Reusing a slot of a live page needs only the owned-budget check.
The VMM free figure comes from the same per-call sample
under the same rule, so the entry sample also bounds the call's first new
allocation; after any allocation, release, trim, private runtime work or, on
an integrated device, page-locked pin or free the next VMM allocation samples
again. A Buffer's runtime reservation takes no
sample of its own: its cap holds the owned budget and the VMM free bound where
needed, and real exhaustion still fails the reservation with a capacity error.
Pure memory reservations set up the device without querying compute-kernel
attributes. Context publication and compute entries perform their own kernel
readiness checks.
Work outside the context (other threads or
processes) may free or take memory after a reused sample, so a decision that
sample could get wrong is retaken on a fresh one: when a Buffer's free-memory
bound refuses an allocation its owned budget admits, or its VMM reservation
fails with capacity, the provider samples again (trimming the caller's pool if
that makes room) and retries once. On an integrated device it first frees the
context's kept control-mirror blocks (see Control mirrors). The retry's
refusal, a refusal on a fresh sample when no kept block was freed and an
owned-budget refusal are final. A host allocator's refusal is final, except
that on an integrated device one that frees kept blocks is retried once. Private runtime work reuses a
sample only when its cap is the owned budget alone and no pool reserve could
need trimming; otherwise it samples first.

On an integrated device the free memory that sizes work is the larger of the
driver's free figure and an estimate from `/proc/meminfo`
(`src/runtime/host_meminfo.hpp`). The estimate is `MemAvailable` plus, when
the kernel reports `NvMapMemUsed`, what free swap can take of the host's
swappable used bytes. Swap cannot take page-locked memory, so these bytes
exclude `NvMapMemUsed`, the kernel's `Unevictable` pages (mlocked pages among
them) and the context's free kept control-mirror blocks (see Control
mirrors), whose total the context passes to the reading. If the kernel also
counts CUDA's page-locked allocations in `NvMapMemUsed`, the kept blocks are
excluded twice and the estimate is low by at most their bytes; a sizing
whose room falls below what it needs frees them first, unless the owned
budget alone is below what it needs (see Control mirrors). Page-locked
memory that the kernel neither reports as unevictable nor counts in
`NvMapMemUsed`, and that the context did not pin itself, is not excluded:
another context's kept blocks and a caller allocator's blocks, for example.
Without `NvMapMemUsed` the estimate is `MemAvailable` alone, which counts no
page-locked byte.

A private `cugeo_geometry_cuda_rt_*` operation samples device memory once at admission, under its
admission lock (runtime_baseline and the free-memory bound of its sizing), and
once after its reservations (observed_peak). Direct private `cugeo_geometry_cuda_rt_runtime_allocate`
calls keep both samples. The presampled binding a Buffer holds covers only
its direct call: a host allocator callback that re-enters `cugeo_geometry_cuda_rt_runtime_allocate`
on the same thread samples as a direct private call.

The public envelope and provider C vtable retain opaque provider-owned handles.
Clients receive typed slice views and lease lifetimes, not VMM base ownership,
slot layouts or permission to free shared pages. Stable Rust bindings use the
C ABI without C++ private types or nightly dependencies. The reserved
cuda-oxide provider is unavailable; C++ evidence qualifies no other provider.

Package tests keep dedicated fallback cap/fault lanes alongside shared-page
pressure, same-cap retry and exact private descriptor accounting. Direct private
contracts execute the actual runtime sources separately from installed public
clients. Full semantic, lifecycle/resource, sanitizer and performance evidence
must bind the installed artifact being released; this policy does not grant
qualification or alter the default provider registry.

## Control mirrors

A cursor (the region-pair and point-region nearest cursors) and a
`cugeo_geometry_cuda_evaluate_region_pairs_device` call copy their control words back into
a page-locked host block, their control mirror. The block is host
bookkeeping: it is admitted against `host_output_bytes` and charged to the
context's reserved host bytes when it is made, before the cursor admits its
own metadata.

With a pinned allocator, each mirror takes a block from the allocator and
returns it, with its charge, at release. Without one, the context keeps the
blocks it pins with `cudaHostAlloc`, each the mirror's size rounded up to 256
bytes, so a mirror is charged what it would be on a new context. A mirror
takes a free kept block of its size; when none is free, it first frees one
free kept block of another size, then pins. Live mirrors never share a block,
and the context never keeps more blocks than mirrors were live at once, each
the size of a mirror it pinned. The bytes the context keeps never exceed
`host_output_bytes`, nor the peak number of live mirrors times the largest
mirror. A block goes back to the context only after the context's stream has
retired the copies into it, and going back allocates nothing. A kept block
stays charged to the reserved host bytes, and their peak counts it, so it
counts against `host_output_bytes`. Creating and releasing cursors one after
another therefore calls `cudaHostAlloc` once.
`cugeo_geometry_cuda_memory_info.host_kept_bytes` reports the bytes of the blocks the
context keeps, so the reserved host bytes less the kept bytes are what the
context's work holds; a caller that reconciles the reserved host bytes across
its work allows them to change by the change in the kept bytes and by nothing
else.

A context's kept blocks never cause a host-budget refusal in that context, and
when the pin of its control mirror fails, the operation returns
`CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED` only after the context has freed them. Every
host-budget admission of the context frees every free kept block, with its
charge, before it refuses for lack of room, and buffer placement counts their
bytes as room. When `cudaHostAlloc` reports page-locked memory exhausted, the
mirror frees every free kept block of its context and retries once before the
operation fails with `CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED`. Only the context's own
operations reach its kept blocks, so a context frees only its own on a
page-locked allocation failure, and one context's kept blocks can make a
page-locked allocation fail in another context or in another allocator in the
process, such as cudf or RMM. Each context's kept bytes stay within the bound
above. The context frees the blocks it still keeps when it is destroyed.

On an integrated device (`CU_DEVICE_ATTRIBUTE_INTEGRATED`, read at run time),
page-locked host memory and device memory are one pool. There kept blocks
also hold device memory and count against the device's free memory, which
reads that pool, and they never cause a device refusal in their context
either:

- The room a context sizes work from (`Context::cap`) counts its free kept
  blocks as free memory and keeps them. This is sound only because the
  provider allocates everything it sizes from that room through Buffer
  admission, which frees them before it refuses. Each sizing names the
  bytes below which it refuses, declines an optional accelerator or falls
  back; when the room is below them and the owned budget is not, it frees
  the kept blocks, with their charge, and samples the free memory again
  first. When the owned budget is below them, freeing the blocks could not
  raise the room above the budget, and every block stays kept, with its
  charge.
- Private runtime work, which allocates outside Buffers, frees them, with
  their charge, before it is sized when free memory and not the owned budget
  bounds its room, and samples the free memory again. When the owned budget
  bounds the room, freeing them would not enlarge it, and they stay.
- When a Buffer's free-memory bound refuses an allocation its owned budget
  admits, the context frees every free kept block, with its charge, before it
  refuses, samples the free memory again and retries once.
- When a Buffer's VMM allocation, or its allocation through a caller
  allocator, fails with `CUGEO_GEOMETRY_CUDA_CAPACITY`, the context frees every free kept
  block, invalidates its memory sample and retries once before the allocation
  fails. A refusal with no kept block to free is not retried, except a VMM
  refusal on a reused sample above. A VMM allocation is attempted at most
  twice, as is an allocation through a caller allocator.
- Every page-locked pin or free of the context invalidates its memory
  sample, so the next sizing or admission in the same call samples again:
  a control mirror's new block, from `cudaHostAlloc` or a caller's pinned
  allocator, its return or free, a kept block freed by a host-budget
  admission, by a mirror or by the steps above, and a block's keep or take,
  which changes the page-locked bytes the free memory excludes.

On a discrete device nothing counts or frees kept blocks for device memory.
The one path that does not free them on an integrated device is another
context's admission, since a context frees only its own kept blocks.

A block whose release synchronization fails is quarantined. A pinned
allocator's block is never returned to it, and the allocator's release is
never called. A block the context pinned is freed with its charge and is never
handed to a later mirror. Release allocates nothing on this path either, so it
completes when host memory is exhausted too. When an operation fails after its
mirror took a block, a block the operation pinned is freed with its charge,
and a kept block goes back to the context: rejected work adds nothing to the
reservations.

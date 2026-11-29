<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stream failure retirement and resource budgets

The provider retains temporary host destinations and device buffers through
completion of their submitted stream uses. A reported copy or synchronization
failure triggers a retirement synchronization before the original status and
message propagate. This happens inside the helper that owns a temporary host
record, before exception unwinding can invalidate that record. The outer
resource drain separately protects device allocation lifetimes. Successful
operations add no extra synchronization.

Releasing a geometry, index or result frees its device storage in stream
order. Every use of that storage the provider enqueues is on the context
stream: work on another stream is ordered through it with
`cuStreamWaitEvent`, and consumers of exports and leases finish their reads
before release. So a freed slot of a live page goes to the next Buffer, whose
work is queued after the old, and a host allocator's `deallocate` runs on the
context stream after that work. The bytes leave `owned_device_bytes` at the
release, and nothing waits for the device. Two releases do wait:
- Destroying the context synchronizes its stream before freeing it.
  Children retain the context, so a geometry, index or result whose release
  drops the context's last reference destroys it and waits.
- A VMM mapping, the storage of a context without a host allocator, cannot
  be freed in stream order: `cuMemUnmap` and `cuMemRelease` take no stream,
  and unmapping memory that queued work still reads faults. A release that
  unmaps a mapping (a dedicated allocation, or a page's last slot) therefore
  first synchronizes the context stream while that stream has work pending
  (`cuStreamQuery`). Once one release has waited the stream is idle, so
  releases with no work queued between them wait at most once, and releases
  after the work retired do not wait. Slot releases never wait.

A job publishes FAILED or CANCELLED only after its provider callback has
retired submitted uses, released unpublished outputs, and released copied host
request storage. Last job release joins its worker. A failed consumer-lease
synchronization leaves the lease and its result/context references intact;
the caller can retry release. Only a successful release consumes the lease.
These rules do not turn a lost CUDA context into a recoverable device.

The package-only `sdk_failure_retirement` test injects a one-shot fence failure
while a real D2H is pending behind a delayed stream callback. Its exact host
destination is registered before submission so pageable-transfer blocking does
not accidentally turn the test into a completed-copy check. The test verifies
FAILED status, original diagnostics, null result publication, copied-request
retirement, no device-buffer free before drain, early last-job release, event
cleanup after failed event publication, and retry of a failed consumer fence
while every caller parent reference has been released. The fault injector is
not installed and adds no SDK ABI or provider callback.

`sdk_simultaneous_resource_limits` keeps a grouped result alive only through a
device lease while a second job retains its output and real CUB selection
scratch. All four budgets are finite and active together. Owned allocations and
scratch are charged at physical VMM granularity; host reservations include
retained exports and provider bookkeeping; output capacity is checked independently. Externally
owned CUDA allocations are not an admission input: the test allocates external
memory, and a job within the context budgets must still succeed and release back
to the same live state. `global_residency_bytes` is device-wide telemetry from
the process's latest reading of the device's free memory, which the test takes
after its external allocation.
Rejected work must restore the prior reservations.
Releasing the same resources restores admission without changing any cap.

Small C++ Buffer slices may share a live physical page. The page is charged once
at context level and is released only when its final retired slice leaves.
Retained and scratch pin footprints can overlap; their sum is not an admission
formula. See `allocation-accounting.md` for the host metadata, dedicated fallback
and exact reclaimable-page contract. Stream failure handling remains unchanged.

Instrumentation scope is explicit: initcheck synchronizes its D2H observation
inside the copy API and cannot reach a fence behind the default before-copy
gate. Its test-only `CUGEO_GEOMETRY_CUDA_TEST_FENCE_AFTER_COPY=1` mode places the delayed
callback after the actual copy; the same failed-fence unwind and allocation
retirement execute with stream work pending, but this mode does not claim a
pending D2H host destination. Normal and memcheck retain the default stronger
before-copy proof. Failed before-copy initcheck attempts remain in the archive.

A separate instrumentation lane predeclares
`CUGEO_GEOMETRY_CUDA_TEST_INSTRUMENTED_RESIDENCY_MIB=256`: external pressure allocates
256MiB instead of 8MiB. Owned12MiB (and the separate10MiB pressure case),
host250bytes, output2rows, inputs and executed work remain unchanged. Its
receipt prints exact limits, observed query residency, owned/host peaks and
executed CUB scratch. Historical receipts from before residency admission was
removed (2026-09-25) exercised the former device-wide rejection and remain
immutable, including the failed normal-cap initcheck attempt.

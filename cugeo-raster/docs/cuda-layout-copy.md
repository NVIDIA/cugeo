<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Explicit CUDA layout copy

The optional `cuda` feature provides an explicit, asynchronous CUDA layout
copy. It preserves sample bits while changing placement or selecting bands.
The caller supplies the source and destination device storage.

## Workload and supported views

Logical indexing is `(row, column, band)`. One CUDA thread copies one native
UInt8, UInt16, or Float32 sample bit-for-bit. BIP-to-BSQ and BSQ-to-BIP use
owned kernels specialized for three, four, and eight bands plus a generic
arbitrary-band implementation. The one-band specialization is the physically
equivalent direct single-band path. Same-layout BIP or BSQ work uses ordered
asynchronous two-dimensional D2D copies.
Views outside those classes, including BIL and spatial steps, use the
`cuda-generic-strided` kernel path. That path reports
each logical sample once in layout-conversion bytes, even when both views have
the same strides.

Preparation accepts optional one-based source indexes in output order.
For a source with `K` bands, an explicit selection of length `M` requires an
`M`-band destination. Repeated indexes write independent output samples.
A nonidentity map uses the generic strided kernel. Identity selection uses
the same accelerated layout paths as the omitted map.

Conversion kernels cap grid dimension x at 65,535 blocks and use a grid-stride
loop, so sample counts beyond one grid pass remain complete without assuming a
device-specific larger maximum grid.

Both source and destination admit general positive sample-aligned strides,
including padding, interior crops and spatial steps.
Width and height match the preparation. The source has its prepared band
count, and the destination has the selected band count. The enqueue validates
dtype, positive sample-aligned strides, forward extents, allocation bounds
and CUDA context. Disjoint writable
samples and disjoint input/output ranges are caller preconditions. Padding bytes are never read as samples or written.
Pinned host allocations, including CUDA-mapped host memory, are refused as
buffers; a device allocation from a foreign context is refused as CUDA unavailable.

The physical traffic target is one source load and one destination store per
logical sample. A converted sample counts once in `copy_bytes`,
`layout_conversion_bytes`, and D2D bytes. Pitched padding is excluded from all
three. A same-layout direct copy has zero layout-conversion bytes.

## Context, stream, and completion ownership

Preparation names an explicit CUDA context. Prepare, enqueue, query, wait,
release, allocation, and destruction temporarily activate that context and
restore the caller's prior current context before return. Any restoration
failure aborts rather than continuing under the wrong context. Enqueue accepts
caller streams, including legacy-default tokens `0`/`1` and the submitting
thread's default token `2`. Python selects the current CuPy stream for
`stream=None`; explicit protocol, integer, `.ptr` and ctypes arguments share
the [stream adapter](python-api.md#cuda-streams). It neither creates a stream nor
synchronizes the device. One prepared object admits one live execution at a
time; release that execution before reusing the preparation, or use distinct
prepared objects for concurrency.

The first mapped enqueue allocates and uploads a retained map with four bytes
per selected band. Each stream orders its copy on the upload event. The
preparation owns the map until its last execution releases it.

Rust `CudaLayoutCopyExecution` retains the source borrow and the destination's
exclusive borrow. C requires source and destination owner records with paired
retain/release callbacks; their leases remain held through event completion.
Python retains the preparation, CUDA Array Interface owners, destination, and
stream owner. An execution lease retains owners through completion; it performs no caller-buffer
overlap admission. The caller guarantees disjoint forbidden accesses, including
concurrent operations. A library-owned pitched BIP allocation also
advertises its outstanding writer stream. CUDA Array Interface producer stream
`0` raises `ValueError` rather than being treated as ready. A fallible explicit destroy
remains retryable, retaining the complete access lease on failure. Python
destructor failures abort the process. The safe Rust
destructor waits on this operation's event; an impossible cleanup or
context-restoration path that cannot preserve ownership aborts instead of
ending a live exclusive borrow.

`query` and `wait` are idempotent. Destroy accepts an already-null handle and
waits only for this execution's event. Receipt timing has separate boundaries:

- `enqueue_time_ns` measures caller-thread time after validation, including
  any initial map allocation and upload, event creation, copy submission and
  completion-event recording.
- `device_execution_time_ns` is CUDA-event elapsed time from the event ordered
  immediately before the payload operation through its completion event.

The receipt reports CUDA-device source and destination residency, exact
layouts, path and logical/output/copy/conversion/D2D bytes. The first successful
mapped submission reports the retained map's allocation, host-to-device bytes
and `cuda-runtime` resource. A retry reports these bytes if an earlier copy
failed after the upload. Reuse reports zero allocation and H2D bytes. D2H bytes
are zero. The allocation API reports convenience allocation metrics.

## Pitched BIP allocation

`CudaBipAllocationPlan` and `cugeo_raster_cuda_bip_allocation_*_v1` provide an
additive CUDA-runtime owner. The caller supplies shape, dtype, CUDA context,
power-of-two sample-aligned row-pitch alignment, and a requested capacity
budget. Planning computes:

```text
logical_row_bytes = width * bands * sample_bytes
row_pitch_bytes = align_up(logical_row_bytes, alignment)
minimum_extent_bytes = (height - 1) * row_pitch_bytes + logical_row_bytes
requested_bytes = row_pitch_bytes * height
```

Every calculation is checked. Capacity below `requested_bytes`, including one
byte below, fails before `cudaMalloc`; no partial owner is returned. The info
record reports the exact context, device ordinal, pitch/alignment, minimum
extent, requested capacity, caller budget, one allocation, requested-byte high
water, and `cuda-runtime` resource identity. Allocator-internal size and CUDA
driver overhead are not claimed as measured.

C options flag `CUGEO_RASTER_CUDA_BIP_CAPACITY_INCLUDES_CONTROL` also charges
`control_budget_bytes`, a reservation for the retained native owner and shared
ownership control, before allocation. The info record repeats this flag.
Device-only capacity remains the default. Neither mode includes opaque runtime
or allocator overhead. Bounded file output uses the combined reservation mode
and retains this owner through returned CuPy views.

Rust owners should call fallible `CudaBipAllocation::close`; C callers use the
fallible pointer-to-handle destroy function. A CUDA free failure preserves the
pointer and owner for retry, and a C destroy while foreign owner leases exist
returns an error without consuming the handle. Repeated close after success is
a no-op. Destructor cleanup is only a last resort and aborts rather than
silently discarding a pointer after a free or context-restoration failure.

Python `CudaBipAllocation.__cuda_array_interface__` presents CHW with explicit
strides `(itemsize, row_pitch, bands * itemsize)`. It never describes pitched
storage as implicitly contiguous.

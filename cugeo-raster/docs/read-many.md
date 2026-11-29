<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Same-dataset native batch reads

`read_many` plans and executes multiple native TIFF windows from one open
dataset. It is intended for workloads that can share physical tiles or strips
and amortize one native submission across many caller-owned outputs. The
portable route is synchronous host execution; it does not create a
language-runtime thread pool, dispatch to a GPU codec, or fall back to GDAL.
Its reusable native plan may own a bounded I/O worker pool selected by
`max_workers`; Python still makes one synchronous C call and creates no Python
workers.

The operation has two boundaries:

```text
ordered pointer-free request specifications
  -> immutable dataset-bound plan + reusable bounded chunk arena
  -> one execution submission with caller-owned destinations
  -> ordered per-request results + one aggregate receipt
```

Planning and execution each cross the C ABI once for the complete array. The
Python wrapper may loop to construct descriptors, but `read_many_into` calls
`cugeo_raster_dataset_read_many_v1` exactly once and never submits a scalar native
read for an individual request.

## Scope and destination contract

One plan belongs to the exact open `Dataset`/`RasterSource` instance that
created it and to that instance's image-family fingerprint. It cannot be used
with a separately opened handle, even if both handles name the same path. A
plan may contain requests for different reported IFD/SubIFD image indices in
that one dataset.

Every `ReadRequest` has a caller-selected, batch-unique unsigned 64-bit ID, an
image index, a non-empty in-bounds `Window`, and an exact destination schema.
Python's window-only shorthand derives the ID from the request position.
Requests and results remain in input order. Duplicate windows are valid when
their IDs are distinct. Their physical chunk references are deduplicated, and
one materialized native chunk is scattered to every consumer.

The pointer-free planning schema fixes all of the following:

- native sample type, width, height, and band count;
- host residency;
- positive, sample-aligned row, pixel, and band byte strides; and
- the exact forward byte extent addressed by those dimensions and strides.

At execution, the pointer and allocation extent may change, but every fixed
field must match. The allocation must cover at least the planned addressed
extent. Every request is preflighted for identity, shape, type, positive aligned
strides and extent before pixel mutation. The caller guarantees disjoint writable
samples, disjoint destinations and forbidden input/output overlap; runtime alias
validation is absent.

Destinations remain caller-owned and live through the synchronous call. Rust and
C retain named dimensions and BIP/BIL/BSQ or general positive strides. Python
uses HW for scalar imagery and CHW for rank-three imagery, independently of
packing. `plan.layouts` describes physical stride classes. Supplied outputs keep
identity; advanced host allocation creates CHW arrays. Ordinary allocating file
collections instead contain CuPy images and preserve collection structure.

The host route reads TIFF-native `UInt8`, `UInt16`, `Int16`, `Int32`,
`Float32`, and `Float64` samples. Each destination may independently use any
of these six types; its band count must match the selected image. Python
`out_dtype` controls allocated results and supplied outputs determine their own
types. Omission preserves each request's source dtype. Plans freeze destination
types and strides; conflicting execution options raise `ValueError`.
Native band order is preserved. Storage conversion follows the
[array contract](array-contract.md#types-and-numerical-rules); color, scale/offset,
mask, nodata and radiometric conversion are absent. The route
inherits the native reader's qualified uncompressed plus LZW/Deflate TIFF,
byte-order, tiled/striped, and contiguous/separate-planar constraints. Classic
TIFF compressed fixtures are oracle-qualified; compressed BigTIFF remains a
named fixture gap rather than an implied claim. Unsupported
compression or sample storage fails explicitly; metadata such as nodata and
masks remains reported metadata and is not applied to these raw native reads.

## Deterministic sharing and memory budget

Planning builds a bipartite graph between requests and physical TIFF chunks.
Each connected component is atomic: all requests that share any chunk, and all
chunks needed by those requests, stay in the same sub-batch. This provides two
important invariants:

- no request is partly scattered at a cancellation boundary; and
- a unique physical chunk is read/materialized at most once in the batch and
  then scattered to all of its consumers.

Components are ordered by their lowest request position and packed greedily
under `memory_budget_bytes`. Within a sub-batch, chunks are ordered by physical
file offset. Contiguous ranges are coalesced into vectored positional reads on
Linux (`preadv`); portable builds use positional reads into the same reusable
arena. Endian conversion, when required, occurs once per materialized chunk
before scatter. The reported planned strategy is `bounded-chunk-staging`; this
is not a direct file-to-destination path. An execution served entirely from
the optional encoded-chunk cache reports `bounded-chunk-cache`. Batch
execution can consume encoded-LRU entries that already exist on the dataset,
but misses do not populate that LRU. Repeating a batch therefore warms only
the operating-system page cache unless another read path populated the
dataset cache.

The default budget is 64 MiB. `memory_budget_bytes` is the ceiling for the
plan's **total retained requested capacity**, not merely its active pixel
payload. It includes the reusable payload arena, immutable request/chunk/
sub-batch schedule capacities, reusable workspace and I/O scratch, requested
worker-stack bytes, and requested queue element storage. The separately owned
dataset encoded-chunk cache is reported by capacity, resident bytes, and
projected batch high-water, but is excluded because it can be shared by
multiple plans. Caller destinations, C/Python descriptor storage, allocator
metadata/size-class slack, OS thread guards, and RSS are also not charged to
the native plan budget.

`max_workers=0` selects one worker below 32 MiB of aggregate logical output and
`min(8, available_parallelism)` with a minimum of one at or above 32 MiB. The
resolved ceiling is also capped by the number of independent candidate jobs.
An explicit value in `1..=8` bypasses the size threshold but remains capped by
available parallelism and candidate work. The plan creates and retains that bounded
native pool and reports its resolved `worker_count`. It may assign fewer
workers to an execution sub-batch based on independent storage ranges, payload
size, and scatter work. The receipt reports the peak native execution workers
assigned to storage or scatter. Any started sub-batch includes the controller
lane and therefore reports at least one; zero means cancellation prevented all
sub-batch work. The controller-only one-worker route creates no worker thread.
Plan information separately reports retained worker-stack count and exact
requested bytes, queue requested slot-storage bytes, and each jobs/results
queue's item capacity. Each slot charge includes its work/result value and
sequence word. The fixed rings, shared reader/gate state, and thread-handle
vector are built through fallible reservations before the first worker spawn;
execution does not grow them. The pool joins every successfully spawned worker
before releasing the stable shared state, including partial-construction
failure. All worker resources are zero for the controller-only route.
Allocator bookkeeping, standard-library thread control blocks, and OS thread
guard pages have no exact byte query.

`minimum_required_bytes` is the smallest total retained-capacity budget that
can hold every fixed retained resource plus the largest indivisible connected
component. Planning fails before execution below that exact value. With
sub-batching disabled, the payload part must hold the full deduplicated batch.
With it enabled, `peak_planned_live_bytes` is the largest packed payload range;
the total retained request remains at or below the selected budget. Planning
allocates the arena and other retained storage once.

The plan is opaque and is not a portable serialized file format. Its owned
workspace is protected by a mutex, so simultaneous executions of the same
plan serialize. Reuse one plan for sequential repetitions; create distinct
plans when execution concurrency is required. In Python, keep the originating
`RasterSource` open until the plan is closed. A Python plan also reuses its
native request/result/receipt descriptor arrays behind a per-plan lock, so
execution and close remain serialized even when `ctypes` releases the GIL.
Closing the plan drains and joins its native workers.

## Cancellation, failure, and atomicity

Cancellation is a thread-safe flag observed before the first sub-batch and
between subsequent atomic sub-batches. It cannot interrupt a read or scatter
inside a sub-batch. A cancelled execution is a successful API call with a
`CANCELLED` receipt: fully scattered requests are `COMPLETED`, and unstarted
requests are `CANCELLED`.

Per-request statuses are authoritative. A chunk-connected component can
contain noncontiguous request positions, so completed results can appear after
an earlier cancelled position. `completed_prefix` (Python also exposes
`completed_prefix_count`) is exactly the length of the leading run of
`COMPLETED` results; it is not necessarily equal to `completed_requests`.

A validation, capacity, plan-identity, or layout error occurs during full-array
preflight and modifies no destination pixels. Rust returns `Err`; C returns a
non-success code and, after successful ABI-record preflight, a semantically
empty receipt; Python raises the ordinary validation or cugeo-raster exception.
The C ABI's initialization of valid result/receipt records follows its normal
versioned-output rules and is separate from destination-pixel atomicity.

A runtime I/O or corrupt-data failure after preflight produces a `FAILED`
receipt. No pixels from the failing atomic sub-batch are scattered. Its
requests are `FAILED`, earlier successful requests remain `COMPLETED`, and
unstarted requests remain `PENDING`. Rust returns the typed receipt with
`failure_message()`. C fills the ordered results and receipt, returns a
non-success code, and puts the diagnostic in `cugeo_raster_error`. Python raises
`ReadBatchError`; its `batch`, `outputs`, `results`, and `receipt` attributes
preserve that partial state.

## Plan estimates and execution metrics

Plan information describes the full requested schedule. A receipt describes
actual work observed through completed sub-batches, plus attempted system calls
and the terminal status. Per-request byte counts describe that request before
cross-request deduplication; aggregate plan/receipt counts deduplicate chunks.

| Field | Meaning |
| --- | --- |
| `max_workers` | Requested plan policy ceiling: zero selects the bounded native default; explicit values are 1 through 8. |
| `worker_selection` | Typed reason for the ceiling: explicit policy, automatic output below 32 MiB, or automatic output at/above 32 MiB. |
| `automatic_worker_threshold_bytes` | Frozen 32 MiB automatic-policy crossover. Explicit policies report it for inspection even though they bypass it. |
| `worker_candidate_jobs` | Number of independent jobs available to cap the resolved worker count. |
| `worker_count` | Plan: resolved retained native-worker ceiling. Receipt: peak native execution workers assigned to storage or scatter; at least one for any started sub-batch and zero only when cancellation prevents all work. |
| `worker_stack_bytes` | Plan-only exact stack reservation requested for retained worker threads; zero for the controller-only route. |
| `worker_stack_count` | Number of retained worker threads receiving the requested stack size; zero for the controller-only route. |
| `worker_queue_requested_bytes` | Exact requested slot-storage bytes across retained jobs/results queues, including each slot's sequence word; excludes allocator bookkeeping. |
| `worker_queue_capacity` | Plan-only bounded item capacity of each retained shared jobs/results queue; zero for the controller-only route with no queues. It is not a byte or allocator-overhead measurement. |
| `payload_arena_required_bytes`, `payload_arena_alignment_bytes` | Retained reusable payload capacity and its required alignment. Encoded staging and endian-conversion scratch are named peak portions of this arena, not additional charges. |
| `schedule_bytes`, `workspace_io_scratch_bytes` | Exact requested capacities retained for immutable scheduling and reusable execution/I/O workspace. For compressed plans, workspace bytes include the exact fixed allocation requests of only the retained LZW and/or Deflate owner kinds. |
| `codec_scratch_bytes` | Named non-additive codec subset spanning the decoded-chunk arena plus one-byte overrun guard and fixed retained codec-owner state. It is zero for an uncompressed-only plan. |
| `total_retained_host_requested_bytes` | Enforced sum of capacities explicitly requested by cugeo-raster for the payload arena, schedule, reusable workspace (including retained codec owners when needed), worker-stack requests, and queue element storage. It excludes the dataset-owned cache. |
| `retained_allocation_count` and resource/exactness fields | Count of nonempty requested retained resources, their Rust-global/system-stack attribution, exact requested-byte status, and explicit absence of allocator-exact/measured bytes. Boolean ABI fields are restricted to zero or one. |
| `chunk_cache_capacity_bytes`, `chunk_cache_resident_bytes`, `chunk_cache_high_water_bytes` | Separately owned dataset cache state at planning; visible but not charged to the plan. Batch misses do not populate it. |
| `system_calls` | Attempted positional read syscalls, including a failed attempt; contiguous buffers can share one `preadv` call. |
| `storage_read_time_ns` | Receipt wall time for encoded-cache lookup/copy and positional storage reads, including waits for native workers. |
| `decode_endian_predictor_time_ns` | Receipt wall time for the decode/endian/predictor stage. It covers native materialization and applicable endian work; unsupported predictor lanes fail. |
| `scatter_conversion_time_ns` | Receipt wall time for scatter and reported layout conversion into caller destinations. |
| `unique_blocks` | Distinct physical TIFF chunks represented by the reported aggregate work. |
| `duplicate_blocks` | Chunk references beyond the unique set; this exposes sharing from duplicate or overlapping windows. |
| `requested_bytes` | Logical native sample bytes requested by the represented completed requests. |
| `stored_bytes` | Stored-format bytes materialized after deduplication. Uncompressed chunks count selected slabs and exclude unused trailing tile payload; compressed chunks count the complete encoded block required by the stream decoder. Cache hits still count. Consult `cache_hits` and `system_calls` to distinguish cache service from file I/O. |
| `read_amplification` | Deduplicated `stored_bytes / requested_bytes`. Plan information covers the full batch. A receipt covers committed completed sub-batches and reports no value exactly when its `requested_bytes` is zero. |
| `decoded_bytes` | Native uncompressed chunk-layout bytes materialized after deduplication. |
| `output_bytes` | Logical sample bytes successfully scattered to caller destinations. |
| `conversion_bytes` | Logical output bytes requiring endian, native dtype or source/destination layout conversion; color conversion is absent. |
| `cache_hits` | Unique chunk materializations served by preexisting entries in the dataset's optional encoded-chunk cache; batch misses do not insert entries. |
| `subbatch_count` | Atomic sub-batches completed and committed to destinations. |
| `peak_planned_live_bytes` | Planned reusable arena high-water mark, not process RSS or total caller memory. |
| `active_payload_high_water_bytes` | Receipt peak payload-arena range activated by sub-batches that actually started; zero for pre-cancellation. |
| `transient_host_high_water_bytes` | Peak execution-created requested host storage. The C ABI includes its preflight/marshalling vectors; Rust direct execution reports its native transient peak. |
| `retained_plan_requested_bytes` | The plan-retained requested total held during execution. |
| `execution_allocation_count`, `execution_allocation_bytes` | Execution-call allocation requests and their requested bytes. The C ABI uses one checked, aligned allocation containing its request-count-scaled preflight/marshalling regions; Python's ctypes descriptor arrays are plan-retained separately. |
| `physical_storage_range_count` | Coalesced physical ranges submitted to positional I/O, including a terminal failed range. |
| device/pinned/transfer/codec fields | Device bytes, pinned-host bytes, and H2D/D2H transfers are explicitly zero for this native host TIFF route. Codec scratch and fixed codec-owner resources are zero only for wholly uncompressed plans; compressed plans account the decoded arena, guard, and fixed owner state as described above. |

`selected_blocks` and the byte fields in each `ReadResult` retain the
request-local view, so their sum can exceed the deduplicated receipt. Compare
`plan_id` in plan information and the receipt when associating measurements.
Rust and Python expose absent receipt amplification as `None`; the C records
pair `read_amplification` with `has_read_amplification` and zero the numeric
field when it is absent.

Stage timers are saturating nanosecond wall-clock observations accumulated over
the synchronous sub-batches. Parallel storage reports controller-observed wall
time rather than summed worker CPU time. Queueing, validation, receipt
construction, and other call overhead mean the three values need not sum to
end-to-end latency.

## Python: one reusable 64-window submission

This example makes 32 windows and duplicates each once under a different ID.
All 64 output arrays are allocated before planning and reused on every call.

```python
import numpy as np
import cugeo.raster

windows = [
    cugeo.raster.windows.Window((i % 8) * 64, (i // 8) * 64, 64, 64)
    for i in range(32)
]
requests = tuple(
    cugeo.raster.io.ReadRequest(window, image=0, request_id=10_000 + i)
    for i, window in enumerate(windows + windows)
)

with cugeo.raster.lowlevel.RasterSource("image.tif") as source:
    image = source.info["images"][0]
    dtype = np.dtype(image["dtype"])
    bands = image["bands"]
    outputs = tuple(
        np.empty((bands, request.window.height, request.window.width), dtype=dtype)
        for request in requests
    )
    policy = cugeo.raster.io.ReadPolicy(memory_budget_bytes=64 << 20, max_workers=0)
    with source.plan_reads(
        requests, out=outputs, policy=policy
    ) as plan:
        first = source.read_many_into(plan, outputs)
        second = source.read_many_into(plan, outputs)

assert all(actual is expected for actual, expected in zip(first.outputs, outputs))
assert all(result.status is cugeo.raster.io.ReadStatus.COMPLETED for result in first.results)
assert first.receipt.completion is cugeo.raster.io.ReadBatchCompletion.COMPLETE
```

`source.read_many(requests)` allocates host CHW arrays in the advanced
`RasterSource` API. Passing `out=` or using `read_many_into` reuses caller
storage. Policy keywords create an implicit plan and cannot override an existing
plan. `max_workers=` cannot be combined with explicit `policy=`.

## Rust sketch

The Rust surface separates pointer-free `ReadRequestSpec` values from the
borrowing `ReadRequest` values used at execution. The following focuses on the
batch lifecycle; checked buffer construction is shown explicitly because it is
part of the safety contract.

```rust,no_run
use cugeo_raster::io::{
    BackendPolicy, ReadDestinationSpec, ReadPolicy, ReadRequest,
    ReadRequestSpec, ReadResult,
};
use cugeo_raster::{Dataset, NativeRasterMut, NativeSampleType, Window};

fn example() -> cugeo_raster::Result<()> {
let dataset = Dataset::open("image.tif")?;
let sample_type = NativeSampleType::U16; // obtain from dataset image metadata
let bands = 3usize;
let windows = (0..32)
    .map(|i| Window::new((i % 8) * 64, (i / 8) * 64, 64, 64))
    .collect::<cugeo_raster::Result<Vec<_>>>()?;
let windows = windows.iter().chain(windows.iter()).copied().collect::<Vec<_>>();
let element = sample_type.size();
let specs = windows.iter().enumerate().map(|(i, window)| {
    let pixel = bands * element;
    let row = window.width() * pixel;
    let extent = window.height() * row;
    Ok(ReadRequestSpec::new(
        10_000 + i as u64,
        0,
        *window,
        ReadDestinationSpec::new(
            window.width(), window.height(), bands, sample_type,
            row, pixel, element, extent,
        )?,
    ))
}).collect::<cugeo_raster::Result<Vec<_>>>()?;
// `new` uses max_workers=0; call `with_max_workers` for an explicit 1..=8 cap.
let policy = ReadPolicy::new(BackendPolicy::NativeTiff, 64 << 20, true)?;
let plan = dataset.plan_reads(&specs, policy)?;

let mut storage = specs.iter()
    .map(|spec| vec![0u8; spec.destination().minimum_extent_bytes()])
    .collect::<Vec<_>>();
let mut requests = specs.iter().zip(storage.iter_mut()).map(|(spec, bytes)| {
    let d = spec.destination();
    // SAFETY: each Vec is a distinct, live, writable allocation covering the
    // declared forward extent and is held until synchronous execution ends.
    let raster = unsafe { NativeRasterMut::from_raw(
        bytes.as_mut_ptr(), bytes.len(), d.width(), d.height(), d.bands(),
        d.row_stride_bytes(), d.pixel_stride_bytes(), d.band_stride_bytes(),
        d.sample_type(),
    )? };
    Ok(ReadRequest::new(spec.request_id(), spec.image_index(), spec.window(), raster))
}).collect::<cugeo_raster::Result<Vec<_>>>()?;
let mut results = vec![ReadResult::default(); requests.len()];
let receipt = dataset.read_many_into(&plan, &mut requests, &mut results, None)?;
assert_eq!(receipt.completed_requests(), 64);
Ok(())
}
```

## C sketch

The C ABI uses exact-size versioned records with zero flags and reserved
fields. This abbreviated sketch assumes every call is checked and all
destinations are distinct, correctly typed, and live through execution.

```c
cugeo_raster_read_request_spec_v1 specs[64] = {0};
cugeo_raster_read_request_v1 requests[64] = {0};
cugeo_raster_read_result_v1 results[64] = {0};
cugeo_raster_read_policy_v1 policy = {0};
cugeo_raster_read_batch_receipt_v1 receipt = {0};
cugeo_raster_read_batch_plan *plan = NULL;

policy.abi_size = sizeof(policy);
policy.backend = CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF;
policy.allow_sub_batches = 1;
policy.max_workers = 0; /* one below 32 MiB output; bounded parallelism above */
policy.memory_budget_bytes = CUGEO_RASTER_READ_DEFAULT_MEMORY_BUDGET_BYTES;
receipt.abi_size = sizeof(receipt);

for (uint64_t i = 0; i < 64; ++i) {
  uint64_t base = i % 32;
  specs[i].abi_size = sizeof(specs[i]);
  specs[i].request_id = 10000 + i;
  specs[i].image_index = 0;
  specs[i].window = make_window((base % 8) * 64, (base / 8) * 64, 64, 64);
  set_packed_bip_spec(&specs[i], 64, 64, bands, native_sample_type);

  requests[i].abi_size = sizeof(requests[i]);
  requests[i].request_id = specs[i].request_id;
  requests[i].image_index = specs[i].image_index;
  requests[i].window = specs[i].window;
  requests[i].destination = make_caller_owned_native_raster(outputs[i]);
  results[i].abi_size = sizeof(results[i]);
}

CHECK(cugeo_raster_dataset_plan_reads_v1(
    dataset, specs, 64, &policy, &plan, &error) == CUGEO_RASTER_SUCCESS);
CHECK(cugeo_raster_dataset_read_many_v1(
    dataset, plan, requests, 64, results, 64, NULL, &receipt, &error)
    == CUGEO_RASTER_SUCCESS);
cugeo_raster_read_batch_plan_release_v1(plan);
```

`make_window`, `set_packed_bip_spec`, `make_caller_owned_native_raster`, and
`CHECK` stand for application helpers; each versioned nested record must also
carry its required `abi_size`. See `include/cugeo/raster/raster.h` for the authoritative
record layouts and release functions.

The reproducible 64-window correctness and timing harness is documented in
[the same-dataset benchmark guide](read-many-benchmark.md).

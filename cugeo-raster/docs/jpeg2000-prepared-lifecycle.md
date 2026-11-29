<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prepared JPEG2000 lifecycle contract v1

This document defines the JP2 prepared-lifecycle contract implemented by the
optional direct `nvjpeg2k` product feature for the Sentinel-2 workflow.
Checked-in fixtures remain contract evidence distinct from the real
Sentinel-2 qualification recorded below.
The executable source of the field and negative matrices is
`config/jpeg2000-prepared-contract-v1.json`; run
`python3 tools/check-jpeg2000-prepared-contract.py` after changing it.

## Decision

Preparation retains one CUDA context, an immutable source binding and a shared
Pool. Omitted pools resolve the native context default; explicit pools use the
same executor. One native State owns the dynamic Slot manager shared by scalar
and batch work. Preparing reserves no Slot, output bank, arena or mapping.
Each scalar execution claims one Slot. The shared guard validates acquisition
and reserves that Slot before SDK work. An owned claim retains the State,
immutable Binding and resource owners while independent Slots execute outside
the shared guard. Shutdown rejects new claims and lets accepted claims finish;
a setup failure retires its claim and notifies the same availability generation.
Each batch claims one of two output banks and its useful population of distinct Slots transactionally. The checked
State ceiling is twice the per-bank scheduling ceiling: automatic policy allows
eight lanes per bank and sixteen native Slots. Byte and allocation-record
capacities remain aggregate MemoryResource limits.

Each enqueue takes an explicit caller stream. Python may omit it to use the
preparation stream as a convenience. Decode, affine sampling and partial-failure
drain use that operation stream. One preparation admits at most one live
execution; another enqueue is InvalidArgument (code 1). Shared bank or Slot
contention instead returns successful WOULD_BLOCK with owned availability and
no submitted work. Python returns None, or waits for admission with
`wait_for_slot=True` before retrying. This wait holds no lifecycle or acquisition
lock and does not wait for the resulting GPU execution.

Both historical candidate names remain explicit policy values:

| Value | Meaning |
| ---: | --- |
| 1 | retained nvImageCodec/nvJPEG2000 candidate |
| 2 | direct nvJPEG2000 candidate |

There is no automatic policy and an explicit route never falls back. A
preparation or enqueue records its first typed route rejection. Unsupported
container/codestream forms fail earlier, while opening `Jpeg2000Source`, and
therefore are not represented as unreachable prepared-route reasons. The
production feature implements only value 2; value 1 remains a comparator
policy, not a second prepared implementation.

## Owners and state transitions

```text
Jpeg2000Source::open(path)
  advisory native bounded container/codestream inspection
          |
          v
prepare_device(options, resources)
  verify current context and explicit stream
  -> bounded read of the source as it exists at prepare time
  -> parse immutable owned host snapshot (authoritative facts)
  -> retain one shared native State and immutable source Binding
          |
          v
Prepared (ready) -- enqueue(selection, destination, stream) --> Execution (in flight)
    ^                         busy while live                 |
    |                                                        |
    +---------------- successful fallible close <--- query / wait / receipt
```

A native source binding owns image, component, precision, type, tile and
resolution facts and retains the immutable compressed snapshot without
copying it. Scalar prepared and execution owners retain that binding separately
from mutable decoder state. The native owner retains bounded decode-state and
codestream slots. Preparing retains a binding without claiming a slot; scalar
enqueue claims one slot, without a batch arena or mapping bank. The slot retains
its source binding through execution close. Batch lanes retain their desired
binding and attach to the same slot records. At the native boundary, replacing
a decoder binding leaves launched lanes on their retained bindings. Binding a
lane records its source. The decode worker synchronizes the reserved slot's
last stream before preparing the slot's codestream. A synchronization or
codestream close failure returns a typed error and releases the worker lease.
The lane retains its source and slot claim for retry. A failed SDK codestream
close consumes that parsed handle, so the worker reparses its retained source
on retry. Failure to close a candidate codestream is terminal. Retained bindings
survive A/B/A source changes without sharing mutable image metadata.

The prepared owner retains the binding, so the source may close after
preparation. An execution retains the binding, backend state and caller
destination borrow, so the prepared owner may close after enqueue without
invalidating that execution. Query and wait retain the slot claim and binding
until execution close, which observes the owned completion chain before
returning the slot. A native owner that can rebind another source also performs
host synchronization of the decoder stream before returning its state. An
affine execution retains this claim through its outer close chain.
Closing the prepared owner removes only its ability to accept another enqueue.
The Pool retains idle native state; trim retires eligible idle storage.
Its State and configured native admission survive until final native cleanup.

Batch calls claim one arena/mapping bank and all selected state slots before
per-slot binding or codec setup. An unavailable bank or state returns private
successful WOULD_BLOCK with no pending owner; earlier claims are rolled back.
All compatible source and pool batch entry points use this shared availability;
actual capacity refusals keep resource code 8. A provisional owner retains every launched lane,
gather and earlier wave until safe transfer to the pending batch or failure
drain. A gather query uses its existing completion event and keeps bank/state
claims. Event readiness does not replace host lane synchronization. Complete
or close returns those claims only after the gather and lanes are quiescent.
Partial-submission cleanup preserves the primary error after successful drain;
unsafe rollback and destructor cleanup abort. Each scalar preparation and
acquired batch bank retains its own immutable source binding.

`prepare`, `enqueue`, `query`, and `wait` require the captured context to be
current. The context is borrowed and must remain live through all retained
owners' cleanup. Ordinary cached reads keep prepared/pool/resource owners after
a read completes; they do not retain the CUDA primary context. Close sources
and other consumers, close explicit pools/resources, and shut down the context
default before releasing, resetting or destroying its context. A primary-context
retain held by the caller does not prevent an explicit reset from invalidating
resources. Context identity checks do not recover externally destroyed owners.
Fallible prepared and execution close activate the stored context,
wait for the owned completion chain where necessary, destroy state in reverse
creation order, and restore the caller context. Cleanup failure retains the exact
cuGeo owner for retry. When an allocator free fails, nvJPEG2000 0.12 still
consumes the decode-state handle. Parsed-stream destroy consumes its handle
even on error. The adapter clears those raw handles and a retry continues the
remaining cleanup with the live parent owner. Quarantined resource records keep
their charges until safe resource teardown; a free error does not prove
allocation exhaustion.
Caller-context restoration failure is terminal and aborts.
Scalar owners keep one immutable source binding. Execution close performs
host synchronization of the decoder stream before returning its state claim,
to satisfy nvJPEG2000 0.12's decode-state reuse rule. The released SDK also
permits synchronizing an event recorded on that stream; the adapter uses stream
synchronization. Query and wait observe
completion and retain that claim until close. Foreign destruction and allocator callbacks may still
block or synchronize; close provides no stronger isolation guarantee.
Legacy void release and language finalization abort when cleanup cannot be
proven. The implemented direct adapter reports an asynchronous CUDA failure
from query or wait while retaining the execution and refreshing allocator
facts before propagating that primary completion error. Close as first
observer waits, refreshes before destruction, reports a completion failure
while retaining the handle, and cleans the already-observed chain on retry. A
secondary receipt-refresh failure never hides the primary completion failure.

Preparation is transactional. A partial foreign setup is destroyed before an
ordinary error returns. Enqueue validates the complete selection and
destination before acquiring the one-in-flight lease. If a codec may have
submitted work but cannot return an execution, it must drain and clean that
work before returning an error; inability to prove quiescence is fail-stop.
After an execution has been returned, asynchronous failure is observed by
query, wait, or close and never releases caller ownership implicitly.
`query` distinguishes a successful incomplete result (`complete=0`) from a
query error. Query and wait errors retain the execution. If close is the first
observer of an asynchronous device error, it reports that error once and
retains the exact handle; retry closes the already-quiesced chain. A cleanup
failure is independently retryable. These states, including prepare-context
mismatch, are rows of the negative matrix in
`config/jpeg2000-prepared-contract-v1.json`.

## Compressed bytes and capacity

`Jpeg2000Source::open` remains an advisory native metadata operation. It does
not choose a CUDA backend or capture a stream. Open retains the exact file
descriptor and its length. Preparation reads that descriptor once, subject to
its capacity, and reparses the resulting immutable snapshot. Path replacement,
symlink retargeting, and later current-directory changes therefore cannot
substitute another inode between open and prepare. Before preparation, the
retained descriptor bytes are reparsed and the complete container,
reference-grid, resolution-count, metadata-authority, and georeference facts
must still equal the open-time facts; same-inode metadata mutation rejects.
The snapshot facts are authoritative for the prepared owner and its receipt.
The selected adapter receives retained memory and never reopens the path.
Prepared owners made concurrently from one source share one immutable snapshot
through reference-counted native ownership. The source keeps one strong cache,
so repeated reads through the same open dataset do not reread or reallocate the
compressed file. Native Pool bindings may retain the snapshot after source or prepared close;
the final binding release frees its bytes.

`max_compressed_bytes` is mandatory and nonzero. File length is checked
before allocating the snapshot; a file larger than the limit is rejected with
`compressed-file-too-large`. Files that cannot fit `usize` are rejected.
Short reads and snapshots that are empty, truncated, malformed, or otherwise
invalid reject in prepare preflight before backend allocation. This is an
immutable snapshot-at-prepare contract, not a stable-file protocol.

Device and pinned-host codec scratch each have two states:

- `explicit-capacity`: a nonzero requested-byte ceiling enforced through a
  backend allocator/callback; or
- `unknown`: permitted only for an explicitly selected backend and reported
  as unknown, never as zero.

If an explicit bound is requested and the selected backend cannot enforce it,
preparation rejects with `scratch-bound-unavailable`. CUDA pool reservation,
foreign allocation high water, and allocator bypass are separate receipt
facts. Caller output is excluded from retained/scratch capacities and is
reported as logical, addressed, and caller-declared capacity bytes.

During enqueue, a failing SDK call is a resource error (code 8) when its
allocator callbacks record a memory refusal, including through scalar C and
affine composition. Evidence belongs to the current operation, its submitting
host thread and its decoder owner. The adapter checks aggregate native-budget
refusal first, explicit device or pinned scratch-capacity refusal second, and
CUDA memory-allocation failure last. The execution output is null; the scalar
rejection receipt reports `backend-rejected`.

Without matching memory evidence, raw nvJPEG2000 statuses, including allocator
failure (5) and execution failure (6), remain backend errors. cugeo-raster
host-control allocation failures also remain backend errors.
Destination and selection preflight keep their precise semantic rejection
receipts. Preparation retains its separate `scratch-bound-unavailable` behavior
for explicit scratch-capacity refusal. Rust preparation reports a proven CUDA
memory-allocation failure as the resource error `Error::ResourceLimit`. The C entry
point `cugeo_raster_jpeg2000_prepare_device_v1` preserves proven resource failures
as code 8 with a null prepared output and a `backend-rejected` receipt.
Compressed-snapshot capacity preflight at the scalar C/Python boundary reports
code 2 with `compressed-file-too-large`, including when the snapshot is cached.
Rust preparation and affine preparation retain `Error::Buffer` (C/Python code 3)
for the same snapshot limit. Python preserves the native receipt in
`Jpeg2000RejectedError` and the native error code in its exception cause. These
classifications use the existing error codes and ABI.

Construct a Pool with an existing device/pinned MemoryResource pair to set its
finite byte and record capacities. `Jpeg2000PrepareOptions::with_pool`, the C
options' nullable `pool`, and Python `pool=` select it. Omission resolves the
native context default. There is no source-private resource or decoder fallback.
The default pool has no device scratch byte ceiling and uses up to 256 device
records. Pinned limits are 64 MiB and 128 records. SDK states and byte backing
grow on demand.

Optional scalar resource arguments validate the actual configured resource pair;
they do not attach resources or construct an anonymous pool. An explicit scratch
limit must equal the configured hard capacity. Omission inherits it. The common
Pool policy validator rejects conflicting lane, native, arena and scratch limits
with code 1. Requested limits remain separate from effective resource facts in
receipts. Counters are cumulative provider facts, including other users, without
per-operation attribution.

A PoolConfig may capture one explicit MemoryAdmission at construction. Its N-byte
lease is acquired once, retained through final native cleanup, and reused by
readers and executions. Another admission owner cannot be attached later. Pool
close releases a reference; shutdown stops acquisitions across all references
and wakes waiters without cancelling retained work. Prepared and source close
also release references. Native state retains both resources through the final
SDK destructor callbacks. Callbacks forward the SDK stream unchanged, including
stream 0. Pinned allocations are host-ready on callback return. Pending and
quarantined frees remain charged; provider failures never select another allocator.
Keep context and operation stream alive through successful execution close.

An ordinary JPEG2000 iterator has a separate output admission that defaults
to 1 GiB. It charges each whole backing while a queued submission or
suspended delivery retains it. The decoder pool has its own native capacity
and keeps its configured admission independently. Caller-only outputs keep
their storage after the iterator releases its lease.

Runtime allocator calls may block the host or synchronize. Multi-tile reduced
enqueue synchronizes the decoder stream between selected tiles before reusing
its decode state. A one-selected-tile enqueue needs no inter-tile wait. The
returned execution covers the final stage; submission has no nonblocking or
latency guarantee. `host_submission_ns` includes callback time;
controller-wait and codec-internal transfer bytes remain typed unknown.

The ordinary `DatasetReader.read()` full-source path automatically selects up to
eight decoder workers. Native-resolution multi-worker reads with zero tile
origins use a shared queue of horizontal one/two-native-tile ROIs, largest area
first, through the same DecodeImage API. Each worker waits and closes its
execution before taking another job. Direct partitioned reads reuse one bounded
compatible group of streams, preparations and host workers per open source.
Calls serialize with each other and source close; compatibility changes and
errors retire the group after draining submitted work. The group retains no
caller output or per-read views. Reduced-resolution reads keep their fixed
rectangles; affine reads keep their per-call resources.
Omitted device and pinned scratch caps
inherit the selected Pool's immutable capacities. Readers and executions share
the automatic pool, which draws device scratch from available CUDA memory and
has a 64 MiB pinned scratch cap. Explicit scratch caps must match
the selected Pool's capacities. The separate compressed-snapshot ceiling defaults
to 256 MiB.

Automatic partition counts are current qualified defaults rather than portable
hardware optima. `decoder_partitions`, `device_scratch_bytes`,
`pinned_scratch_bytes`, and `max_compressed_bytes` expose the policy without
requiring them for the Rasterio-familiar call. Automatic planning may
downshift; an explicit partition count either runs exactly or rejects.
The same policy covers exact selected-resolution decode and ordinary nearest
windows with resizing, fractional bounds, clipping or integer boundless
padding. Destination partitions are disjoint. Each native ordinary preparation
keeps the original global request and a validated destination rectangle;
source ROI and coverage come from that native plan. Its sampler evaluates
global destination indices before applying the original map. The compressed
snapshot is shared and no stitched output is allocated. An exact
selected-resolution decode uses reduced tile-aligned source windows and no
affine intermediate. Advanced affine calls retain their translated local maps
and explicit caller-stream lifecycle.

## Resolution, window, and output

The public resolution selector is `discard_levels`. Zero is full resolution.
The native snapshot parser carries the JPEG2000 SIZ reference-grid facts
`Xsiz`, `Ysiz`, `XOsiz`, and `YOsiz`; it does not discard the image origin. At
discard level `d`, the selected reference-grid bounds are
`ceil(XOsiz / 2^d) .. ceil(Xsiz / 2^d)` and likewise for Y. Width and height
are the reduced limit minus the reduced origin. For example, X bounds 3..130
at `d=1` become 2..65, hence width 63—not `ceil((130-3)/2)=64`.

Reduced scalar decode uses one state for all selected tiles. Before reusing
that state for another tile of the same image, it host-synchronizes the decoder
stream. A one-tile selection needs no inter-tile
wait. Cross-image/source reuse retains the SDK-required host stream
synchronization. These waits can block submission; no nonblocking or latency
guarantee is made.

The native codestream parser also supplies the number of levels. A requested
value must be less than that count. Codestreams whose tiles or components do
not present a uniform public resolution ladder are rejected rather than
approximated. The receipt carries both reduced reference-grid bounds and
derived dimensions.

An optional ROI is `(x, y, width, height)` in local pixels of the selected
resolution, with a half-open positive extent: local `(0,0)` corresponds to the
reduced reference-grid origin above. It is not expressed in full-resolution
coordinates and is not called a TIFF overview. `has_window=0` selects the full
selected resolution. The direct v1 route accepts arbitrary partial ROIs at
native resolution. At a reduced level, the ROI must begin and end on that
level's reduced tile boundaries; this is the contract used by the ordinary
partitioned decoder. Misaligned reduced ROIs reject as
`resolution-unsupported` before the adapter lease, allocation, or submission
boundary, without draining pre-existing caller-stream work. Destination width
and height equal the accepted selection extent.

V1 output is caller-owned CUDA memory with pitched BIP or BSQ storage. An
omitted band map selects all source components in order. An explicit map uses
one-based indexes and preserves their order and repetitions. An empty map
returns invalid argument. Null and zero select all bands at the C boundary.
The selected count determines the destination shape.

For precision 1--8, samples are UInt8. For precision 9--16, they are UInt16.
BIP requires adjacent components within each pixel. BSQ requires adjacent
pixels within each row and nonoverlapping band planes. Rows can be padded.
The declared extent covers the last addressed sample.

An identity selection with BIP output can decode directly to the destination.
Selected or planar output uses an intermediate with all source components,
followed by a CUDA gather. Readiness covers the gather and the SDK decode.
Both paths preserve raw sample values.

Signed, subsampled, mixed-size, mixed-precision, and unsupported precision
sources reject during native source inspection. Destination layout, shape,
dtype, pitch, and one-byte-short failures reject before acquiring the prepared
lease or touching output.

Current builds use released nvJPEG2000 0.12.0.58 for CUDA 13. On NVIDIA
L40S with driver 615.71.10 and CUDA 13.4, the generated one-bit and eight-bit
C1/C3/C4/C9 JP2/raw-J2K sources in
`tests/data/jpeg2000_components/SOURCE_MANIFEST.json` match every GDAL 3.8.4
sample through full-image tight and padded UInt8 BIP destinations. Component
order is unchanged; one-bit samples occupy one UInt8 byte with value zero or
one. Nonzero counts remain subject to source-format and checked byte extents,
not a nine-component semantic maximum.

The C9 tests also qualify native ROI, ordered BIP batch reads and translated
nearest affine output. The larger C9 JP2 cases check the full discard-one
grid against GDAL's codestream resolution. Existing UInt16 C3 regressions
pass; C1/C4/C9 UInt16 and other component counts remain unqualified. This
synthetic qualification assigns no Sentinel quality-flag meaning and
establishes no authentic-mask or component-subset support. Encoding accepts
one or three components.

Historical 0.11.0.51 receipts record `backend-rejected` with Unsupported
code 2 for the synthetic C9 sources; their native metadata remained
inspectable. Those receipts retain their original runtime context and do not
define the current build baseline. A build without the direct backend reports
`backend-unavailable`.

## Same-stream affine composition

Native ordinary window preparations accept CUDA's current-context default,
legacy-default and per-thread-default stream sentinels, as well as explicit
streams. This includes wholly outside windows that require no decode.
Advanced affine preparations and shared source-pixel-map sampling also accept
these native default streams. Every path validates the current context and stream;
ordinary geometry retains its nearest-sampling admission.
Ordinary Python nearest reads join incoming producers with events and use
the existing asynchronous retirement owner for plain arrays. A requested
completed receipt observes the same retained execution before closing it.

`Jpeg2000Source::prepare_window_device` accepts an optional destination
`PixelWindow`. The C `cugeo_raster_jpeg2000_window_prepare_device` accepts a
pointer to the same rectangle; NULL selects the complete normalized output.
The rectangle must be nonempty and contained in that output, with half-open
ends at most 2^52. Preparation copies it, preserves the original global map
and plans the local source ROI from global indices. Prepare and execution
receipts report `destination_window` separately from global geometry.

`Jpeg2000Source::prepare_affine_device` is the advanced composed owner. Its
transform maps destination pixel-corner coordinates into the full-resolution
source-local grid and retains the affine-v1 center convention. Each destination
pixel is sampled with all bands in the source's native unsigned schema.
The outer affine or window options copy optional one-based band indexes and
preserve their order and repetitions. The nested decoder uses all source bands
and requires an empty selection. Nearest has a one-sample footprint. Bilinear has the
normalized physical-edge weights and conservative source halo defined
by the pixel contract. Nodata, fill, status, optional LSB-first validity, and
ties-to-even integer conversion are the existing affine semantics; the codec
does not reinterpret them.

At discard zero, source-window planning selects one conservative native ROI
and `local_plan` subtracts its origin before sampling. At nonzero discard,
direct nvJPEG2000 decodes the complete selected grid and the six public
full-resolution coefficients are divided by `2^discard`; the translation also
accounts for the full and ceiling-reduced reference-grid origins. Odd origins
and image dimensions therefore retain the parser's selected grid. An all-outside
plan skips decode and enqueues the ordinary affine fill/status path with zero
decode scratch. Public dataset windows use full-resolution coordinates;
ordinary window preparation owns clipping and integer boundless coverage.
Direct codec ROI selections must lie completely within the selected image.
The advanced affine owner retains explicit all-outside fill
semantics for callers constructing transforms directly.

The advanced enqueue accepts caller-owned decode scratch, destination, status,
and optional destination validity. Decode scratch is packed-component pitched BIP.
For a nonidentity selection, enqueue also takes the packed full-band sampled
scratch described by the preparation receipt and gathers into the selected BIP
or BSQ destination. Identity selection uses the caller's affine destination
directly. The ordinary reader retains native decode scratch, status and per-lane
sampling, mask or coverage buffers under its aggregate budget. It preserves
the caller's final output identity. Shape, stride, extent, allocation range and
context are checked before submission. Keep caller buffers disjoint through
completion. The smallest meaningful saturation case is one output pixel.
Memory traffic includes compressed staging, a write of the decoded source grid,
reads of the interpolation footprint, and writes of status and validity. With
band selection, sampling writes all source-band values to scratch. The gather
reads the requested values and writes the selected destination samples.

Decode, affine and any final band gather enqueue in order on the per-operation
caller stream. The final stage's event represents completion of the entire
chain. `query`, `wait`, and fallible close retain all buffer owners. If affine
submission fails after decode submission, the guard synchronizes that stream
and closes the decoder. If the gather fails to enqueue after sampling, cleanup
drains sampling and decode before returning the error. The process aborts if
cleanup cannot establish completion. Receipts preserve the child
decoder and compute records and explicitly report the compressed host
snapshot, intermediate capacities, public waits, `fallback=false`, zero
decoded-pixel host-round-trip bytes, known/unknown H2D/D2H/D2D facts, legacy
allocator host-block and possible device-synchronization risks, and unknown
foreign codec scratch without turning unknown into zero.
`public_wait_count` counts explicit wait calls, including one that returns an
observed asynchronous child failure.

## Typed receipts

Preparation and execution expose versioned typed receipts. The canonical
field list and types live in the executable contract. The groups are:

- native parser, JP2/J2K container, GMLJP2/GeoJP2/none authority, codec, explicit
  backend, first rejection, and `fallback=false`;
- context, stream, authoritative SIZ bounds, source width/height, component
  count, precision and derived dtype, source file bytes, storage reads,
  retained compressed bytes, compressed-host allocation count, cugeo-raster
  retained-host bytes, requested device/pinned scratch kind and capacity,
  preparation duration, resolution count, discard level, reduced bounds and
  dimensions, and ROI;
- device residency, BIP or BSQ layout, logical output bytes, addressed
  output bytes, caller capacity, intermediate bytes and band map upload bytes.
  The caller owns the final output allocation;
- known/unknown plus capacity/high-water facts for device scratch,
  pinned-host scratch, foreign device memory, and foreign pinned memory, plus
  device and pinned allocator call counts refreshed after query/wait;
- known/unknown compressed H2D, D2H, and D2D byte counts plus conversion bytes;
  and
- host-controller wait, host submission, raw processing status, and pending,
  complete, or failed device completion.

Known/unknown is part of the type for measurements. A zero byte count is a
measurement only when its corresponding `known` flag is true. No
automatic route is chosen while relevant foreign memory is unknown.
Scratch call counts and high-water values are cumulative provider facts when a
resource pair is used. They are not per-execution deltas.

## Rust, C, and Python surface design

The backend-neutral Rust primitives are already available without a codec
feature: `Jpeg2000BackendPolicy`, `Jpeg2000PrepareOptions`,
`Jpeg2000ImageSpec`, `Jpeg2000Selection`, `Jpeg2000DestinationSpec`,
`Jpeg2000ReferenceGrid`, `Jpeg2000ResolutionBounds`,
`Jpeg2000PreparedReadSpec`, `Jpeg2000ScratchLimit`, and
`Jpeg2000RejectionReason`. They validate the pointer-free contract without a
codec feature. With `nvjpeg2k`, `Jpeg2000Source::prepare_device`,
`Jpeg2000Prepared`, `Jpeg2000Execution`, and typed receipts perform the owned
direct decode. Python raises `Jpeg2000RejectedError` with a
`Jpeg2000RejectionReceipt` and `Jpeg2000RejectionReason`; classification reads
the native receipt's `first_rejection` enum and never parses error text.

The C ABI exposes opaque
`cugeo_raster_jpeg2000_prepared` and `cugeo_raster_jpeg2000_execution` owners,
versioned prepare-options/selection/prepare-receipt/execution-receipt records,
and the exact function family recorded below and in the machine contract. New
records use fixed-width integer fields, fixed `uint64_t[4]` reserved storage,
and a nullable retained Pool pointer in preparation options. The selection record carries four `uint64_t`
window fields directly; the existing `cugeo_raster_raster` remains the
destination descriptor. Every
new symbol remains present as a safe unsupported stub when its selected
feature is absent. Exact layouts and signatures are checked against generated ABI pins.

The ABI review fixes these record groups before implementation:

| Record | Frozen contents |
| --- | --- |
| `cugeo_raster_jpeg2000_prepare_options_v1` | exact `abi_size`; zero flags/reserved; backend policy; context; stream; nonzero maximum compressed bytes; device and pinned scratch kind plus capacity; nullable shared Pool |
| `cugeo_raster_jpeg2000_selection_v1` | exact `abi_size`; zero flags/reserved; discard levels; `has_window`; four `uint64_t` local-window fields |
| `cugeo_raster_jpeg2000_prepare_receipt_v1` | backend and first rejection; parser/container/metadata/dtype facts; context/stream; source dimensions and resolution count; source/storage/retained bytes; requested scratch bounds; preparation time |
| `cugeo_raster_jpeg2000_execution_receipt_v1` | backend/status/fallback/conversion; selected resolution and ROI; output logical/addressed/capacity bytes; output allocation count; typed scratch/foreign-memory high water; typed transfer bytes; controller wait; submission time; raw processing status; device-completion state |

`prepare_device_v1` initializes both the prepared-handle slot and a prepare
receipt. An eligibility rejection leaves the handle null but returns the
first typed rejection in that receipt. `prepared_enqueue_v1` similarly
initializes the execution slot and an enqueue receipt before ordinary
preflight errors. The receipt-query functions refresh the successful owner's
state without transferring ownership. Pointer-to-pointer fallible close is
idempotent for a null handle and clears the slot only after success. This
matches the repository's existing ABI alias, reserved-field, panic-boundary,
and retryable-close rules.

The exact ordered layouts are frozen in
`config/jpeg2000-prepared-contract-v1.json` under `abi_design.records`; order
is contractual, not just field membership. In compact form they are:

```text
prepare_options: abi_size:u32, flags:u32, backend_policy:u32,
  device_scratch_kind:u32, pinned_scratch_kind:u32, reserved0:u32,
  context:uintptr, stream:uintptr, max_compressed_bytes:u64,
  device_scratch_capacity_bytes:u64, pinned_scratch_capacity_bytes:u64,
  reserved:u64[4], pool:const-pool-pointer
selection: abi_size:u32, flags:u32, discard_levels:u32, has_window:u32,
  window_x:u64, window_y:u64, window_width:u64, window_height:u64,
  reserved:u64[4]
prepare_receipt: fixed u32 parser/container/backend/source facts, uintptr
  context/stream, u64 SIZ bounds/dimensions/capacities/byte counts/duration,
  known_flags:u64, reserved:u64[4]
execution_receipt: fixed u32 policy/status facts, u64 reduced bounds,
  dimensions/ROI/output/scratch/allocation-count/transfer/timing facts, known_flags:u64,
  reserved:u64[4]
```

`known_flags` determines whether optional capacities, measurements, timings,
or raw status values are known; zero alone never means known. A set bit means
the corresponding field value is known, whether configured or measured.
Unassigned bits must be zero. The exact ABI enum tables are also frozen:

| Enum | Numeric values |
| --- | --- |
| backend policy | nvImageCodec `1`; direct nvJPEG2000 `2` |
| rejection reason | none `0`; backend unavailable `1`; resolution `10`; window `11`; destination `12`; layout `13`; compressed size `14`; scratch bound `15`; backend rejected `16` |
| scratch kind | unknown `0`; explicit capacity `1` |
| parser | native JPEG2000 `1` |
| device completion | pending `0`; complete `1`; failed `2` |
| container | existing header values JP2 `1`; J2K `2` |
| metadata authority | existing header values none `0`; GeoJP2 `1`; GMLJP2 `2` |
| codec | existing header value JPEG2000 `1` |
| dtype | existing header values UInt8 `1`, UInt16 `2`, Float32 `3`, Float64 `4`; prepared JPEG2000 emits only the first two |

The prepare receipt assigns known bits 0, 1, and 2 respectively to requested
device scratch capacity, requested pinned scratch capacity, and storage-read
bytes. The execution receipt assigns bits 0--7 to device scratch capacity/high
water, pinned scratch capacity/high water, foreign device capacity/high water,
and foreign pinned capacity/high water; bits 8--10 to compressed H2D, D2H, and
D2D bytes; bit 11 to controller-wait nanoseconds; and bit 12 to raw processing
status. The machine contract duplicates every symbol, numeric value, bit, and
mask and the checker compares existing enum copies directly with
`include/cugeo/raster/raster.h`.

The frozen signatures are:

```c
cugeo_raster_error_code cugeo_raster_jpeg2000_prepare_device_v1(const cugeo_raster_jpeg2000_source *, const cugeo_raster_jpeg2000_prepare_options_v1 *, const cugeo_raster_memory_resource *, const cugeo_raster_memory_resource *, cugeo_raster_jpeg2000_prepared **, cugeo_raster_jpeg2000_prepare_receipt_v1 *, cugeo_raster_error *);
cugeo_raster_error_code cugeo_raster_jpeg2000_prepared_receipt_v1(const cugeo_raster_jpeg2000_prepared *, cugeo_raster_jpeg2000_prepare_receipt_v1 *, cugeo_raster_error *);
cugeo_raster_error_code cugeo_raster_jpeg2000_prepared_enqueue_v1(cugeo_raster_jpeg2000_prepared *, uintptr_t, const cugeo_raster_jpeg2000_selection_v1 *, const cugeo_raster_raster *, cugeo_raster_jpeg2000_execution **, cugeo_raster_jpeg2000_batch_availability **, cugeo_raster_jpeg2000_execution_receipt_v1 *, cugeo_raster_error *);
cugeo_raster_error_code cugeo_raster_jpeg2000_prepared_close_v1(cugeo_raster_jpeg2000_prepared **, cugeo_raster_error *);
void cugeo_raster_jpeg2000_prepared_release(cugeo_raster_jpeg2000_prepared *);
cugeo_raster_error_code cugeo_raster_jpeg2000_execution_query_v1(cugeo_raster_jpeg2000_execution *, int *, cugeo_raster_error *);
cugeo_raster_error_code cugeo_raster_jpeg2000_execution_wait_v1(cugeo_raster_jpeg2000_execution *, cugeo_raster_error *);
cugeo_raster_error_code cugeo_raster_jpeg2000_execution_get_receipt_v1(const cugeo_raster_jpeg2000_execution *, cugeo_raster_jpeg2000_execution_receipt_v1 *, cugeo_raster_error *);
cugeo_raster_error_code cugeo_raster_jpeg2000_execution_close_v1(cugeo_raster_jpeg2000_execution **, cugeo_raster_error *);
void cugeo_raster_jpeg2000_execution_release(cugeo_raster_jpeg2000_execution *);
```

Python is a thin owner facade. `Jpeg2000Source.prepare_device(...)` requires an
explicit context, stream, compressed-byte limit, and the `nvjpeg2k` backend;
scratch bounds are explicit capacities or reported unknown. The prepared and
one-shot `read_device_into(...)` methods retain supplied context/stream owners, the destination, and
native/Rust execution owners until close succeeds. They do not allocate an
output, choose an automatic backend, loop over windows, or wait for decode
completion implicitly. Native allocator callbacks may still host-block as
described above.

## Scalar compatibility

Rust `Jpeg2000Source::enqueue_device_read` and
`cugeo_raster_jpeg2000_source_read_device_v1` remain explicit nvImageCodec
comparator calls. Python spells that comparator
`read_device_into_nvimagecodec(...)`; `read_device_into(...)` is the direct
nvJPEG2000 one-shot helper. `Jpeg2000Source::open` performs native bounded
inspection without a codec feature. Builds without `nvjpeg2k` retain the
prepared C symbols as safe unsupported stubs.

## Released SDK component qualification

Run the synthetic component probe with an installed
`nvidia-nvjpeg2k-cu13==0.12.0.58` package, its public Linux x86_64 wheel and
an explicit CUDA toolkit. The runner verifies the wheel SHA-256, installed
distribution version, and exact header/version-header/library bytes before
compiling. It records the compiler, probe, resolved libraries, GPU and
independent GDAL 3.8.4 fixture identities. The wheel must already be available
locally; qualification makes no network request and modifies no SDK files.

Use an oracle Python environment with GDAL 3.8.4 `osgeo` bindings and NumPy
1.26.x. The library's uv project does not install GDAL. Make a C++17 compiler
available as `c++` on `PATH`, or select one with `CXX`. The selected CUDA
toolkit must provide `bin/nvcc`, headers and runtime libraries.
Point `UV_PROJECT_ENVIRONMENT` at the oracle
environment so `uv run --no-sync` uses its installed bindings.

From the library directory:

```console
UV_PROJECT_ENVIRONMENT=/path/to/oracle-venv \
uv run --no-sync python tools/qualify-jpeg2000-components.py \
  --sdk-prefix /path/to/site-packages/nvidia/nvjpeg2k \
  --sdk-wheel /path/to/nvidia_nvjpeg2k_cu13-0.12.0.58-py3-none-manylinux2014_x86_64.whl \
  --cuda-root /usr/local/cuda \
  --output /tmp/cugeo-components
```

Runtime execution uses exclusive quiet GPU admission. `result.json` reports
failure if a typed status, exact pixel comparison, cleanup or negative control
differs. Resource qualification requires a fresh allocation rejection from
the current decode's allocator owner; stale, foreign-owner and free-side
evidence cannot establish allocation exhaustion. Reports retain the raw SDK
status: release 0.12.0.58 returns `EXECUTION_FAILED` (6) for the exercised
allocation rejection, rather than its documented `ALLOCATOR_FAILURE` (5).
This qualifies the callback-proven resource outcome, not raw-status conformance.
Synthetic component qualification does not establish real-product
coverage or encoder-pool integration.

## Sentinel-2 L2A qualification

On 2026-09-18 the owned path passed the real pinned B02 product at native
resolution and every available reduced level. The source was
`R10m/B02.jp2`, 120,874,117 bytes, SHA-256
`4a08d2f457c075aafa31effb2c798c414f04a3f3742766b96c4cabb07a96fb25`.
The external oracle was GDAL 3.8.4 with its JP2OpenJPEG driver. Temporary raw
oracle files stayed outside the repository.

| discard | shape | exact oracle SHA-256 |
| ---: | ---: | --- |
| 0 | 10980 x 10980 | `fbe8c82aba9d4832225c4ad17e05a0c13e59a17fa6ce16058aa78f1178468062` |
| 1 | 5490 x 5490 | `e6f3cd18b246005fca0f4920b42c79dfef899a8f357d6eecd13023094b6127d6` |
| 2 | 2745 x 2745 | `f2b9f03ebcdbe62c270ae20f26b4a02680ee8141666c39fbd5946bfe34e6e221` |
| 3 | 1373 x 1373 | `ce6da8421d89e26f01ba1a6ee261e25820e13e1f56e88ffae85a4551a943d855` |
| 4 | 687 x 687 | `e6971dd516ca02986cd00cd54baf3af7db3a9020c8e0a778be5c6d6e8fa52d8f` |

The native-resolution ROI `(x=137, y=211, width=513, height=377)` also matched
GDAL exactly, SHA-256
`5fe31f96899a7b3daa3851c72eb30724b0fd3560d3dcd83fdc1f64be994059a9`,
on both first and warm execution. Its caller allocation had a 1,536-byte row
pitch for a 1,026-byte logical row, so the evidence exercises padding rather
than merely a packed allocation.

Both first and warm executions at every level and for the ROI matched exactly
on an NVIDIA RTX 6000 Ada Generation, UUID
`GPU-2bf97bed-11b7-51da-2c17-94e1946f5b06`, driver 580.126.16, CUDA 13.1. The
loaded `libnvjpeg2k.so.0` was package 0.11.0.51,
SHA-256 `9a0900e9408e23d3733a199aa35667e9b1bbbdc28e942b6759c7a8b2ade366af`.
Preparation retained one 120,874,117-byte host snapshot and took 57.087 ms in
the final run. After synchronizing destination poisoning before each timer,
warm submission-plus-wait observations spanned 1.662--1.674 s across the five
full-image levels (first observations 1.664--1.690 s); the ROI observations
were 14.25--14.66 ms. These are diagnostic observations, not a throughput
claim, and allocator calls
make submission host-blocking as documented above. Receipts confirmed direct
policy, GMLJP2 authority, no fallback or conversion, zero cugeo-raster output
allocations, caller capacity, complete device status, and refreshed allocator
call/peak facts after wait.

The `nvjpeg2k` feature wheel built from a freshly generated sdist bundled only
`libnvjpeg2k.so.0` beside `libcugeo_raster.so` with an `$ORIGIN` runpath; linkage
contained no GDAL, OpenJPEG, or nvImageCodec. Installed Python execution from
outside the source tree reproduced the exact discard-0, native ROI, and
discard-4 hashes above through `Jpeg2000Source.read_device_into(...)`.

The exact reproduction command is:

```bash
NVJPEG2K_ROOT=.venv/lib/python3.12/site-packages/nvidia/nvjpeg2k \
CUGEO_RASTER_SENTINEL2_B02=/tmp/cugeo-raster-product-datasets-verify/sentinel2-s2b-31udq-20200624/R10m/B02.jp2 \
tools/test-jpeg2000-direct.sh

# Fresh sdist -> feature wheel -> isolated install -> outside-tree Python run.
CUGEO_RASTER_SENTINEL2_B02=/tmp/cugeo-raster-product-datasets-verify/sentinel2-s2b-31udq-20200624/R10m/B02.jp2 \
tools/test-jpeg2000-feature-wheel.sh
```

Not established: explicit codec scratch bounds (foreign memory is reported as
unknown) and injected asynchronous-failure coverage. Lossy codestreams are not
supported.

The direct adapter supports native-resolution ROI, full-image
reduced-resolution decode, and reduced-resolution ROI that begins and ends
on reduced tile boundaries. Misaligned reduced-resolution ROI and nonzero
codestream reference-grid origins reject explicitly. GeoJP2 and the bounded
two-dimensional `+x-y` UTM GMLJP2 RectifiedGrid profile exercised above are
supported; other GMLJP2 profiles reject. Lossy JPEG2000 remains unqualified.

The separately authenticated Sentinel-2A L1C B02 passed the same native,
padded native ROI, and discard-level 1--4 matrix on the same host. Its source,
oracle, first/warm timing, cumulative scratch, negative preflight, DSO, and
fresh-sdist wheel facts are recorded in the
[L1C qualification](jpeg2000-l1c-qualification-2026-09-18.md). L1C and
L2A remain distinct qualification inputs; neither result implies general
Sentinel-2 or JPEG2000 format coverage.

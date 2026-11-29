<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# CUDA mask execution boundary

Native format adapters use one CUDA compute boundary for separate uint8
validity arrays. The [mask contract](dataset-mask-contract.md) defines source
precedence and dataset combination. The [array contract](array-contract.md)
defines presentation, streams and caller ownership.

## Source descriptors and computation

`RasterSource::plan_masks` owns source selection, effective nodata, storage
association and nearest geometry. `MaskGrid` describes the checked decode ROI
and the scale from the selected image into its storage image.
`cugeo_raster_dataset_prepare_mask_plan` retains that actual immutable native
plan and its original source snapshot under the supplied planning budget.
`cugeo_raster_mask_plan_sample_spec` copies a selected position's original
zero-based band and pointer-free source/grid facts, preserving ordered repeats
and native dataset selection. Queries neither replan nor decode.
Its projection selects original source facts, physical coverage, or an already
sampled external-NONE result. The last uses a logical one-plane identity grid;
original storage facts remain available through the source projection.
`cugeo_raster_mask_plan_info_get` reports native band, direct dataset or dataset
OR presentation. Direct presentation preserves partial byte values.
`cugeo_raster_mask_plan_admit_source` inspects the existing native storage
classifier without CUDA or codec state; metadata admission does not prove
runtime qualification.

`cugeo_raster_mask_plan_storage_requirements` prepares the same native block
parameters used by storage enqueue. It reports actual vector/record charges and
required device/pinned staging payloads without I/O or CUDA. Callers aggregate
the shared plan once, each concurrently live execution and every distinct whole
backing before output writes. `cugeo_raster_mask_plan_enqueue_storage` uses the
existing internal uncompressed-bit or external uncompressed-byte engine and
returns the existing mask completion owner. That execution retains the same
plan/source after the plan handle closes. Its receipt reports actual issued
encoded reads, transfers, allocations and storage-image resolution. Compressed
external byte decoding uses the existing qualified nvTIFF source owner;
compressed internal bit storage remains unsupported.

`io::CudaMaskInput::new` takes those facts and an optional decoded device ROI.
Its `enqueue` takes `CudaMaskSampling`, carrying the native selected-grid map,
frame extent, local output shape, global destination origin, source-coverage
presence and exact half-open physical bounds. The origin is a `[column,row]`
pixel index. Each local index is added to that integer origin before the
unchanged map evaluates its half-pixel center; translating map coefficients
can select a different nearest source sample at an integer seam. Nonempty
half-open destination ends must be at most the existing exact half-center
limit, 2^52. TIFF obtains a zero-origin record directly with
`CudaMaskSampling::from_read_sampling`; a format
with a phased reduced grid supplies its native owner's selected map and bounds
without rounding. The decoded ROI stays in `MaskGrid`. All-valid and uncovered
sources require no decoded storage. Nodata compares original source samples;
alpha preserves partial values, including UInt16 scaling. Internal masks enter
sampling as unpacked bytes. Source sample types include UInt8, UInt16, Int16,
Int32, Float32 and Float64; alpha admits UInt8 and UInt16 only.

`io::enqueue_unpack` expands packed rows with a bit offset of 0 through 7 and
TIFF fill order 1 or 2. `io::enqueue_any_valid` combines already sampled uint8
band masks into 0/255 dataset validity. A shared mask or selected alpha mask
instead passes through unchanged according to the native dataset rule.

The C `cugeo_raster_mask_sampling_grid` mirrors this sampling record inside
`cugeo_raster_mask_sample_spec`. The compute equivalents are
`cugeo_raster_mask_cuda_sample`, `cugeo_raster_mask_cuda_unpack` and
`cugeo_raster_mask_cuda_any_valid`.
Each returns a completion owner and accepts positive byte strides. They
allocate no device buffer, decode no container and transfer no sample data.
The Python module `cugeo.raster.io._masks_cuda` marshals CUDA Array Interface
views and retains foreign owners; native format adapters supply source facts.

For JPEG2000 padding, `cugeo_raster_jpeg2000_coverage_sample_spec` projects
physical coverage through the same native read plan as band-mask sampling.
It supplies a geometric plane with zero mask flags: sampling it without
decoded storage produces 255 inside the source and zero outside. This query
does not inspect or admit source validity. A source whose mask metadata is
unsupported can still supply physical coverage for padding-only fill;
per-band validity requests retain their independent admission checks.

## Ordinary pixel finishing

Format adapters pass already sampled original pixels to
`io::CudaPixelFinishInput::new` and `enqueue`, or to
`cugeo_raster_mask_cuda_finish_pixels`. The source view contains the original
source bands; indexes are one-based, ordered and repeated. A mask view has one
shared band or one band per selected output. Physical coverage has one band.
All views have the same sampled height and width and may have positive padding
and strides. The native band-selection owner checks selections.
Known backing charges use the checked union of complete regions supplied by
CuPy allocation owners or the authorized CUDA foreign-pointer range query.
Each view retains its original region and provenance. Overlapping or contained
regions count their covered bytes once; disjoint regions add, preserving gaps
and distinct adjacent allocations. Stage budgets project these same observed
regions without promoting an interior caller output to a containing region.
The receipt's additional intermediate capacity is the operation union less
the caller's original complete region. Its intermediate allocation count
counts additional charged regions: zero can coexist with private logical
allocations inside a containing caller region. These fields do not count
allocator calls or establish an allocator or SDK census.
Native admission checks the union of descriptor
forward address spans as a lower bound; it does not discover full capacities.
Writable samples must not overlap inputs or other writes; accounting adds no
runtime alias check.

Fill mode 0 preserves each selected source sample, including invalid samples.
Mode 1 replaces only that selected band's mask-zero samples. Mode 2 replaces
only coverage-zero padding and preserves in-image samples regardless of their
validity. The adapter resolves bounded versus explicit-boundless behavior;
`window=None` uses bounded semantics. Fills are scalar or per original source
band and use the native exact source-dtype normalizer. Stored values equal to
a fill remain independent of validity.

This stage admits UInt8, UInt16 and Float32 source/output pairs of the same
type. Read-time dtype conversion returns Unsupported (2). It uses the shared
CUDA scalar converter for exact fills and copies preserved samples directly.
It adds no geometry, sampling, decoder, device allocation or sample transfer.
The completion owner retains selection, fill and launch records together with
borrowed input/output views; foreign source/prepared/pool owners remain the
caller's lifetime obligation, as for mask computation.

Ordinary native JPEG2000 nearest reads compose this stage with the existing
retained decoder and source-grid sampler. Scalar indexes produce HW; sequences
produce CHW and preserve order and repeats. Caller outputs may use positive
strides and padding. Allocating calls use CuPy on the selected current device
and stream. Source and output dtypes must match. Full-source native and exact
selected-resolution reads use the existing tile-aligned decoder partitions.
Other ordinary nearest windows use disjoint destination partitions, including
fractional or clipped bounded windows, integer boundless windows and resizing
at a selected resolution. Each native window preparation retains the original
global geometry and its destination rectangle; the tile grid schedules work
without defining source ROIs. Explicit counts retain their native tile-grid,
resolution and nonempty-destination constraints.

Bounded explicit fill first admits native validity for every selected band.
Raw reads without fill do not require validity admission. Explicit integer
boundless windows use coverage-only padding, including wholly outside windows.
Composed plain arrays return after submission and use ordinary asynchronous
retirement. Reader close drains retirement; completed receipts wait and gather
codec, mask and finishing facts before releasing the original owners.
A failed close retains the failed execution and its dependent owners for retry
by source/reader close or the next read. Successful active operations stay
with their ordinary retirement owner.
Finishing receipts report final caller layout and addressed extent, complete
known intermediate backings, common mask records and known retained JP2 lane
payloads. The native record-cost query supplies actual compressed vector
capacity and source/plan identities, so shared payloads count once. Allocator
bookkeeping, source metadata and pool/SDK controls remain unexposed. Wait counts
cover exposed native public and common mask waits; foreign internal waits
remain unexposed.

## Retained TIFF codec sources

`NvTiffPrepared::from_dataset` binds an already-open `Arc<Dataset>` and a
selected image. An optional zero-based `mask_band` instead resolves that
image band's external byte-mask storage through the native mask owner.
The C entry is `cugeo_raster_dataset_prepare_nvtiff`; C++ uses
`io::nvtiff::prepared::from_dataset`. Source metadata returns the actual
storage shape and sample type as a packed raster descriptor with a null data
pointer. The descriptor describes storage; it is not a device allocation.

Preparation retains the original root and its sidecars. Slot creation and
pooled rebind use that source's physical IFD byte offset. Full-image requests
also preserve the selected IFD. Each decode retains its own matching source
after completion returns the slot for reuse. Replacing or unlinking logical
paths, closing the dataset or releasing the preparation does not switch the
pending decode's file. Optional device and pinned resources use the existing
shared pool, allocator limits and failure draining.

This source interface admits contiguous little-endian classic TIFF with
UInt8, UInt16 or Float32 samples, up to four native gray/RGB components, orientation 1
and none/LZW/Deflate compression. Float32 requires predictor 1; integer
samples accept predictors 1 and 2 where the codec permits them. Tiled storage
requires tile dimensions divisible by 16. External mask storage requires
UInt8 samples and independent codec admission. Separate-plane NONE masks use
the native block assembly described below; this SDK interface refuses that
layout. Internal one-bit storage uses GPU unpack, and compressed internal
one-bit storage remains unsupported.

`NvTiffPrepared::record_cost` and `NvTiffWindowPrepared::record_cost` report
requested native payload bytes for the binding, sampling plan and execution.
The C queries are `cugeo_raster_nvtiff_prepared_record_cost` and
`cugeo_raster_nvtiff_window_record_cost`; both C++ prepared owners expose
`record_cost()`. Preparation captures the complete native execution size from
the same allocation-free size query that enqueue uses. Scalar pointer-bearing
descriptors live inline in that execution; batch descriptors retain their
variable-length vectors. Enqueue refuses an insufficient quote before
allocating its execution or submitting SDK work.

Outside windows reserve no C++ decode record. Prepared and sampling-plan
identities permit shared record deduplication; embedded bodies count once. Queries need
no current CUDA context, SDK work or slot acquisition. Shared decoder-pool
state, allocator internals, reference-count controls, source metadata and opaque
SDK/CUDA event storage remain excluded. These charges do not measure total
heap or SDK allocations.

`NvTiffWindowPrepared::new` forwards optional device/pinned resources through
the same pool. Its ordinary-read marker admits nearest sampling on current
and default streams, including outside windows. Advanced sampling also admits
default streams. Resource binding validation also
applies to outside windows without acquiring a decoder.

Direct codec checks compare original samples, including alpha and nodata,
without applying validity or fill. SDK compressed-stream integrity and unexposed
allocation, I/O and wait costs retain the direct decoder's limitations.

## Ordinary TIFF nearest reads

`DatasetReader.read`, `read_masks` and `dataset_mask` reuse the
retained native TIFF source and mask plan. Bounded full base-image nearest pixel reads
with all bands in source order, packed BIP output and no fill decode directly
into the caller's array. They allocate no intermediate device arrays; SDK
allocation costs remain unexposed. Other reads use the common finisher. Native
precedence, selected IFD, mask overview or base fallback, ROI and nearest map
remain authoritative. Scalar indexes use HW; sequences use CHW and preserve
ordered repeats. Supplied outputs retain their identity, positive strides and
padding. Allocating calls use CuPy on the current device and selected stream.

The source interface admits UInt8, UInt16 and Float32 imagery under the profiles
above. Validity comes from all-valid facts, effective nodata, eligible UInt8 or
UInt16 gray-alpha/RGBA, independently admitted external byte NONE/LZW/Deflate
storage, or internal uncompressed one-bit storage. Separate-plane external NONE
storage uses native block assembly. Compressed internal bit masks and other
unqualified profiles refuse before caller writes, without selecting a lower
precedence source or host fallback. Image codec eligibility does not establish
mask codec eligibility.

Bounded reads preserve each selected band's stored samples unless explicit fill
replaces its mask-zero samples. Explicit integer-boundless windows fill padding
only; `window=None` remains bounded. Fills normalize in the exact source dtype.
No decoded pixel or mask plane passes through host memory. Encoded storage reads
and uploads remain visible native staging operations.

Before submission, admission aggregates the shared retained plan once, actual
codec preparation/execution records, storage and common records, both native
resource controls, and distinct complete device/pinned backings. The private
preallocated resource adapter retains actual CuPy allocations through native
completion and failed-close retry. The pure
`cugeo_raster_mask_storage_resource_host_bytes` query supplies the existing
native resource construction charge; it grants no allocation. Output pointer
validation uses the shared native context/device/access/span authority.

Plain arrays use existing background retirement. Completed receipts observe all
retained stages before close. Failed close retains the actual outer route and
its source, arrays and resources for reader-close or next-read retry in the
recorded context. SDK initialization may block as described below. SDK pool,
allocator and source-metadata costs remain unexposed rather than reported as zero.

## Native packed-mask storage

`NvTiffPrepared::plan_masks` borrows the preparation's selected native image
and its retained sidecars. External byte-mask bindings refuse mask planning. It uses the same mask planner,
geometry and source precedence as `Dataset::plan_masks`, without opening a
pathname, acquiring a decoder slot or submitting CUDA. The native source stays
retained while the prepared owner lives, including after codec close. The plan
borrows that owner; execution APIs retain the file and resource owners they
need through completion. This Rust entry adds no ordinary reader composition
or mask codec admission.

Direct nvTIFF slots bind their SDK file stream to the native source's retained
Linux file descriptor through `/proc/self/fd`, keeping the logical dataset path
for metadata. Pathname replacement or unlink does not select a different file
at lazy slot creation or pooled rebind. Missing descriptor aliases return
Unsupported (2). The source owner stays alive through SDK stream destruction;
in-place changes to an opened inode retain the existing mutation contract.
SDK I/O, allocator and wait costs that the SDK does not expose remain unknown.

`MaskReadPlan::enqueue_internal_storage_cuda` reads one resolved internal
UNCOMPRESSED one-bit mask into the plan's storage ROI as uint8 0/255. This
Rust storage stage uses the same native block plan as host mask decoding.
It reads original retained file spans and uploads packed bytes, then runs the
common unpack kernel with each block's crop, row stride and bit order. Selected
compressed one-bit storage returns Unsupported (2) before I/O or submission.

The caller supplies preallocated device and host-ready pinned
`MemoryResource` owners. Their existing allocation and completion ledgers
retain backing; no separate mask pool is created. The operation retains the
original file descriptor, native block facts, resources and output borrow.
All packed I/O completes before output kernels are submitted. Completion and
failure draining use `CudaMaskReadExecution` and the shared CUDA event owner.
All blocks enqueue on the caller's stream before return. Waiting observes the
final event for the batch, then closes completed block events without further
host waits. Failed closes retain their event and resources for retry.
This stage decodes storage only; it does not admit an ordinary pixel/mask pair.

Its receipt records actual stored bytes/read syscalls, packed H2D bytes,
unpacked output bytes, requested scratch/pinned allocations and source image.
`allocation_count` counts the two data suballocations. Budgets include full
caller output backing, the complete originally registered device and pinned
allocation extents, and requested Rust records. A smaller resource quota limits
suballocations without reducing the retained backing charge. Raw C/Rust callers
must describe the registered allocation truthfully; retention outside that
declared region is not measured.

Caller-created resource control storage is outside this operation's compute
budget. Its generic native resource/record-array and Rust-inner payload is
separately queryable before construction. Opaque Arc, allocator, CUDA event and
driver costs remain distinct. An operation that creates its own resources must
admit their known control payload before construction. Test observation
downloads are outside the operation's transfer counts.

## Native external-byte storage

`MaskReadPlan::enqueue_external_cuda` reads one zero-based source-image band's
resolved external UInt8 UNCOMPRESSED mask and samples it on the native plan's
output grid. The plan's selection supplies presentation order and repetitions.
The stage accepts contiguous and separate-plane strips or tiles with
predictor 1, orientation 1 and fill order 1. Other storage profiles return
Unsupported (2) before I/O or submission. This Rust stage adds no ordinary
reader admission or compressed-mask decoder.

The existing physical-block iterator supplies offsets, crop rectangles, row
strides and planes. Encoded NONE blocks are read through the retained file,
uploaded unchanged, then assembled into a device ROI with row copies. The
common mask sampler preserves intermediate byte values; the common dataset OR
consumes sampled masks. No decoded host plane is produced. Caller outputs
support positive strides and padding. Integer boundless padding is zero;
fully uncovered reads submit no source I/O or data allocation.

The stage uses the internal-mask stage's resource and completion owner.
It charges the same full registered backings and known record scope, including
when an uncovered execution retains supplied resources. All source reads finish
before any caller output submission. Failed staging releases through the
existing resource ledger. The native Rust receipt also reports
`device_to_device_bytes`: the actual row-copy payload, including retained
components and planes. H2D counts uploaded block bytes; storage bytes include
the full read spans. `decoded_bytes` counts the assembled source ROI before
sampling, while scratch includes uploaded blocks and that ROI. The two data
suballocations are counted separately from caller-created resource controls.
Opaque driver and provider costs remain separate.

## Completion, budgets and receipts

The current context and selected caller stream govern submission. Default
streams are accepted. Producers must precede compute; Python records producer
events and enqueues stream joins before returning. No runtime alias check or
device migration occurs. Input and output samples must be disjoint.

Rust borrows input/output views through successful execution close. C callers
retain allocations, source/codec owners and producer resources until close;
C++ can attach a `resource_lease`. Python retains arrays, parameters, stream
and explicitly supplied foreign owners. Closing a source after all-valid
submission is safe because that execution copies its source facts and needs
no file or codec state.

Query does not wait. C/Python wait observes completion and seals completed
events; repeated waits add no waits. Fallible close drains in the captured context
and keeps the owner on failure for retry. Omitted cleanup follows the existing
CUDA event owner's failure-drain rules. Plain Python arrays use the existing
background read retirement owner; a completed receipt waits before returning.

SDK initialization and resource requirements can block host calls. Cold module
launches and pinned copies under Initcheck can wait behind prior work.
Initialized pending-return checks do not establish cold host progress.
CUDA documents [possible runtime blocking](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/api-sync-behavior.html)
and [module-loading serialization hazards](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/lazy-loading.html).
Library wait counts exclude SDK-internal synchronization.

`memory_budget_bytes` covers complete caller device backings and requested
native host execution/plan records. The caller supplies complete backing
capacity, rather than just the addressed output extent. Python charges CuPy
backing capacity or queries the driver's allocation range for a foreign view.
For ordinary Python mask reads that allocate a result with the default
workspace limit, the binding offsets the native charge for that result's
complete backing. Intermediate backings, staging and records still count
against the workspace limit. An explicit budget includes the result backing.
CUDA event and driver allocations are unexposed foreign costs. Native buffer
admission uses the shared current-device/context and mapped-extent authority,
including accessible CUDA pool allocations.

JPEG2000 mask admission charges every selected-band sample record, including
repeats. A dataset mask charges every source-band sample plus the final OR
record. Before caller writes, the adapter charges actual decode/mask backings
and native source, prepared, execution and common records. Concurrent jobs
reserve decoder execution costs using the actual codec state capacity and
every live no-decode execution independently of that capacity. Shared source
and plan payloads count once. Codec scratch retains its separate
finite resource limits. Completed receipts report the observed known record
peak and complete retained device backings.

The native source-only record query reads the existing compressed snapshot
cache without warming it. An absent cache contributes zero snapshot payload;
an existing snapshot contributes its vector body and capacity even when an
all-valid mask needs no decoder. `memory_accounting` identifies unexposed
source metadata, reader, allocator, shared-pointer, pool and SDK controls.
The JPEG2000 mask wait count includes native mask waits and the adapter's
explicit decode observation. SDK-internal waits remain unexposed and are
identified separately in `memory_accounting`.

Before admitting concurrent jobs, query their native host record costs with
`cugeo_raster_mask_cuda_primitive_host_bytes` for primitive sample/OR or
`cugeo_raster_mask_cuda_finish_host_bytes` for finishing. Rust finishing exposes
`CudaPixelFinishInput::preflight`; C++ exposes the queries through
`mask_cuda_execution`. Finishing uses the same typed descriptors, selection,
exact fills and parameter reservation as enqueue. The C charge includes its
execution record and embedded Rust bodies once, plus retained vector/map
payload. The Rust charge includes the Rust completion body and those payloads.

These disposable queries initialize no CUDA context, access no device pointer,
and submit or allocate no GPU work. Finishing may allocate bounded temporary
host records. Query options ignore context and stream; complete backing bytes
come from retained allocation facts supplied by the caller. Query every actual
live job and admit their aggregate before the first output write. Enqueue
validates its actual descriptors and budget independently; an equal-cost valid
subview needs no historical identity token. Arc/allocator/foreign codec or pool
controls and process RSS are excluded opaque costs. Missing CUDA support
returns Unsupported (2); invalid arguments return (1) and budget/overflow return (3).

The native receipt distinguishes addressed output bytes, output extent,
retained device backing and native host records. Its operation values are
0 for sampling, 1 for dataset OR, 2 for unpack, 3 for an all-valid read
4 for ordinary pixel finishing, 5 for packing and 6 for retained storage.
Storage reads, decoded bytes and transfers are zero at this compute boundary;
an adapter must account separately for its decoder and source I/O. Host wait
counts come from the retained shared event owner and include its wait and
close synchronization calls, including issued calls that return an error.
Foreign allocator and codec waits outside this compute boundary are unexposed.

## Direct all-valid entry and qualification

The lower-level `cugeo_raster_dataset_masks_cuda_admit` and
`cugeo_raster_dataset_read_masks_cuda` entry points admit image 0, nearest,
bounded in-bounds integer windows at native resolution with every resolved band
all-valid and an admitted image profile. Their source/geometry floor is separate
from ordinary Python composition through the retained plan. Unsupported source
profiles return code 2, resource exhaustion code 8 and pre-submission cancellation
code 4; direct execution built without CUDA returns code 5. Refusals preserve
supplied output samples.

The production source list registers `kernels/cuda/masks.cu` through the shared
CUDA builder. Source and profile tests compare original pixels and validity
separately; ordinary fill uses its own pinned reference.

The on-demand runner `tools/test-masks-cuda.sh` takes an explicitly built
`CUGEO_RASTER_LIBRARY` and matching `CUGEO_RASTER_MASKS_TEST_BINARY`, compiles
the public C/C++ consumer and runs the CuPy and native Rust suites.
`CUGEO_RASTERIO_FILL_PYTHON` selects the source-built Rasterio 1.4.4 /
GDAL 3.8.4 interpreter defined by the
[qualification contract](qualification-contract.md) for finishing comparisons.
Run it through `cugeo-geometry/tools/gpu_run` from the repository root.
Missing native-library, CUDA/nvTIFF build, CuPy, fill-reference interpreter or compiler inputs return SKIP/77. Tests compare full
arrays with pinned GDAL fixture data, separate from capability refusal tests.

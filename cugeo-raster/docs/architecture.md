<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Architecture

cugeo-raster is one Rust ownership and planning core exposed through a safe Rust
API, a versioned C ABI, a header-only C++ facade, and a thin Python facade.
Raster operations use one lifecycle:

```text
operation specification
  -> immutable typed plan
       -> prepared reusable resources
            -> in-flight execution
                 -> typed receipt
```

Orthorectification and temporal composition are orchestration layers over the
same raster, TIFF, terrain, geometry, sampling, reduction, memory, and
completion owners. They do not define a second raster model.

## Dependency direction

```text
Rust API   C ABI   C++ facade   Python facade
    \        |         |             /
     +-------+---------+------------+
                     |
                     v
       typed domain operation lifecycles
       memory | io | warp | reproject | ortho | composite
              /                         \
             v                           v
    pipeline orchestration       explicit route planning
              \                         /
               +-----------+-----------+
                           |
                           v
                    backend leaves
 native TIFF | owned CUDA | nvTIFF | nvImageCodec | NPP | cugeo-proj
                           |
                           v
                runtime and ownership primitives
```

Dependencies point downward. Runtime primitives know no raster semantics.
Backends expose eligibility, resource, and completion facts but do not select
policy. cugeo-proj owns coordinate operations; cugeo-raster owns grids, inverse
mapping, windows, sampling, status, terrain, and raster I/O. The dependency is
one-way from cugeo-raster to cugeo-proj.

## Source ownership

- `src/sentinel2.rs` and `src/sentinel2/` own SAFE XML admission, products,
  assets, bands, groups and source metadata. `src/ffi/sentinel2.rs` and its
  child adapter expose these core owners in every feature selection.
  `cugeo/raster/io/sentinel2.py`, `io/_safe_subdataset.py` and the catalog in
  `jpeg2000.hpp` use the shared JPEG2000 readers and lifetimes. Optional
  `extensions/sentinel2/` processing consumes these core interfaces; it does
  not own ordinary SAFE dispatch or raw auxiliary-plane reads.

- `src/rpc_metadata.rs` owns detached GeoTIFF RPC values, GDAL-domain token
  conversion and the catalog's RPC string view. `src/rpc.rs` owns executable
  sensor admission and evaluation. `cugeo/raster/rpc.py` adapts named fields
  and independent lists without a sensor, DEM or CUDA context.
  `src/rpc_transform.rs` owns point initialization, inverse policies, numerical
  options and point status. Its DEM owner retains native raster and cugeo-proj
  resources. Explicit preparation retains either immutable decoded point nodes
  or a bounded native source; inverse policy is independent. Point snapshots
  release the source file/cache after decoding. Module helpers, ordinary warps
  and grid planning reuse
  bounded native DEM windows through one operation-local cache. Batches group
  exact codec-window demands within the available storage, then write results
  in input order. Ordering indices and overlapping cache replacements count
  against the operation budget. Unvisited codec blocks are not decoded.
  `kernels/cuda/rpc.cuh` supplies the Float64 polynomial shared by
  device point batches and CUDA orthorectification. Python presents host
  coordinates and marshals device buffers without a numerical inverse.
  `src/rpc_correction.rs` owns separate image-plane state, finite/inverse
  admission and image-plane arithmetic. The point owner removes that correction
  before its existing inverse iteration; `SensorModelHandle` retains it for
  reusable host/CUDA geometry. Plain metadata export refuses nonidentity state.

- `src/raster_grid.rs` owns `GeoGrid`, validation, outward alignment and sampled
  envelopes, plus extent-free checked affine coordinates shared by dataset
  helpers. Exact floor and nearest-pixel coverage belong to `src/window.rs`.
  `src/raster_grid/suggestion.rs` owns suggested extent, scale,
  dimensions and overrides, with one source-pixel/target-world mapping seam.
  Its affine mapping retains the selected cugeo-proj operation and derives
  its inverse from that operation. `src/raster_grid/rpc_suggestion.rs` supplies
  RPC mapping from one borrowed native transformer and its shared height/DEM
  resources; it consumes the same extent/scale/border/override owner.
  `src/raster_grid/domain.rs` encloses the
  complete source affine footprint; only cugeo-proj certifies coordinate
  charts and intermediate operation domains. Python adapts values without
  computing grid geometry or interpreting CRS definitions.
- `src/geolocation/planning_cuda.rs` owns synchronous planning batches over
  prepared CUDA geometry and shared arithmetic workspace.
  `kernels/cuda/geolocation_planning.cuh` owns the planning chart, transient
  seed lattice, finite lookup and virtual-square selection. Seed construction
  uses ordered scatter, stable CCCL sorting and cell-local replay, with bounded
  device tile reconstruction when storage is constrained. It calls the
  geolocation classifier and coordinate completion owner; it does not sample
  imagery or establish physical pixel coverage. Device fields stay on the
  device. Host control exchanges reduced metadata and bounded coordinate/status
  batches with the suggested-output mapping seam.
- `src/ffi/validity.rs` owns native HW boolean/packed-bitmap conversion
  admission and host conversion; `kernels/cuda/warp.cu` supplies the device
  conversion on the caller stream. Both use caller-owned ancillary buffers.
- `src/ffi/` owns C representations, common panic/error/close behavior, and
  domain marshalling. `src/ffi/codecs/` is the real module boundary for
  device-read, JPEG 2000, nvImageCodec, and nvTIFF ABI adapters. `mod.rs` is
  the compatibility assembly point; all FFI domains are real Rust modules and
  exported symbols remain unchanged.
- `src/cuda/` owns context activation/restoration, completion events, runtime
  error translation, one-in-flight admission, affine sampling, and grid
  generation. Other CUDA domains keep their backend-specific completion
  chains.
- `src/tiff/` separates the native data model and destinations, bounded cache,
  source execution, parser/GeoTIFF metadata, endian-aware decode, batch I/O,
  and diagnostic JSON while retaining one native-TIFF authority.
  `src/io/sampling.rs` owns scalar read admission and the selected-image map/ROI;
  `src/tiff/source_sampling.rs` composes native integer decode, band selection
  and host sampling. `src/warp/bilinear_sample.rs` owns the bilinear evaluator
  shared with affine sampling. Python marshals arrays and receipts.
- `src/device_read/` separates the backend-neutral model, pointer-free plan,
  preparation, explicit pool facade, execution/chronology, and tests. nvTIFF
  scalar, prepared, true-batch and affine callers borrow reusable slots from
  one context-bound pool owner; codec state remains in the backend leaf.
- `src/read_batch/` separates public model and receipts, pointer-free planning,
  execution, reusable workspace, workers, scatter, and deterministic
  subbatch scheduling.
- `src/ortho_pipeline/` owns specialist file admission, explicit terrain and
  coverage controls, reusable caller arenas and detailed receipts. Its host
  and device geometry adapters submit to the shared file controller.
  `diagnostics.rs` admits retained receipt payload through the existing host
  memory owner before record growth and output mutation.
- `src/mapped_file/` owns bounded geometry-map, source-window, native-decode
  and sampling waves. Host/device geometry adapters retain their own model,
  terrain and coordinate resources. `src/window.rs` and the shared CUDA
  sampling arithmetic define source footprints in the full image frame.
  Device maps stay on device; bounded summaries select native host TIFF
  decode windows before explicit H2D staging and `SourcePixelMap` sampling.
  Ordinary reprojection and specialist file orthorectification use this same
  controller for wave admission, splitting, decode staging and retirement.
  Registered geolocation supplies its existing complete inverse and map-window
  reduction through the geometry interface; it adds no file scheduler or
  sampler. Implicit file-grid planning composes the same admission and CUDA
  allocation owners, including host preparation and coordinate uploads.
  Specialist adapters preserve caller-owned device arenas and native/nvTIFF
  format admission; ordinary adapters retain their all-band validity rule.
  Borrowed geometry, status and requested validity storage is admitted before
  geometry submission. Terrain and source-image storage is admitted before
  decoding. Capacity shortfalls split the wave; a minimum borrowed-arena
  shortfall returns a buffer error. Owned allocation exhaustion retains its
  resource-limit class.
  One completion retains each submitted wave until safe reuse. Shared
  cugeo-proj callback resources charge coordinate workspaces to the same
  owned payload cap; opaque driver/allocator storage remains unknown.
- `src/composite_pipeline/` separates model, receipts, memory, source access,
  candidate preparation, planning, source validation, and execution.
- `cugeo/raster/_ffi/` owns library loading, ctypes structures, signature
  configuration, host/CUDA array inspection, errors, fail-stop lifecycle
  support, and the CUDA driver and runtime calls the package makes outside the
  C ABI (`cuda_driver.py`). `cugeo/raster/_core.py` remains the compatibility and composition
  facade.
- `cugeo/raster/io/` owns the ordinary format-neutral dataset facade and typed
  `DatasetReadReceipt`, but no codec state. It detects only the owned
  TIFF/BigTIFF and JP2/raw-J2K families, then delegates metadata and execution
  to `RasterSource` or `Jpeg2000Source` respectively. Ordinary device reads order
  writes before subsequent work on the selected stream. Plain nvTIFF array reads
  retain executions for background retirement; reader close drains its jobs
  before batch-session and source teardown. Keep the borrowed CUDA context alive
  through reader close. Completed receipts wait, observe errors and close
  execution resources. JPEG2000 and other paths retain waits required for SDK
  safety or host-observed codec errors.
  Prepared resources may outlive the call. Full native-resolution scalar
  JPEG2000 uses bounded managed streams. Direct
  partitioned reads cache one compatible worker group per open source, retaining
  the selected native pool, its resources and any admission reservation until
  retirement or source close. The CUDA context remains a caller-owned borrow;
  the cache does not retain a primary context. JPEG2000 reads share the selected
  explicit pool or context default.
  Its native decoder manages dynamic slots for scalar and batch work; two
  output banks retain mapping buffers and arena storage. Prepared bindings
  retain compressed snapshots without reserving slots. Operations retain their
  slots, bindings and pool through host-observed completion, including after
  source, dataset or public pool handles close. Synchronous JPEG2000 reads wait
  before returning; advanced submission and the chip iterator hold explicit
  pending owners. TIFF device batches retain two nvCOMP staging and
  scratch banks on one explicit stream. Their plans own positional-read file
  descriptions; pending executions retain resources through reader/source
  closure. Chip iteration groups shared tiles into bounded decode waves and
  yields smaller views of independently owned wave outputs. None of these
  routes implements codec fallback.
- `build_support/` separates production-contract orchestration, ELF exports,
  CUDA discovery/compilation, optional adapters, runtime discovery, and
  cugeo-proj native dependency discovery.

The direct JPEG2000 adapter separates immutable source bindings from mutable
codec state. Each binding retains the source's immutable compressed snapshot and
its image/component/type/tile/resolution facts. Scalar executions and batch lanes
retain their binding through native cleanup. Each acquired Slot parses the
selected binding. One Pool State serves scalar and batch operations; source
changes preserve retained immutable bindings. The native handle owner retains
private worker streams and resource owners through final
codec destruction and allocator callbacks. Retired lanes leave idle streams
available for reuse within that owner; the retained stream count is bounded by
its maximum simultaneous lane count. Scalar caller streams remain caller-owned
borrows.

The native owner retains bounded state/codestream slots. Scalar preparation
retains a source binding without claiming a slot. Enqueue claims one slot and
execution close returns it after observing the owned completion chain; query
and wait retain the claim. Execution close synchronizes the decoder stream
before returning its state claim. This satisfies nvJPEG2000 0.12's reuse rule,
which also permits synchronization of an event recorded on that stream. Failed
observation retains the conservative drain before cleanup returns the claim.
Reduced scalar tiles host-synchronize that stream between selected tiles.
Batch lanes attach to the same dynamic Slot records only during an operation.
Transactional claims grow this shared population within checked twice-per-bank
capacity (automatic eight lanes per bank, sixteen Slots). Lane construction
retains source facts and private streams; per-slot codec setup follows admission.

Batch submission claims one arena/mapping bank and every selected state before
binding slots or submitting codec work. An unavailable member returns private
successful WOULD_BLOCK with no pending owner and rolls back earlier claims.
Sources using the context default or an explicitly supplied Pool expose this as
success with a null asynchronous pending handle and owned availability token
(Python `None`). Synchronous source and ordinary reads wait for availability.
Actual allocation capacity refusal returns resource error 8. Busy does not retry
smaller allocation schedules. A provisional owner retains the bank, states, binding,
streams, arena, mappings and every launched gather/lane through failure drain.
It transfers ownership to the pending batch only after submission succeeds.
Bank publication, retirement ordering, gather-handle close and claim release
take the pool lock. Rollback observes gather and lane completion outside it.
Query observes the existing gather completion event and
retains all claims. Reservations span wave waits and return at batch completion
after gather completion and required host lane synchronization. Unsafe rollback
or destructor cleanup remains fail-stop.

Shared terrain-window scratch interpretation belongs to `src/ortho/`.
Packed terrain views and declared-nodata agreement belong to `src/terrain.rs`.
Both pipelines delegate to those owners.

## Ownership and asynchronous execution

Caller-owned allocations are the stable floor. Preparation binds to the
declared CUDA context and any declared stream. Compute enqueue uses its explicit caller stream. Ordinary file reads capture
the calling thread's current device and stream, including the default stream. Query distinguishes incomplete work from failure;
wait observes asynchronous failure without releasing ownership.

CUDA completion events have one narrow owner, used by both the general CUDA
paths and orthorectification, that retains context identity and keeps a failed
explicit close retryable. Its ordinary implicit cleanup is fail-stop if drain,
destruction, or context restoration cannot be proven.
Composite's outer session/execution owner is stricter under destructor-time
context drift: it intentionally retains the event, lease, and borrowed owners
and leaves the prepared object busy rather than switching contexts and falsely
claiming completion. Codec futures, multipass composition state, allocator
snapshots, child handles, and orthorectification geometry retain their distinct
completion chains where their semantics differ.

Python wrappers retain foreign Python owners through successful close. A shared
internal handle component owns identical query, wait, retryable pointer-slot
close, retained-owner clearing, lock ordering, and fail-stop finalization for
warp, reprojection, layout, orthorectification, composition, codec, read-plan,
and device-read wrappers. Domain wrappers still own result materialization and
backend-specific completion. Ordinary array and file warps share one Python
allocation and retirement owner. It records possible submission before
allocation, zero-fill or preparation, retains complete backings and drains
before releasing them after partial failure. Domain adapters supply native
submission and receipt access. Synchronous conveniences observe and close their
executions through the same native lifecycle. Source-cached preparations retain
pool and allocator owners between calls. The partitioned JPEG2000 controller
schedules native ROI executions; Python executes no pixel kernels or codec fallback.

## Raster, memory, and route facts

Strides are authoritative. Layout labels never replace byte-extent,
alignment, shape, dtype and positive-stride validation. Non-overlap is a
caller precondition without runtime alias checks. Packed-only backends reject
unsupported layouts or use an explicit planned conversion.

Internal route decisions carry the operation semantic key, authoritative
layouts and residencies, backend eligibility or first rejection, memory and
transfer facts, work partition/concurrency, fallback rule, and selected route.
Each operation retains its own route enum and policy. Internal accounting distinguishes logical bytes, caller-addressed bytes,
retained requested capacity, execution scratch, measured high-water,
allocator capacity, physical residency, and known or unknown foreign memory.
An unknown foreign allocation is never represented as zero. Public receipts
remain operation-specific and versioned views over these facts.

Explicit backend selection never falls back. Automatic selection is a small,
reviewed predicate tree. Plans describe eligibility, the first rejection,
layouts, work partitioning, transfers, and memory; receipts report the route
and resources actually used.

## Geolocation inverse ownership

`src/geolocation.rs` owns borrowed lattice metadata. `geolocation::InversePlan`
composes the cell, analytic inverse, complete streaming search and numerical
completion owners for synchronous host coordinate mapping. The
{repo}`native Rust CUDA plan <cugeo-raster/docs/api-contract.md#native-cuda-geolocation>` lowers those
owners and composes cugeo-proj with shared device sampling.
[Registered array bindings](geolocation.md) expose the same owner through Rust,
C, C++ and Python ordinary reprojection. File execution and physical sensor
grid production remain separate capabilities. The [pixel contract](pixel-contract.md#geolocation-inverse-contract)
owns the domain, multiplicity and numerical completion rules; the
[API contract](api-contract.md#geolocation-descriptors) owns admission,
borrowing and error surfaces.

cugeo-raster owns lattice inversion, candidate discovery, source windows,
sampling and their resource accounting. cugeo-proj owns coordinate operations
and frames. A destination query must reach the declared geolocation chart
through that coordinate-operation boundary; raster inversion does not perform
an implicit chart conversion. GDAL and independent host root-set oracles are
comparison infrastructure, never runtime fallbacks.

The selected discovery strategy is complete tiled/streaming traversal with no
persistent spatial index or candidate truncation. For a finite cell map, its
conservative box encloses the map's values at the four corners of its exact
clipped parameter rectangle, including any outer band. Original-node boxes
can miss the extended image. An unmarked nonfinite node cannot supply a box
that proves exclusion; the pixel contract's unresolved-cell rule applies.
A box hit only selects a candidate; exclusion proves absence only with
conservative construction and complete traversal. Remote overlaps participate
equally. A nearest-K list or the first converged root cannot establish uniqueness.
Traversal may stop when two proved distinct roots or a continuum already
establish ambiguity.

Cell-local analytic classification establishes the actual polynomial degree
and root set, excludes distinct quadratic branches proved outside the closed
first-parameter band, recovers the other parameter, and verifies both original
equations and rectangle membership. Degenerate affine and bilinear cases,
including zero recovery vectors and continua, participate in classification.
Bracketed trials around an analytic hint and bisection refine only an
identified isolated branch.

Arithmetic uses binary64 outward error enclosures and bounded error-free
arithmetic for exact zero, sign and equality predicates. Fixed expansion
capacity must follow from the expression graph, with overflow and underflow
behavior tested. Unresolved arithmetic remains unresolved. Physical source
intervals use directed affine endpoint bounds, exchanging endpoints for
negative steps and enclosing center/offset cancellation. A local certificate
does not replace complete classification across cells.

Each isolated branch permits at most 128 local refinement updates, stopping
earlier when decisions are stable or the enclosure stalls. This is a work
budget, not an accuracy or convergence theorem. Exhaustion can affect
well-conditioned inputs; an unresolved predicate, root count, boundary or
sampling decision produces pixel status 3 under the pixel contract.

For `C` cells and `N` active destination pixels, streaming has `O(N*C)`
worst-case candidate tests and bounded root/continuum summary state per active
pixel. Planning must account for borrowed geometry extents, active coordinate
and status storage, cugeo-proj workspace, traversal and refinement state,
alignment, scratch and allocator capacity. Geometry remains borrowed and
unchanged; device nodes are not read or classified on the host. Missing
workspace cannot be represented as missing candidates or outside coverage;
actual minimum-workspace exhaustion uses the API contract's global resource
error.

The host plan retains discriminant arithmetic buffers and one completion slot
in `HostInverseWorkspace`, independent of lattice and batch sizes.
`workspace_bytes()` includes their requested payload; `create_workspace(budget_bytes)`
checks actual retained vector capacities against that budget and reports
allocation failure as `Error::ResourceLimit` before queries or outputs are accessed.
The arithmetic buffers hold the bounded terms for `b*b`, `4*a*c` and their
difference, including separate exponents for products below binary64 range.
They reuse the same expansion arithmetic as smaller fixed-capacity stack values.
Queries and coordinate/status outputs belong to the caller. Mapping consumes
queries sequentially, reuses its buffers and allocates no candidate list or
per-query heap storage. The budget excludes borrowed geometry and the
compiler-dependent call stack used by the smaller arithmetic values.

The CUDA plan generates destination pixel centers, executes the existing
cugeo-proj destination-to-lattice operation, completes the inverse on the device,
and passes the resulting map to the shared source-pixel-map sampler. Preparation
uploads host fields without expanding separable axes and retains borrowed device
fields without reading their nodes. Enqueue uses prepared storage and events;
completion is the explicit synchronization and worker-report download boundary.
Preparation completes kernel warm-ups before producer-dependent enqueue; attribute
queries alone do not complete CUDA's lazy launch preparation.

Device expansion terms occupy explicit global workspace: 64 reusable slots of
5,633 binary64 terms per active worker. For `N` query slots and `W` workers,
reports start at `round_up(17*N, 8)`, the arithmetic arena starts at
`round_up(round_up(17*N, 8) + 8*W, 16)`, and total workspace adds
`2,884,096*W` bytes. The checked layout includes both alignment gaps in budget
admission and receipts. Expression-specific capacities remain
bounded separately. The preparation budget, query count and kernel occupancy
limit active workers; each worker processes its assigned queries in waves and
visits every eligible cell. Reconstructed root witnesses retain their refinement
budget. Compiled per-thread local storage and registers are queried during
preparation and reported separately from workspace and coordinate resources.
The local-storage sum excludes driver backing reservations and allocator overhead.

Independent exact root-set, source-enclosure and GDAL sample comparisons qualify
synthetic device cases. They establish no real-size memory peak, performance
claim or guarantee that every boundary case completes within the arithmetic
budget. Singular affine maps, repeated eliminant roots and unexcluded zero recovery vectors
remain unresolved; they never establish absence or uniqueness.

## I/O and pipeline boundaries

Native TIFF is the production metadata authority for TIFF workflows. Parsing,
metadata, storage ranges, codec execution, conversion, transfer, and output
residency remain separate layers. GDAL and Rasterio are test, fixture, and
benchmark oracles only and never enter production artifacts.
The portable host codec leaf owns only LZW/Deflate byte expansion and
predictor reversal; native read planning continues to own IFD/overview
selection, block geometry, file ranges, metadata semantics, caller strides,
scratch bounds, and final assembly.

Read-many plans are pointer-free and preflight every destination before
mutation. Connected request/chunk components remain atomic, subbatches are
deterministic, scatter preserves request order, and one reusable plan owns one
bounded workspace/concurrency rule.

Device reads retain a backend-neutral plan and explicit closed dispatch.
nvTIFF and nvImageCodec keep distinct metadata, scheduling, allocator, and
completion behavior; neither is a universal decoder.
Scalar CUDA TIFF and JPEG2000 use one native decode/sampling coordinator for
device scratch, same-stream dependencies, partial submission draining and
retryable completion ownership. TIFF supplies its integer ROI and pitched
scratch layout; JPEG2000 retains resolution mapping, partitions and pool policy.
The common sampler retains full physical bounds and subtracts decoded ROI
origin only after evaluating the destination-to-source map.

The implemented output architecture extends the same separation to writing.
Native TIFF/BigTIFF/COG and JP2 assemblers own container layout and metadata;
portable encoders, nvTIFF, and nvJPEG2000 are codec leaves. A write plan
classifies every requested metadata field as encoded, format-derived, or
rejected before creating the destination. Finalization reopens the temporary
result through the native parser before atomic publication. The complete
contract is in [metadata-complete raster writing](raster-writing.md).

The ordinary Python reader has one fixed product route per format rather than
an automatic backend policy. NumPy TIFF band selection and affine resampling
may use host staging, which its receipt reports. CUDA Array Interface output
never triggers that host route: TIFF delegates to direct nvTIFF, while
JPEG2000 delegates to the explicitly named `Jpeg2000Source` backend. The
ordinary policy first selects a JPEG2000 codestream resolution using GDAL's
strict 1.2 oversampling threshold. An exact full-source selected-resolution
request uses managed tile-aligned parallel decode and no affine kernel. At
native resolution with zero tile origins, jobs cover individual physical tiles,
largest area first. One host controller fills managed decoder streams and
observes completion before reusing each slot's staging.
Reduced-resolution requests keep their fixed tile-aligned rectangles.
A source retains one compatible group of streams, preparations and a host controller;
context, concurrency, compressed ceiling, scratch limits or explicit pool changes
retire it. Direct partitioned reads and source close serialize. Failed reads drain
submitted executions before retirement. Output views and job lists belong only
to the call. Source close releases cached resources using the existing retryable
native close and fail-stop finalization rules. All cached contexts must remain
live through that cleanup. Close readers before explicit pools/resources; shut
down each context default while its context is current and before releasing or
resetting that context. No context resurrection or recovery of externally
invalidated CUDA/SDK owners is provided.

Asynchronous full-band JPEG2000 submissions use the same native pool and
single-tile decomposition. SAFE catalogs pass one queue group to their band
readers. Each context/pool/slot configuration has one submitting thread;
request boundaries do not drain the decoder slots. Per-request pending owners
observe completion independently and retain native bindings and outputs after
reader/catalog closure. Queue admission bounds pending requests by the decoder
slot count. Producer events are recorded on the calling thread and observed
before decode, including per-thread-default producer streams. Last-owner close
joins the controller, drains native work, and retires cached resources.
Base-resolution full-source affine requests use managed parallel
decode-plus-affine lanes: source tile boundaries are projected onto the
destination, each lane receives a translated pixel-corner affine and
conservative decode ROI, and disjoint caller-output views eliminate a stitch.
A residual resize after reduced-resolution selection uses one managed scalar
decode-plus-affine stream. Windowed composition and advanced calls retain the
scalar same-stream owner.
Unsupported bands and layouts fail before submission.

Prepared JPEG2000 follows the same separation. The optional `nvjpeg2k` feature
implements the selected direct backend: preparation retains one Pool, context
and immutable compressed-byte snapshot without reserving a Slot. Omitted pools
resolve the native context default. Each execution supplies its caller stream,
claims one Slot and retains it through safe close. A preparation admits one live
execution (code 1 otherwise); shared pressure returns successful no-submit
availability. Python may wait for admission outside lifecycle locks.
Native-resolution ROI and tile-aligned reduced-resolution selections target
caller-owned pitched BIP or BSQ, with optional ordered one-based band indexes.
Repeated indexes write distinct output channels.
The backend is explicit. Unknown foreign scratch blocks automatic routing. See
[prepared JPEG2000 lifecycle](jpeg2000-prepared-lifecycle.md).

The composed physical work unit is one destination pixel. At native resolution
the affine footprint determines a conservative decoded ROI (including the
bilinear halo) and the local sampler subtracts that ROI origin. At nonzero
discard, direct decode can partition the selected grid on reduced tile
boundaries. The affine owner decodes the complete selected grid
before residual sampling; full-resolution public window
coordinates are divided by `2^discard` and adjusted for the ceiling-reduced
reference-grid origin before sampling. Decode scratch is
packed-component pitched BIP with the source dtype/bands, while destination,
status, and optional validity are caller-controlled in the advanced API. The ordinary API allocates CuPy output when omitted and otherwise preserves
the caller output. It retains bounded native CUDA scratch/status separately. Within each operation both stages enqueue on its selected stream
and one affine completion covers that lane's preceding decode. Scalar calls
wait once; managed direct partitioned calls wait once per job, and affine calls
wait once per lane after concurrent submission. No host wait occurs between a
lane's stages.

The native decode/sampling owner coordinates same-stream submission, scratch
validation, completion, partial-submission draining and retained leases. The
JPEG2000 adapter retains resolution selection, decoder pools and partitions.
Ordinary window sampling evaluates the full selected-grid map before subtracting
the decoded ROI origin. Physical coverage remains separate from scratch bounds:
an odd full-resolution image can end within the last ceiling-reduced pixel.
Wholly outside integer boundless reads submit a fill stage without a decoder ROI.
Receipts retain requested/effective geometry, the selected-grid map, actual ROI
and executed interpolation alongside codec and compute facts.

Orthorectification composes sensor, terrain, grid, source-window, sampling,
host-read, device-staging, and receipt owners. Its ordinary NumPy file call
reuses the host executor. Its ordinary CuPy C1 call reads each native TIFF ROI
into bounded host storage, submits an explicit H2D on the caller's stream, and
then reuses the existing CUDA geometry and sampler; the synchronous facade
drains that stream, while the lower-level geometry/sample API retains explicit
asynchronous completion ownership. The prepared nvTIFF C3 branch remains a
separate forced backend. Neither route invokes GDAL or Rasterio. Temporal composition composes
the production source, terrain, warp, orthorectification, reducer, provenance,
memory, and backpressure owners while preserving scene order and precision.

## Build, packaging, and evidence

`config/production-build.txt` is the machine-readable production build
contract for native and CUDA sources and flags (including optional adapters),
architecture defaults, features, ABI/ELF identity, installed headers, runtime
identity and placement, supported discovery overrides, wheel feature controls,
and binary/source package groups. `build.rs`, `build_support/`, `setup.py`, the
wheel lane, and CUDA artifact inspection consume it;
`tools/check-build-contract.py` validates their agreement without loading
optional runtimes.

The base package requires the shared cugeo-proj host authority and its PROJ/database dependencies. It contains no GDAL, CUDA, nvTIFF, nvImageCodec, NPP, RMM,
cuTile, or experimental Rust device-compiler requirement. Optional libraries
are feature leaves with explicit discovery and packaging rules.

Evidence lifecycles are intentionally separate:

- `tests/data/` contains reviewed deterministic fixtures;
- `benchmarks/` contains programs and deterministic methods;
- `.local-evidence/` contains ignored machine qualification records;
- `.baselines/` contains ignored A/B comparator packets;
- `artifacts/` contains ignored large traces and reproducibility bundles.

Canonical behavior lives in [the API contract](api-contract.md), [the pixel
contract](pixel-contract.md), [memory layout](memory-layout.md), [memory
resources](memory-resources.md), [read-many](read-many.md), and [device
read](device-read.md). The [window contract](window-contract.md) defines
required ordinary window behavior and distinguishes it from installed support.
The output contract lives in [metadata-complete raster
writing](raster-writing.md). Capability state lives in
[capabilities.md](capabilities.md).

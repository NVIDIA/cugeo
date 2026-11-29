# Share immutable processing resources

Pass caller-decoded device arrays to `run` or `stage_toa`: UInt16 source HW
and UInt8 quality CHW with nine components. Positive strides admit interleaved
quality storage. Keep both arrays live, unmodified and ready on the explicit
processing stream until completion. `run_multiband` takes a `decoded_bands`
mapping from each requested band to `(source, quality)`. These entry points
perform no imagery I/O. The standalone `file_runner` drivers verify image
identities, decode, process and retain inputs through supplied-stream completion.

Use `physical.native.PhysicalResources` to share native host preparation across
independent `PhysicalModel.open(..., resources=owner)` calls. `GranuleSession`,
`run` and `run_multiband` accept the same owner as `physical_resources`.
The owner retains typed datastrips, selected calibration, decoded geoids and
raw orthometric HGT nodes. Each constructor limit counts entries in one of
those four representations; zero disables retention. Limits bound retained
entries, not live bytes. Include construction storage and outstanding model
leases in application admission. Eviction and owner closure preserve leases.

Concurrent host misses serialize construction and publication within each typed
owner. Failed construction preserves its native error and leaves no retained
entry. Retained hits refresh eviction order. File identities include canonical
path, device/inode, length and nanosecond modification/change times. Calibration
also keys the declared source inventory, datastrip, band set and selection mode.
Keep files immutable during execution; replacements rebuild on subsequent open.
Malformed HGT descriptors fail validation before filesystem or cache lookup.

Raw HGT nodes remain EGM96 orthometric metres. To retain ellipsoidal device tiles
and their max trees, call `owner.enable_terrain(context=..., capacity_bytes=...,
library=...)` before opening models. Supply the native terrain DSO path as
`library`. Each tile identity includes the versioned HGT and geoid, cell and
resolution; the owner fixes the library and CUDA context. Misses serialize
construction and publish only complete tiles. Failed entries can be retried;
earlier successful tiles remain retained. `model.preload_terrain(stream=...)`
prepares planned regions on a producer stream. Independent models assemble
their own atlas metadata and pointer tables and queue producer event waits.
Sensor plans, trajectory state, scratch and outputs stay model-owned.

`owner.terrain_info()` returns capacity, charged live bytes, charged high water,
retained device bytes, retained pinned staging payload bytes and retained tile
count, followed by `tile_builds`, `tile_hits` and `tile_evictions`. These counters
accumulate until terrain retention is reconfigured or its owner closes.
`tile_builds` counts successful immutable tile publications; failed construction
does not increment it. `tile_hits` counts retained tile lookups, including lookups
in requests that later fail. `tile_evictions` counts entries removed by either
explicit eviction operation. Clearing an empty owner changes no counters.

Call `owner.evict_unused_terrain()` to release only unleased retained tiles.
The native publication lock protects both the Rust handoff check and a read-only
C++ atlas/execution lease count. Active cached tiles remain available for hits;
tiles whose last lease ends become eligible for the next explicit call. This
operation does not choose a swath, prefetch window or eviction schedule.
`owner.clear_terrain()` drops every retained entry, including active ones;
their leases keep allocations charged until release, and a later request can
build another copy. Device charges use CUDA allocation extents, including tiles
leased by models/executions after `owner.clear_terrain()`. Admission reservations contribute
to the high water. Exhaustion returns native physical resource-limit code 3;
there is no implicit eviction or uncached fallback. Clear releases all retained
tiles explicitly. The bound excludes model atlas metadata, execution scratch,
construction temporaries, host nodes and pinned staging. Include those in caller
admission. Reservation precedes allocation; extent reconciliation admits the
allocation or frees it. Capacity bounds admitted extents, not peak device memory.
Owner closure preserves all live native leases. Keep the CUDA context
alive through owner, model and execution closure. Omit `enable_terrain` for
uncached device terrain.

Python exposes physical status 3 as `physical.errors.Sen2VMResourceLimitError`,
derived from `Sen2VMError`, with `status == 3`. Catch that class when choosing
whether to evict unused terrain, release other leases or retry. Invalid inputs
remain `Sen2VMInputError`; capability and CUDA statuses keep their existing
classes. Admission performs no automatic eviction or retry.

Use `surface_resources.OrthometricDem(dem, hgt_cells=...)` for a separate native
EGM96 mosaic. GeoTIFF input accepts ordered paths and explicit `metres_per_unit`.
The identity includes versions, HGT cells/resolution or ordered TIFFs and units.
Attaching a plan rejects changed sources. `dem.prepare(stream=...)` returns an
immutable context-bound upload. `SurfaceResources(dem, stream=..., hgt_cells=...)`
owns both handles; pass it as `surface_resources` to `NativeGeometry`, `run` or
`run_multiband`. Plans lease the host nodes and prepared executions lease the
upload. Readiness events order consumers; executions drain their last use before
releasing leases. `dem.nbytes` reports host node capacity; `upload.nbytes` reports
the CUDA allocation extent, excluding driver allocator backing. Path metadata,
preparation temporaries, solar storage and execution scratch are separate.
The caller retains or closes these handles; no process-global retention runs.
Orthometric mosaics never alias geoid-adjusted physical tiles.

`PreparedSen2CorTables(shared_tables=owner)` delegates cross-wrapper retention
to a caller owner implementing `get(key, build)` and
`source(path, expected_sha256, capture)`. `get` returns `(SharedLut, built)`;
it calls the builder only on a miss. The execution wrapper queues readiness
and retains the returned handle through use. Keys contain exact captured bytes, digest, band, resolution,
spacecraft, context and device. `source` must version the canonical file,
validate captured bytes through `capture`, and return `(bytes, digest)`.
`resource_identity.file_version` supplies a metadata version without hashing.
Source hits need no content read/hash. Each execution wrapper accounts its
references; shared storage must be counted once by application admission.

`SharedLut` retains immutable storage and its producer stream, records a CUDA
readiness event, and queues consumer waits in the same process/context.
Retain returned storage through the last consumer use. Close/drain execution
wrappers before destroying their context. The caller chooses retention,
eviction and admission; the native builders own typed preparation and readiness.
`FileIdentities` supplies bounded digest retention for immutable metadata.
Discovery, downloads, swath grouping, scheduling and prefetch belong to the
application. Omitting owners retains the uncached serial physical route.

For a workload with slot threads, create/configure `PhysicalResources` and
`SurfaceResources` once in the producer's current CUDA context, plan a physical
model and optionally preload its terrain, then pass the owners to each slot.
Each slot keeps a separate model/session and explicit stream in that context.
The native handles replace prototype cache-configure/stat and HGT-provider
functions: use host entry limits, explicit terrain admission/clear/info, and
orthometric handles. There is no provider callback registration or observation
API. Keep workload declarations, discovery, scheduling and eviction choices in
the caller. Drain slot work before destroying owners and the context. Rebuild
the source-only session and physical DSOs together with these bindings; the
private symbols are unavailable in the ordinary installed raster build.
The private `cugeo_local_physical_resources_terrain_info` output is nine
`size_t` values in the order above. Bind `resources_terrain_evict_unused` with
the same owner/error arguments as `resources_terrain_clear`; the terrain DSO
also exports `cugeo_terrain_tile_leases`. Rebuild both private physical and
terrain libraries together with the Python bindings.

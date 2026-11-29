<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Warp a registered geolocation grid

Use the local `warp` module from this experiment directory to warp imagery
whose longitude and latitude are supplied on a regular source-pixel lattice.
The lattice can come from the physical model, another engine, or analytic
NumPy or CuPy arrays. These interfaces are experimental and are absent from
the installed `cugeo.raster` package.

Build the private library with `build_cuda.py --session-library`, using the
[experiment build recipe](README.md#reproduce-the-native-builds). Pass its library,
inverse and helper paths explicitly. Run GPU examples through the repository's
GPU admission wrapper.

For decoded device sources, `build_cuda.py --decoded-library` builds the same
warp API with only CUDA and cugeo-proj. It needs no JPEG2000 SDK, links no codec
library and rejects JP2 paths with unsupported code 7. The codec-enabled build
acquires its reusable codec pool only on a JP2 request.

## Supply an independent grid

The following example needs CuPy, NumPy and the private libraries. It uses an
already decoded device image, so it needs no product, physical metadata or
JPEG 2000 input. `split_example.py` executes this example and checks its pixels.

```python
import cupy as cp
import numpy as np
from warp import Destination, RegisteredGeolocationGrid, WarpSession

stream = cp.cuda.Stream(non_blocking=True)
with stream, WarpSession(
    library=local_library,
    inverse_library=inverse_library,
    helper_library=helper_library,
    stream=stream,
) as session:
    image = cp.asarray(np.arange(35, dtype=np.float32).reshape(5, 7) - 17)
    longitude, latitude = np.meshgrid(
        np.array([0., 3.5, 7.]), np.array([0., 2.5, 5.])
    )
    grid = RegisteredGeolocationGrid(
        longitude, latitude, source_shape=(5, 7),
        offset=(0., 0.), step=(3.5, 2.5), convention="pixel_corner",
    )
    destination = Destination(7, 5, (0., 1., 0., 0., 0., 1.), "EPSG:4326")
    result = session.warp_geolocation(image, grid, destination=destination)

pixels = result["nearest"].pixels
```

`pixels` remains owned and readable after session closure. The module-level
`warp_geolocation` convenience accepts the same arguments plus the stream and
three library paths, opens a session, and returns the same owned result.

## Convert a physical result

`PhysicalModel.open`, `plan` and `compute` produce the physical lattice.
`DirectLocationGrid.registered_grid` converts its registration to the generic
warp input. The `physical` function in `split_example.py` is an executable
function accepting the product/resource paths and destination:

```python
with PhysicalModel.open(configuration, product=product) as model:
    model.plan(PhysicalParameters(detectors=(detector,), bands=(band,)))
    grid = model.compute(band, detector)
    window = grid.granules[0]
    registered = grid.registered_grid(window.granule_id, source_shape=source_shape)
    result = session.warp_geolocation(
        window.image_path, registered, destination=destination, source_nodata=0.
    )
```

Run compute on `session.stream`, or record a producer event and pass it when
preparing the grid and sampling the source. Altitude stays in `grid.values[2]`;
warping consumes only longitude and latitude. Each band and detector has its
own lattice, source dimensions and registration. Reuse satellite state and
terrain through the model, and codec/projection resources through the session.
Compute and register every band's grid separately.

For geometry alone, compute without creating a warp session or opening an
image decoder:

```python
with stream, PhysicalModel.open(configuration, product=product) as model:
    model.plan(PhysicalParameters(detectors=(detector,), bands=(band,)))
    grid = model.compute(band, detector)
    stream.synchronize()

longitude, latitude, ellipsoidal_height = grid.values
```

The native model owns metadata, planning, time/frame/sensor math, terrain and
intersection. Python binds configuration and caller-owned result arrays;
the [physical guide](physical/README.md) describes the separate native build.
Open and plan use the CPU only. Compute requires an active explicit nondefault
stream and binds the model to that context and stream. It is asynchronous;
close drains model-owned work before releasing scratch. The three returned
CuPy planes remain owned by `grid` after model closure. The explicit wait
above also completes the geometry example.

## Inputs and results

| Input | Supported contract |
| --- | --- |
| Grid arrays | Matching C-contiguous 2D Float64 NumPy or CuPy arrays, at least two nodes on each axis. Values use literal longitude/latitude degrees in `EPSG:4326`, traditional X/Y order. No longitude wrapping. |
| Registration | Finite X/Y offsets, independently signed finite nonzero X/Y steps, source shape `(height, width)`, and explicit `pixel_corner` or `pixel_center`. Center adds half a lattice step, not half a source pixel. |
| Grid holes | Optional `x_nodata` uses ordinary equality. Unmarked NaN/infinity remains unresolved rather than supplying an exclusion proof. |
| Image | A raw JP2 path with a matching single-component UInt16 native source, or a C-contiguous 2D Float32 CuPy array of exactly the registered source shape. |
| Destination | Explicit width, height, GDAL-order affine `(c, a, b, f, d, e)` and `EPSG:<integer>` CRS. cugeo-proj owns conversion to the grid chart and rejects unavailable operations. |
| Resampling | `"nearest"`, `"bilinear"`, or a tuple containing either or both. Default is both. |
| Image nodata | Explicit `source_nodata`, default `None`. A finite scalar or NaN; no implicit zero nodata for device imagery. |
| Fill | Explicit finite Float32-representable scalar or NaN, default zero. |
| Outputs | `WarpResult.planes` maps resampling names to `WarpPlane(pixels, status, validity)`. Pixels are packed Float32 `(height, width)`, status packed UInt8 of that shape, validity packed LSB-first UInt8 of length `ceil(width*height/8)`. |

Pass `out={"nearest": WarpPlane(...)}` to use caller-owned arrays for a
nearest-only request. Supply exactly the requested modes. Output arrays must
be contiguous, have the exact types/shapes, and not overlap one another or the
source. Reusing caller output overwrites it. Unused validity tail bits are
preserved; newly allocated validity starts at zero. Source masks, other source
dtypes, strided arrays, multiband imagery and other resamplers are rejected.
There is no radiometric normalization or host sampling fallback.

Device pointers must expose a context and bounded CUDA allocation range. The
default CuPy memory pool is qualified; stream-ordered pool pointers whose
context attribution is absent are rejected.

Nearest preserves the selected Float32 value, including negative finite DN and
zero. Bilinear uses binary64 interpolation, excludes zero-weight contributors,
and clips its footprint at physical image edges according to the raster
[pixel contract](../../docs/pixel-contract.md). Inverse multiplicity is decided
on the closed registered domain before half-open imagery coverage. Output
statuses are 0 valid, 1 outside coverage, 2 source nodata, and 3 coordinate
failure, ambiguity or unresolved inverse. Invalid pixels receive fill and a
clear validity bit.

The inverse retains its existing finite analytic and authentic-image
qualification. It provides neither universal certification nor the CPU
solver's algebraic certificate.

## Completion and memory

Create and call a session on the same host thread with the same current CUDA
primary context. Supply an explicit nondefault CuPy stream. Keep it live
through `close`; use a context manager for the session. Concurrent/reentrant
entry is rejected by the Python adapter. The private C API requires serial
handle access.

Source, device-grid and caller-output producers must run on that stream, or
finish before a supplied `producer_event` recorded on another stream.
`prepare_grid` waits on that event and returns a reusable `PreparedGrid`. Two
device planes use GPU cell and hierarchy preparation by default. Pass
`device=False` to select the CPU reference preparation, including downloading
device planes. Host or mixed host/device planes use CPU preparation. The snapshot is
independent of subsequent array mutation or release. Close it explicitly or
let the session close it. A prepared grid belongs to its creating session.

To reuse an inverse map across source planes, pass the same live `PreparedGrid`
and destination to the same session. The owner keeps one completed map. A hit
skips destination coordinates, projection and inversion; source decode/cast,
nodata, fill and sampling still run for the current call. Resampling modes and
caller output may change. Passing a raw registered grid prepares a new snapshot
each time and cannot hit. Equal-valued independent snapshots remain distinct.

The key contains the immutable grid identity, destination width, height, EPSG
code and all six affine coefficients, compared by their binary64 bits. The
identity stays alive with the map, including after grid close, so a recreated
grid cannot alias it through address reuse. Changing the key or growing the
workspace replaces the retained map. A failed native warp or grid preparation
invalidates it; validation rejected entirely in Python leaves it untouched.
The next successful warp rebuilds it. No map is shared across sessions, streams
or contexts.

Calls are blocking. The native boundary drains its supplied stream on success
and partial failure before releasing leases. It returns no asynchronous
handle. A failed request raises `WarpError`; output contents after a submitted
failure are unspecified. Close clears a consumed native handle even when cleanup
reports an error; a retained nonnull handle can be retried after its precondition
is restored. Context drift retains the handles so the caller can
restore the context and close. Unproved native completion aborts before
foreign allocations can be released unsafely.

GPU preparation downloads no coordinate plane and uploads no cells. The host
computes exact clipped spans for each axis using the shared clipping authority;
the device builds registered cells and an ordered bounding hierarchy on the
supplied stream. The spatial hierarchy splits rectangular cell regions along
their longer axis and stores `2*N-1` nodes for `N` cells. Traversal enumerates
intersecting cells in ascending lattice order. Only finite ordered world bounds
enter the hierarchy; unbounded cells cannot enlarge its search domain. CUB
compacts the other nonempty, non-hole cell IDs in lattice order into a separate
fallback list. Traversal merges that list without restarting the spatial search
for its entries: with `U` unbounded cells, enumeration adds `O(U)` work to the
bounded-cell search. For a query outside the bounded cells' overall bounding
box, traversal checks the root once and consumes the fallback list.

Each cell occupies 200 bytes and each node 64 bytes on 64-bit platforms. The
spatial index also reserves `N+1` `size_t` values for fallback IDs and their
device-resident count, including unused capacity. Construction allocates one
`size_t` parent and one unsigned arrival counter per node, plus CUB's queried
selection scratch. Arithmetic uncertainty remains unresolved.
If any spatial allocation fails for lack of memory, preparation tries
a padded tree over the next power of two of the cell count, then a full scan if
that allocation also fails. Both fallbacks preserve lattice order. Other CUDA
errors propagate to the caller.
Required cell or axis allocation failure raises resource-limit code 4.
CPU preparation downloads device coordinate planes, builds cells and the index
on the host, and uploads them once per prepared grid. Both routes complete the
supplied stream before returning, including partial submission failure.

The padded fallback hierarchy can retain more memory than the host hierarchy.
For a 2304×2552 source at one-pixel grid spacing,
receipts imply about 1.98 GB of retained device storage for device preparation
versus 1.74 GB for host preparation. A prior L40S qualification of fresh physical
geometry and one 256×256 nearest/bilinear chip, including native owner closure,
measured median host/device times of 29.90/2.59 seconds over three unprofiled
repetitions after one warmup per route. Device preparation's maximum observed
NVML memory sample was 228 MiB higher. These samples include process/context
baseline and are not exact peaks; the receipt sizes are reasoned buffer counts.
Those timings predate the allocation-retry and shared-bounds changes. Full
consumer processing and other GPU architectures remain unqualified.

`PreparedGrid.receipt` records `preparation` (`"device"` or `"host"`),
`grid_d2h_bytes`, `h2d_bytes`, retained `device_bytes`, temporary axes, spatial and
CUB selection scratch and discarded spatial index storage in
`temporary_device_bytes`, `host_cell_bytes`, `host_axis_bytes`, explicit native
`stream_synchronizations`, and `indexed` (0 or 1). These are requested buffer
payloads, excluding allocator overhead and host index-construction scratch;
temporary bytes include only successfully allocated buffers, including on a
fallback. Spatial construction with allocated scratch adds one explicit stream
wait before freeing it. These counts are not measured peak memory. Python
coordinate downloads are additional blocking transfers. Allocations can impose
implicit synchronization.
The private grid descriptor's `device` flag is 0 for host or 1 for device
coordinates; `cugeo_local_warp_grid` also requires a sized
`CugeoLocalGridReceipt`. The private inverse-info call returns retained bytes,
index use, temporary bytes and stream waits. Rebuild private libraries, fault
fixtures and callers together.

Compressed JP2 bytes are
staged by the existing codec; decoded UInt16 pixels cast to Float32 on the
device. Decode finalization retains its existing stream wait. Projection,
inverse maps and sampling remain on the device. Each warp downloads 56 bytes
of inverse counters after resident completion; its receipt names this copy.
Full pixels, statuses and validity download only when the caller explicitly
exports them.

The native owner reuses projection workspace, coordinate/map buffers and one
codec pool across bands. Scratch uses context-attributed CUDA allocations accepted by the pinned
projector. Allocation/free and foreign codec/projector storage can impose
implicit CUDA allocation synchronization; explicit waits use the supplied stream.
The existing codec/projector owners manage their own storage and completion;
opaque foreign allocation sizes remain unknown. A warp uses about 18 bytes
per destination pixel for coordinates/status maps, plus cells, projection
workspace, codec storage and optional decoded source planes. Results require
about 5.125 bytes per pixel per requested filter. Actual resource exhaustion
is an error, with no automatic host route.

Successful warp receipts expose `map_reused`, `projection_points` and
`inverse_points`. Hits report zero points and zero projection/inverse device
stage times. Identity-CRS misses also report zero projected points. Inverse
status counts describe the geometry for this destination, including on hits;
source nodata and output validity remain per-call results. Accounting reads
owner state without adding profiling callbacks. `workspace_bytes` is retained
requested coordinate workspace (`18 * capacity_pixels + 56`); `retained_map_bytes` is the
completed map's logical coordinate/status/counter payload
(`17 * destination_pixels + 56`), already inside that workspace. These counts
exclude retained decoded source planes, allocator overhead, grid cells,
projection/codec storage and results; foreign allocation sizes remain unknown.

`WarpError.code` is 2 invalid input/context/extent, 3 I/O or runtime failure,
4 resource limit, 6 busy, or 7 unsupported meaning/backend/dtype/layout.
Native would-block errors map to 6; invalid-argument/buffer errors map to 2; I/O, CUDA and internal errors
map to 3; unsupported/CUDA-unavailable errors map to 7. JPEG2000 rejection
reasons for source windows and destination mismatch map to 2, compressed-file
capacity to 4, unavailable backend/resolution/layout/scratch/profile to 7, and
an absent rejection reason to 3. Classification uses typed variants and codes. `warp.h` and
`warp_driver.rs` define and validate the typed private boundary; no functional
job files, environment mutation or raster subprocess is used by this API.

Bilinear image sampling follows the shared
[pixel contract](../../docs/pixel-contract.md#validity-and-boundaries): an
invalid mapped source pixel produces nodata; other invalid neighbors are
excluded and the surviving weights are normalized. Zero-weight neighbors do
not contribute. Inverse materialization preserves integer and half-integer
boundary sides because mapped-pixel validity and interpolation footprints
depend on them. Generic nodata-hole controls use independent GDAL 3.8.4
references; authentic-scene qualification remains separate from those controls.
The native mapped-pixel rule uses exact floor. The pixel contract also states
the narrow near-integer convention difference from GDAL's biased selection;
`cuda_validation/boundary_probe.py` records both engines' actual outcomes.

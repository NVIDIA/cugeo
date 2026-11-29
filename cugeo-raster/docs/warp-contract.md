<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ordinary warp and reprojection contract

This engineering contract defines the ordinary NumPy and CUDA array interface
for reprojection. The [Python reference](python-api.md) describes
its public calls. Imagery axes and storage follow the [array contract](array-contract.md).
Grid and bounds utilities execute synchronously on the host through the native raster grid service.

The admitted workflow accepts arrays or native TIFF references with affine or
RPC georeferencing, supplied or suggested grids, and supplied or allocated
output. Supplied output retains its identity. NumPy completes before return. CUDA work can remain queued on
the selected stream. GDAL and Rasterio are independent references, never
runtime fallbacks.

## Namespace and calls

`cugeo.raster.warp` exports `reproject`, `WarpResult`, `aligned_target`,
`transform_bounds` and `calculate_default_transform`. The existing pixel-affine
function is named
`cugeo.raster.warp_affine`; there is no callable `warp` at the package root
and no root `reproject` alias. Reusable `lowlevel.AffineWarp`,
`lowlevel.Reproject` and their prepared CUDA owners retain their purpose.
Changing the ordinary names updates every caller and generated API inventory
directly, without legacy keyword aliases or deprecation shims.

The required signature follows Rasterio 1.4.3's positional order, with cuGeo
extensions after `*`:

```text
reproject(source, destination=None, src_transform=None, gcps=None, rpcs=None,
          src_crs=None, src_nodata=None, dst_transform=None, dst_crs=None,
          dst_nodata=None, dst_resolution=None, src_alpha=0, dst_alpha=0,
          masked=False, resampling=Resampling.nearest, num_threads=1,
          init_dest_nodata=True, warp_mem_limit=0, src_geoloc_array=None,
          *, stream=None, return_status=False, return_receipt=False, **kwargs)
```

Arrays require `source`, exactly one of `src_transform` or `rpcs`, `src_crs`
and `dst_crs`. File references use the source rules below. Missing source
georeferencing is invalid. An omitted destination
transform uses the native suggestion, with supplied output dimensions or the
requested `dst_resolution`. Omitted output allocates CHW on the source
residency. A supplied destination transform requires a destination and ignores
resolution. The [suggested-output contract](suggested-output-contract.md)
defines the finite planning domain, resolution conflicts and rounding rules.

The [resampling interface contract](resampling-contract.md) owns the shared
15-member IntEnum, numeric input normalization, Python argument/property names
and public-to-native mapping. Ordinary warp consumes that owner; it defines no
second enum or normalizer. Nearest (0) and bilinear (1) are admitted within
the selected route's existing limits. Other recognized members, including
Gauss (7), raise UnsupportedError with code 2, even from binding admission.
Unknown integers raise ValueError and wrong input types raise TypeError as
that shared contract specifies. Rasterio warp rejects Gauss with ValueError;
cuGeo's uniform recognized-method capability classification is an explicit
interface difference inherited from the shared resampling contract.

The separate pixel-affine helper has this signature:

```text
warp_affine(source, destination_to_source, *, destination_shape=None, out=None,
            resampling=Resampling.nearest, source_nodata=None, output_fill=0,
            source_validity=None, stream=None,
            return_status=False, return_receipt=False)
```

Its Affine maps destination pixel corners to source pixel corners, with no CRS
interpretation. It retains any-band nodata, explicit validity and invalid-output
fill. With `out=None`, allocate NumPy for host input or CuPy for CUDA input,
using the source dtype and `destination_shape` when supplied, otherwise the
source HW/CHW shape. An HW destination shape preserves source bands for CHW
input; an explicit singleton channel is retained. CuPy is loaded lazily;
allocating device output requires it. A supplied output
is authoritative and any explicit destination shape must agree with it.
Source validity is an HW boolean array in the imagery's residency, usable
directly from another ordinary result. Packed LSB-first bitmaps remain the
prepared sampler's interface. Default return is the
output array. Either result flag selects the WarpResult described below, with
`transform=None` because a pixel map does not declare a world grid. CUDA
stream/ownership and receipt rules below apply to this helper too.

## Arrays and returned values

| Concern | Required behavior |
| --- | --- |
| Host imagery | Exact native-endian NumPy ndarray, rank two HW or rank three CHW |
| Device imagery | CUDA Array Interface version 2 or newer, including CuPy ndarray, with the same HW/CHW meanings |
| Dtypes | UInt8, UInt16 or Float32; source and destination have identical dtype |
| Channels | Equal band counts; HW and 1HW may be paired; an explicit singleton axis is retained |
| Dimensions | Nonempty positive dimensions; no NCHW/TCHW overload on a single-image call |
| Storage | Governed by the [array descriptor and route requirements](array-contract.md#storage-and-execution-support) |
| Output | Governed by the [caller-output requirements](array-contract.md#storage-and-execution-support); return conventions are below |
| Coercion | No implicit array conversion, transpose, repacking, dtype conversion, host staging or mixed-residency execution |
| Aliasing | Caller obligations from the array contract; no runtime caller-buffer overlap proof |

Masks, arbitrary ndarray subclasses and foreign Rasterio Band objects
are outside the admitted sources. Reject them explicitly instead
of obtaining pixels through `asarray` or losing their mask/metadata meaning.
Negative and zero strides remain invalid. A valid descriptor that a route
cannot execute is unsupported, distinct from malformed alignment or extent.
No packed specialization removes the existing generic CUDA sampler.

The ordinary return is `(destination, dst_transform)`. The transform is the
canonical Affine describing the supplied destination grid. No status or
receipt flag changes output identity. If either flag is true, return one
immutable `WarpResult` with fields `data`, `transform`, `validity`, `status`
and `receipt`. `data` is the destination; `transform` is the same value as in
the ordinary tuple. With `return_status=True`, `status` is an HW UInt8 field
and `validity` is an HW boolean field, both in the imagery's residency;
otherwise both are `None`. `receipt` is a completed ComputeReceipt only when
requested, otherwise `None`. This record does not wrap or substitute the
array and adds no second asynchronous execution engine.

The native validity adapter packs ordinary HW boolean fields into the
prepared sampler's bitmaps, and expands returned bitmaps into HW boolean
fields on the same residency and selected stream. These ancillary buffers
are accounted in scratch/allocation receipts; no image repacking or device
pixel transfer is implied. The native `cugeo_raster_validity_convert` adapter implements same-residency
conversion on caller-owned buffers, including ordinary facade fields.
The adapter allocates no storage or scratch. Its caller accounts any boolean
fields and packed bitmap allocations. Reuse this adapter for ordinary calls.

Allocating reprojection returns NumPy for NumPy source and CuPy for CUDA
source. Allocated output is always CHW, even for an HW source. Supplied HW
output can be returned as a distinct
NumPy view in the reference. cuGeo's exact supplied-object identity is a
deliberate stronger guarantee inherited from the array contract.

## Source references

Native TIFF paths, open `DatasetReader` objects and `band(reader, indexes)`
references use the shared native geometry/window/decode/sampling controller.
Native JPEG2000 readers and their Bands use that controller with CUDA output
and nvJPEG2000. JPEG2000 file execution is unqualified; host output remains
unsupported (code 2).
Band indexes are one-based; integers describe HW sources and ordered sequences
describe CHW sources, preserving repetition. Explicit output retains its rank;
allocated output is CHW. Supplied NumPy output selects synchronous host work.
Supplied CUDA output selects its current/explicit stream; omitted file output
allocates CuPy. Other formats and alpha/internal/external mask sources receive
capability code 2. Scalar nodata remains admitted.

An omitted file georeferencing form selects the stored affine. Explicit RPC
or registered geolocation suppresses that default. RPC metadata shares the retained native RPC owner with
suggestion and point conversion. All supplied forms, including empty forms,
participate in mutual exclusion. Wrapper source CRS defaults to the file CRS
for affine input, the registered field CRS for geolocation and WGS84 for RPC input. RPC ground remains WGS84 despite
unrelated wrapper/dataset CRS metadata. The [RPC contract](rpc-contract.md)
owns height, DEM, vertical and inverse policies; ordinary user Z is zero.

File options `memory_budget_bytes`, `preferred_shape` and `minimum_shape`
bound complete waves and known retained output/working payload. A path opens
native TIFF metadata under that same cap before allocating or changing output.
The adapter requests demanded typed facts from the retained source rather than
constructing an ordinary reader or copying every image catalog. Its controls,
text and derived-fact overlap are included; supplied Reader/Band catalogs stay
caller-owned.
For registered-file geometry, CRS values created by Python normalize under the
same cap. Their
constructor request, native parser, metadata and return transports are admitted
before growth; WKT export queries its complete size before materialization.
The `crs_preparation` receipt separates requested retained and peak bytes from
unknown opaque storage and known external input spans. Passing an existing
canonical CRS retains that value without charging its historical preparation
to the operation. Foreign `to_wkt` callbacks run once per normalized input;
their internal allocations remain external, while subsequent owned copies
are admitted.

The native reprojection plan admits its coordinate-operation preparation under
the same file cap. Known requests include complete definition copies, request
and metadata transports, parsed fields, operation candidates, selected plans
and host worker state. Retained state stays charged through execution and
drain. Rust `ReprojectPlan::new` and `new_rpc` accept an optional
`(budget_bytes, retained_input_bytes)` pair; `host_memory()` returns preparation
facts. The C constructors and C++ `reproject_plan` factories accept the same
scalar values, with zero selecting unbounded preparation. Their retained-host
count excludes the declared input. Cap refusal uses resource code 8 before
output mutation. Opaque PROJ and runtime allocations remain unknown; the cap
bounds known requested storage rather than process memory.

Parser growth charges the overlapping old and replacement buffers; retained
tables, strings, sidecars and admission controls remain charged during grid
planning, output allocation and execution. The `source_metadata` receipt gives
opening attempts, retries, requested retained bytes and the opening peak.
Unadmitted Reader and Band metadata remains external; explicit source admission
retains its metadata charge during execution.
Unobserved coordinate-provider, XML-parser and transport internals remain
unknown. Diagnostic JSON requested separately is outside the file operation.
Source and DEM
need only their status-qualified decode windows. CUDA maps stay on device;
bounded summaries select native host TIFF decode windows, followed by explicit
H2D staging and shared device sampling. The completed file receipt reports
waves, source windows, splits, known peaks, transfers and waits. Unknown
foreign allocations remain unknown. This is an owned payload cap, not a
whole-process memory guarantee. A failed native read completion raises I/O
code 4; earlier complete waves remain observable. Minimum-wave exhaustion
retains resource code 8. No runtime decoder fallback is added.

JPEG2000 windows decode directly to device storage through a bounded codec lease.
The same cap admits the compressed snapshot, known decoder records and
device/pinned callback requests alongside live geometry, image and output
storage. Reordered or repeated bands add a device layout copy before the shared
sampler. Decoder leases drain before their buffers retire and before another
wave starts. `source_codec`, `codec_known_peak_bytes` and
`codec_device_copy_bytes` identify this work. `decoded_bytes` counts requested
packed source-window payload; vendor-internal decoded work and private storage
remain unknown. `host_to_device_bytes` counts owned transfers, including band
maps; `codec_host_to_device_bytes` is null for unexposed codec transfers.
Source georeferencing is still supplied by the selected affine,
RPC or registered grid; the codec supplies no replacement transform or CRS.

Registered file geometry uses the [same inverse and sampling contract](geolocation.md#reproject-a-file-or-band)
as CUDA array imagery. Its complete candidate traversal and signed source
registration survive wave splitting. Empty source windows skip decode while
preserving geometry statuses. Implicit grid preparation charges its owned
uploads and host state against the file cap; its separate `geometry_planning`
receipt records admission attempts and any incomplete retry counters. Output
allocation uses the native CUDA owner before sampling; retained output views
are never reused as wave workspace. Known auxiliary output payload appears as
`retained_auxiliary_bytes`, separately from full backing capacities. Unknown
foreign backing sizes remain unknown, with declared addressed spans charged.
Plan/controller construction admits text, controls and live output overlap.
`grid_creation`, `controller_creation` and `geometry_creation` hold separate
host preparation facts. Raw X/Y pairs create grid metadata under the same cap;
supplied registered grids remain external unless explicitly admitted.

Explicit registered-file execution accepts `ReadCancellation`, checked before
first submission and between atomic waves. It stops new submissions and drains
submitted work; unsubmitted output pixels, statuses and validity bits remain
untouched. A receipt's `complete` describes submitted work. A full request also
requires `completed_pixels == requested_pixels`; `cancelled` and
`submitted_pixels` describe an interrupted request. Ordinary `reproject`
exposes no cancellation argument and returns a complete image on success.

## Grids and coordinate authority

All public transform values use upstream `affine.Affine` and the single
adapter specified by the [Affine contract](affine-contract.md). Raw six/nine
coefficient sequences raise TypeError. Python order is `(a,b,c,d,e,f)` and
native/GDAL order is `(c,a,b,f,d,e)`; conversion inserts no half-pixel shift.
Each grid maps pixel-corner `(column,row)` to world X/Y. Sampling evaluates
destination pixel centers at `(column+0.5,row+0.5)`.

CRS inputs use `cugeo.proj.CRS.from_user_input`: canonical CRS values, EPSG
integers, strings, mappings and foreign `to_wkt()` objects. Foreign conversion
runs once. Python exports explicit WKT2_2019 and native requests retain complete
source/destination definitions. Native cugeo-proj inspection validates both
values, including semantically equal source/destination requests, before any
identity bypass. Identity matching may ignore geographic axis order for the
explicit raster X/Y execution mapping; public declared-axis equality is
unchanged. Python does not substitute an affine engine.

Full-definition transport does not admit every parsed CRS to this 2D operation.
Geographic 3D, geocentric, vertical, compound, bound and epoch-bearing meanings
that this route cannot serve receive typed unsupported errors. No authority
best-match, component stripping or epoch default makes them executable. The
[shared CRS interpretation contract](../../cugeo-proj/docs/crs-contract.md)
owns value interpretation and export.

cugeo-proj owns coordinate interpretation and operation admission. Only its
existing supported two-dimensional horizontal operations are admitted here,
on each requested residency. A valid but unavailable operation is unsupported;
an invalid CRS remains invalid. Raster execution explicitly uses traditional
X/Y order with the operation's declared units, independently of authority
axis declaration and public CRS equality. No vertical transform, epoch
default, grid download or host-coordinate fallback is added.

Preparation queries the retained resolution's native executor. It preserves
the projection-plan accelerator when selected and uses the native typed route
for admitted WGS84 geographic, UTM and Web Mercator unit/axis variants otherwise.
Both paths retain the selected operation and resources; ordinary CUDA execution
requires no orthorectification feature.

The shared native reprojection plan owns destination pixel -> destination
world -> cugeo-proj -> source world -> source pixel. Same-CRS grids have the
mathematical map `(~src_transform) @ dst_transform`. Native numerical
admission owns finite coefficients, nonsingularity and representable inverse;
upstream Affine construction alone establishes none of them.

## Nodata, sampling and initialization

Ordinary reprojection selects an explicit native sampling policy equivalent
to Rasterio's `UNIFIED_SRC_NODATA=YES` with one scalar source nodata. A source
pixel is invalid only when **all** its bands match source nodata. Otherwise
every band at that pixel contributes, including a band equal to nodata.
NaN nodata matches NaN. With omitted `src_nodata`, zeros and NaNs are not
implicitly declared nodata. No dataset metadata is inferred from an array.

The native host and CUDA sampling owner implements this policy beside its
existing any-band policy. The ordinary Python facade has no policy selection
interface. Existing reusable plans, pixel-affine sampling, orthorectification and temporal
consumers default to any-band/fill. Native affine and reprojection calls
carry explicit policies through Rust, C, C++, ctypes and CUDA parameters; no
consumer guesses them from a function name, band count or workload.
Orthorectification rejects Preserve as Unsupported and retains its fill
contract for imagery, terrain and geometry failures. GDAL comparisons of this
ordinary policy use unified nodata directly, without synthetic union alpha.

Nearest and bilinear retain the [pixel contract](pixel-contract.md)'s coverage,
center coordinates, mapped-pixel gate, normalized surviving bilinear weights,
single-row/column rule and zero-weight exclusion. The selected nodata policy
applies consistently to the mapped-pixel gate and contributing neighbors.
Per-band masks, alpha/density weighting and masked output are unsupported.

`dst_nodata` defaults to `src_nodata` when supplied, otherwise zero. Explicit
zero is distinct from omission. Nodata must be representable in the imagery
dtype; NaN is admitted for Float32. Malformed/out-of-range nodata is invalid.
No integer conversion is used to conceal an unrepresentable declaration.

With `init_dest_nodata=True`, initialize all destination samples to
`dst_nodata`, then overwrite valid samples. With False, preserve all samples
for which this warp supplies no valid result, including outside coverage,
nodata and coordinate failure. Status and validity describe this warp's
contribution, regardless of retained old destination values. Initialization
and sampling use the execution stream on CUDA. With newly allocated output,
False leaves samples without a valid contribution unspecified; status and
validity remain defined for every destination pixel.

Status codes remain 0 valid, 1 outside physical coverage, 2 source nodata and
3 coordinate failure. Whole-call runtime failures raise through their existing
code owners; an ordinary failed source coordinate is a per-pixel status.
An error after execution begins may leave partial output; no transactional
rollback or retry is promised.

Exact-floor mapped-pixel selection remains the governing boundary policy.
GDAL 3.8.4 adds a positive integer-conversion offset, so nearest results and
bilinear validity can differ immediately below an integer. This contract
does not adopt that offset. The required matrix distinguishes exact,
immediately-below and immediately-above boundaries and states this difference.
An unrestricted GDAL pixel-equivalence claim is therefore unavailable.
Integer bilinear retains clamp and ties-to-even rounding; GDAL rounding ties
are separately qualified, not reproduced by changing native arithmetic.

Valid sampled values are preserved even when equal to `dst_nodata`. cuGeo
does not apply GDAL's destination-nodata collision adjustment. Some integer
GDAL warp paths decrement a valid value equal to destination nodata, or
increment it when it is the datatype minimum. Other paths preserve it.
This is a deliberate numerical compatibility difference, separate from
rounding ties and source-nodata validity. A returned validity field/status
distinguishes a valid sample equal to nodata from invalid output; downstream
consumers that infer validity solely from value equality cannot distinguish
those cases. The same preservation rule applies on host and CUDA.

Copied nearest samples, shapes, types, identity and status/mask meanings compare
exactly outside the declared boundary and nodata-collision differences.
For ordinary Float32
bilinear qualification use `abs(actual-reference) <= 1e-5 + 1e-6*abs(reference)`
on finite values, exact NaN classification and exact validity. Computed integer
bilinear may differ by one sample unit at a rounding tie or a reference
destination-nodata collision adjustment; other differences fail. Tests identify
each case independently from the inputs and reference policy, rather than
allowing a blanket one-unit discrepancy. For a collision case the expected
cuGeo value comes from an independent interpolation/quantization model, with
the GDAL result and adjustment recorded separately. These are qualification tolerances, not admission
thresholds or permission to alter source coordinates.

## Streams, completion and resources

NumPy calls complete synchronously without importing CuPy or initializing CUDA.
For device imagery, `stream=None` captures the calling thread's current CuPy
stream and context, including the default stream. An explicit CuPy stream or
native stream handle overrides it; non-CuPy providers require an explicit
stream when CuPy is unavailable. Bind preparation to the current context and
validate all buffers there. No peer access, device migration or hidden global
execution stream is introduced.

Use the producer-stream validation/handoff owner shared with ordinary reads.
Declared foreign producer streams are ordered onto the selected stream with
retained CUDA events. Providers without a producer declaration establish
readiness before submitting; unrelated streams are not assumed ordered. Do not erase a CUDA Array Interface producer declaration
to make validation pass. Source, destination and status initialization, CRS
coordinates and sampling must precede subsequent consumers on the selected
stream before the function returns. Cross-stream consumers establish their
own event dependencies as for normal CuPy work.

Do not wait for device completion solely to return the ordinary tuple or
status fields. Retain source/destination owners, prepared native owners,
scratch, status/validity allocations, stream/context leases and any recorded
dependencies through completion, even if the caller drops every result.
Reuse the retained-execution retirement mechanism used by ordinary device
reads, extracting the common owner if necessary. No reader object is required
for array computation. Safe retirement releases resources after completion,
not at Python stack exit or merely after recording an event.

The existing native execution's query/wait/close and partial-failure draining
remain authoritative. CUDA execution errors are observable at normal
selected-stream synchronization while the context and process remain usable.
Fatal context faults can make completion or cleanup unprovable; background
retirement and receipt completion then terminate the process through the native
fail-stop boundary, which can race the caller's synchronization. Such faults
are not guaranteed to produce a catchable Python exception.
Application-level errors not observable there
must be checked before an ordinary array is returned, even when this requires
a wait. A retirement worker cannot swallow an error or turn failed work into
an apparently successful ordinary result. Callers needing an explicit
query/wait/close handle use the existing prepared API.

`return_receipt=True` is a completion boundary: observe errors, then obtain a
truthful completed receipt before return. No pending receipt or invented zero
transfer/allocation counts are returned. Report native preparation/workspace
allocations, binding-owned scratch/status, waits and any actual transfers.
`wait_count` counts explicit completion synchronizations, including native
preparation and execution close. Native route table uploads contribute to H2D
transfer bytes; they contain coordinate metadata, not imagery. Retained backing sizes are reported when the
provider exposes allocation ownership; an opaque foreign provider reports
`None`. Requested allocation bytes exclude allocator metadata and pool capacity.
No pixel H2D/D2H staging or CPU retry is permitted in the device path. Host
planning and small metadata preparation do not imply that the call is free
of host work or latency. Convenience calls may allocate device scratch and
same-residency output when omitted. Receipts include allocated output in
`allocation_count` and `allocated_bytes`, and exclude it from `scratch_bytes`.
Repeated allocation avoidance
is available through prepared plans, not a new global plan cache.

## Grid and bounds utilities

These utilities perform synchronous host metadata calculations. They do not consume image
buffers or imply CUDA execution of grid planning. Native cugeo-raster owns
grid/bounds rules and delegates coordinate operations to cugeo-proj; Python
only adapts arguments and Affine/CRS values.

### Aligned target

`aligned_target(transform, width, height, resolution)` returns
`(Affine, width, height)`. Width and height are positive integers. Resolution
is a finite positive scalar or `(xres,yres)` pair in the grid's world units.
The admitted input is north-up: `a>0`, `e<0`, `b=d=0`. Rotated, sheared,
reflected and south-up valid grids receive unsupported, not an invented
axis-aligned replacement.

For input `x0=c`, `x1=c+a*width`, `y1=f`, `y0=f+e*height`, align outwards:
`L=floor(x0/xres)*xres`, `R=ceil(x1/xres)*xres`,
`B=floor(y0/yres)*yres`, `T=ceil(y1/yres)*yres`.
Return `Affine(xres,0,L,0,-yres,T)`,
`max(1,ceil((R-L)/xres))`, `max(1,ceil((T-B)/yres))`.
Binary64 floor/ceil determine ties; insert no epsilon or pixel-center shift.
Reject nonfinite derived values, nonpositive resolution and dimension overflow
before publishing a result. The utility does not infer CRS or units.

### Transformed bounds

`transform_bounds(src_crs, dst_crs, left, bottom, right, top, densify_pts=21)`
returns a four-float tuple in target traditional X/Y units. Admit finite
source rectangles with `left<=right`, `bottom<=top`, and existing
two-dimensional horizontal operations. `densify_pts` is a nonnegative integer,
not a boolean; geographic destinations require at least two interior samples,
matching GDAL's minimum. Zero-width, zero-height and point bounds are admitted;
their degenerate edges repeat coordinates and do not represent missing input.
Nonfinite and reversed-latitude rectangles are invalid.
A geographic `left>right` denotes a deferred antimeridian crossing
and receives unsupported; a reversed projected X interval is invalid.

For each edge include both endpoints and `densify_pts` equally spaced interior
points, at fractions `k/(densify_pts+1)`. Transform every sampled point through
cugeo-proj and return the componentwise extrema. Duplicate corners do not
change the answer. Zero densification for a projected target samples corners
only. This finite sampling approximates nonlinear edge extrema; it does not
promise an exact conservative bound between samples. It is not a replacement
for a suggested-output planner.

Source or destination antimeridian crossings, longitude wrapping, polar seams
and rectangles crossing an operation discontinuity are deferred. Detect these
in native geometry/coordinate admission and return unsupported. Admission
requires the coordinate owner to establish a continuous operation domain for
the rectangle; successful sampled endpoints alone do not prove it. Do not return
a near-global envelope, silently unwrap longitude, or invent `right<left`.
Geographic input/output qualification uses a single continuous longitude chart
in [-180,180], excluding crossings. Any failed/nonfinite transformed sample
fails the whole utility as unsupported for that domain; do not skip points or
return a partial/empty envelope. Malformed input is still invalid.

Dimension/count overflow is a buffer/resource error. Finite large admitted
densification requests are not capped by an arbitrary point threshold; use
bounded native batches and fail only on actual resource limits. Qualification
uses metre bounds with absolute tolerance `1e-6` and degree bounds with
absolute tolerance `1e-10`, plus relative tolerance `1e-12` for both; source
and reference must select the same coordinate operation and resources.
Bounds requiring an unavailable coordinate operation remain unsupported.

### Default transform and output derivation

The [suggested-output contract](suggested-output-contract.md) defines the
implemented bounds-based `calculate_default_transform` utility and ordinary
destination grid/allocation and `dst_resolution` behavior. Both consume the
same native planner. No Python corner-only target envelope, source-shape
copy or runtime Rasterio/GDAL call substitutes for the shared native planner.
RPC default-transform calculation uses that same native planner and the shared
model/height owner, and ordinary RPC execution retains that same snapshot.

## Compatibility and refusal matrix

| Feature | Disposition |
| --- | --- |
| Explicit-grid ndarray nearest/bilinear reprojection | Required for NumPy and caller-owned CUDA output |
| Default `(destination, transform)` return | Required; exact supplied output identity |
| North-up `aligned_target` | Native host outward alignment |
| Densified continuous-chart `transform_bounds` | Native host sampled envelope with whole-domain certification |
| Bounds-based `calculate_default_transform` | Native host reference-compatible finite suggestion |
| Omitted transform/output and `dst_resolution` in `reproject` | Native suggestion; allocated CHW NumPy/CuPy follows source residency |
| Scalar nodata, `init_dest_nodata` True/False | Required, explicit unified-nodata policy |
| MaskedArray, other ndarray subclasses, foreign Band sources | Deferred input forms, never coerced |
| `masked=True`, nonzero `src_alpha`/`dst_alpha`, per-band masks | Deferred, missing capability |
| RPC metadata/options | Native NumPy/CUDA geometry, shared suggestion/height and sampling owners |
| GCP inputs | Unavailable here; more than one source georeferencing form is invalid |
| Registered geolocation or raw X/Y pair | [CUDA array and native TIFF execution](geolocation.md); complete literal CRS/registration and the same ordinary sampling/output policies |
| Additional dtypes, dtype conversion, other resamplers | Deferred, missing capability |
| `num_threads=1`, `warp_mem_limit=0` | Admitted defaults; native execution/budget policy applies, without promising GDAL's worker count or memory size |
| Nondefault thread/memory controls, unhandled transformer/warp `kwargs` | Deferred; shared RPC options and explicit native file controls are consumed, never ignored |
| Native TIFF paths/readers/Bands | Bounded host decode; host or CUDA geometry/sampling according to output residency |
| `transform`, `transform_geom`, WarpedVRT | Outside this warp delivery |
| Cross-antimeridian/polar bounds and arbitrary CRS operation expansion | Deferred, typed capability refusal |

Known valid unsupported options raise `UnsupportedError`, with native code 2
when native admission owns the decision. Binding method admission also sets
code 2 under the shared resampling contract; other binding-owned capability
refusals retain `code=None`. Wrong Python protocols/types raise TypeError; malformed
values/shape/rank/resampling raise ValueError where Python owns validation.
Native invalid arguments retain code 1; resources code 8; caller buffers code 3; I/O code 4;
unavailable CUDA code 5; CUDA failures code 6.

Shared Python CRS normalization retains cugeo-proj's typed interpretation
errors. Interpretation inside the native operation uses the
[raster CRS contract's error mapping](crs-contract.md#writer-and-operation-admission).
Valid unavailable operations retain the native capability refusal.
Never retry unsupported meaning as a different engine or residency.

## Qualification boundary

The API baseline is Rasterio 1.4.3, source distribution SHA256
`201f05dbc7c4739dacb2c78a1cf4e09c0b7265b0a4d16ccbd1753ce4f2af350a`.
Its [warp source](https://github.com/rasterio/rasterio/blob/1.4.3/rasterio/warp.py)
and [native adapter](https://github.com/rasterio/rasterio/blob/1.4.3/rasterio/_warp.pyx)
define the candidate call/default behavior. The inspected Linux CPython 3.12
wheel uses GDAL 3.9.3 and PROJ 9.4.1; its results are distinguished from the
GDAL 3.8.4 pixel oracle. Qualification records build/source and PROJ/database
identity separately. Reference probes establish no delivered cuGeo behavior.

Public-call qualification compares complete arrays, transforms, identities,
statuses and supplied-output preservation, including CHW singleton/multiband,
interleaved/padded/stepped views, nodata omitted/zero/NaN/one-band/all-band,
actual CRS changes, outside coverage and failed coordinates. Unsupported
capabilities and invalid arguments are separate populations. Device evidence
requires real CuPy buffers, selected streams/current contexts, early owner
release, failure draining and completed receipts under GPU admission.
Changing expected pixels, coefficient order, return shape or removing nonlinear
edge samples must fail an applicable independent check. Missing references,
runtime or zero comparisons are incomplete, never a compatibility pass.

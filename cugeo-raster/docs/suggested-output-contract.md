<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Suggested output and allocating reprojection contract

Reprojecting an array without a destination grid requires a destination
transform and dimensions before allocating pixels. This engineering contract
defines that interface. The native bounds/RPC suggested-output planner is
implemented as a synchronous host utility through Rust, C, C++ and Python.
Ordinary reprojection uses that service for omitted transforms and allocates
output on the source residency when destination is omitted. The
[Python reference](python-api.md) describes the calls and their restrictions.

This contract extends the [ordinary warp contract](warp-contract.md) only for
grid derivation, `dst_resolution` and omitted output. Its supplied-output
identity, source types, sampling, nodata, result records and execution rules
remain authoritative. The [array contract](array-contract.md) owns axes,
descriptors and lifetime; the [Affine contract](affine-contract.md) and
[CRS contract](crs-contract.md) own the canonical values and adapters.

## Default-transform interface

`cugeo.raster.warp.calculate_default_transform` has this positional order and
these defaults, from Rasterio 1.4.3:

```text
calculate_default_transform(src_crs, dst_crs, width, height,
                            left=None, bottom=None, right=None, top=None,
                            gcps=None, rpcs=None, resolution=None,
                            dst_width=None, dst_height=None,
                            src_geoloc_array=None, *, context=None, stream=None,
                            **kwargs)
```

It returns `(transform, width, height)`: a canonical Affine and two Python
integers. Bounds and RPC inputs use synchronous host metadata calculation.
Registered geolocation uses geometry-only CUDA planning on `context`/`stream`;
these arguments are invalid for other source forms. No image is sampled.
Native cugeo-raster calculates the
grid; cugeo-proj interprets complete CRSs and executes coordinates. Python
adapts values and calls that native owner. GDAL, Rasterio and direct PROJ
calls are not raster runtime implementations.

The finite interface admits bounds-based, RPC and registered geolocation inputs. Source `width` and
`height` are positive integers, excluding booleans. For bounds input, all four bounds must be
present and finite. They describe outer pixel corners in source traditional
X/Y units. For ordered bounds, the planning grid is:

```text
Affine((right-left)/width, 0, left, 0, (bottom-top)/height, top)
```

No half-pixel shift is inserted. The native grid owner applies the
[source-grid numerical admission](affine-contract.md#validation-and-error-ownership),
including representable inversion. A collapsed rectangle supplies no usable
source grid. No `max(1, dimension)` repairs a collapsed or empty suggestion.

Bounds-based calls refuse nonempty transformer `kwargs`. RPC calls accept the
shared [RPC options](rpc-contract.md#shared-height-policy), including the native
DEM and reference inverse policies. Unhandled options receive capability code 2.

Exactly one source georeferencing form is allowed: bounds, GCPs, RPCs or
geolocation arrays. Any supplied bounds member identifies the bounds form;
partial bounds are invalid. Multiple forms or no form are invalid.
A sole GCP form receives a missing-capability refusal. Registered geolocation
uses the mapping below and the [registered-array interface](geolocation.md).
An empty supplied collection is not permission to
select another form. Source affine input is absent from this function's
signature; ordinary `reproject` supplies bounds as described below.

Both CRS parameters occupy required positional arguments; omitting either is a
normal invalid Python call. RPC input accepts `src_crs=None` and uses WGS84
ground coordinates independently of a supplied dataset CRS. A supplied
`src_crs` is normalized but does not replace that RPC default. The separate
`SRC_SRS` transformer option remains unsupported, code 2. For bounds input,
an explicit `src_crs=None` with
an otherwise valid target is accepted by Rasterio but unsupported by this
finite interface. It must not inherit `reproject`'s invalid-source-CRS rule.
An explicit `dst_crs=None`, including both CRSs set to `None`, is invalid.
Admitted non-None definitions normalize through `CRS.from_user_input`.
The complete definition, traditional X/Y mapping and
coordinate units follow the [shared authority](../../cugeo-proj/docs/crs-contract.md).
Parsing a CRS does not admit an operation, and identifying an EPSG match does
not authorize replacing its definition.

## Suggested scale and extent

GDAL **3.8.4** defines suggested transforms and dimensions. Rasterio 1.4.3
defines the Python call and override rules. Its distributed GDAL 3.9.3 wheel
has different same-CRS suggestion behavior; that wheel is not the grid oracle.
In particular, pinned GDAL computes square suggested pixels for a same-CRS
north-up source with unequal pixel sizes. Copying the source grid is wrong
for that case.

The numerical reference is
[GDALSuggestedWarpOutput2 with options zero](https://github.com/OSGeo/gdal/blob/v3.8.4/alg/gdaltransformer.cpp#L407-L1204)
and an exact source-pixel to target-world transformer. The planner must match
its observable grid within the comparison tolerances below. It need not copy
GDAL's evaluation order or memory strategy. The following rules identify
consequential reference behavior; a sampled conservative envelope is not an
equivalent result.

- The reference samples all four source edges, including endpoints. Its
  number of intervals per edge is
  `min(100, max(20, floor(min(width,height)/50 + 0.5)))`.
  Pixel coordinates span `[0,width] x [0,height]`.
- It checks inverse mapping of transformed edge samples. Failed mapping or
  inverse recovery outside one sampling interval triggers an interior
  lattice with the same interval count on each axis. It refines horizontal
  sample intervals at failed mappings or target-X sign changes by up to
  sixteen bisections. A sign change can occur on a continuous operation.
- The reference collects successful transformed extrema, augments eligible
  affine/reprojection bounds through its two-interior-point transformed-bounds
  calculation, and handles geographic seams and poles. Its partial-domain,
  seam and pole branches do not grant support for those domains here.
- Suggested scale is the transformed source diagonal length divided by
  `sqrt(width*width + height*height)`. If either diagonal component is zero,
  or the endpoint pair is unavailable, the reference uses the extent's
  diagonal instead. This is not the average of the two source pixel sizes.
- For positive extents and scale `s`, initial dimensions are
  `floor((xmax-xmin)/s + 0.5)` and `floor((ymax-ymin)/s + 0.5)`.
  Evaluate division, then addition of `0.5`, then floor in binary64.
  An exact half rounds upward, including `2.5` to `3`; Python's ties-to-even
  `round` is not equivalent. The round-up-size option is not selected.
- The anchor is `(xmin,ymax)`. Rotation and shear of the returned grid are
  zero. The reference checks right and bottom borders with 21 inverse/forward
  samples, trying scale reductions of `s*r/dimension` for
  `r` in `(0, 0.001, 0.01, 0.1, 1)` when the entire border fails its
  one-pixel recovery test. X and Y scales can therefore differ after border
  adjustment. Geographic edge clamping is another reference adjustment.
- Final right and bottom bounds derive from the returned dimensions and
  adjusted scales. The result is not guaranteed to enclose every transformed
  source point or to align to a multiple of resolution. `aligned_target`
  owns outward alignment separately.

For example, in EPSG:32631 a 13 by 7 source with outer bounds
`(500000, 0, 500260, 70)` has 20 m by 10 m input pixels. The pinned
suggestion is 14 by 4 pixels with transform
`Affine(s,0,500000,0,-s,70)`, where `s=sqrt(72500/218)` metres,
approximately `18.236469157691946`. Its right edge is inside the source
right edge. Substituting a conservative envelope changes the contract.

## Registered geolocation planning mapping

Geolocation planning supplies a geometry-only `Mapping` to the same suggested
grid owner. Its reference is GDAL 3.8.4's
[geolocation transformer](https://github.com/OSGeo/gdal/blob/v3.8.4/alg/gdalgeoloc.cpp)
with default BACKMAP inversion, oversampling factor 1.3 and maximum-accuracy
refinement enabled. The resulting grid and the overrides below are observable
answers. A bounds proxy or the sampling-completed inverse cannot replace this
mapping. A planning coordinate establishes no image coverage or uniqueness.

Forward evaluation converts source pixel/line to lattice coordinates with
`(source - offset) / step - shift`, where `shift` is zero for corners and one
half for centers. It uses the closest available edge square for extrapolation,
without clipping to the physical image or the sampling inverse's outer band.
The center shift remains half a lattice step under unequal or negative steps.
At a declared X-nodata base node the reference fails that row. If a complete
square is unavailable, its planning evaluator tries the available horizontal
edge, then vertical edge, then base node. These planning fallbacks do not
change the pixel inverse's complete-cell hole rule. Y has no nodata declaration.
Sparse and separable storage retains its explicit registration and does not
acquire a full-resolution affine grid.

The reference's geographic planning chart has its own conditional behavior.
When the coordinate owner identifies a geographic CRS and all original
non-nodata X extrema lie within `[-180,180]`, interpolation around a reference
longitude below -170 or above 170 shifts an opposite-edge neighbor by 360
degrees and reduces the result back once. Otherwise coordinates are literal.
Planning preserves this reference behavior without modifying borrowed nodes;
the pixel inverse always retains its literal chart. The existing coordinate
operation owner still defines admitted CRS profiles, axes, units and domains.

The inverse planning domain is not the forward evaluator's infinite extension.
The reference derives a finite seed lattice from node extrema, virtual
right/bottom edges for corners, or half-step edge extensions for centers. Its
seed resolution derives from those extents, node counts and oversampling.
Float32 seed coordinates, hole filling with distance three and one smoothing
iteration, and subsequent horizontal gap interpolation affect branch selection.
Seed and final coordinates use the common classifier and Binary64
coordinate-completion owner. Seeds convert to Float32 at their storage
boundary; their intermediate rounding is not a public guarantee or a target
for reference bit matching. An exact singleton cannot admit a different hint.
Scaled floating hints remain proposals; exact comparisons certify their use.
Completion bisects ordered Binary64 encodings, so finite one-signed brackets
reach adjacent values within 64 cuts even near zero. If floating expansion
arithmetic underflows, planning retries the same classifier with exact sparse
signed radix-2^32 digits in the existing bounded arena. This representation
preserves predicate signs across the finite input exponent range without
changing coordinate tolerances. Containment proves the selected branch lies
in the finite local square before that bracket is used for enclosure; a remote
root need not have a representable Cauchy bound. Arithmetic capacity remains
bounded. The same 128-update per-branch work bound spans both representations,
limiting CUDA work independently of reference evaluation strategy; exhaustion
remains explicit and does not prove absence.
The horizontal gap rule requires both source-coordinate endpoint differences
to be at most two. The inverse requires an in-range seed square and a valid
upper-left entry. It interpolates available seed neighbors, then searches
near that estimate in the reference spiral order, radius three, or five for
geographic latitudes of magnitude at least 85. The first containing virtual
square supplies its analytic inverse branch. A failed lookup remains failed;
no nearest global root, invented coordinate or global exterior injectivity
assumption repairs it. This is a planning branch policy, not the pixel
inverse's complete-candidate, unique-only acceptance rule.

The suggested-grid owner must preserve per-row failure through its edge,
interior-lattice and border checks. A failed edge or inverse recovery can
trigger the reference interior sampling. Successful samples and their refined
horizontal intervals determine the bounds. Fewer than ten successful samples
fails the suggestion. The geolocation transform also supplies the four
coordinate pairs attaining its retained extrema, transformed through the same
coordinate operation; these augment the sampled bounds. They can lie outside
the source image, and their values depend on registration and node dimensions.
The diagonal, rounding, border adjustments and overrides remain owned here.
No sample-coverage promise follows from the resulting grid.

For example, the 13 by 7 plane `X=500000+20*pixel`, `Y=70-10*line` can
produce a 14 by 4 suggestion whose bottom is outside the source image. Its
geometry-only inverse is distinct from sampling completion, which correctly
reports that border as outside. A dense 7 by 13 lattice and a two-by-two
lattice of the same plane can have different adjusted scales because their
planning seed domains differ. Expected registration-specific values belong
to the independently generated oracle, not to an affine replacement.

Geometry evaluation, extrema reduction, seed construction and planning inverse
work for device fields must execute on the device. Explicit preparation may
upload host fields through the geolocation owner. It must not download device
nodes for host scans, expand separable coordinates, force a host snapshot or
substitute host inversion. Bounded host control of the grid heuristic may
exchange query/result/status batches and reduced metadata at explicit planning
completion boundaries. The native lattice owner constructs dimension-only sample
abscissae on the host, retaining the reference recurrence and block traversal.
Terminal range bounds follow the reference's exit-point block assignment,
including zero-initialized ranges.
CUDA evaluates those samples once per construction wave, uses stable CCCL sorting
by backmap cell and replays each cell’s updates in original order. Bounded tile
reconstruction shares the same update and classification owners.
Preparation accounts transient device seed/work buffers,
uploads and transfers; storage-limited execution processes waves or reconstructs
seed tiles. Such scratch is not a persistent candidate index or reusable pixel
map. Existing checked byte arithmetic and actual resource refusal remain
authoritative. Root solving and bounded refinement reuse native geolocation
arithmetic, independently of planning's branch-selection policy.

Required nonfinite or failed coordinate-operation rows cannot become usable
coordinates. A malformed reference output is recorded as a reference defect.
In the pinned Linux oracle, an unmarked nonfinite Y can leave GDAL's return code
successful while its suggested dimensions are negative and transform is NaN.
That is not a valid grid: cuGeo must report failure before allocation. The hole controls also retain a reference success with NaN Y and a finite
returned point that fails substitution into the input geometry. Neither supplies
a usable planning certificate: an unestablished required branch fails the
suggestion rather than producing a fabricated coordinate. Degenerate or
all-X-nodata seed extents also fail. No fabricated unit grid or numerical
resource failure replaces a failed suggestion.

The generator `scripts/generate_geolocation_planning.py` pins the source,
registration, raw coordinate and query bits, forward and inverse row flags, and actual
`GDALSuggestedWarpOutput2` options-zero grids. It retains invalid reference
outputs separately from usable suggestions. Rational input equations check
forward coordinates independently. The endpoint image control additionally
records complete GDAL nearest image values and coverage for public array tests.
Geometry observations alone establish no pixel sampling, public binding execution
or sensor accuracy.

## Resolution and destination dimensions

Overrides apply to the completed suggested grid `(A,W,H)`, including its
rounded dimensions and border adjustments, rather than to the raw extrema.
Keep `A.c` and `A.f` fixed. In the formulas below, `xres` and `yres` are
positive target resolutions; the returned Y coefficient is `-yres`.
There is no resolution snap or target alignment.

| Request | Result |
| --- | --- |
| No override | Return the suggested grid |
| Positive scalar resolution `r` | Use `(xres,yres)=(r,r)` |
| Positive one-element resolution sequence | Repeat its element, as Rasterio does |
| Positive two-element resolution sequence | Use independent `(xres,yres)` |
| Resolution override | Return `Affine(xres,0,A.c,0,-yres,A.f)`, `ceil(W*(A.a/xres))`, `ceil(H*(A.e/(-yres)))` |
| Both `dst_width=U`, `dst_height=V` | Return `Affine(A.a*(W/U),0,A.c,0,A.e*(H/V),A.f)`, `U`, `V` |
| Only one destination dimension | Invalid |
| Resolution override together with both dimensions | Invalid; neither takes precedence |

Destination dimensions are positive integers, excluding booleans. Resolution
components are finite positive numbers in destination axis units. `None`,
numeric scalar zero and empty resolution lists/tuples mean omission, following
Rasterio's truth test; they do not conflict with explicit dimensions.
Nonpositive sequence components, negative scalar resolution and nonfinite
resolution are invalid numerical requests. Extra sequence components remain
unsupported by this finite interface; do not silently truncate them.
Wrong protocols/types are invalid at the Python boundary.

Evaluate each parenthesized ratio first in binary64, then multiply, then
apply `ceil` for resolution overrides. Reassociation can change an exact
integer dimension. A 6 by 6 grid at 10 m with resolution 60 m returns 1 by 1;
a 9 by 9 grid at 10 m with resolution 0.03 m returns 3001 by 3001 in the
pinned reference. Multiplying before dividing gives different counts.
Insert no epsilon and do not substitute neighboring-count acceptance.
Derived arithmetic must be finite, and dimensions and byte products must be
representable before publishing a result or allocating output.
The base suggestion retains GDAL's maximum dimension of `INT_MAX-1` per axis;
exceeding that representation is a resource failure. Requested dimension
overrides additionally undergo the native grid and byte-size checks.

For the example above, resolution `(17,9)` gives 16 by 9 pixels. Explicit
dimensions `(9,4)` retain the suggested extent, yielding scales
`s*(14/9)` and `s`. Scaling the original bounds directly would give a different
grid.

## Coordinate profiles and domain limits

GDAL 3.8.4's [legacy CRS transport](https://github.com/OSGeo/gdal/blob/v3.8.4/ogr/ogrct.cpp#L169-L189)
can lose projected north/east axes on Web Mercator definitions before applying
data-axis mapping. cuGeo retains the complete definition and returns traditional
X/Y. The independent fixture records the incorrect default reference grid and
the correct public GDAL/Rasterio grid with its complete native coordinate
operation supplied explicitly. The allocating pixel oracle uses that public
option in both directions; the inverse default can return only fill values.
Direct PROJ and a spherical Mercator model check every pixel center independently;
product execution has no such override.

The first finite planner subset uses these existing two-dimensional horizontal
coordinate profiles, including definitions recognized as equivalent by the
coordinate owner:

| CRS pair | Existing coordinate authority |
| --- | --- |
| Same CRS among WGS84 degree geographic, Web Mercator and WGS84 UTM | cugeo-proj's admitted identity operation |
| WGS84 degree geographic to/from Web Mercator | `epsg-3857-web-mercator` |
| WGS84 degree geographic to/from WGS84 UTM northern/southern zones | `wgs84-utm`, selected Poder/Engsager arithmetic |

The same coordinate-owner family query classifies both endpoints on every
branch. Projected units and axes do not distinguish these families: existing
international-foot, US-survey-foot and projected north/east variants are
admitted with their actual definitions. Datum, ellipsoid, prime meridian,
projection parameters, epoch and components remain authoritative. The
geographic endpoint retains degree units and traditional X/Y. Identity still
requires complete CRS equivalence (ignoring geographic axis order); sharing
a family grants no projected-to-projected conversion. Other families, including
World Mercator and equidistant cylindrical, remain unsupported independently
of their coordinate-library execution capabilities.

These names refer to the
[coordinate registry](../../cugeo-proj/registry/operations.json) and its
[operation rules](../../cugeo-proj/docs/operations.md), not a raster-owned CRS
parser or a new projection implementation. The selected operation, resources
and requested pixel-execution residency must be available. Grid planning on
the host does not authorize host-coordinate execution for device pixels.
Other valid operations remain unsupported by this finite planner, even if
the coordinate library serves them elsewhere.

Admit only a single continuous longitude chart in `[-180,180]`, excluding
antimeridian crossings, wrapping, polar seams and operation discontinuities.
The selected cugeo-proj execution owner must certify the mathematical domain
and chart over the whole closed source rectangle, including every intermediate
stage and retained declared implementation/selection restrictions. It also
certifies the inverse-check domains, including closed segments spanning each
proposed right/bottom border and every scale-adjusted trial. Use that owner's
whole-rectangle query, including degenerate rectangles for border segments.
Successful corners, edges or finite lattices alone do not prove continuity.
Raster bounds utilities own sampled envelopes, not coordinate certification.

Prepare inverse execution from the same retained selected operation, with its
identity, resources, axes, units and restrictions preserved. Resolving swapped
CRSs can select another operation and cannot supply that inverse. Raster adds
no second certifier, selector or proof from an EPSG identifier. Registry
implementation bounds are capability restrictions, not mathematical-domain
definitions or geodetic accuracy.

Certification establishes mathematical chart/intermediate domains and retained
restrictions, not a global bound on libm error or a promise that numerical rows
cannot fail. Check every required forward/inverse coordinate row separately for
failure and nonfinite output, even after certification succeeds.

A geographic `left>right` requests an unsupported crossing. Unwrapped
longitudes, reversed projected bounds, south-up bounds and reversed latitude
intervals are outside this bounds-based subset. Ordinary rotated/sheared
source affines remain admitted through their bounds proxy; the original
source grid still undergoes its own numerical admission for sampling.
Do not normalize these unsupported bounds into a different request.

Any failed/nonfinite coordinate needed for an admitted suggestion or its
inverse/border checks fails the whole request with a domain capability refusal.
Do not skip samples and return a partial grid. A zero-sized suggestion is
unsupported, not a successful empty output or a one-pixel replacement.
Nonfinite input bounds and singular source grids are invalid. Overflow or
actual allocation exhaustion is a resource failure. Extreme anisotropy alone
does not make a valid affine singular; a nonempty representable suggestion
can still be required to obtain an output grid.

GDAL's `CHECK_WITH_INVERT_PROJ=YES` and `NO` can yield different grids outside
this domain. cugeo-raster imports no GDAL environment setting and offers no
extrapolation switch here. Qualification checks both reference settings on
admitted cases; partial-domain and crossing results are recorded as unsupported
cases. This contract makes no arbitrary-CRS, partial-domain or conservative
coverage guarantee.

## Omitted grid and output in reproject

The [ordinary signature](warp-contract.md#namespace-and-calls) is unchanged.
Arrays supply source width, height, band count and dtype. `src_transform`
and `src_crs` remain required in the affine subset; no CRS, identity transform
or georeferencing is inferred from an absent argument.

When `dst_transform` is omitted, derive source bounds as Rasterio 1.4.3's
[array_bounds](https://github.com/rasterio/rasterio/blob/1.4.3/rasterio/transform.py#L193-L213)
does. A north-up affine supplies its outer bounds directly; rotation or shear
uses extrema of all four outer corners. Nonrotated reversed axes retain
Rasterio's signed bounds in the proxy; the ordinary planner normalizes the
output orientation. The public ordered-bounds calculator keeps its separate
ordering requirements. Pass the proxy and the original
source dimensions to the shared planner. This creates an axis-aligned
planning proxy even for a rotated source. Pixel evaluation retains the
original source affine; it does not sample that proxy as imagery.

| Destination | Destination transform | Required behavior |
| --- | --- | --- |
| Supplied | Supplied | Existing explicit-grid execution; `dst_resolution` has no grid effect, as in Rasterio |
| Supplied | Omitted | Use its spatial dimensions as `dst_width/dst_height`; derive only its transform |
| Omitted | Omitted | Suggest grid, apply `dst_resolution` if supplied, then allocate |
| Omitted | Supplied | Invalid, matching Rasterio's requirement to supply destination with its transform |

A resolution override with supplied destination and omitted transform conflicts
with its explicit dimensions and is invalid. Supplied output retains exact
object identity, HW/CHW rank, strides and residency. A band mismatch is invalid.
No suggestion replaces that object or copies back into it.

Omitted output always allocates CHW: HW and 1HW sources produce `(1,H,W)`;
CHW sources produce `(C,H,W)`. Preserve source dtype. The ordinary return is
`(destination, transform)`; status/receipt flags select the existing
`WarpResult` with that same data and transform. Status and validity remain HW.

| Source | Allocated destination |
| --- | --- |
| Exact admitted NumPy ndarray | NumPy ndarray on the host; no CuPy import or CUDA initialization |
| Admitted CUDA Array Interface source, including CuPy | CuPy ndarray on the calling thread's current device/context and selected stream |

Array computation selects the source's residency when allocating; the ordinary
file-read CuPy default does not change this rule. Use existing NumPy allocation
and lazy CuPy allocation providers. A foreign CUDA source does not supply an
allocator protocol: omitted output requires installed CuPy and a compatible
current context. Otherwise the caller supplies output through the existing
interface. Missing CuPy or CUDA is explicit failure, never NumPy fallback,
pixel download, peer migration or another provider dependency. The allocated
CHW view may have any supported positive-stride physical layout.

Destination initialization and nodata use the ordinary warp policies.
`init_dest_nodata=False` leaves unwritten samples of newly allocated storage
unspecified, as Rasterio does; it does not request zero initialization. Returned
status/validity describe this execution independently of those sample bits.
Malformed calls and unsupported planning requests fail before pixel submission.
There is no new rollback guarantee for post-submission failures.

## Native ownership and resource limits

The raster-native grid service owns suggestion and its output `GeoGrid`, shared
with `ReprojectPlan`. Its input carries source dimensions, the bounds-proxy
affine, complete source/target CRS and one optional resolution or dimension
override. Its output carries dimensions and the corner affine. Coordinate
selection, execution, units and statuses use `src/proj_abi.rs` and cugeo-proj's
public boundary. No Python geometry algorithm or consumer-specific PROJ mirror
implements suggestion.

`raster_grid::suggested_rpc_output` and C `cugeo_raster_rpc_suggested_output`
borrow a retained `RpcTransformer`. The RPC model/height owner supplies
source-pixel to ground transformations and their inverse to the common native
planner; scale, extent and override rules have one owner. Python's
`calculate_default_transform(rpcs=...)` prepares one snapshot for both directions.
The internal omitted-grid adapter accepts that same retained owner and optional
output shape. Ordinary RPC reprojection uses that retained snapshot for pixels
and native file-window execution.
RPC coefficients, inversion, heights, vertical reference, DEM policy and epochs
belong to that model/height contract. They acquire no zero-height default or
terrain-coverage promise here. The delivered `plan_rpc_grid` sampled fixed-height
envelope is not a reference-compatible ordinary suggestion and cannot serve as
an independent second ordinary planner.

Every needed RPC inverse, reverse and border point must succeed. Planning uses
user Z zero plus the shared constant/DEM/vertical height. A failed point refuses
the complete suggestion with capability code 2; global I/O and resource errors
retain their codes. Polynomial normalization scales retain the executable
model's positive-scale admission; reference-valid signed normalization scales
receive capability code 2. Signed DEM height scaling is admitted. Coordinate
charts retain the finite profiles above. Perimeter samples prove neither full
terrain coverage nor global sensor invertibility. DEM preparation retains its
native storage and resource lifetime; no image pixels are read for geometry.

Allocating calls reuse the [ordinary stream and retention rules](warp-contract.md#streams-completion-and-resources)
and [native lifecycle](api-contract.md#ownership-and-asynchronous-lifetime).
Capture current device/stream on the calling thread; allocation readiness,
initialization, coordinates, sampling and returned ancillary fields are ordered
on the selected stream. Retain the source, complete output backing, prepared
owners, scratch and stream/context dependencies through completion and failure
draining. Early result release cannot permit pool reuse. A completed receipt
remains a completion boundary.

Use existing native scratch-size queries, workspace capacities and
[memory-resource/admission controls](memory-resources.md). The ordinary
`warp_mem_limit=0` default adds no GDAL memory-size promise; nondefault values
remain unsupported. The complete result backing must fit its allocator.
Bounded coordinate/sampling batches do not reduce that result requirement.
Check dimension, extent, scratch and output-byte overflow before allocation or
submission. Fail on actual provider or native resource exhaustion rather than
an arbitrary pixel-count cap. Do not install a global allocator or add a new
budget, isolation or concurrency guarantee.

Completed receipts include requested output allocation bytes and accounted
native preparation, scratch, status/validity, transfers and waits. Preserve
unknown physical/pool overhead as unknown; a CuPy pool reservation is not an
exact per-operation physical byte count. Native resource failures use code 8;
NumPy/CuPy allocator exceptions retain their provider's type. Other validation,
capability, CRS and CUDA failures follow the
[ordinary refusal mapping](warp-contract.md#compatibility-and-refusal-matrix).
Numeric domain gaps use native unsupported code 2, never message-text dispatch.

## Independent qualification

Use Rasterio 1.4.3 source SHA256
`201f05dbc7c4739dacb2c78a1cf4e09c0b7265b0a4d16ccbd1753ce4f2af350a`
for signatures, default/override behavior, allocated rank and return structure.
Its [native adapter](https://github.com/rasterio/rasterio/blob/1.4.3/rasterio/_warp.pyx#L685-L825)
calls exact GDAL suggestion with options zero. GDAL 3.8.4 supplies independent
grids and pixels; build Rasterio against that GDAL for combined allocation
comparisons. Record wheel observations with their actual GDAL separately.
Use exact coordinate transformation for the GDAL pixel oracle. Rasterio's
ordinary pixel mapper approximates to 0.125 source pixel; its pixel output
alone does not establish exact-mapping equivalence.

Dimensions, rank, dtype, supplied identity and status meaning compare exactly.
The literal binary64 upward-half and ratio-first `ceil` rules also apply at
ties and adjacent representable inputs. Coordinate tolerances do not permit a
different integer dimension or excuse a changed border decision. Do not exempt
near-boundary cases or accept either neighboring count.
For grid coordinates use `abs(actual-reference) <= atol + 1e-12*abs(reference)`:
`atol=1e-6` in metres and `1e-10` in degrees. Convert other admitted axis units
to metres/degrees through coordinate-owner metadata before comparison. Compare
both world coordinates at every pixel center and every grid corner over the
complete finite qualification grid, together with all six coefficients.
A coefficient-only, extent-only, corner-only nonlinear or roundtrip-only check
does not establish the grid. Pixel comparisons use the ordinary warp contract's
independent exact/tolerance rules and declared boundary/nodata differences.

Include same-CRS unequal pixels, non-square images, anisotropic overrides,
rotated/sheared source bounds proxies, actual UTM and Web Mercator changes,
inverse geographic output, crossing/domain-edge refusals, nonfinite input,
failed coordinates and resolution/dimension conflicts. Include adjacent
representable inputs around half, integer-ceil and border thresholds and the
6-by-6/60 m and 9-by-9/0.03 m operation-order cases. Full-grid comparisons
must reject changed rounding, ratio reassociation and an omitted nonlinear
edge extremum. A design probe comparing references establishes reference
behavior only; it does not qualify a cuGeo implementation.

Device qualification requires real CuPy allocation, independent full pixels
and grids, current and explicit streams including default, producer handoff,
context mismatch, early source/result release, eventual resource release,
capacity boundaries, failure draining and completed receipts under GPU
admission. Missing references, CUDA runtime, or zero comparisons are skipped
or incomplete, never a compatibility pass. No GPU or performance qualification
follows from this contract or from a host metadata probe.

The finite allocating corpus is generated by
`scripts/generate_allocating_reproject.py`; `--check` regenerates both its JSON
manifest and NumPy payload against GDAL 3.8.4, Rasterio 1.4.3 linked to that GDAL,
and PROJ 9.4.0. The manifest retains complete definitions, selected reference
pipelines, array hashes, tolerances and classified pixel exceptions.
The merge-tier `tools/test-native.sh` checks committed fixture hashes and host
workflows without requiring Rasterio or pyproj. The on-demand
`tools/test-native.sh --allocating-oracle` entry checks the generator with the
pinned reference stack and runs the ordinary allocation tests. Its reference
environment also needs the host native libraries. The merge-tier namespace
package test runs `tools/test-allocating-reproject.py` with installed wheels;
that entry rejects product imports or payloads outside the interpreter prefix.

For an installed CUDA build, set `PYTHON` to its interpreter and run
`tools/test-gpu.sh --allocating-reproject-only`. This entry obtains exclusive
GPU admission and runs the real-CuPy workflow and isolated error controls.
For zero-error memcheck/initcheck, run the installed entry with
`--gpu --sanitizer` under the same admission. That selection lists the
intentional error controls it omits; the ordinary on-demand entry runs them.
Missing fixtures, an empty selection or a skipped requested test fails the
installed qualification entry.

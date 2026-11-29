<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# RPC metadata, coordinates and warp contract

An RPC-georeferenced image needs the same coefficients and height interpretation
when an application reads metadata, locates a point, proposes a grid or warps
pixels. This engineering reference defines shared ownership and required RPC
interfaces for API and native implementers, including the deliberate reference
corrections for known-zero error estimates, failed-point Python errors,
height arithmetic independent of batch composition, mapping wrappers and
inverse DEM seeding specified below. Requirements here do not establish
callable support.
The [Python reference](python-api.md) and
[capabilities](capabilities.md) describe delivered routes.

Rasterio 1.4.4 defines the ordinary Python shape; GDAL 3.8.4 defines independent
numerical reference behavior, subject to the explicit differences below.
The existing ordinary warp and suggested-output API baseline remains Rasterio
1.4.3; the 1.4.4 comparison here covers their RPC extension and point/value APIs.
Both use GDAL 3.8.4 for numerical qualification. This does not upgrade the
unrelated ordinary baseline or create another planner.
`scripts/generate_rpc_uncertainty.py` uses a separately provisioned independent
Python reference RPC model. GDAL, Rasterio and the reference RPC model supply
qualification comparisons. cugeo-raster owns RPC execution. The
[warp contract](warp-contract.md),
[array contract](array-contract.md), [CRS contract](crs-contract.md) and
[error contract](python-errors-contract.md) retain ownership of their shared
rules. This contract extends their admitted source forms; it does not define another warp, metadata catalog or coordinate
engine. It covers host point utilities and host/CUDA pixel execution.

## Value metadata and serialization

`cugeo.raster.rpc.RPC` is a detached value with Rasterio's named fields and
constructor order:

```text
RPC(height_off, height_scale, lat_off, lat_scale,
    line_den_coeff, line_num_coeff, line_off, line_scale,
    long_off, long_scale, samp_den_coeff, samp_num_coeff, samp_off, samp_scale,
    err_bias=None, err_rand=None)
```

The detached value carries the supplied fields; constructing it is not
executable-model admission. `to_dict()` returns these lowercase names, supplied
scalar values and independent coefficient lists, including both optional
error fields. `from_gdal(mapping)` follows Rasterio's converter: it consumes
uppercase GDAL RPC-domain keys and string values, parses the first scalar token
and at most the first twenty tokens of each coefficient field. It does not add
missing required scalar fields; the reference raises KeyError for those.
Conversion is distinct from validating a usable polynomial. Non-error fields
in `to_gdal()` use decimal scalar strings and space-separated coefficient
strings in their supplied order. GDAL's GeoTIFF metadata view formats
numbers with `%.15g`; comparisons through that view allow its decimal
rounding while binary tag/value round trips preserve the stored doubles.

One native parsing owner supplies the separate value-conversion and executable
metadata-extraction adapters. Direct executable GDAL-domain mappings follow
`GDALExtractRPCInfoV2`: missing offsets default to zero, scales to one and error
estimates to minus one when the required coefficient keys are present. That is
not the detached `from_gdal()` converter's missing-field behavior. Do not route
one through the other and change its defaults or coefficient-token handling.
Python presents the converted values without another semantic parser.

The direct executable adapter also carries `MIN_LONG`, `MIN_LAT`, `MAX_LONG`
and `MAX_LAT`, whose GDAL defaults are respectively `-180`, `-90`, `180` and
`90` degrees. They are RPC-domain metadata, not fields of the structured `RPC`
value or entries in the 92-value tag. When either longitude bound differs from
its default, `GDALCreateRPCTransformerV2` considers the midpoint of both bound
pairs as the inverse reference point, falling back to offset-based initialization
if its image coordinates fail the reference checks. `GDALRPCOpenDEM` uses the
same bound/offset choice for a probe in its DEM-CRS no-op test; cugeo-proj still
owns coordinate operation selection and execution.

Preserve these inputs and their reference effects when the direct adapter
consumes a mapping or full dataset RPC domain. They are not a hard validity
footprint. Do not silently drop them or widen coordinate comparison bounds to
hide a different initialization. A detached `RPC` does not acquire hidden
bounds from a dataset; its named fields retain their separate value contract.

The existing native `RpcModel::from_geotiff_tag` requires exactly 92 finite
values, error slots equal to `-1` or nonnegative, positive normalization scales
and nonzero denominator polynomials. Those are executable tag-model invariants,
not additional detached-value constructor or converter restrictions. Malformed
raw GeoTIFF storage remains distinct from a reference-accepted metadata mapping.
If an ordinary reference-valid model cannot use the native executable domain,
report a capability refusal (2), not invalid input solely because of that gap.

`err_bias` and `err_rand` are independent optional RMS horizontal error
estimates in metres per axis. Missing estimates convert to `None`;
`from_gdal()` preserves a supplied `-1` as `-1.0`, as does Rasterio's GeoTIFF
reopen. That value denotes unknown error, not zero. A supplied zero remains
zero in the detached value and `to_dict()`. The converter does not silently
collapse either representation into the other. `to_gdal()` omits an error
field only for `None`; supplied zero and `-1` are emitted as GDAL decimal
strings. GeoTIFF has two required error slots: absent estimates encode as
`-1`, while supplied zero encodes as zero and reopens as zero. An absent
estimate therefore reopens as `-1.0`, not `None`.

This deliberately corrects Rasterio 1.4.4's `to_gdal()` truth-value test,
which omits both `None` and known zero but emits `-1.0`. With its GDAL 3.8.4
writer, an `RPC` object's known-zero or `None` error estimates both persist
as `-1` and reopen as `-1.0`, through creation `rpcs=` and the writer's `rpcs`
setter. cuGeo must preserve supplied zero through ordinary writer persistence
as well as value conversion. Error estimates do not change point coordinates
or certify accuracy.

GeoTIFF tag 50844 contains exactly 92 DOUBLE values in this zero-based order:

| Positions | Meaning |
| --- | --- |
| 0, 1 | `ERR_BIAS`, `ERR_RAND` |
| 2..6 | `LINE_OFF`, `SAMP_OFF`, `LAT_OFF`, `LONG_OFF`, `HEIGHT_OFF` |
| 7..11 | `LINE_SCALE`, `SAMP_SCALE`, `LAT_SCALE`, `LONG_SCALE`, `HEIGHT_SCALE` |
| 12..31 | `LINE_NUM_COEFF` |
| 32..51 | `LINE_DEN_COEFF` |
| 52..71 | `SAMP_NUM_COEFF` |
| 72..91 | `SAMP_DEN_COEFF` |

Ordinary `src.rpcs` returns `RPC` or `None` for proven absence. Unsupported
metadata is not absence. Malformed stored metadata retains the native I/O
classification; an explicitly malformed RPC argument uses `RPCError`, native
INVALID_ARGUMENT (1). Returned values own their storage and remain usable after
reader closure. Reading them neither prepares an executable transformer nor
loads a DEM. An RPC value contains no image extent, destination CRS, resource
handle, stream, image-plane correction or covariance model.

`open(path, "w", ..., rpcs=value)` accepts `RPC` or a GDAL-domain mapping and
snapshots its inputs for the native writer session's lifetime. Ordinary RPC
writing preserves supplied zero error estimates in tag 50844 and the reopened
RPC domain; absent estimates use the unknown encoding above. Python
`RasterWriteProfile.rpcs` and `Georeference.rpcs` use the same
value authority, replacing their numeric
sequence fields in the direct interface change. The ordinary creation spelling is
`rpcs`; changing the tuple-based Python surface updates all callers and pins
directly, without retaining `rpc_coefficients` as an ordinary alias. Native
92-value transport remains an explicit serialization boundary. A copied
reader profile does not implicitly copy RPCs; callers supply `rpcs=src.rpcs`.
Writer format admission and close-only publication remain unchanged.

`tags(ns="RPC")`, `src.rpcs`, writer metadata and tag 50844 derive from one
native metadata owner. Do not add a generic tag parser or a second mutable
copy of the coefficients. RPC-domain mutations, where supported by the writer,
validate the complete resulting model before changing it; malformed updates
cannot leave tags and typed values disagreeing. Conflicting typed and generic
RPC declarations are invalid. Typed/tag coherence includes preserving known
zero separately from unknown under the error-field encoding above. The four
direct-adapter bound keys retain their executable meaning without becoming
structured RPC fields. File serialization uses the format's RPC storage:
GeoTIFF tag 50844 replaces the entire embedded XML RPC domain on read, and
ordinary writer creation persists only its sixteen tag-derived keys, including
when the supplied mapping contains bounds or additional keys. A TIFF with no
RPC tag retains its embedded XML RPC domain and exposes detached values with
the converter's optional-error and coefficient-length semantics. JP2 top-level
RPC XML metadata takes precedence over GeoJP2 tag metadata, independent of box
order; XML RPC metadata inside the GeoJP2 TIFF alone is not exposed by GDAL.
These file rules do not discard bounds from a direct executable mapping or
full runtime domain.
An unrecognized transformer option is never inferred from a metadata tag.

## Native numerical authority

Rust owns RPC parsing, admission, evaluation, inversion, options and per-point
status. The C ABI and C++ facade expose that same owner. Python presents values,
broadcasts host inputs, applies user callables and retains native lifetimes.
Integration uses one native inverse owner for point helpers, ordinary suggestion,
warp and `plan_rpc_grid`; the private Python `_invert_rpc` is replaced, not
retained as another solver.

Extend [the native RPC model](../src/rpc.rs) and the existing fused Float64
[CUDA evaluator](../kernels/cuda/orthorectify.cu). No CuPy polynomial or Python
Newton iteration supplies runtime math. Host and CUDA share coefficient order,
normalization, height/options semantics and failure classification; arithmetic
may use their natural evaluation order within the declared comparison bounds.

Let `L=(longitude-long_off)/long_scale`,
`P=(latitude-lat_off)/lat_scale`, and `H=(height-height_off)/height_scale`.
RPC00B uses this coefficient order for all four polynomials:

```text
1, L, P, H, LP, LH, PH, L², P², H², LPH,
L³, LP², LH², L²P, P³, PH², L²H, P²H, H³
```

Each numerator divided by its own denominator is scaled and offset to obtain
line or sample in the RPC's pixel-center convention. Native raster coordinates
are pixel corners: add `0.5` once to each result. Preserve GDAL's single
longitude unwrap when the difference from `long_off` exceeds 270 degrees in
magnitude. Do not clamp normalized inputs to `[-1,1]`: the normalization range
is not a validity footprint. Finite extrapolated coordinates, including image
positions outside coverage, remain transform results. A zero/nonfinite
denominator, nonfinite evaluated coordinate or failed inverse is a point
failure under the native finite-evaluation contract, independently of how
Python presents it. GDAL can instead report success for a nonfinite rational
result, as described below; native status is not a reference warning guarantee.
An explicit footprint is a separate validity declaration.

RPC ground coordinates are WGS84 longitude/latitude in degrees and ellipsoidal
height in metres after height interpretation. They do not inherit an image's
unrelated `src.crs`. cugeo-proj owns every CRS operation, vertical correction,
resource lookup, epoch interpretation and ECEF/local-frame coordinate operation.
Raster owns sensor equations, DEM sampling and raster grids.

## Point transformation

The public `cugeo.raster.transform` module's RPC forms are:

```text
RPCTransformer(rpcs, **rpc_options)
transformer.xy(rows, cols, zs=None, offset="center")
transformer.rowcol(xs, ys, zs=None, op=None)
xy(transform, rows, cols, zs=None, offset="center", **rpc_options)
rowcol(transform, xs, ys, zs=None, op=None, **rpc_options)
src.xy(row, col, z=None, offset="center", transform_method=TransformMethod.affine,
       **rpc_options)
src.index(x, y, z=None, op=None, transform_method=TransformMethod.affine,
          **rpc_options)
```

`transform` is an RPC value or full GDAL-domain mapping for module dispatch
and the transformer constructor. `TransformMethod` belongs to
`cugeo.raster.enums`; its `rpcs` selection uses the dataset's full native RPC
domain, retaining initialization bounds absent from the structured `src.rpcs`
value. Default dataset selection stays affine. With both affine and RPC metadata, choosing RPC is
explicit; missing selected RPC metadata raises a capability error (2), not an
affine identity or another sensor. These additions extend the existing affine
helpers; GCP fitting and GCP transformer semantics have their separate owner.
No deprecated `precision` parameter or compatibility shim is added.

`xy` returns `(longitude, latitude)` from `(row, column)` by solving the RPC
inverse. Before inversion it adds these pixel-corner offsets:

| Offset | Column increment | Row increment |
| --- | ---: | ---: |
| center | 0.5 | 0.5 |
| ul | 0 | 0 |
| ur | 1 | 0 |
| ll | 0 | 1 |
| lr | 1 | 1 |

`rowcol` evaluates `(longitude, latitude, height)` to continuous native
`(column, row)`, then returns row first after applying `op` to successful finite
coordinates. It adds no center offset to the supplied ground coordinates.
Default exact floor uses
no epsilon, clamping or nearest rounding. Module/class default results are
NumPy int64 scalars or arrays, with OverflowError outside that integer range.
Dataset `index` is scalar and returns Python ints. A callable `op` receives
each continuous row and column separately; module/class output uses NumPy
dtype inference, while dataset `index` applies Python `int()` to its results.
Callable failures propagate. These are the existing
[coordinate rounding rules](affine-contract.md#coordinate-conversion-and-rounding),
including the deliberate difference from Rasterio's int32 default and its
in-place NumPy ufunc path.

Admit finite real Python/NumPy scalars and one-dimensional host sequences or
arrays for both horizontal inputs and `zs`. Omitted Z supplies zero. Broadcast
all three together: scalars and length-one vectors repeat to the common
length; an empty input with scalar/length-one companions gives empty output.
Other unequal lengths raise ValueError. Return two Python floats for scalar
`xy`, two NumPy scalars for scalar module/class `rowcol`, and owned NumPy
vectors when either horizontal input is a vector. Empty vector `xy` returns
float64 vectors; empty default `rowcol` returns int64 vectors; callable `op` gives empty
float64 vectors and is not invoked. Dataset `index` retains its scalar
horizontal-input wrapper.

This uses the shared host coordinate presentation owner. Multidimensional,
complex, string and CUDA coordinate containers raise TypeError; there is no
implicit device download. Nonfinite input raises ValueError. Models, options,
offsets and callable admission are checked even for empty input. Scalar return
selection follows Rasterio's horizontal arguments: scalar X/Y or row/column
with vector Z returns the first broadcast result, and indexing an empty such
result raises IndexError. To retain a result for every Z, supply a horizontal
vector too. Rasterio flattens some multidimensional inputs inconsistently;
the existing cuGeo scalar/1-D boundary stays explicit.

### Inversion, options and failures

Image-to-ground inversion uses the pinned reference's apparent image residual:
`max(abs(back_column-column), abs(back_row-row)) < threshold`, in source
pixels. Default `RPC_PIXEL_ERROR_THRESHOLD` is `0.1`. This is an inverse
stopping tolerance, not horizontal accuracy or a pixel resampling tolerance.
`RPC_MAX_ITERATIONS` defaults to 10 without DEM and 20 with DEM; a positive
integer overrides it, nonpositive values select the reference default.
GDAL reads an explicit threshold with `CPLAtof` and iterations with `atoi`.
An explicit nonpositive threshold never satisfies the strict test and exhausts
the iteration limit. Those reference-accepted settings are not invalid input
merely because they prevent convergence. Preserve reference option conversion;
an unavailable reference-valid meaning is a capability refusal (2).

Outside the deliberate reference corrections below, the native inverse must
reproduce ordinary reference success/nonconvergence and independently expected
solutions within the declared fixture tolerances.
Its initialization and DEM iteration behavior are established from
`GDALCreateRPCTransformerV2` and `RPCInverseTransformPoint`, with the deliberate
first-guess corrections below. A seed is not a successful terrain sample.
GDAL can accept a provisional seed over a nodata stencil when its pixel
residual already meets the threshold. cuGeo requires a successful terrain
sample before reporting convergence; an explicit missing-value replacement
remains applicable.
No global injectivity, arbitrary rational-root isolation or universal
convergence guarantee is implied. Faster native strategies share this contract
and status owner.

When the initial inverse guess has no DEM height, GDAL 3.8.4 tries a provisional
boundary/reference height. In the low-line branch, the source repeats
`else if (dfDEMPixel < 0) dfDEMPixel = 0.5` instead of testing and adjusting
`dfDEMLine`. A negative DEM line can therefore remain unsnapped. This copy-paste
defect alone does not establish which image points fail to converge. The native
inverse must correct that branch to test `dfDEMLine < 0` and set
`dfDEMLine = 0.5`.

The same fallback has a separate height defect: after a successful snapped
`GDALRPCGetDEMHeight` sample, GDAL evaluates the RPC at `z+d`, using raw DEM
height without `RPC_HEIGHT`, `RPC_HEIGHT_SCALE` or vertical correction.
The native inverse must instead prepare that sample through the
[shared height authority](#shared-height-policy) and evaluate at `z+h0+s*d+v`,
including for pixel-only snaps.
Determine the snapped sample's location from its DEM pixel/line and affine.
cugeo-proj supplies the applicable `v` at that location using the effective DEM
CRS/vertical declaration, explicit overrides and retained resources/epoch of
the shared height policy. Snapping chooses the provisional height sample;
the RPC evaluation keeps the current inverse horizontal guess.

If snapping cannot supply a sample, retain the reference-point fallback
location selected by the bound/offset rules above. The ground height prepared
at that location (the counterpart of GDAL's `dfRefZ`) already includes
`h0+s*d+v` from the shared height authority; the seed uses
`z+prepared_ground_height`. Do not apply
offset, scale or vertical correction to that prepared height again.
Retain the other reference seed and convergence rules subject to both the
line-clamp and raw-height corrections. Neither provisional fallback establishes
valid DEM coverage at the requested point or guarantees convergence; resource
and coordinate-operation failures retain the shared height/error rules.
Qualification needs independent height/seed expectations for both corrections,
including pixel-only snaps with nonzero `h0`, nonunit `s` or nonzero `v`, and
positive, boundary, missing-coverage and nonconvergence controls. Defective GDAL
seed outputs are not their numerical oracle.

The RPC option names are `RPC_PIXEL_ERROR_THRESHOLD`, `RPC_MAX_ITERATIONS` and
the seven `RPC_*` height names in the table below. `RPC_FOOTPRINT` is also
recognized. Names are case-insensitive; Rasterio normalizes them in keyword
insertion order, with a later spelling replacing an earlier case variant.
Use that reference behavior rather than the writer creation owner's distinct
duplicate-key rule. Path/SRS values retain their meaning.

The [shared keyword admission](warp-contract.md#keyword-admission) owns
unhandled transformer/warp keywords for point, grid and warp calls. Selecting
RPC does not turn `SOURCE_EXTRA` or another non-RPC keyword into invalid RPC
input. Recognized but unavailable RPC meanings also raise UnsupportedError
(2). An admitted value is invalid (1) only where reference rejection or the
approved native/error contract establishes that classification, never merely
because conversion is permissive. General polygon `RPC_FOOTPRINT` is a bounded
capability gap and must refuse explicitly until a native polygon owner is
available; the native rectangular `RpcFootprint` does not implement arbitrary
WKT/GeoJSON. Diagnostic GDAL configuration/logging switches are not executable
RPC transformer options.

Native calls retain per-point success and the failure cause, including DEM,
coordinate-operation and numerical/nonconvergence failure. For points whose
GDAL success flag is false, Rasterio warns and returns nonfinite coordinates
in either direction, including ground-to-image DEM-coverage failure and
image-to-ground nonconvergence. Its default `rowcol` can then cast a nonfinite
coordinate to an integer sentinel. The reference does not flag every numerical
failure: a zero evaluated denominator can produce a nonfinite ground-to-image
coordinate with GDAL success true and no Rasterio warning. That differs from
the native finite-evaluation status contract above.

Ordinary Python RPC coordinate methods raise `CugeoRasterError` if any computed
point fails or is nonfinite, before invoking a user `op`, flooring or converting
any coordinate to an integer. They return no partial coordinate result and do
not substitute warnings or integer sentinels. For a successful native batch
call containing failed points, the binding exception has `code=None` and owned
context identifying the operation and the native point failure causes and
positions. A native call-level failure retains its integer code and established
typed translation under the shared error contract. Native batch consumers keep
per-point status and never infer success from a sentinel. A failed point is not
an invalid RPC model and does not by itself select `RPCError` or code 1.
Global resource, I/O and missing-capability failures retain their own codes.
Closing `RPCTransformer` releases its retained native resources;
context-manager exit closes it, close is idempotent, and use after close raises
ValueError. Module/dataset one-shot helpers close temporary transformers.
Retained point transformers decode a supplied DEM at creation and keep immutable
nodes; subsequent file changes do not alter point results. Bounded preparation
for one-shot helpers, suggestions and ordinary/file warps reads demanded native
windows. The native constructor selects storage independently of inverse policy.
The raster CUDA point call prepares and allocates execution resources; retained
nodes, pinned upload staging and device copies are charged to its budget.

## Shared height policy

Point transformation, ordinary RPC suggestion and ordinary RPC warp use one
native height/options interpretation. Omitted per-point Z is zero, not
`height_off` and not an inferred terrain surface. With no options, this means
zero WGS84 ellipsoidal height. A nonzero height is generally necessary for
useful positioning; the default makes no accuracy guarantee.

For user Z `z`, constant offset `h0`, sampled DEM value `d`, DEM scale `s` and
vertical correction `v`, the shared effective height is:

```text
height = z + h0 + s*d + v
```

| Option | Default and required meaning |
| --- | --- |
| `RPC_HEIGHT` | `h0=0`; constant additive height in metres, including when a DEM is supplied |
| `RPC_HEIGHT_SCALE` | `s=1`; scales the sampled DEM value, not per-point Z or the constant offset; has no numerical effect without DEM |
| `RPC_DEM` | No DEM; supplied path selects a native-readable height raster; per-point Z remains an additive above-ground displacement |
| `RPC_DEMINTERPOLATION` | `bilinear`; admit `near`, `bilinear`, `cubic` with GDAL RPC DEM semantics |
| `RPC_DEM_MISSING_VALUE` | Absent; nodata or outside DEM coverage fails the point. A supplied finite value replaces the missing raw DEM sample before scale/offset. |
| `RPC_DEM_SRS` | DEM's stored CRS; supplied complete CRS overrides it through cugeo-proj |
| `RPC_DEM_APPLY_VDATUM_SHIFT` | True; use an available compound vertical component to derive `v`; false explicitly disables that correction |

DEM sampling uses the first band and its nodata declaration. Stored imagery
scale/offset metadata is not implicitly applied; `RPC_HEIGHT_SCALE` supplies
the explicit DEM unit factor. A usable invertible DEM affine is required.
The reference treats an absent DEM CRS as WGS84 longitude/latitude; ordinary
RPC matching retains that default, while an unsupported or malformed present
CRS must not masquerade as absence. The specialist terrain interface keeps
its stricter declarations.

Options without a DEM do not invent DEM samples. `RPC_HEIGHT` and `RPC_DEM`
combine additively as the general GDAL path does; neither silently overrides
the other. Z is not ignored with a DEM, despite Rasterio's `_transform.pyx`
method note. Metadata `HEIGHT_OFF`/`HEIGHT_SCALE` normalize the resulting height;
they are distinct from these transformer options.
The transformer height scale can be zero or signed and is distinct from the
positive RPC normalization scale. GDAL parses numeric options with `CPLAtof`
and vdatum selection with `CPLFetchBool`; a strict numeric or boolean-token
whitelist is not their reference contract. Preserve those conversions or
report a reference-valid unimplemented meaning as capability (2).

GDAL 3.8.4's optimized same-latitude DEM batch evaluates
`z + (h0+d)*s` instead of `z+h0+s*d` when its optimization applies. This makes
coordinates depend on batch composition when `h0!=0` and `s!=1` in this
no-vdatum comparison. `GDAL_RPC_DEM_OPTIM=NO` selects the general-path expression
for reference probes. cuGeo consistently uses `z+h0+s*d+v`, matching the
general path, across batch composition, execution strategies and provisional
inverse seeds. With no DEM, height is `z+h0`; no DEM scale or vertical
correction is manufactured.
The optimized reference expression is a deliberate correction boundary.
Qualification compares the combined options against the general path and an
independent height model; default-scale and constant-only cases do not establish
this combination.

DEM interpolation follows `GDALRPCGetDEMHeight`, not imagery resampling or the
specialist strict-terrain sampler. It uses pixel-center interpolation; cubic
is a bicubic B-spline over a 4-by-4 neighborhood, omits nodata and normalizes
surviving weights. At borders it falls back to bilinear, then nearest.
Bilinear rejects nodata in its four-sample neighborhood. Near checks its one
sample. Preserve the pinned sample-location, nodata-comparison and fallback
rules; do not substitute the imagery sampler's edge clipping or zero-weight
admission. An unrecognized `RPC_DEMINTERPOLATION` value selects bilinear under
the pinned reference; do not reclassify that accepted fallback as malformed
input. `RPC_DEM_MISSING_VALUE` replaces sampling absence, not file
open failure, unsupported decoding, missing coordinate resources or a failed
CRS operation. A missing required DEM/grid cannot return all-fill success.

### Vertical overrides and specialist terrain

Ordinary compatibility follows the DEM declaration and reference default:
without an applicable vertical component there is no implicit geoid shift.
No filename or nominal product name establishes a vertical datum. Coordinate
execution and available operations/resources remain cugeo-proj-owned. Absent
required operations or grids refuse before execution when knowable, rather than
falling back to another datum or CPU engine.

The cuGeo keyword extensions `terrain_vertical_reference`,
`terrain_grid_directory` and `terrain_coordinate_epoch` retain the
[specialist vertical meaning](crs-contract.md#writer-and-operation-admission).
They are also consumed by the shared RPC height owner when explicitly supplied
to ordinary RPC calls. `terrain_vertical_reference="wgs84_ellipsoid"` declares
DEM heights ellipsoidal; an admitted complete compound CRS explicitly overrides
the terrain horizontal/vertical definition. An applicable compound DEM correction requires
an explicit `terrain_grid_directory`, whether its CRS is stored or supplied.
Missing that carrier raises capability code 2. Raster does not infer a grid
directory from `PROJ_DATA`; cugeo-proj owns database and grid lookup and retains
its native error classification. The finite epoch is a decimal year, or absent;
cugeo-proj decides whether that absence is admissible. Directory/epoch without
an applicable compound DEM is invalid.
Conflicting `RPC_DEM_SRS`/vdatum and explicit cuGeo declarations are invalid;
redundant equivalent declarations may not apply a correction twice. These
extensions require a DEM on ordinary calls. The native owner passes complete
X/Y/height and the explicit resources/epoch through cugeo-proj's 3D operation;
it does not add scalar geoid samples in Python.

The specialist `orthorectify` contract still requires explicit terrain units
and vertical reference, strict contributor coverage and its documented
WGS84(G2139) conversion. Its prohibition on implicit zero terrain remains.
Ordinary reference defaults do not weaken those guarantees. Specialist and
ordinary DEM interpolation policies stay explicit inputs behind shared native
blocks. The ordinary default WGS84 interpretation does not manufacture an
observation epoch or identify a WGS84 realization absent a declaration.

## Suggested grids and ordinary warp

`warp.reproject(rpcs=...)` and `warp.calculate_default_transform(rpcs=...)`
consume an `RPC` value or a GDAL-domain mapping plus options. Callers need no
`RPCTransformer`; passing an executable Python transformer as metadata is a
TypeError. Planning and execution retain the same immutable model/options
snapshot and DEM/coordinate resources.

Rasterio 1.4.4's documented mapping forms do not yield a numerical result in
these wrappers: passing a GDAL-domain `dict` to `calculate_default_transform`
or suggested-grid `reproject` raises AttributeError for missing `line_off`,
while explicit-grid `reproject` raises AttributeError for missing `to_gdal`.
The proxy-dataset wrappers assume an `RPC` object. Those are reference
wrapper defects, not failures of the RPC equations. cuGeo's required mapping
admission corrects those wrappers through the shared native direct executable
adapter defined above, including its scalar defaults and bound keys, rather
than the detached `RPC.from_gdal()` converter or an independent planner/warp
parser. Equivalent admitted value and mapping inputs share one model/options
snapshot and planner.
Mapping tests need independently expected results rather than the crashing
reference wrapper. This requirement establishes no delivered support and does
not change the shared keyword refusal rules.

Exactly one source form is selected. Reprojection forms are `src_transform`,
`gcps`, `rpcs` or `src_geoloc_array`; default-transform forms are bounds, GCPs,
RPCs or geolocation arrays. Presence, including an empty supplied collection,
counts as selection. More than one form and missing selected metadata are
invalid. [Source Band admission](warp-contract.md#source-references), band
ordering, residency and allocation belong to the shared warp contract,
independently of source georeferencing. Where affine and RPC metadata coexist,
default affine selection stays affine; an explicit `rpcs=src.rpcs` selects RPC without
injecting the dataset affine as a competing form. Additional formats or codec
profiles require their own admission, not an RPC-specific decoder fallback.

RPC ground coordinates remain WGS84 independently of unrelated dataset CRS
metadata. `src_crs` handling follows the selected wrapper, not a new universal
WGS84-equality guard: Rasterio's ndarray `reproject` requires `src_crs`, while
its RPC `calculate_default_transform` accepts `src_crs=None`. A supplied
dataset/MEM CRS does not replace GDAL's WGS84 RPC ground default. The distinct
explicit `SRC_SRS` transformer option can override the reference transformer's
source SRS and remains under shared keyword capability admission. Reference
Band-wrapper checks can differ when deriving a grid; they do not justify
classifying every non-WGS84 source declaration as invalid. Coordinate meanings
that cugeo-proj cannot execute receive capability (2). `dst_crs` remains
required for ordinary warp/suggestion.

Default-transform calculation uses positive source width/height and no source
bounds when `rpcs` is selected. It returns `(Affine, width, height)` from the
shared native suggested-output authority, supplying RPC image-to-ground
mapping and its inverse. The [suggested-output contract](suggested-output-contract.md)
owns square-pixel default scale, dimension rounding, border checks, resolution
and explicit-dimension overrides. An RPC image perimeter must be transformed
as RPCs; an affine bounds proxy cannot substitute for it. Reference grids
come independently from GDAL 3.8.4 `GDALSuggestedWarpOutput2` with exact
mapping and options zero, with the same RPC height/options and target CRS.
Cases affected by the reference height/seed defects require the independent
expectations specified under qualification below.

`plan_rpc_grid` remains an explicit sampled-envelope proposal: caller or
center-selected UTM CRS, fixed height/height range, boundary sample count,
center-step resolution estimate and outward snapping. It is not GDAL suggested
output and promises neither terrain coverage nor a conservative nonlinear
footprint. Its shared native inverse request retains the existing explicit
`max(abs(sample residual), abs(line residual)) < 1e-5` source-pixel stopping
test and 30-iteration limit. It must not inherit ordinary GDAL `0.1`/10
defaults: changing those probes can change center-step resolution and envelope
dimensions. Preserve its existing normalization-bounded Newton-step policy
when factoring the inverse; sharing an owner does not authorize changing
numerical results or the two grid algorithms' different promises.

Ordinary RPC suggestion retains the finite coordinate-family/chart admissions
of the existing planner. RPC nonlinear domains additionally require every
needed image-to-ground, reverse and border check to succeed. Finite boundary
samples alone establish neither complete terrain coverage nor a continuous
nonlinear footprint. A domain the native/coordinate owners cannot admit gets
capability code 2; do not return a partial envelope, clamp it to one pixel or
claim arbitrary projection support. Resource exhaustion is code 8, not a
geographic refusal. Explicit destination grids can run within their separately
admitted execution domain without pretending that suggestion succeeded.

The [ordinary warp rules](warp-contract.md#arrays-and-returned-values) govern
HW/CHW input, supplied output identity, allocating CHW output, source-residency
allocation, dtype/resampling, nodata, `(destination, transform)` and optional
`WarpResult`, including the shared source-reference allocation policy.
RPC options do not authorize forced UInt16, a special fill sentinel or
a different mask policy. Warp pixel status remains 3 for CRS operation failure,
4 for terrain failure, 5 for sensor evaluation/inverse/footprint failure, and
1/2 for source coverage/nodata after a successful sensor map. Apply ordinary
fill/preserve policy; count failures independently of fill pixel values.

Host calls complete synchronously. CUDA execution resolves the current CuPy
stream on omission or an explicit stream through the shared stream adapter,
including default execution streams. Native APIs receive the resolved stream;
CAI producer stream 0 remains invalid metadata. Preserve producer handoff,
context validation, completion visibility, memory budgets and failure draining
from the [warp execution owner](warp-contract.md#streams-completion-and-resources).
Retain model, DEM/source Band readers, resource/coordinate owners, complete
array backings, scratch and stream/event leases through completion even when
all Python results are dropped. No independent RPC stream parser, global
allocator or eager wait solely to return the ordinary tuple is introduced.
Grid-only and host point calculations remain synchronous host work; their host
staging is not evidence that device pixel geometry may fall back to the host.

## Image-plane correction and uncertainty

The specialist image-plane correction is a separate native sensor operation,
not fields added to plain `RPC`. For raw RPC center coordinates `(line,sample)`
and six parameters `(a0,a1,a2,b0,b1,b2)`:

```text
corrected_line   = a0 + a1*line + a2*sample
corrected_sample = b0 + b1*line + b2*sample
```

Identity is `(0,1,0,0,0,1)`. Apply the correction before the single `+0.5`
pixel-corner shift. Validate finite parameters and a representable invertible
2-by-2 linear part for inverse use. Mixed line/sample rational denominators
produce higher-degree products in general; an adjusted model cannot generally
serialize as RPC00B. Keep correction parameters in the explicit specialist
plan, outside `src.rpcs` and the RPC metadata domain. Plain serialization must
not silently bake or discard an attached correction.
Host and CUDA evaluation apply the same correction and inverse conventions;
the device path extends the existing fused evaluator.

`RpcImageCorrection` owns finite parameter admission and image-plane arithmetic.
`RpcTransformer::from_gdal_corrected` and Python
`lowlevel.CorrectedRPCTransformer(rpcs, correction=(0,1,0,0,0,1), **rpc_options)`
retain this state alongside the existing point/DEM owner. Their forward
admission does not require a usable inverse reference seed. Host `xy` first
removes the corner shift and correction, then uses the existing inverse policy.
Its strict stopping residual is measured against the supplied target in
corrected image pixels, including cross-axis mixtures and scales. Stopping
uses corrected coordinates computed before raw-corner rounding;
both coordinate forms share one polynomial evaluation. Reference
initialization, iteration steps, DEM oscillation/boost heuristics and seed
heights remain in the uncorrected RPC image domain. The grid policy retains
its normalization-bounded steps, 30 iterations and `1e-5` stopping residual,
also in corrected pixels. Neither policy guarantees global convergence,
uniqueness, terrain coverage or ground accuracy. Finite arithmetic and the
chosen threshold can prevent convergence for extreme scales or cancellation.

Nonfinite parameters are invalid (1). A singular linear part or an inverse
with nonfinite coefficients refuses inverse use as unsupported meaning (2),
even for an empty batch; forward evaluation remains admitted. Inversion scales
binary exponents and retains product residuals to avoid overflowing a finite
determinant or imposing a determinant/conditioning cutoff. Nonfinite raw RPC,
corrected coordinates or inverse-target arithmetic is numerical point status 1;
DEM missing-value replacement and imagery fill do not convert it to success.
Device inverse remains unsupported (2), with no host fallback.

`SensorModelHandle::corrected_rpc` and Python
`lowlevel.RpcModel(values, correction=...)` supply corrected sensors to the
existing reusable `Orthorectify` host/CUDA geometry and sampling paths.
Terrain, coordinate operations, sampling, source ROI, status, buffers and
completion retain their existing owners. CUDA geometry/sample arrays must be
ready on the selected stream with producer `None` or that stream (CAI 1 also
matches execution 0); foreign producer tags are rejected. Raw stream handles
and native buffer lifetimes remain caller obligations.

`SensorModelHandle::rpc_geotiff_tag`, C
`cugeo_raster_sensor_model_rpc_values` and Python `RpcModel.geotiff_values`
export plain coefficients only for an identity correction; every nonidentity
correction refuses missing capability (2), including special cases that could
be baked algebraically. `RpcTransformer::model` applies the same guard.
Python executable transformers are not metadata arguments to `RPC`, writers,
ordinary suggestion or reprojection. Plain `RPC`, `RPC.from_gdal`, `src.rpcs`,
RPC domains and stored tag coefficients retain their detached value rules.
No correction serialization format or lossless RPC bake is provided.

A separately named native specialist uncertainty operation supplies image
partials with respect to ground coordinates and six correction parameters,
ground covariance in a declared local east/north/up frame, and LE90/CE90
in metres with status. It takes a declared point/height, correction covariance,
image mensuration covariance and height uncertainty model. Units, parameter
order, reference frame, observation epoch and correlations are explicit.
The local linear model assumes zero-mean errors, finite positive-semidefinite
covariances and the caller-declared independence/cross-covariance terms.
Validate rank and numerical solvability; do not manufacture tiny positive
variance to hide a singular model.

For independent height and image/parameter errors, let `G` be the image
Jacobian in pixels/metre, `A` its parameter Jacobian, `Cp` parameter covariance,
`Cm` mensuration covariance, and `Ih` height information in the same ground
frame. The local covariance is
`C = inverse(Ih + Gᵀ inverse(A Cp Aᵀ + Cm) G)` where these inverses exist.
Zero-variance constraints require explicit constrained treatment rather than
division by zero. Unknown error inputs yield unknown uncertainty with a typed
status, not a fabricated default accuracy. Known-zero `ERR_BIAS`/`ERR_RAND`
must remain distinguishable from unknown; those two scalar estimates alone
do not uniquely determine six-parameter covariance or correlations. Any
estimator deriving that covariance must expose its assumptions.

Under the declared zero-mean Gaussian model, `LE90 = 1.6448536269514722 *
sqrt(C_up,up)`. CE90 is the radius containing probability 0.9 in the horizontal
bivariate Gaussian defined by the 2-by-2 horizontal covariance, not a synonym
for the major axis of a 90% ellipse.
Zero covariance gives zero error when the constrained model establishes it;
singular/unknown information is not zero accuracy. These outputs are model
predictions, with no claim of measured statistical accuracy or 90% empirical
coverage.
Host/CUDA qualification compares derivatives, covariance, summaries and
failure meanings independently; matching adjusted forward coordinates alone
does not qualify uncertainty propagation.

### Callable uncertainty surface

`lowlevel.RpcModel.uncertainty(points_ecef, noise=None, known=None, *,
frame_anchor, observation_epoch, step_metres, out=None, statuses=None,
stream=None, memory_budget_bytes=512*1024*1024, context=None)` evaluates packed
Float64 `(N,3)` EPSG:4978 positions in metres. `frame_anchor` is WGS84 longitude
and latitude in degrees followed by ellipsoidal height in metres. Its detached
cugeo-proj frame fixes the East/North/Up basis for the batch. The height
observation is displacement along that frame's Up. It is not an implicit DEM,
geoid or ellipsoidal-height constraint away from the anchor.
`observation_epoch` is the caller's finite decimal-year declaration; this static
WGS84 operation performs no realization or epoch mapping.
The supplied RPC coefficients use longitude/latitude degrees and WGS84
ellipsoidal height metres. No vertical correction or alternative height unit is
inferred from metadata.

`noise` is Float64 `(N,41)`. Its first 36 values are row-major correction
covariance in `(a0,a1,a2,b0,b1,b2)` order; the next four are row-major
mensuration covariance in `(sample,line)` order; the last is Up variance in m².
Correction offsets have pixel units and linear coefficients are dimensionless;
covariance entries carry the corresponding products of parameter units.
Mensuration covariance has pixel² units. Correlations within either matrix are
supported. The three blocks are independent, so no cross-block correlation is
silently inferred or dropped. `known` is UInt8 `(N,)`, with bits 1/2/4 declaring
the three blocks. Supplied noise defaults to all three known; omitted noise
always declares all blocks unknown, regardless of `known`. RPC error tags never
determine these blocks, including when both tags are known zero.

Returned `RpcUncertaintyResult.values` is Float64 `(N,37)`:

| Slice | Meaning and row order |
| --- | --- |
| `0:2` | Corrected sample, line, in pixel-corner coordinates |
| `2:8` | Sample/line rows by ECEF X/Y/Z columns, pixels/m |
| `8:14` | Sample/line rows by East/North/Up columns, pixels/m |
| `14:26` | Sample/line rows by the six correction parameters, pixels/parameter-unit |
| `26:35` | Row-major ENU ground covariance, m² |
| `35:37` | LE90 and circular CE90, metres |

Named result properties expose views of these fields. `statuses` is UInt32
`(N,3)`: derivative status, uncertainty status and stable cause. The public
`RpcUncertaintyStatus` and `RpcUncertaintyCause` enums identify them. A successful
derivative status validates `0:26`; successful uncertainty validates `26:37`.
Failed payload fields are unspecified. Point/coordinate/footprint failures remain
distinct. Unknown inputs, proved-invalid covariance, degenerate geometry and
uncertified numerical arithmetic have separate outcomes. Invalid known blocks
take precedence over missing blocks; propagation needs all three blocks known.

`step_metres` is the caller's positive finite central ECEF difference step.
cugeo-proj transforms the centre and six perturbed points. Raster differences
the unrounded RPC centres, then applies the correction's linear map; corner
shifts and correction offsets do not enter the ground derivatives. Parameter
partials are analytic at the centre. The finite-stencil result approximates a
tangent; its error depends on the step, coordinate provider and RPC curvature.
There is no universal derivative-accuracy promise independent of those inputs.
An ECEF stencil segment that touches or crosses the polar axis returns
degenerate. A segment crossing the sensor's longitude chart cut also returns
degenerate: its endpoint longitude differences from `LONG_OFF`, after the RPC
evaluator's single unwrap at ±270 degrees, differ by more than 180 degrees.
A canonical antimeridian crossing is admitted when it stays in that chart. Proximity
to the axis alone does not reject a stencil whose segments stay in the chart.
Every stencil point must be admitted by the coordinate owner and sensor.

For identifiable image-plus-Up geometry, the implementation solves
`H = [G; 0 0 1]` and propagates
`C = H⁻¹ diag_block(A Cp Aᵀ + Cm, height_variance) H⁻ᵀ`.
This equals the information expression where its inverses exist, and admits
zero and singular noise covariance without artificial variance. A singular
correction or horizontal linearization is unobservable even with zero noise.
No conditioning threshold is used.

Known matrices must be finite and exactly symmetric. Diagonal power-of-two
congruence scaling and bounded nonoverlapping binary64 expansions certify
principal-minor signs.
Certification assumes round-to-nearest binary64 with gradual underflow;
qualification uses the default host/device floating-point environments.
A certified negative minor is invalid covariance; zero minors admit
semidefinite inputs. Capacity exhaustion, nonfinite arithmetic, inexact scaling
or an unrepresentable product residual returns numerical failure with a stable
arithmetic cause. These are arithmetic completion limits, not repaired inputs
or a universal exact-classification guarantee. Covariance accumulation also
uses expansions. Summaries use its unrounded covariance; returned covariance
entries are independently rounded to binary64.

Circular CE90 uses the Gaussian radial survival integral, including rank-one
and isotropic limits. Composite midpoint quadrature has the analytic normalized
error bound `pi²/(12*N²)` over the quantile bracket. Refinement also accounts
for binary64 summation and a native elementary-function rounding allowance,
and bounds the root distance of an indeterminate survival interval using
`|S'(r)| > 1/64` over the normalized quantile bracket. It stops when the
normalized radius bracket is at most `1e-7` relative. Failure to resolve the
bracket within the native quadrature capacity is numerical failure. Independent
conditional-Gaussian integrals check the implementation. This numerical model
predicts uncertainty under the declared Gaussian assumptions and establishes
no empirical coverage.

Host NumPy calls finish synchronously. CUDA Array Interface inputs stay on the
device for stencils, coordinate conversion, derivatives, propagation and
summaries. Arrays must be contiguous in these shapes; valid unsupported strides
receive code 2. Caller outputs retain identity, including interior packed views.
Writable outputs must be disjoint from all inputs and outputs. Empty batches
retain their shapes. Producer events, input/output backings, sensor, stream and
an optional context object remain retained through completion. Raw context
handles remain caller-lived. `wait()` observes completion; `query()` is
nonblocking. Managed retirement also drains a dropped result. Native Rust/C/C++
execution owners expose query/wait/close; close can activate and restore the
captured context. Runtime failure can leave partial output and drains submitted
work before reclamation. Budgets cover retained caller backings, native resource
control and device payload, excluding unmeasured driver/runtime-private memory.

The independent corpus compares pixels and parameter partials at `1e-10`
absolute. Ground partials use `2e-9*s + 2e-6*abs(reference)`, where `s` is the
sum of absolute correction slopes for that image row. This also checks rows
whose correction scales their derivatives close to zero. The independent
analytic tangent comparison includes the independently measured central-stencil
error. Host checks compare the complete generated payload. CUDA covariance
checks use an input-based rational interval enclosure of `H⁻¹ S H⁻ᵀ` for the
admitted derivative errors, plus `1e-6 + 5e-6*abs(reference)` for propagation
arithmetic. The enclosure uses no observed output; a determinant interval
containing zero cannot qualify that case. A separate rational calculation at
the reported linearization checks propagation itself. Small derivative errors
can amplify unevenly across covariance entries; the input-based enclosure
accounts for that amplification without a conditioning cutoff or repaired
covariance. Both LE90 and CE90 retain direct input-based comparisons at
`1e-6 + 3e-6*abs(reference)`, alongside conditional-Gaussian stage checks.
Status, order, shape and known-zero results are exact. These bounds qualify
the declared corpus and stencils, not arbitrary RPCs or difference steps.
They add no runtime admission cutoff. Forward differences from the reference
RPC model are compared with an independent forward stencil separately from the
central derivative/tangent comparison.

Coordinate conversion and ENU frame construction belong to cugeo-proj.
Physical sensor models and direct geolocation grids are separate contracts.

## Reference sources and qualification

The primary release sources below pin API shape and numerical decisions.
Hashes are SHA256 of the linked file bytes, not hashes of rendered pages.

| Release and file | SHA256 |
| --- | --- |
| [Rasterio 1.4.4 rpc.py](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/rpc.py) | `16afc9c3db1036b812257a2750ad81fc402635f54ca7721afd63415ea3732101` |
| [Rasterio 1.4.4 transform.py](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/transform.py) | `89ea586d4352e0b2c1a5afc0053f4b078b0ad58daf87e4f49ed6d1f31f3ec992` |
| [Rasterio 1.4.4 _transform.pyx](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_transform.pyx) | `8608e8411b66d8eef2d08ec83ab56ef30a183c57f79f19a62d9db349db98d998` |
| [Rasterio 1.4.4 warp.py](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/warp.py) | `cc01fcb6b3bf10cd508af8013c1fd9b5a452d88c2365b74b41cb03995d7fc8b1` |
| [Rasterio 1.4.4 _warp.pyx](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_warp.pyx) | `5271758c1d670f57bcb91f74211604d7f4c24197e4e0700f70fe4f334a9bbeb1` |
| [Rasterio 1.4.4 _base.pyx](https://github.com/rasterio/rasterio/blob/1.4.4/rasterio/_base.pyx) | `3b1c2c0b194635b9a6cae68f43dfc0ba61ccb8251e743df4ef938dbc48e082b9` |
| [GDAL 3.8.4 gdal_rpc.cpp](https://github.com/OSGeo/gdal/blob/v3.8.4/alg/gdal_rpc.cpp) | `d243aaf6c6d5bec83d6420878094c9d19e54a070e17c3bb19dadb04be66997bc` |
| [GDAL 3.8.4 gdaltransformer.cpp](https://github.com/OSGeo/gdal/blob/v3.8.4/alg/gdaltransformer.cpp) | `5e6768e9893daf1713e018741c02b3a1411c916eadd36a2d146b176385d1dbc9` |
| [GDAL 3.8.4 gdal_misc.cpp](https://github.com/OSGeo/gdal/blob/v3.8.4/gcore/gdal_misc.cpp) | `47d546e97b9d28b91055daac1326d91159bb9f8450a342d542505ead29945822` |
| [GDAL 3.8.4 geotiff.cpp](https://github.com/OSGeo/gdal/blob/v3.8.4/frmts/gtiff/geotiff.cpp) | `ee70d004e25db783f311fd8a7d0347b5fd430dd35e25370e5d8c8b8c734eb05e` |

`RPCTransformerBase`, `TransformerBase`, `RPCInverseTransformPoint`,
`GDALRPCGetHeightAtLongLat` and `GDALRPCGetDEMHeight` establish defaults,
broadcasting, inverse stopping and DEM behavior. Warp wrappers establish
mutual exclusion, option transport and exact suggested-output mapping.
Qualification records Rasterio's linked GDAL separately; a wheel linked to a
different GDAL cannot qualify the pinned numerical contract.

Metadata checks compare every named field, coefficient position and optional
error representation at the selected conversion boundary. Zero-preserving
`to_gdal()` and ordinary writer fixtures use explicit GDAL string metadata and
independent tag expectations; Rasterio's truthiness omission is not their
expected result. Check absence-to-`-1` encoding separately from known zero and
detached `None`. Direct-domain inverse fixtures retain the four
bound keys and their defaults rather than changing tolerance for a different seed.
Point fixtures compare both directions against
independent expected coordinates, including asymmetric/cubic coefficients,
heights, all offsets, integer boundaries, extrapolation and nonconvergence.
A round trip alone does not establish either direction. Fixtures declare
small coordinate tolerances in degrees/metres or residual pixels as
appropriate; integer indexes, shapes, statuses and unknown semantics stay
exact. The inverse stopping threshold is not the comparison tolerance.
Compare native point statuses separately from ordinary Python exceptions;
warning-only or silent nonfinite reference results do not define successful
cuGeo results. Combined-height fixtures select the general GDAL path and an
independent height model. The initial DEM line-clamp and raw-height corrections
need independent seed/terrain expectations and the controls above, including
pixel-only snaps whenever `h0!=0`, `s!=1` or `v!=0`. Check prepared reference
heights separately to detect double application of offset, scale or vertical
correction. Ordinary convergence cases unaffected by these reference defects
remain pinned GDAL comparisons. Correcting a seed alone does not establish
numerical parity or complete inverse qualification.

Pin independently expected grids and pixels separately. Grid fixtures retain
all six coefficients, dimensions, complete CRS/options and full finite-grid
center/corner comparisons using the suggested-output tolerances. Pixel
fixtures use independently chosen explicit grids as well as suggested grids,
with exact GDAL mapping, and retain complete arrays/status/validity under the
warp comparison rules. Rasterio's default approximate pixel mapper does not
establish exact-mapping parity. Include DEM interpolation/nodata/borders,
missing resources, vertical overrides and unsupported projection cases.

Merge-tier fixtures need no runtime reference installation. Their generators
execute the pinned offline references and record versions, loaded libraries,
source/resource hashes and any reference defect. Coefficient permutation,
missing half-pixel shifts and deliberately failed/missing reference comparisons
must fail qualification. On-demand CUDA qualification exercises real device
geometry/pixels, current/explicit streams, early release, budgets, partial
failure and sanitizers. Specialist adjustment/derivative/covariance checks
need independent analytic or finite-difference models and statistical-model
checks separately from RPC/GDAL comparisons. No host probe, contract text or
reference RPC model comparison establishes numerical CUDA parity or performance.

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Supported operations

cugeo-proj supports a reviewed set of coordinate operations. It is not a general
replacement for every pipeline that PROJ can construct.

## How selection works

When you call `Transformer.from_crs()`, PROJ resolves the source and target
coordinate reference systems. cugeo-proj then compares the selected operation,
parameters, direction, units, axes, and domain with
`registry/operations.json`.

The plan is created only when an exact executable profile matches. This avoids
three ambiguous behaviors:

- choosing a related projection with different parameters;
- dropping a datum or deformation step; or
- moving a CUDA request to the CPU without telling the caller.

For a three-dimensional pair, CUDA preparation lowers the operation PROJ
selects to a route of typed steps. Each projection step requires a registered
executable profile. Host preparation runs PROJ stages and can use one PROJ
stage when no typed route is available. A two-dimensional pair executes as a
projection plan when one runs the selected operation in `always_xy` order and
that operation serves every row, and otherwise as a route. CUDA route
preparation fails when a selected step has no native form. A missing grid or
epoch for a time-dependent operation also prevents preparation.

Execution requires equal source and target ordinate counts, two or three.
After a usable operation resolves, a pair with different counts has no
executor and `Transformer.from_crs()` raises `UnsupportedError`
(`CUGEO_PROJ_UNSUPPORTED`). For example, `EPSG:7912@2020.0` to `EPSG:32631`
has a three-dimensional source and a two-dimensional projected target. A
coordinate epoch does not change this requirement; execution neither drops
nor supplies a CRS ordinate.

### Host preparation storage

Rust callers can supply `PreparationOptions` through
`ResolutionRequest.preparation`, `Plan::from_crs`, `Plan::from_epsg`, and the
resolution's executor, projection-plan, host and retained-inverse preparation
methods. A positive cap includes the declared simultaneously retained input
and known first-party definitions, JSON fields, candidate and stage containers,
parsed grids, worker state and overlapping copies before allocation.
`memory_info()` returns the result's preparation history. The executor query
returns its facts alongside the executor classification and releases its trial
transforms before returning.

The C constructors, executor and CRS classification queries accept `memory_budget_bytes`,
`retained_input_bytes` and an optional `cugeo_proj_preparation_info` output.
Zero leaves the call unbounded. Initialize the output's `abi_size` before the
call. With a positive cap, `admitted=1` identifies valid retained facts;
`retained_bytes` includes the declared retained input, and `peak_bytes` also
includes temporary overlap. On refusal, `retained_bytes=SIZE_MAX` is
unadmitted and the attempted peak can exceed the cap. A cap refusal returns
`CUGEO_PROJ_RESOURCE_LIMIT` (13). Handle creation failures leave the output
handle null.

`cugeo_proj_transform_host` and `cugeo_proj_host_transform_3d` accept the same
scalar admission arguments for native status, failure, descriptor, partition,
logical block records and worker working storage. Refusal precedes coordinate, status and validity
writes. Successful execution facts retain only newly created worker storage
in addition to declared input; the caller retains those facts with the plan.
Numerical row failures keep their row statuses and NaNs.

Caller-preexisting immutable storage and captured shared spans are separate
from new owned copies. Opaque PROJ, libtiff, platform-thread and allocator
storage remains unknown. These facts bound known requested host storage;
they do not measure process memory, stack use or physical residency.

CUDA preparation decodes each selected grid on the host. Before committing
storage, it validates the grid's tile or strip layout and admits the decoded
samples and decode scratch together: first against a positive cap, which
returns `CUGEO_PROJ_RESOURCE_LIMIT`, then against the host memory available
to the process, the smaller of `MemAvailable` and the cgroup v2 headroom of
the process's group and its ancestors up to the mount root. A footprint
beyond that memory, a host allocation the allocator refuses, or memory facts
that cannot be read return `CUGEO_PROJ_INTERNAL_ERROR` (255) and leave the
process able to prepare later requests.

CUDA preparation and workspace constructors accept the same scalar admission
arguments. They admit native host records, copied route values, explanation
text and overlapping delegated device requests before growth. Their peak
includes that overlap; retained facts count host storage. Retained device
payload stays with the device resource and workspace, whose ownership and
stream contracts apply. Opaque driver/runtime storage remains unknown.

### Transverse Mercator algorithm

PROJ has two Transverse Mercator algorithms, Poder/Engsager and
Evenden/Snyder, and an `auto` choice between them. A `tmerc` or `utm` stage
names its algorithm with `+algo` or `+approx`. A stage that names none runs
the default of the PROJ context, `tmerc_default_algo` in `proj.ini`. The
exported pipeline is the same for every default. For example, EPSG:4326 to
EPSG:32631 at (6, 0) returns an easting 15.5 micrometres smaller with
`evenden_snyder` than with `poder_engsager`.

cugeo-proj implements Poder/Engsager only. When a plan, route, geocentric
profile or frame graph is created, cugeo-proj asks the PROJ context that
selected the operation for its default once. It then works out the algorithm
each Transverse Mercator stage runs, as PROJ does:

- A true `+approx` runs Evenden/Snyder, whatever `+algo` names. PROJ reads
  `+approx` as a boolean. It is true with no value, with an empty value, or
  with a value that starts with `t` or `T`. It is false with a value that
  starts with `f` or `F`. cugeo-proj refuses any other value as a missing
  capability.
- Otherwise `+algo` runs the algorithm it names.
- A stage without either runs the context default.
- `auto` runs Poder/Engsager when the latitude of origin is not 0, the scale
  factor differs from 1 by more than 0.01, or the ellipsoid's eccentricity
  squared exceeds 0.1. Otherwise it runs Evenden/Snyder
  near the central meridian, within 3 degrees of longitude for a forward
  projection, and Poder/Engsager elsewhere.
  EPSG:7777 therefore runs Poder/Engsager under `auto`, and UTM does not.

When any Transverse Mercator stage runs another algorithm, creation fails
with `UnsupportedError` (`CUGEO_PROJ_UNSUPPORTED`), a missing capability. The
message names the algorithm and whether the stage or the context default
chose it. cugeo-proj does not replace that algorithm with Poder/Engsager.
`explain()` reports each Transverse Mercator stage as `transverse_mercator`,
with `requested` (the algorithm the stage or the context names), `origin`
(`stage` or `context_default`) and `effective` (the algorithm PROJ runs). It
appears in the `stage_graph` of a plan, the projection steps of a route, and
the PROJ selection of the geocentric UTM profile and the Qatar frame graph.

A PROJ context created by `proj_context_create` copies the process's default
context, which keeps the first `PROJ_DATA` it reads. Set `PROJ_DATA` before
the first PROJ call of a process to choose its `proj.ini`.

## Coordinate acceptance and numerical agreement

For a selected supported operation, the coordinate contract requires the same
acceptance, failures and results as the runtime PROJ algorithm. Under this
contract, computational checks must come from that algorithm rather than nominal
CRS areas of use or sampled validation coverage. The narrower implementation
bounds described below are capability gaps against this contract.

Operation selection is separate: a fixed UTM plan keeps its selected zone and hemisphere.
cugeo-proj does not switch zones or fall back to CPU execution for a CUDA request.

Successful rows must agree with PROJ within a maximum horizontal error of
`1e-6` metre, except fixed WGS84 UTM forward rows whose PROJ northing exceeds
`1e8` metres, as the next paragraph states. This measures numerical agreement
with PROJ, separately from geodetic accuracy and projection distortion.
Sampling establishes evidence for the tested rows; it does not authorize
successful results with a weaker error contract. No option relaxes this
numerical requirement. The default CUDA implementations are marked
`implemented-unqualified` in the
[compatibility matrix](compatibility.md#projection-compatibility). That label
describes release qualification of artifacts and runtime lanes; it does not
relax the numerical requirement or certify that current results meet it.

Fixed WGS84 UTM has one reference rounding divergence. PROJ takes sine and
cosine from the host libm, which does not round every value correctly. More
than 60 degrees from the central meridian and within about 30 degrees of the
equator, the CUDA forward path rounds them correctly except within about
`2^-59` relative of a rounding midpoint; elsewhere, it uses values within
1.5 ulp, which move coordinates by less than `5e-8` metre. Far off-zone
forward rows near the equator, about 87 to 93 degrees from the central
meridian, magnify a one-ulp difference in one of those values past a
micrometre. Where PROJ's northing `|y|` exceeds `1e8` metres, these rows agree
with PROJ within the larger of `1e-6` metre and `2^-47 * |y|` metres; the
largest observed difference is `5.6e-15 * |y|`. Row statuses still match PROJ
exactly, and rows with `|y|` at most `1e8` metres keep the `1e-6` metre bound.

GRS 1980 UTM runs the same CUDA implementation and keeps the `1e-6` metre
bound on every successful row. CUDA execution returns `OUT_OF_DOMAIN` with
cause `OUTSIDE_IMPLEMENTATION_LIMITS` for a GRS 1980 UTM forward row whose
computed northing `|y|` exceeds `1e8` metres; host execution returns PROJ's
result for it. Sampled rows beyond that northing differed from PROJ by up to
`3.4e-6` metres.

Null rows have status `NULL_INPUT` and a cleared output validity bit.
Other rows have their output validity bit set, including failed rows. Nonfinite input has
status `INVALID_INPUT`. Every failed row returns quiet-NaN coordinates.
PROJ's `PROJ_ERR_COORD_TRANSFM_INVALID_COORD` and
`PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN` errors map to row status
`OUT_OF_DOMAIN` with cause `OUTSIDE_OPERATION_DOMAIN`. A row that PROJ may
answer and cugeo-proj does not also has status `OUT_OF_DOMAIN`, with cause
`OUTSIDE_IMPLEMENTATION_LIMITS`. Each check reports its own cause, so one
projection can report both:

- A check that holds PROJ's own test reports `OUTSIDE_OPERATION_DOMAIN` for
  the rows that test rejects. Examples are the forward input preparation (a
  latitude beyond a pole, a longitude beyond 10 radians), the orthographic,
  gnomonic and azimuthal equidistant horizon and antipode tests, their
  inverse radii, the geostationary visibility test and inverse ray, the
  Lambert azimuthal equal-area antipode, the Lambert conformal conic
  opposite pole and the transverse Mercator easting test. A row outside a
  bounded Transverse Mercator profile's longitude or latitude box, such as
  EPSG:7777's, is classified by that test: past the corrected
  normalized easting limit by more than 1e-12 it is
  `OUTSIDE_OPERATION_DOMAIN`, as PROJ rejects it; otherwise PROJ answers
  it, or the arithmetic cannot decide, and it is
  `OUTSIDE_IMPLEMENTATION_LIMITS`.
- Every other check reports `OUTSIDE_IMPLEMENTATION_LIMITS`: a registered
  bound narrower than PROJ's, such as Web Mercator's latitude bound, a
  qualification band, an inverse outline, the region a prepared operation
  choice supports, and the arithmetic guards of the oblique Mercator,
  Krovak, oblique stereographic and polar stereographic rows.
- When PROJ has several operations for an unpinned pair, it retries a row
  that its pick fails. It tries up to two more picks among the operations
  whose areas hold the row, then its last resort, the first operation in its
  list that uses no grid. A row that cugeo-proj's operation fails with an
  operation-domain or grid cause keeps that cause only when every operation
  of that retry is prepared and fails the row with such a cause too. When
  one is not prepared, transforms the row or fails it otherwise, the cause is
  `OUTSIDE_IMPLEMENTATION_LIMITS`. A row that no operation's area holds ran
  the last resort, which PROJ does not retry, and keeps its cause. With a
  per-row choice, host and CUDA execution run the retry's prepared operations
  to classify the row only, when causes are requested; its status and
  coordinates stay those of its pick. A pair that runs one selected
  operation prepares no other, so its rows keep their cause only when no
  other operation's area holds them and the selected one is the last resort.
  Such a pair executes as a route, not a projection plan.
- The Helmert, geocentric and frame operations report
  `OUTSIDE_OPERATION_DOMAIN` for their own bounds.

In projection plans and routes, host and CUDA input checks for a forward general
Transverse Mercator stage snap derived geographic coordinates onto its raw-degree
longitude and latitude box when the deviation is at most
`64 * 2^-52 * max(1, |lower|, |upper|)` degrees per axis. This covers projection
handoffs and degree/radian conversions. Coordinates inside the box stay unchanged;
longitudes do not wrap. Direct unconverted degree inputs use exact bounds. The
frame operation uses exact bounds for its Helmert-derived target input.

Host and CUDA execution apply the same input bounds and retry with the same
causes. Host execution runs PROJ on the rows inside cugeo-proj's input
bounds, so a row beyond a projection's inverse outline, or one that a CUDA
arithmetic guard fails, reports PROJ's own outcome on the host, where CUDA
execution reports `OUTSIDE_IMPLEMENTATION_LIMITS`. Robinson and ellipsoidal
sinusoidal inverses state PROJ's test past their outlines.
An implementation that cannot meet the numerical contract for a
PROJ-evaluable row has a capability gap, not evidence that the row is
mathematically invalid.

Several implementations apply narrower registry bounds on both host and
CUDA execution, returning `OUT_OF_DOMAIN` with cause
`OUTSIDE_IMPLEMENTATION_LIMITS` for rows PROJ evaluates. Restricted
profiles in the registry have these capability gaps. A selectable profile or a successful
build does not establish agreement over PROJ's complete computational domain.

`capabilities()["coordinate_contract"]` exposes the required acceptance policy,
including normalization, boundary tolerances and failure classifications. The
registry records execution restrictions under `implementation_limits`,
with `reference_equivalence` set to `not-established`, or explicit `null` when
there are no additional implementation bounds. These restrictions do
not define PROJ's computational domain. Optional `area_of_use` metadata describes
the CRS region; `oracle_corpora`, `qualification_cases` and optional
`validation_sample_bounds` describe validation samples. Neither supplies computational admission rules. Coordinate-operation
profiles, including Helmert and geocentric compositions, store their existing
execution bounds in `implementation_limits.bounds` with the same explicit
`not-established` reference equivalence. Those bounds are capability limitations;
their numbers do not establish CRS areas of use or PROJ computational limits.

`explain()["implementation_limits"]["parameters"]` reports the selected plan's
applied bounds when present. For fixed WGS84 UTM, `implementation_limits` is
`null`; the selected algorithm performs its own computational checks.
`stage_implementation_limits` reports implementation bounds for each projection
stage. `area_of_use` and `stage_area_of_use` report optional CRS metadata
separately, without adding execution bounds. The explanation also includes
`coordinate_contract`; its
`numerical_tolerance_metres` comes from that contract. A numerical inability
requires `NUMERICAL_FAILURE`, distinct from mathematical-domain rejection.
The narrower-bound `OUT_OF_DOMAIN` refusals described above are capability
gaps against this requirement as well as against PROJ acceptance.

## Rectangle domain queries

Before sampling a rectangle for a coordinate envelope, call
`cugeo_proj_host_transform_certify_rectangle` on the prepared host executor.
Rust exposes `HostTransform::certify_rectangle([min_first, min_second,
max_first, max_second])`; C++ exposes `cugeo::proj::certify_rectangle` for a
borrowed native host executor and the same four bounds. The bounds use that
executor's input axes and units. Native EPSG:4326 order is latitude/longitude;
`always_xy` order is longitude/latitude.

Success certifies mathematical definition and continuity on the entire closed
rectangle, including its interior and mathematical intermediate stages. It
also checks retained implementation, domain and selection restrictions. Points and lines are
valid rectangles. The query returns no envelope, transforms no rows, calls
no CUDA API and selects no operation. The executor retains its metadata
after its source resolution is released; a borrowed executor must remain
live through the query. Calls sharing the executor require serialization.

The implemented proof covers selected `noop`, regular WGS84 UTM and spherical
Web Mercator stages, with their unit conversions and axis swaps. Every stage
must have a proved enclosure. Geographic longitude stays in [-180,180]
degrees, or the corresponding declared angular units, and latitude excludes
both poles. Selection-region containment must also be proved. Unknown CRS
charts, unproved stages and per-row operation choices return
`UNSUPPORTED` (2), even when sampled coordinates are finite. Conservative
enclosures can refuse a mathematically valid rectangle. Nonfinite or
reversed bounds and three-dimensional executors return `INVALID_ARGUMENT`
(1). A certificate does not replace coordinate row-status checks or supply
a numerical-accuracy qualification, and numerical coordinate execution can
still fail. [Rectangle certification](rectangle-certification.md) explains
the proof and its separation from coordinate validation.

## Two-dimensional datum and projection routes

A two-dimensional route runs the selected PROJ pipeline step by step on the
GPU: unit conversions, axis swaps, the Cartesian and Helmert steps of a datum
shift with the height saved and restored around them, and projection steps.

- A projection step runs only when it matches a registered profile exactly,
  such as `grs80-utm` or `epsg-28992-amersfoort-projection-stage`. A row
  outside that profile's implementation limits fails with `OUT_OF_DOMAIN` and
  failure cause outside the operation domain, even where PROJ would return a
  value. Host execution applies the same domain checks.
- A null transformation (`+proj=noop`), such as NAD83 to WGS 84 (1), runs as
  the identity.
- Rows enter the pipeline with a height of 0, as in PROJ, and leave without
  one.
- PROJ picks an operation for each point. At a point, PROJ takes the first
  usable candidate whose area of use contains it, offshore or not, and
  switches to a later one that is strictly more accurate, or equally
  accurate with a smaller area, unless the later one's area is offshore.
  PROJ tests a point against each area placed in the source CRS, and for a
  geographic source in degrees also at its normalized longitude. To
  normalize, PROJ adds 360 to a longitude below -180 or subtracts 360 from
  one above 180. If the result `r` is still outside [-180, 180], PROJ
  replaces it with `fmod(r + 180, 360) - 180`, whose remainder keeps the
  sign of `r + 180`. A longitude above 180 therefore lands in [-180, 180],
  but one below -540 lands in (-540, -180]: PROJ tests -877 at -517.
  Resolution evaluates that choice over the checked region: the selected
  candidate's area of use in the source CRS, narrowed by
  `area_of_interest`.
  - When PROJ picks one candidate throughout the region, that candidate
    runs, and a row outside the region fails with `OUT_OF_DOMAIN` and
    failure cause outside the operation domain, on the host and on CUDA.
    `explain()` states the region as `pick_region`, in each axis order.
  - When PROJ picks more than one candidate in the region, each row runs
    the candidate PROJ picks for it, on the host and on CUDA. The checked
    region is then the `area_of_interest`, or every row without one.
    `explain()` lists PROJ's list of usable entries and the candidates
    that rows run as `row_choice`.
  - A row that lies in no candidate's area runs PROJ's first candidate that
    uses no grid, as PROJ does. When every candidate uses a grid, PROJ
    returns no coordinate for the row, with
    `PROJ_ERR_COORD_TRANSFM_NO_OPERATION`; the row fails with
    `OUT_OF_DOMAIN` and failure cause outside the operation domain.
  - PROJ retries a point whose operation fails with its next pick, at most
    twice, and then with that first candidate without a grid. cugeo-proj
    does not retry: the row keeps its failure. A projection step fails rows
    outside its profile's limits that PROJ transforms, and a retry there
    would return another operation's coordinate.
  - The rows whose pick fails only PROJ's own check that an input longitude
    lies within 10 radians (about 573 degrees), which cugeo-proj mirrors,
    are a gap in parity with PROJ. PROJ retries such a row and returns its
    next pick's coordinate; cugeo-proj fails it with `OUT_OF_DOMAIN` and
    failure cause outside the operation domain. For example, from WGS 84 to
    NAD83 at longitude 894.8417 and latitude 54.293, PROJ picks the inverse
    of NAD83 to WGS 84 (2) through the normalized longitude 174.84, that
    operation rejects the longitude, and PROJ returns its ballpark
    coordinate.
  - Creation fails with `UnsupportedError` (`CUGEO_PROJ_UNSUPPORTED`) when
    PROJ picks, for some row, a candidate that uses a grid, or when the
    candidates rows run take different coordinate epochs. Pass an
    `area_of_interest` in which PROJ picks one candidate, or pin one with
    `operation`. A pinned operation serves every row, as in PROJ.
  - A resolution with a row choice has no record: `to_record()` fails with
    `UnsupportedError`, because a record pins one operation.

  For example:
  - S-JTSK (EPSG:5513, EPSG:5514) to WGS 84 runs S-JTSK to WGS 84 (3),
    accurate to 6 m, and the 1 m candidates for Czechia and Slovakia where
    PROJ picks them. With an area of interest inside Czechia, PROJ picks one
    1 m candidate, and points in Slovakia fail with `OUT_OF_DOMAIN`. Points
    on the north and east edges of the area of use lie outside the Krovak
    profile's limits after the datum shift, and fail with `OUT_OF_DOMAIN`.
  - WGS 84 to NAD83 (EPSG:4326, EPSG:4269) runs the inverse of each of
    these operations where PROJ picks it:
    - NAD83 to WGS 84 (3) in its area around Hawaii (latitude 15.56 to
      25.58, longitude -163.74 to -151.27). It is as accurate as (1), 4 m,
      and its area is smaller.
    - NAD83 to WGS 84 (1) in the rest of its area, North America from
      longitude -172.54 to -47.74 and latitude 23.81 to 86.46.
    - NAD83 to WGS 84 (2), accurate to 8 m, on the Aleutian Islands west of
      longitude -172.54, as at longitude 179.9 and latitude 52.
    - PROJ's ballpark geographic offset, the identity, everywhere else, as
      at longitude 0 and latitude 0.

    An area of interest over the conterminous United States runs (1). One
    inside the area of (3) runs (3), and rows outside the area of interest
    fail with `OUT_OF_DOMAIN`.
  - WGS 84 to Nakhl-e Ghanem (EPSG:4326, EPSG:4693) runs Nakhl-e Ghanem to
    WGS 84 (6) inside its 17 km area only.
  - A projection plan does not check the region or choose per row, so such
    a pair executes as a route.
- A pair whose selected operation needs a grid that is absent from the
  resource directory never selects it. Pinning that operation fails at
  creation with `MissingResourceError` (`CUGEO_PROJ_MISSING_RESOURCE`).

The same registry drives planning, generated documentation, tests, and
capability output. Applications should not maintain a second support table.

## Discover support

In Python:

```python
from cugeo.proj import capabilities

catalog = capabilities()
```

For a specific pair, create a plan and inspect it:

```python
from cugeo.proj import Transformer

transformer = Transformer.from_crs("EPSG:4326", "EPSG:32631")
print(transformer.explain())
transformer.close()
```

The generated [capability reference](capabilities.md) is useful for browsing,
but `registry/operations.json` is canonical.

## What is covered

The registry contains projection profiles and registered Helmert, geocentric
and frame operations. The [generated capability reference](capabilities.md)
lists them. Each profile states its supported directions, implementation limits,
dimensions, units, row statuses, backend and qualification state.

WGS 84 Universal Transverse Mercator (UTM) support covers northern zones
EPSG:32601 through EPSG:32660 and southern zones EPSG:32701 through
EPSG:32760. The selected runtime PROJ algorithm defines acceptance, longitude
normalization and boundary tolerance. Execution accepts off-zone and opposite
nominal-hemisphere coordinates where that algorithm succeeds. Inverse execution
does not snap coordinates onto nominal zone or latitude boundaries.
For example, inverse EPSG:32617 at (199980 m, 3100020 m) returns finite
longitude and latitude through host, public CUDA, the experimental C++ device
API and the Rust SIMT adapter. An ordinary arithmetic strategy and a wider strategy share the same row
contract; strategy eligibility does not reject coordinates. Validation samples
and CRS areas of use do not restrict execution.

The CUDA implementation resolves fixed UTM arithmetic at preparation or
descriptor export. When the loaded PROJ matches no unique implemented arithmetic
model, these calls report a missing capability instead of selecting arbitrary
arithmetic. This unresolved implementation gap grants no support, tolerance or
coordinate-admission exception. Host projection plans execute selected PROJ
directly and do not require a CUDA arithmetic model.

At the π + 1e-12 radian longitude wrap threshold, floating-point rounding can
select equivalent longitudes that differ by 360°. This ambiguity is permitted
only within four fp64 steps at 180° (about 1.14e-13°) of either representation
of that threshold. The one-micrometre maximum physical horizontal error still
applies. Outside this narrow band, longitude representation must match the
selected runtime's normalization.

GRS 1980 UTM zones, such as NAD83 EPSG:26901 through EPSG:26923, ETRS89
EPSG:25832 and SWEREF99 TM EPSG:3006, follow the same selected runtime PROJ
acceptance, longitude normalization and boundary rules as WGS 84 UTM, in every
zone and hemisphere a selected stage names. EPSG:25832 transforms Berlin
(13.4° E), and EPSG:3006 transforms Göteborg (11.97° E) and Kiruna (20.2° E),
as PROJ does. Their one capability gap is the CUDA forward northing bound in
[Coordinate acceptance](#coordinate-acceptance-and-numerical-agreement). The
experimental device descriptor, UTM convergence and the Rust SIMT adapter
cover WGS 84 UTM only. Other families use narrow named profiles rather than
broad method-level promises.

Some registry entries are deliberately unsupported. They remain in the catalog
so callers get a clear answer instead of a close substitute.

## Qualification language

These terms have distinct meanings in this repository:

- **Implemented** means code and a selectable profile exist.
- **Tested** means a named check ran on a named environment.
- **Qualified** means the exact artifact and runtime lane have matching
  numerical evidence.
- **Released** means a package was deliberately published.

A successful build does not qualify a new GPU, CUDA version, or compiled
artifact. See [Compatibility](compatibility.md) for the currently exercised
lanes.

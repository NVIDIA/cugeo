<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python query API

The experimental `cugeo.geometry` module executes PostGIS-style SQL over local
file sources and collects deferred dataframe projections using cuGeo's Rust
planner and native cuDF backend. See the
[installation guide](../../../docs/site/guide/how-to/install-geometry-for-the-interface-you-use.md)
and [first spatial join tutorial](../../../docs/site/guide/tutorial/find-the-buildings-with-the-most-nearby-taxi-pickups.md).

Importing `cugeo.geometry` and constructing file-source descriptions do not
initialize CUDA. Registration and query execution require an NVIDIA GPU and
the native libraries.

## Eager file input

```text
cugeo.geometry.read_file(path, *, columns=None, geometry=None, active_geometry=None,
                         format=None, options=None, session=None) -> GeoDataFrame
```

`read_file` reads immediately. Source declarations identify geometry columns;
Binary columns alone imply no geometry. A text `geometry` selects a declared
column or declares an untyped WKB column. A mapping to `"wkb"`/`"ewkb"` declares
encoded columns and must agree with authoritative metadata. Source CRS stays
per column; coordinates are unchanged.

`active_geometry` selects a declared geometry. Otherwise the source primary,
or its sole geometry, is active; missing or ambiguous geometry raises
`ValueError`. `columns` projects unique exact source names and automatically
retains the active geometry. With no projection all columns are read, including
other declared geometries. Unsupported valid profiles raise classified
`QueryError` capability refusals.

The result has a fresh cuDF RangeIndex in reader occurrence order. Feature IDs
remain attributes, including duplicates. Immutable native storage stays valid
after the source or Session is released; computations require the original
open Session. An omitted Session uses the default owner. The
[eager tutorial](../../../docs/site/guide/tutorial/assign-locations-to-districts-with-dataframes.md#join-and-inspect-the-assignments)
shows a complete query; the [I/O guide](../../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md)
owns formats, reader options and errors.

## File sources

```text
cugeo.geometry.table_from_file(path, *, format=None, options=None) -> cugeo.geometry.Table
```

Returns an immutable source description without opening the file.

| Argument | Behavior |
| --- | --- |
| `path` | A nonempty text path or text `os.PathLike`, such as `pathlib.Path`. Embedded NUL characters are rejected. |
| `format` | An optional reader name: `"parquet"`, `"shapefile"`, `"flatgeobuf"`, `"filegdb"`, `"geopackage"`, `"kml"`, `"osm_pbf"`, `"csv"`, `"geojson"` or `"geojsonseq"`. Omit it to select the reader by extension. Use it for a file with an unconventional extension. |
| `options` | A mapping of reader options with string keys and JSON-compatible values. Values are copied at construction. |

The returned `Table` exposes `path`, `format`, and `options`. Each access to
`options` returns a fresh copy.

Without `format`, `.shp` selects the Shapefile reader, `.fgb` FlatGeobuf,
`.gdb` FileGDB, `.gpkg` GeoPackage, `.kml` KML, `.osm.pbf` OSM PBF, `.csv` CSV, the GeoJSON suffixes below select their document reader, and
`.parquet`, a path without an extension or a directory selects Parquet (a dataset
directory of top-level `.parquet` files). `.gdb` is recognized before this
directory rule. File contents are never inspected.

These invalid reader descriptions raise `cugeo.geometry.QueryError` when a
query binds the source. The
[Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md)
gives the refusal class for the planner's source failures:

- an unknown `format` name;
- an option the selected reader does not support.

Any other extension raises `cugeo.geometry.QueryError` with no refusal class:
name the reader with `format`.

Reader selection and option validation live in Rust. New readers use this entry
point without adding format dispatch to Python.

GeoJSON FeatureCollections (`.geojson`, `.json`) and Feature sequences
(`.geojsonl`, `.geojsons`, `.ndjson`) are queryable. Properties and optional
Feature IDs become columns. Select the typed `geometry` column directly;
`ST_GeomFromWKB(geometry)` preserves the same geometry and source facts.
GeoJSON uses OGC:CRS84 (SRID 4326), with longitude/latitude coordinates and
planar operations in degrees. NULL geometry remains NULL, and supported
EMPTY geometry remains EMPTY. Missing or malformed documents raise a native
I/O error. See [Input formats](../../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md)
for property typing and geometry restrictions.

## FileGDB layers

Declare the exact logical layer with `table_from_file("project.gdb",
options={"layer": "Points"})`, or add `format="filegdb"` for a directory with
another suffix. A layer in a feature dataset uses its exact catalog name.
Missing or empty layer declarations fail when the query binds the source.

Ordinary version 3 spatial and nonspatial tables are queryable. Select the
Geometry column directly or use `ST_GeomFromWKB` as an identity. ObjectIDs keep
their original values, including gaps after deleted rows; NULL and typed EMPTY
geometry remain distinct. See [Input formats](../../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md#file-and-layer-lookup)
for scalar typing, datetime precision, CRS and unsupported storage.

## GeoPackage layers

Use `table_from_file("survey.gpkg", options={"layer": "features"})` for an
exact feature-table name. The suffix selects the reader; another suffix
needs `format="geopackage"`. Select the source's named Geometry column
directly, with XY Point, LineString, Polygon and multipart NULL/EMPTY values.
Typed attributes, projection, repeated queries and zero-row results use the
ordinary file-source interfaces.

Keep the database quiescent and free of SQLite sidecars. The SRS catalog's
EPSG authority supplies the geometry SRID independently of its local SRS ID;
undefined CRS uses SRID 0. See [GeoPackage feature layers](../../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md#file-and-layer-lookup)
for scalar types, CRS limitations, capability refusals and file-change guards.

## KML layers

Use `table_from_file("survey.kml", options={"layer": "Sites"})` to select an
exact LIBKML logical layer. Omit `layer` only for a file with one layer. The
source exposes `id`, `Name`, `description`, scalar ExtendedData and typed
`geometry` in SRID 4326, with longitude/latitude and optional altitude
preserved. Select geometry directly or through the identity
`ST_GeomFromWKB(geometry)`. Collection and non-XY execution retain the shared
capability boundaries; ordinary-only projections avoid geometry decoding.
See [KML layers and fields](../../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md#file-and-layer-lookup)
for layer naming, scalar typing, NULL/EMPTY and namespace behavior.

## OpenStreetMap PBF layers

Use `table_from_file("map.osm.pbf", options={"layer": "lines"})`. The exact
layer is required: `points`, `lines`, `multilinestrings`, `multipolygons` or
`other_relations`. Plain `.pbf` and other suffixes require `format="osm_pbf"`.
The first four layers expose source-owned XY Geometry in longitude/latitude
degrees, SRID 4326. Select it directly or through `ST_GeomFromWKB`.
`other_relations` supports ordinary attributes; collection geometry demand
refuses with `missing_capability`. IDs are exact signed decimal text, promoted
attributes are nullable text, and `lines.z_order` is Int32. See
[OpenStreetMap PBF layers](../../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md#file-and-layer-lookup)
for dependencies, malformed geometry, codecs and default osmconf behavior.

## CSV geometry mappings

Declare how CSV rows produce geometry in `options`. The file needs a header
row, and column names match that header exactly:

```python
import cugeo.geometry as geo

points = geo.table_from_file("points.csv", options={
    "geometry": {"type": "point_xy", "x": "X", "y": "Y"},
    "srid": 4326,
})
```

| `geometry` object | Geometry values |
| --- | --- |
| `{"type": "none"}` | Ordinary columns only; no geometry column. |
| `{"type": "point_xy", "x": "X", "y": "Y"}` | A Point from two distinct nonempty column names; either NULL ordinate produces NULL geometry. |
| `{"type": "wkt", "column": "shape"}` | WKT/EWKT text; NULL remains NULL and typed EMPTY values retain their members. |
| `{"type": "hex_wkb", "column": "hex"}` | Hexadecimal WKB/EWKB text with the same NULL and EMPTY behavior. |

`srid` defaults to 0 and accepts integers from 0 through 999999. It labels
coordinates without transforming them. An embedded EWKT/EWKB SRID must agree
with it, except that over SRID-0 binary `geometry`,
`ST_GeomFromWKB(geometry, srid)` with a literal SRID overrides the declared
and encoded SRIDs. Geometry-free sources require SRID 0. `delimiter` defaults to `","`;
it accepts one non-space printable ASCII character other than `"`, or tab.
The quote character is `"`.

With SRID 0, use `ST_GeomFromWKB(geometry)` to build the declared geometry;
there are no raw geometry bytes to select. A nonzero SRID exposes typed
`geometry`, selectable directly or through the same identity spelling.
Declared axis sets may include XYZ without blocking supported XY operations.
The reader rejects actual unsupported Z/M geometry when it is demanded;
attribute-only queries avoid that geometry decode.

Rust validates options when a query binds the source. Missing or malformed
recognized mappings raise `QueryError` with no refusal class, stage
`source_binding`, layer `planner` and no native status. Unknown outer or
geometry keys have refusal class `missing_capability`. Construction stays
lazy and snapshots nested options. See [Input formats](../../../docs/site/guide/reference/file-formats-layers-and-coordinate-metadata.md)
for source errors and [Query your own files](../../../docs/site/guide/how-to/query-your-own-map-layers.md#inspect-a-csv-layer)
for a complete example.

## Eager container contract

[Assign locations to districts with dataframes](../../../docs/site/guide/tutorial/assign-locations-to-districts-with-dataframes.md)
shows installation and a complete eager query.

The eager interface composes public cuDF attributes and indexes with immutable
geometry owned by the shared native execution layer. The constructor is
`GeoDataFrame.from_arrow(obj, *, geometry, active_geometry=None, index=None,
session=None)`. `geometry` uses the Arrow registration's explicit WKB/EWKB
column declarations or native GeoArrow metadata. Each geometry column contains
XY Point, LineString, Polygon and MultiPolygon values, including mixtures,
NULL and EMPTY. In a column containing LineString, every MultiPolygon row must
be EMPTY. Point/Polygon/MultiPolygon mixtures accept nonempty MultiPolygon.
Each geometry column retains its source CRS declaration. Polygonal values retain
their family, parts, rings and EMPTY members; selection does not promote or
explode them. Other dimension and family profiles follow the shared classified
failure contracts. Column labels are unique text.

`frame.crs` describes the active geometry; `series.crs` describes that column.
A known uniform authority or full definition is an immutable `cugeo.proj.CRS`,
including its declared axes. CRS84 and EPSG:4326 remain distinct. Absent and
unknown declarations both present as `None`, with their distinct canonical
states retained in schema metadata, including zero-row and all-NULL columns.
Selection and explicit Arrow/GeoPandas exports preserve these facts. Opaque
and per-value declarations receive a classified capability refusal.
Eager construction also refuses an explicit known source declaration without an admitted
native PostGIS integer SRID, including zero-row and all-NULL inputs.
CRS inspection exports no coordinates. Reading a labelled source changes no
coordinate: area remains in squared coordinate units and distance in coordinate
units. Existing numeric-operation admission still applies; a CRS label adds
neither reprojection nor geodesic computation.

The active geometry defaults to the sole or first declared geometry.
`active_geometry` selects a declared column explicitly. `index=None` creates a
RangeIndex; a supplied public cuDF Index has matching length and homogeneous
integer or string labels. Duplicate index labels denote separate occurrences.
Mutable Arrow input buffers and supplied indexes are snapshotted. Result
registration retains immutable Result storage; its copy argument has no effect.
A device Result
supplies its schema and row count without downloading geometry or populating
the caller's full host cache. Attributes cuDF can preserve use device export;
other admitted attributes use an attribute-only host conversion. Geometry
uses the registered source's native storage. Native gathers retain occurrence
order without a geometry encode/decode cycle. Explicit host export uses native
Point/Polygon layouts and member-preserving EWKB for lines, multipart or mixed
columns, avoiding the qualified host consumer's unsafe native
multipart layout. Exports remain readable after source or Session release;
new computation requires the original live Session. Omitted `session`
uses the existing default Session.

Selection from a RangeIndex returns a derived range for an arithmetic progression,
the original range for an identity selection, and an explicit index for repeated
or nonuniform occurrences. An empty result from a nonempty source has a canonical
empty range; an empty frame keeps its range, while an empty Series mask or
`dropna` returns a canonical empty range. Near signed 64-bit
limits, pandas 3.0.3 can overflow a computed range stop and return an empty
index for selected rows. cuGeo computes the stop with integer arithmetic and
retains the selected labels.

| Operation | Result and row contract |
| --- | --- |
| `frame[label]` | A GeoSeries for geometry; an independent public cuDF Series for an attribute. |
| `frame[list_of_labels]` | A geometry frame if any geometry remains, otherwise an independent public cuDF DataFrame. Column order follows the selection. |
| `frame.geometry` | The active GeoSeries. Removing its column leaves no active geometry. |
| `frame.set_geometry(label)` | A new frame selecting a declared geometry. |
| `frame.set_crs(...)`, `series.set_crs(...)` | Assign, override or clear the selected CRS without changing coordinates. Return a separate wrapper, or update and return the receiver with `inplace=True`. |
| `frame[mask]` | A public cuDF Boolean Series mask must have exactly the frame's index occurrences in order. False and missing entries discard rows. |
| `frame.take(positions)` | Public cuDF validates and selects positions, preserving order, repetitions and every geometry column. |
| `series.isna()`, `series.isnull()` | Public cuDF nonnullable bool Series: NULL is True, present EMPTY is False. Preserve exact ordered index occurrences, index dtype/name and displayed Series name, including zero rows. Requires the original live Session. |
| `series.notna()`, `series.notnull()` | Complement of `isna()` with the same container, index, name and Session contract; present EMPTY is True. |
| `frame.dropna(...)`, `series.dropna(...)` | New immutable containers retaining the selected occurrences, all visible columns and active geometry. |
| `frame.drop_duplicates(...)`, `series.drop_duplicates(...)` | New immutable containers selecting duplicate classes with exact WKB geometry equality and the pinned attribute comparison. |
| `series.geom_type`, `frame.geom_type` | Unnamed public cuDF Series: `Point`, `Polygon` or `MultiPolygon`, including typed EMPTY. Dtype is `str` with any present value, otherwise `object`. NULL stays missing. Preserve index dtype, name and ordered occurrences, including zero rows. Frames use active geometry. |
| `series.count_coordinates()`, `frame.count_coordinates()` | Unnamed public cuDF nonnullable int32 Series counting every stored coordinate, including closing ring vertices, holes and all parts. NULL and EMPTY give zero. Preserve index dtype, name and ordered occurrences, including zero rows. Frames use active geometry. |
| `series.total_bounds`, `frame.total_bounds` | Host NumPy float64 ndarray of shape `(4,)`: `minx,miny,maxx,maxy`. Reduce native bounds with public cuDF and copy the four reduced values together once. Ignore NULL/EMPTY; zero/all-NULL/all-EMPTY give four NaNs. No CRS warning or transformation. Frames use active geometry. |
| `series.bounds` | Public cuDF DataFrame with `minx,miny,maxx,maxy` float64 columns and an unnamed column index. Preserve receiver occurrences/index/name; NULL/EMPTY give four NaNs. Polygon bounds use shells and every multipart member in source-coordinate units, without a transform or CRS warning. |
| `series.length` | Unnamed public cuDF float64 Series in planar source-coordinate units. Point/EMPTY are zero, NULL is NaN; LineString sums its segment lengths and Polygon/MultiPolygon sum every shell, hole and part, including structurally admitted degenerate rings. Preserve occurrence index/name. Geographic CRS emits `UserWarning` even for zero rows; projected or absent CRS does not warn. No reprojection or geodesic conversion. |
| `series.is_empty`, `frame.is_empty` | Unnamed public cuDF nonnullable bool Series: present EMPTY is True; NULL and nonempty geometry are False. Preserve index dtype, name and ordered occurrences, including zero rows. Frames use active geometry and raise AttributeError when it is absent. Requires the original live Session. Native SQL retains nullable IsEmpty behavior. |
| `series.area` | Unnamed public cuDF float64 Series with the input occurrence index and index name; missing geometry is IEEE NaN and EMPTY is zero. |
| `series.centroid`, `frame.centroid` | Unnamed retained XY Point GeoSeries of planar centroids. Frames use active geometry. Preserve occurrence index/name and full source CRS; NULL stays NULL and every EMPTY gives Point EMPTY. Geographic CRS emits `UserWarning`, including zero rows. No transformation. Coordinates follow the SDK [CENTROID](../../../backends/cuda/contracts/geometry-functions.md) tolerance against the exact centroid, except for a polygon with a self-intersecting ring, whose centroid is computed but not held to it. |
| `series.envelope`, `frame.envelope` | Read-only property returning an unnamed retained GeoSeries of planar XY boxes. Frames use active geometry; explicit secondary-series access uses that column. Preserve occurrence order, index dtype/name and full selected source CRS. Collapsed boxes yield Point or two-vertex LineString; other nonempty boxes yield Polygon. NULL stays NULL; EMPTY retains its family and member structure. Shells determine polygonal extrema; holes do not widen them. Copied extrema compare exactly with numeric zero equality; ring start and winding are unspecified. Nonfinite Points remain a classified capability gap. No geographic warning or transformation. Requires the original live Session, including zero rows; completed output stays exportable after source release and Session close. |
| `series.intersects(other, align=None)` | Unnamed public cuDF nonnullable Boolean Series; NULL, EMPTY and missing partners give False. A Shapely Point/Polygon scalar preserves the receiver index and ignores `align`. A GeoSeries aligns homogeneous non-null integer or string indexes: equal indexes pair positionally, unequal indexes form sorted outer label pairs, expanding duplicates in left-position/right-position order. `align=None` warns on unequal indexes; `True` aligns silently. `False` keeps the left index and pairs by position, raising ValueError for unequal lengths. |
| `series.disjoint(other, align=None)`, `frame.disjoint(other, align=None)` | Unnamed public cuDF nonnullable bool Series. Present EMPTY is disjoint from a present scalar; NULL is False. Nullable canonical Intersects is negated before missing-value presentation. Preserve receiver occurrence index and its name; frames use active geometry. |
| `series.touches(other, align=None)`, `frame.touches(other, align=None)` | Unnamed public cuDF nonnullable bool Series. Boundaries intersect while interiors do not; NULL/EMPTY are False. Preserve receiver occurrence index and its name. Frames use only their active geometry. |
| `series.contains(other, align=None)` | Unnamed public cuDF nonnullable bool Series of row-contains-scalar. NULL/EMPTY and boundary-only membership are False; holes are exterior. Preserve the receiver occurrence index and its name. |
| `series.covers(other, align=None)` | Unnamed public cuDF nonnullable bool Series of row-covers-scalar, including shell and hole boundaries. NULL/EMPTY are False. Preserve the receiver occurrence index and its name. |
| `series.covered_by(other, align=None)`, `frame.covered_by(other, align=None)` | Unnamed public cuDF nonnullable bool Series of native row-CoveredBy-scalar. Include shell and hole boundaries; hole interiors are exterior. NULL or present EMPTY on either side gives False. Preserve receiver length and exact index occurrences, dtype and name; frames use active geometry. |
| `series.within(other, align=None)` | Unnamed public cuDF nonnullable bool Series of row-within-scalar, preserving the occurrence index and its name. NULL or EMPTY on either side is False. Boundary-only membership is False; a polygon hole is exterior. |
| `series.distance(other, align=None)` | Unnamed public cuDF float64 Series of planar distance in input coordinate units, with the Intersects occurrence alignment for a GeoSeries operand. Scalars preserve the receiver index. NULL, EMPTY or unmatched partners give IEEE NaN. No CRS, geodesic or units conversion occurs. |
| `series.dwithin(other, distance, align=None)`, `frame.dwithin(other, distance, align=None)` | Unnamed public cuDF nonnullable bool Series: planar distance at most one finite scalar radius in source-coordinate units. NULL/EMPTY give False. Preserve exact occurrence index and name; frames use active geometry. Geographic CRS emits UserWarning, including zero rows. |

Family and coordinate-count calls require the original live Session, including
zero rows. Completed Series remain usable after source release and Session
closure. A frame without active geometry raises `AttributeError`. These calls
read stored XY geometry without a CRS warning or transformation. Family values
use the native geometry-type owner; counts use native NPoints with its signed
Int32 range. Neither operation exports geometry to the host. The pinned
container defines the names and missing presentation; PostGIS defines geometry
answers and native errors.

`covered_by`, `touches`, `disjoint`, `contains`, `covers`, `within` and `distance` accept a Shapely XY Point or Polygon, including EMPTY,
with SRID zero. Each call owns one serialized scalar and uses the frame's
original live Session. The shared scalar owner, also used by `intersects`,
interprets SRID-zero scalars in receiver coordinates while retaining the full
source CRS declaration. Coordinates are unchanged; no transform or CRS guess
occurs. Native SQL retains strict mixed-SRID errors and operation-specific
EMPTY behavior. `align` is ignored for scalars, including unusual values,
without truth conversion or alignment warnings. None, NaN, numbers and lists
raise TypeError even for zero rows. Geometry Series operands (except eager
GeoSeries passed to `distance`), geometry frame operands, other Shapely families,
Z/M and nonzero SRID raise the frontend
`refusal_class="missing_capability"`, `stage="input_load"` refusal. Empty inputs preserve their index
type and name and still require a live Session. Returned Series remain usable
after source release or Session closure.

`dwithin` shares this scalar ownership, CRS and Session contract. Python and
NumPy Boolean, integer and floating radii, including zero-dimensional numeric
arrays, are accepted. Invalid scalar radii such as None, text and complex
numbers raise TypeError after the geographic warning. A negative radius
raises the native PostGIS error when both geometries are present, including
EMPTY; NULL rows and zero-row inputs do not demand that error. Nonfinite
radii, geometry Series operands and radius arrays raise the classified
frontend capability refusal. Positive thresholds use the native
[distance tolerance](../../../backends/cuda/contracts/distance-pairs.md#the-value);
either Boolean is permitted inside that numerical band. At radius zero,
closed-set intersection is exact. Coordinates are never transformed.

`covered_by` uses the named native operation with row geometry first. Polygon
and MultiPolygon receivers, including mixed columns and EMPTY members, retain
whole-geometry membership. A MultiPolygon scalar is outside this profile.
Frames without active geometry raise AttributeError before operand validation.
Invalid operands and capability refusals precede the closed-Session check.
The scalar inherits discovery's actual stored receiver SRID; absent, unknown
and reader-omitted CRS declarations remain distinct. Reader-omitted CRS84 may
have stored SRID zero, while explicit CRS84 and EPSG:4326 keep their own full
axis definitions at stored SRID 4326. No coordinate swap, transform or
geographic warning occurs. Input attributes, schema, active and secondary
geometry and each column's full CRS remain unchanged. Masks carry no CRS.

Centroid uses the existing native computation and Result adoption. It requires
the original live Session, including zero rows. Completed geometry remains
exportable after input release and Session closure; new computation still
requires that Session. The unnamed GeoSeries exports an Arrow Table whose
geometry field is named `"0"`; its GeoPandas export has name `None`.

`series.buffer(distance, resolution=16, cap_style="round", join_style="round",
mitre_limit=5.0, single_sided=False, **kwargs)` returns an unnamed polygonal
GeoSeries in source-coordinate units. `frame.buffer(...)` uses its active
geometry and returns the same geometry-only container. Both retain the full
source CRS and ordered index, including duplicate labels and its name. A buffer
can split a Polygon into MultiPolygon; NULL stays NULL and finite-distance
EMPTY results are Polygon EMPTY. The receiver's payload and secondary geometry
remain intact. Results require the original live Session for further work and
remain exportable after that Session closes.

Buffer accepts one Python or NumPy Boolean, integer or floating distance,
including a zero-dimensional NumPy array containing such a scalar.
NaN produces missing geometry on every row, including EMPTY. Either infinity
raises `ValueError` when any geometry is present, including EMPTY; all-missing
and zero-row inputs succeed. These eager rules adapt the container contract;
SQL and native Buffer retain their own nonfinite-distance behavior. Geographic
CRS emits `UserWarning`, including zero rows, except when the original distance
is a Python `int` or `float` equal to zero. The warning precedes scalar
argument errors. A distance-Series index mismatch raises before delegation.
No reprojection occurs.

Round cap/join styles (`"round"` or scalars converting to integer `1`),
two-sided buffers (false scalar truth value)
and finite real mitre limits are admitted. Resolution defaults explicitly to
16 segments per quadrant. Signed Int32 integers at or below zero mean one;
positive integers through 65536 are admitted. Larger Python integers outside
Int32 raise `OverflowError`. NumPy integers outside Int32, integer resolutions
above 65536, valid noninteger resolution, other valid styles, single-sided buffers,
nonfinite mitre limits and per-row distances raise a classified
`missing_capability` refusal. Unknown style names raise `ValueError`; `None`
distance/resolution/mitre limit, string distance and unexpected keywords raise
`TypeError`. Invalid scalar resolution text raises `ValueError`; array/object
resolution raises `TypeError`; NaN raises `ValueError` and infinity raises
`OverflowError`. Truthy scalar `single_sided` values select the single-sided
capability gap. Scalar options are validated before a valid per-row-distance
capability refusal, including on zero rows.

Buffer geometry tests consume stored pinned PostGIS outputs through the native
[Buffer comparison contract](../../../backends/cuda/contracts/geometry-functions.md).
Container tests consume stored GeoPandas/pandas observations. Runtime calls and
ordinary fixture checks do not run either reference engine.

Series Intersects and Distance require both operands to belong to the same live Session,
have strictly equivalent CRS declarations (including matching absent or unknown
states), and have equal stored native SRIDs. Equivalent declarations such as
EPSG:3857 and ESRI:102100 have different stored SRIDs and receive a classified
capability refusal. Coordinates and SRIDs are never changed by alignment.
Equal indexes and positional pairing reuse the retained geometry handles.
For Intersects, positional pairs of LineString with Point, Polygon or MultiPolygon
execute in either order. With `align=None` or `align=True`, aligning unequal
indexes in Intersects with a LineString operand raises a classified capability
refusal.
Unequal indexes pass exact public cuDF position maps to paired native evaluation
without gathering geometry.
Results retain reference union ordering, duplicate multiplicity and index
metadata, including RangeIndex reconstruction. An empty left index inherits the
nonempty right index's name. Values remain readable after input release and
Session closure.

Integer alignment preserves exact labels across signed and unsigned widths.
A reference result requiring an integer-valued pandas object index receives a
classified capability refusal because public cuDF cannot represent that index.
Pandas 3.0.3 can narrow signed labels to the unsigned left dtype without checking
fit: right label `300` can become `44` against a `uint8` index, producing false
matches or an internal TypeError. cuGeo preserves the integer labels and uses a
lossless common dtype for these reference-defect cases. Labels `44` and `300`
remain disjoint, with False for each missing partner. Stored independent
occurrence maps and PostGIS products cover the divergence.
The pinned GeoPandas `intersects` call can also raise `TypeError` when two
integer indexes have different names and the right index contains every left
label, including a right `RangeIndex`. cuGeo retains the index metadata from
the pinned pandas index join. Singleton `RangeIndex` inputs at the two signed
64-bit endpoints can raise `IndexError`. cuGeo returns the exact outer
occurrence products.

Series Distance uses the same occurrence maps without gathering geometry and
returns unnamed float64 values, with NaN for NULL, EMPTY or an unmatched partner.
Series Distance accepts Point, Polygon and MultiPolygon. Other geometry
families raise a frontend `missing_capability` at `input_load`.
A geographic receiver emits a planar-distance `UserWarning`, including zero rows.
It follows any alignment warning and precedes an `align=False` length error.
cuGeo's geographic warning wording differs from GeoPandas; distances remain planar
in source-coordinate units.

Row operations retain every geometry column and preserve occurrence identity
independently of index labels. Alignment for other binary predicates, mutation beyond `set_crs`,
`loc`/`iloc`, public factorization, caching and a deferred bridge
are outside this interface. Geometry-bearing cuDF export is absent;
attribute-only projection supplies the public GPU dataframe.

Missingness masks can select rows directly: `frame[frame.geometry.notna()]`
retains present geometry, including EMPTY, together with every payload and
secondary geometry column. `isnull` aliases `isna`; `notnull` aliases `notna`.
cuGeo emits no transitional EMPTY warning for `notna` or `notnull`, unlike
GeoPandas 1.1.4.
Completed masks own their values and remain usable after source release or
Session closure. Computing a mask still requires the receiver's original live
Session, even when another Session is open.

`len`, columns, index, active geometry, CRS, schema and `repr` read metadata;
`repr` exports no row or geometry payload. Exposed mutable cuDF values are
independent snapshots. Stored geometry, children and explicit exports retain
their owners and remain readable and exportable after source release or Session
closure. New native computation or submission on a closed Session fails;
foreign-Session inputs retain the shared typed mismatch contract.

`to_arrow()` and `to_geopandas()` explicitly copy full attributes and geometry
to host memory, retaining column order, schema and occurrence index. Arrow uses
standard pandas index metadata. Neither metadata inspection nor representation
implicitly performs these exports.

Native Polygon Arrow fields use 64-bit list offsets; the locked GeoPandas
GeoArrow exporter uses 32-bit offsets. Geometry fields also carry the native
column identity metadata. Schema checks compare every other field detail with
the independent exporter, retaining names, child types, nullability and CRS.

Tests use the locked GeoPandas 1.1.4, pandas 3.0.3 on Linux, Shapely 2.1.2 and
PyArrow 23.0.1 environment as an independent reference for this bounded
constructor/projection/index/return/missing presentation, Series
`isna`/`isnull`/`notna`/`notnull`, row-wise `dropna`
and exact WKB geometry factorization equivalence. Eager `drop_duplicates`
uses that geometry equivalence consistently, with ordinary attributes and
method presentation defined by the pinned container reference.
Geometry answers
and native errors remain defined by the pinned PostgreSQL/PostGIS reference.
Eager NaN/False presentation adapts native NULL results without changing native
or SQL semantics. Reference disagreement fails validation rather than changing
expected answers silently.
Dropping the active column clears the eager active-geometry metadata. GeoPandas
retains the absent column's label in that case; both require an explicit
geometry selection before active-geometry access.

### Assigning a CRS

Use `frame.set_crs(epsg=4326)` to label the active geometry's existing
coordinates. Use `frame.geometry.set_crs(...)` for a Series result. Both expose
`set_crs(crs=None, epsg=None, inplace=False, allow_override=False)`.
The method preserves coordinates, NULL/EMPTY, occurrence index and name,
attributes, column order, active selection and every secondary geometry's CRS.
It requires the original open Session, including equal targets and zero rows.

`crs` takes precedence over `epsg`, even when `crs` is invalid. Selected
non-Boolean integral scalars, including NumPy integers, normalize to Python
integers before cugeo-proj parses them. CRS equality includes declared axis
order. Replacing a known, unequal CRS requires `allow_override=True`;
omitting both arguments clears a known CRS to unknown with stored SRID zero
under that same override rule. Invalid CRS input keeps cugeo-proj's typed
exception. A frame without active geometry raises `AttributeError` first.

An equivalent target retains the original complete declaration, source state
and actual stored SRID. This includes reader-default CRS84 with stored SRID
zero and explicit CRS84 with stored SRID 4326. GeoPandas adopts the parsed
target representation instead. A different target retains its complete
definition and needs an equivalent authority identity in the stored native
SRID catalog; otherwise it raises `QueryError` with
`refusal_class="missing_capability"`, `stage="input_load"`. No coordinates
are transformed or swapped.

`inplace=True` validates and constructs the replacement before updating and
returning the receiver. Failure leaves it unchanged. A frame alias and Series
selected from that frame observe its new active-column metadata. Updating a
Series rebinds only that Series; its parent and sibling selections keep their
metadata. Prior exports and independent projected containers keep their
immutable geometry and metadata. Other eager methods retain their own
mutation restrictions.

### Eager spatial joins

Join two eager frames in their original live Session:

```text
frame.sjoin(df, how='inner', predicate='intersects', lsuffix='left', rsuffix='right',
            **kwargs) -> GeoDataFrame
cugeo.geometry.sjoin(left_df, right_df, how='inner', predicate='intersects',
                     lsuffix='left', rsuffix='right', distance=None,
                     on_attribute=None, **kwargs) -> GeoDataFrame
```

The method delegates to the module function; `distance` and `on_attribute`
reach the method through `kwargs`. Both operands are eager cuGeo GeoDataFrames
with active XY Point, Polygon, MultiPolygon or mixed polygonal columns.
Every ordered pairing of those column profiles is admitted. NULL, EMPTY,
polygon holes, boundary contacts and multipart EMPTY members retain their
native meaning. Boundary contacts satisfy Intersects; NULL/EMPTY active
geometry never matches. Secondary geometry remains in the result.

`how='inner'` returns every matching occurrence pair. `how='left'` also returns
one row for each unmatched left occurrence, with every retained right value
missing, including its exposed index and secondary geometry. A nullable right
payload does not identify whether a match exists. Repeated geometry, repeated
takes and duplicate index labels keep their occurrence multiplicity. Results
follow left occurrence order; partners within one left occurrence have no
ordering guarantee.

Both frames must use the same actual live Session, including zero-row inputs.
Sharing a device does not make Sessions interchangeable: a foreign native
context raises `CONTEXT_MISMATCH`. Joins retain the original owner and never
select or reopen a default Session. Inputs remain independently usable.
Stored result values and explicit exports survive input/intermediate release
and Session closure; further computation requires that Session.

Active CRS declarations must match canonically: both absent, both unknown, or
the same admitted known declaration. Different declarations, including absent
versus unknown, receive a capability refusal even for zero rows. Coordinates
are unchanged. The left active geometry and its declaration survive; every
secondary geometry keeps its own declaration independently. Geometry gathers
copy coordinates, families, parts, rings, EMPTY members and NULL/EMPTY state
without promotion or geometry computation.

Payload uses every attribute admitted by eager construction/public cuDF,
including nullable and nested children. Ordinary Arrow-backed integer payload
stays exact above 2^53. Ordinary binary/large_binary attributes cannot form an
eager join input in the pinned public-cuDF profile; they have no implicit
list, string or host representation. Explicit WKB geometry ingress and
geometry export follow their existing contracts. A generated right integer
index column follows pinned pandas float promotion and rounding when it has
missing matches; it is separate from exact integer user payload.

The occurrence index is the selected/repeated left index. Integer/string
labels and duplicates retain their meaning, with the pinned empty-result
RangeIndex/Index presentation. Names and columns follow these rules:

1. Omit the right active geometry, then reset both indexes, left first. A
   named index uses its name. An unnamed index uses `index_<suffix>` (including
   `index_None`), or `index_<suffix>0` when its frame has an `index` column.
   Having both `index` and `level_0` columns raises `ValueError`. A named
   reset label colliding with its own payload, or a generated
   index label colliding with either frame's retained columns, raises
   `ValueError`, including for zero rows.
2. Apply suffixes to overlaps among both reset labels and retained columns,
   except each frame's active name while that frame retains any geometry
   column. The left active name stays exempt. A right index named like the
   dropped right active geometry stays exempt only if right secondary geometry
   remains. A suffix may be text or None;
   None leaves an overlap unchanged and empty text adds a trailing underscore.
   Overlap with both suffixes false/empty raises `ValueError`. Equal reset-index
   labels or duplicate final columns equal to the retained active name raise
   `ValueError`. Other duplicate columns accepted by the reference receive a
   capability refusal under the unique-label profile.
3. Restore the left reset column as the result index. A named left index keeps
   its suffix-modified name; an originally unnamed index has name None. The
   columns are the original left columns, exposed right index, then retained
   right columns. For two indexes named `id`, default suffixes produce result
   index `id_left` and right column `id_right`.

The restored index name and data columns occupy separate namespaces. With
both indexes named `id`, right payload `id_left` and `rsuffix=None`, cuGeo
preserves that payload and the left occurrence index named `id_left`.
GeoPandas 1.1.4 with pandas 3.0.3 drops this Arrow-backed payload and forms a
tuple index; NumPy-backed payload instead raises inside `set_index`. cuGeo
returns the complete output for this reference defect. Arrow export stores
the colliding index under a synthetic physical field and restores its name.

Zero-row results retain column order, schema, geometry declarations and CRS.
Inner 0×N, N×0 and 0×0 are empty; left 0×N and 0×0 are empty; left N×0 retains
each left occurrence once with missing right values. Source, argument and
Session admission still applies before publishing an empty result.

Argument checks precede refusals of otherwise valid options: unknown keywords
raise `TypeError`; a non-GeoDataFrame operand or invalid `how` raises
`ValueError`; absent active geometry raises `AttributeError`; missing or active
`on_attribute` fields raise `ValueError`. Indexed-side predicate/distance
checks precede reset/suffix checks. Only then are valid unselected workflows
refused. Thus invalid suffix overlap still raises `ValueError` with otherwise
valid `how='right'`, `predicate='within'` or `on_attribute` options.

Predicate/distance validity depends on whether the indexed side has any
non-NULL, non-EMPTY active geometry. Intersects, unknown predicates and DWithin
index the right side; Within indexes the left side as inverse Contains.

| Arguments | Indexed side has nonempty geometry | Indexed side has none |
| --- | --- | --- |
| Intersects, distance=None | Selected join | Selected empty-pair join |
| Intersects, distance supplied | ValueError | Distance ignored; selected empty-pair join |
| Unknown predicate | ValueError | Valid unselected option; capability refusal |
| DWithin, distance missing | ValueError | Valid unselected option; capability refusal |

Only inner/left Intersects with `on_attribute=None` executes. Empty list/tuple
`on_attribute` are reference-valid unselected options. Right joins, other
predicates, broader indexes/labels and valid unsupported layouts receive
`QueryError` with `refusal_class='missing_capability'`, `stage='input_load'`,
`layer='frontend'` and SQLSTATE `0A000`. Host GeoPandas GeoDataFrames are valid
but unadmitted operands, with no implicit registration. Ordinary DataFrames,
Series, eager GeoSeries and LazyFrames receive the operand `ValueError`.
Native status classes and deciding layers remain unchanged.

### Eager nearest joins

```text
GeoDataFrame.sjoin_nearest(right, how="inner", max_distance=None,
                          lsuffix="left", rsuffix="right",
                          distance_col=None, exclusive=False)
cugeo.geometry.sjoin_nearest(left_df, right_df, how="inner", max_distance=None,
                            lsuffix="left", rsuffix="right",
                            distance_col=None, exclusive=False)
```

Use `sjoin_nearest` to attach each left occurrence's nearest right partners.
Both eager frames must use the same live Session and matching canonical active
CRS declarations. The bounded profile accepts planar XY Point columns and
polygonal columns (Polygon/MultiPolygon), with projected, unknown or absent CRS.
A column mixing Point and polygonal rows remains outside eager ingress. Distances use source-coordinate units; coordinates are unchanged.

`how="inner"` returns matched occurrences. `how="left"` also retains every
unmatched left occurrence with missing right values and distance. NULL and
EMPTY geometries never match. An empty input or an all-ineligible right side
follows the same rule. Results preserve left occurrence order; partners within
an occurrence form a bag. Repeated labels and repeated equal geometries remain
separate occurrences. Suffixes, exposed right index, secondary geometry, exact
nullable payload and result lifetime follow the eager Intersects join rules.

`max_distance` is optional and must be a positive finite scalar. The cutoff is
inclusive. `distance_col` names an optional Float64 output column; it may replace
ordinary payload or secondary geometry. Replacing the left active geometry
receives a capability refusal. Right joins, `exclusive=True`, nonfinite cutoffs,
nontext output labels and geographic/geodesic workflows also receive classified
`missing_capability` errors. With a nonempty indexed right domain, zero,
negative and nonscalar cutoffs raise the captured ValueError/TypeError. When
that domain has no non-NULL, non-EMPTY geometry, these arguments are unselected
and the workflow receives a capability refusal. Invalid `exclusive` values
follow the same presence rule. An empty-list `distance_col` raises ValueError
for a nonempty result and a capability refusal for an empty result.

Nearest membership uses exact native binary64 equality: every right occurrence
at the native minimum below `FLT_MAX` is retained. A demanded distance at or
above `FLT_MAX` raises `missing_capability` (`BACKEND_MISMATCH`, SQLSTATE `0A000`),
for both join modes. It never becomes an unmatched left row. A nearer bounded
partner, or a cutoff strictly below `FLT_MAX` proving no match, retains its
ordinary answer; huge coordinates alone do not cause a refusal.

Independent reference membership may differ within `2^-45 S + 2^-510` of the
reference minimum or cutoff, where S is the pair's largest finite coordinate
magnitude. Exact native ties remain mandatory. This comparison allowance does
not widen production equality or cutoff. Symmetric polygon targets can differ
from the reference tie set by one binary64 ulp.

### Drop missing rows

```text
frame.dropna(*, axis=0, how=<no_default>, thresh=<no_default>, subset=None,
             inplace=False, ignore_index=False) -> GeoDataFrame
series.dropna(*, axis=0, inplace=False, how=None, ignore_index=False) -> GeoSeries
```

Frame `how` defaults to `"any"`; `"all"` removes only rows missing every
selected value. `thresh` instead requires at least that many present values.
Supplying both `how` and `thresh` raises `TypeError`. `subset` is a column
label or an iterable of labels, with repeated labels counted repeatedly.
Omitting it examines every visible column, including nonactive geometry.
An absent label raises `KeyError`. An empty subset retains every row for
`how="any"` and no row for `how="all"`; its present-value count is zero.

Only NULL geometry is missing. EMPTY and topology-invalid geometry are
present. Attribute missingness follows the Arrow schema: a NULL is missing,
while a valid floating-point NaN remains present, as in the reference's
Arrow-backed attributes. Series `how` is unused, matching the pinned reference;
Series has no `subset` or `thresh` parameter.

`axis=0`, `axis="index"` and `axis="rows"` select rows. A valid frame column axis (`1` or
`"columns"`) and `inplace=True` raise the shared `missing_capability` refusal
at `input_load` in the frontend. Invalid axes, malformed arguments and invalid
`how` values retain invalid-input errors. Column dropping requires a separate
schema and active-geometry contract; mutation requires a mutable ownership
model.

The result retains the original index occurrences and index name unless
`ignore_index=True` requests a fresh RangeIndex. Column order, schema, CRS,
every visible geometry and active-geometry selection are preserved, including
when no rows survive or the input has no active geometry. The source is
unchanged. Stored results and exports keep the ordinary post-close lifetime;
calling `dropna` requires a live Session.

### Drop duplicate rows

```text
frame.drop_duplicates(subset=None, *, keep="first", inplace=False,
                      ignore_index=False) -> GeoDataFrame
series.drop_duplicates(*, keep="first", inplace=False,
                       ignore_index=False) -> GeoSeries
```

Frame `subset` selects a column label or sized iterable of labels. Unsized
iterators raise `TypeError` on a nonempty frame. Omitting `subset`
compares every visible geometry and attribute column; index labels never
participate. Repeated subset labels are accepted. An absent label raises
`KeyError`; an empty subset on a nonempty frame raises `ValueError`.
Series compares only its geometry and retains its name.

`keep="first"` or `"last"` retains that occurrence of each class in source
order. `keep=False` removes every member of a repeated class. Geometry classes
use the exact WKB relation below: coordinate and ring order and signed zero
participate, NULLs form one class, and EMPTY is a present value. Raw GeoPandas
single-geometry duplicate selection can vary with Python's hash seed for signed
zero. cuGeo deliberately uses the pinned WKB factorization relation for both
single-geometry and multi-column duplicate selection.

Arrow-backed attributes retain their reference comparison. NULL and valid NaN
are distinct. A single selected floating attribute uses scalar duplicate
equality; multi-column factorization distinguishes floating signed zero and
NaN payload bits, including a repeated subset label. Nested attributes can be
retained as payload; selecting them as duplicate keys raises the shared
`missing_capability` refusal at `input_load` in the frontend.

The result preserves column order, schema, CRS, every visible geometry, active
geometry and original index occurrences. `ignore_index=True` requests a fresh
RangeIndex. As in the pinned frame method, zero-row frame inputs retain their
empty index and do not inspect `subset`, `keep` or `ignore_index`. Series
validates `keep` and applies `ignore_index` even when empty.

`inplace=True` raises the shared immutable-container capability refusal.
Other malformed arguments retain invalid-input errors. The source is
unchanged, and results and exports keep the ordinary post-close lifetime.
New duplicate selection requires a live owning Session.

### Geometry factorization keys

The shared native adapter supplies internal nullable Int32 equality-class
labels for selected planar XY Point or polygonal columns, retaining their CRS. Two present rows have equal labels exactly when the pinned GeoPandas
factorization reference's little-endian WKB values are byte-equal. Coordinate
and ring order and signed zero participate; topological equality does not
replace this relation. NULL geometry has a NULL label. EMPTY is a present
value, with the reference's WKB serialization of EMPTY.

Columns containing LineString are not admitted as geometry duplicate keys.

Labels identify classes only within one input column and call. Their numbering
and order, cross-column or cross-call comparison, persistence and run-to-run
identity are unspecified. The source's rows and selected column order are
preserved. Scalar label storage remains readable after source release or
Session closure; computing new labels requires the owning live Session.

The adapter uses the existing device WKB exporter and native cuDF dictionary
encoding. Only ordinary scalar labels pass through the existing Result/Arrow
device owner into public cuDF. No binary geometry is published as UTF-8, and
`Result.to_cudf()` retains its geometry and Binary refusals. There is no public
`factorize`, `unique` or geometry-key grouping API in this interface.

## Deferred dataframe projections

```python
import cugeo.geometry as geo

frame = geo.LazyFrame(geo.table_from_file("records.parquet"))
column = frame["payload"]
result = frame.select(["payload", "id", "payload"]).collect()
```

`LazyFrame(source)` accepts a [Table](#file-sources) or a
[RegisteredTable](#arrow-and-result-sources). Construction, column access,
`select`, `filter`, comparisons, `groupby`, grouped counts, `set_geometry`, geometry expressions and `repr` neither open sources
nor initialize CUDA. `frame[label]`
requires text and returns a scoped `ColumnExpr` backed by Rust intent. Column
labels resolve exactly, including case, when collected. Missing or ambiguous
labels raise `QueryError` at `dataframe_compilation` in layer `frontend`, with
`sql_code=None`.

Rust bounds the depth and retained size of deferred intent. Construction,
column access, `select`, comparisons, Boolean operators, null tests and `filter`
can raise `QueryError` before collection when those compiler bounds are exceeded,
without opening a source or initializing CUDA.
The error has stage `dataframe_compilation`, layer `frontend`, refusal class
`resource_limit` and SQLSTATE `54000`. Its SQL code, native status and all five
deciding fields are `None`; neither memory-exhaustion flag is set. This fixed
compiler bound is separate from device or host memory exhaustion.

`frame.select(columns=(), **named)` accepts a list or tuple of text labels and
preserves their order and duplicates. Named values must be `ColumnExpr` objects;
they follow the positional labels in keyword order, with keyword names as output
labels. Omit `columns` for a projection containing only computed outputs. Each
projection returns another deferred frame. Positional expression lists are unavailable.


## Comparisons and filtering

Filter a frame with Decimal `amount` and Boolean `flag` columns:

```python
from decimal import Decimal

selected = frame.filter((frame["amount"] >= Decimal("0.10")) & frame["flag"])
result = selected.select(["id", "amount"]).collect()
```

`ColumnExpr` supports `==`, `!=`, `<`, `<=`, `>`, `>=`, `&`, `|`, `~`,
`is_null()` and `is_not_null()`. Parenthesize comparisons combined with `&` or
`|`. Python `and`, `or`, `not` and chained comparisons require a truth value;
expressions raise `TypeError` when converted to a Python Boolean.

Operands may be columns, exact builtin `bool`, `int`, `float` or `str`, exact
`decimal.Decimal`, or `None`. Subclasses, NumPy scalars and conversion objects
raise `TypeError`. Integers infer Int32, then Int64, then exact Decimal through
38 digits. Finite Decimal values retain their tuple value and fractional scale,
independently of the Python Decimal context. Floats retain IEEE bits, including
NaN, infinities and signed zero. Strings are UTF-8 Text with binary comparison.
`None` takes its peer's type or Boolean context; `column == None` is nullable
equality. Use `is_null()` to test for NULL.

`frame.filter(condition)` returns a deferred frame containing only TRUE rows.
False and NULL discard rows; constant True/False/None broadcast over the input.
Filtering preserves columns, active geometry and duplicate payload occurrences.
Saved columns cross filters through retained slots; unrelated sources never
reconnect by label. Both collection methods retain their ordinary ownership rules.

Out-of-bounds exact scalars and non-finite Decimal values raise while building
comparisons, before collection. At collection, non-Boolean filters carry binder
`TypeMismatch`. Boolean/Text ordering is
`unsupported_meaning`; incompatible categories are errors. Finite values outside
38-digit representation bounds retain the shared construction cause. Non-finite
Decimal values carry frontend `missing_capability` without a common origin or
SQLSTATE. Precision-18 literals and Int64-backed scale-zero 19-digit Decimal
recipes are executable. A demanded surviving wide literal carries planner
`missing_capability`; an explicit Float64 peer can promote a known exact
constant through the shared coercion policy. Arithmetic, casts, temporal scalar
inference, callbacks and index alignment are unavailable.

## Grouped counts

```text
frame.groupby(keys, *, dropna=False, sort=False, as_index=False)
grouped.agg(**named) -> LazyFrame
grouped.size(*, name="rows") -> LazyFrame
```

Use `agg` to count non-NULL values and `size` to count every input occurrence:

```python
import cugeo.geometry as geo

frame = geo.LazyFrame(geo.table_from_file("records.parquet"))
grouped = frame.groupby("region")
valid = grouped.agg(stops=("stop_id", "count"))
rows = grouped.size(name="rows")
with geo.Session() as session:
    counts = valid.collect(session=session)
    sizes = rows.collect(session=session)
```

`keys` is one text label or a nonempty list or tuple of text labels. Labels
resolve during collection, with the same missing/ambiguous-label errors as
`select`. `agg` requires at least one named descriptor. Each descriptor is
exactly a two-tuple of text `(column_label, "count")`; counts follow keyword
order. `size` returns one count with the supplied text name, defaulting to
`"rows"`. Both methods return a deferred frame with keys first, in key order,
then counts. Duplicate key/count labels are preserved; looking up such a
label later is ambiguous.

Unlike pandas, the defaults retain NULL key tuples and expose keys as ordinary
columns. `sort=False` promises no group order. All three options require actual
Boolean values and support only `False`. `True` and the recognized aggregate
names `"sum"`, `"mean"`, `"min"` and `"max"` raise `QueryError` with stage
`dataframe_compilation`, layer `frontend` and refusal class `missing_capability`.
Wrong types and malformed descriptors raise `TypeError`; empty keys, empty
aggregate requests and unknown aggregate names raise `ValueError`.

`agg` counts non-NULL values, so an all-NULL group counts zero. `size` counts
NULL values and duplicate occurrences. Counts are checked, nonnullable Int64
values. Empty keyed input returns zero rows with the complete declared schema.

Grouping creates new output references, including for unchanged key labels.
Use expressions from the grouped frame in later selections: saved input
expressions cannot refer to grouped outputs. LazyGrouped handles, frames and
expressions retain their source dependencies. Registered inputs still require
an explicit live `Session` at collection, as described below.

## Logical geometry

Choose the geometry column explicitly before computing its area:

```python
raw = geo.LazyFrame(geo.table_from_file("regions.parquet"))
regions = raw.set_geometry("shape")
areas = regions.select(["id"], area=regions.geometry.area)
result = areas.collect()
```

`set_geometry(label)` returns an immutable frame with that output slot interpreted
as Geometry. An already typed Geometry passes through; source Binary WKB decodes
lazily under the same label and in the same position. Physical source declarations
stay Binary. `regions["shape"]` and `regions.geometry` refer to the same logical
value. Keep `raw` to collect the original bytes; a saved `raw["shape"]` expression
cannot refer through the replacement to its decoded value.

The geometry accessor follows one retained or renamed output slot. Dropping it
clears the selection; retaining it in several slots makes the accessor ambiguous.
Missing or ambiguous active selection raises `QueryError` during collection, with
stage `dataframe_compilation`, layer `frontend` and no SQL code. Wrong types retain
the binder's diagnostics. Binary expressions without supported source lineage are
refused as `missing_capability`; malformed WKB raises the runtime decoder's error.

`regions.geometry.area` computes planar binary64 area in squared coordinate
units. NULL propagates; EMPTY, points and lines contribute zero. Area requires XY
geometry. Activation neither transforms coordinates nor inherits a GeoParquet
footer's CRS. Binary decode starts with Unknown CRS; each record's EWKB SRID
decides its label, or zero without one. Typed Geometry keeps its declared meaning.

Collecting logical geometry pays for decoding and publication through the shared
result encoding path. Selecting away an unused geometry output allows the shared
planner to prune it. Raw WKB bytes can be published unchanged beside values
computed by decoding the same physical field in one source read. To retain the
bytes, copy the raw column to another output label before activating geometry.

```text
cugeo.geometry.scan_file(path, *, geometry, format=None, options=None) -> LazyFrame
```

`scan_file` composes `table_from_file`, `LazyFrame` and `set_geometry`. The
geometry label is required; format and reader options have the same meaning as
for [file sources](#file-sources).

## Spatial joins

Join two deferred frames with `sjoin`. For ordinary eager rows, use
[eager spatial joins](#eager-spatial-joins).

```python
points = geo.scan_file("points.parquet", geometry="geom")
regions = geo.scan_file("regions.parquet", geometry="boundary")
joined = points.sjoin(regions, how="left", predicate="within")
result = joined.collect()
```

The [first spatial join tutorial](../../../docs/site/guide/tutorial/count-observations-by-region-in-one-deferred-query.md)
runs a file-backed left join and grouped count against pinned complete rows.

```text
left.sjoin(right, *, how="inner", predicate="intersects", lsuffix="left", rsuffix="right") -> LazyFrame
```

Both inputs must have an explicit, unambiguous active geometry selection.
The predicate applies to `(left.geometry, right.geometry)` in that order.
Supported predicates are `intersects`, `contains`, `within`, `covers`,
`covered_by` and `touches`, with PostGIS boundary, NULL and EMPTY behavior.
Native admission determines which geometry families can execute together.

`how="inner"` retains every matching occurrence pair, including duplicates.
`how="left"` additionally emits one row for each unmatched left occurrence,
with NULL in every retained right column. A NULL predicate does not match.
Results have no ordering guarantee, implicit sort, index alignment or generated
index columns. Joining a frame to itself or branches sharing one read preserves
occurrences; source labels do not identify rows. Inputs remain immutable.

The output contains all left columns in order, followed by right columns in
order except its active geometry, which is always omitted. After that omission,
a label present on both sides receives `_<lsuffix>` on the left and
`_<rsuffix>` on the right. Suffixes must be nonempty text without NUL characters.
Duplicate labels within a retained side or the final output, including a
suffixed label colliding with another label, raise a frontend `QueryError` during
collection. cuGeo does not choose a duplicate or add a counter.

The left geometry keeps its typed value, CRS and position through suffixing;
`joined.geometry` follows its output label even when it collides with a right
attribute. Other Binary and explicit index columns remain ordinary payload.
A saved source expression with several retained descendants is ambiguous even
when their suffixed labels differ; select the intended joined output by label.

Recognized `how="right"`, `how="full"` and `predicate="dwithin"` raise
`QueryError` with stage `dataframe_compilation`, layer `frontend`, refusal class
`missing_capability` and SQLSTATE `0A000`. Unknown strings or keywords, wrong
types and malformed suffixes raise `TypeError` or `ValueError`. There is no
radius or distance argument. Missing active selection raises a frontend
`QueryError` during collection.

A join containing registered inputs requires an explicit live Session for every
collection. Frames, columns and grouped requests retain each source's
release-aware registration. Explicit source release prevents later collection;
using a different native context raises `CONTEXT_MISMATCH`. Collected results
retain their storage after the sources and session close, as described under
[dataframe collection](#dataframe-collection).

## Dataframe collection

```text
frame.collect(*, session=None, device=None, geometry_encoding="auto") -> Result
frame.collect_chunked(*, session=None, device=None, geometry_encoding="auto", chunk_read_limit=0) -> ChunkedResultReader
```

Each collection discovers the reachable sources and compiles fresh, including
after a failed collection. An unused frame does not add its sources to another
frame's collection. The returned [Result](#results) retains device output;
reading `rows` or exporting to a host table copies data only on request.
`geometry_encoding` has the same validation and publication behavior as
[Session.sql](#sessions), including for attribute-only projections.

File roots use an explicit live `Session`, or the existing default session on
device 0 when `device` is omitted or `None`. A nonnegative int ordinal selects
another device. Booleans and other types raise `TypeError`; negative or
unrepresentable ordinals raise `ValueError`. Supplying both a session and a
non-`None` device raises `ValueError`.

Registered roots require `collect(session=session)` with a real live Session;
default sessions and the `device` argument do not satisfy this requirement.
Frames and columns keep their release-aware registrations alive. Collection
acquires the registration's native handle at submission: explicit `release()`
refuses future collections with `ValueError`, while in-flight work keeps its
acquired handles. A closed session also raises `ValueError`. A foreign native
context, including a different session on the same GPU, raises `QueryError`
with `native_status=CONTEXT_MISMATCH`. Frames do not keep a dropped Session
usable. Collected Results keep their existing owners and remain readable after
the source and session are released.

Use `collect_chunked` to consume a result through the existing
[chunk reader](#results-in-chunks). It uses the same session/device selection
and discovers and compiles fresh on every call. Registered roots require an
explicit live `session` for either collection method.

```python
with joined.collect_chunked(geometry_encoding="wkb", chunk_read_limit=256 << 20) as reader:
    for chunk in reader:
        write(chunk.to_arrow())
```

`chunk_read_limit` is a nonnegative integer number of GPU bytes; Booleans and
other types raise `TypeError`. Zero lets the plan choose batches. A positive
limit keeps at least one row per chunk, even if that row exceeds the limit.
Read/project-only and other nonstreamable plans return one whole chunk with
`streamed=False`; so do plans with streamed or partitioned inputs. That whole
result must fit in GPU memory. Empty delivery returns one empty chunk.
Every chunk has the reader's fixed schema and type metadata.

The first chunk is computed before `collect_chunked` returns. An allocation
`KeyboardInterrupt` during construction releases the computed result before
the call raises, and a subsequent collection starts fresh. Recovery ends
before the first publication. A later runtime failure ends the reader and
each later read raises the same typed error without replaying rows. A
memory-resource `KeyboardInterrupt` during a later read keeps its computed
chunk unread for the next read.

Closing the reader, leaving its context manager or garbage-collecting it
cancels unread work. Published chunks and device exports keep their storage
and session memory charges until final release. An open reader remains
usable after `Session.close()`. See [Results in chunks](#results-in-chunks)
for shared memory limits and Arrow device-stream export behavior.

## SQL execution

```text
cugeo.geometry.sql(text, *, tables, device=0, geometry_encoding="auto") -> cugeo.geometry.Result
```

`text` must be a nonempty SQL string without embedded NUL characters. `tables`
must be a nonempty mapping from SQL relation names to `cugeo.geometry.Table`
objects, [prepared geometry](#prepared-geometry) objects or [registered
tables](#arrow-and-result-sources).

Mapping keys are exact identifiers:

- A string names a relation in the `public` schema.
- A `(schema, name)` tuple names a relation in another schema.
- Mixed-case or unusual names must be quoted in SQL.
- Several names can refer to the same source. Duplicate mappings for the same
  schema and relation are rejected.

For a Parquet file at `/data/trips.parquet` with an `id` column, bind the source
as `"Analytics"."Trips"`:

```python
import cugeo.geometry

trips = cugeo.geometry.table_from_file("/data/trips.parquet")
result = cugeo.geometry.sql(
    'SELECT id FROM "Analytics"."Trips"',
    tables={("Analytics", "Trips"): trips},
)
```

Python variables are not looked up automatically. SQL text passes directly to
the Rust query engine; Python does not parse it. The supported language is a
[bounded PostgreSQL/PostGIS subset](../../../crates/sql/README.md).

`sql` runs the query on the default [session](#sessions) of CUDA device
`device`, which the first call for that device creates. The default session sets
no device memory limit; on an integrated device its context still has the bound
[Sessions](#sessions) describes. It executes eagerly and releases the GIL while
the Rust core runs the query. When the query finishes, the native library frees
the query's inputs and working memory and keeps the result's columns in GPU
memory. `sql` returns a
`cugeo.geometry.Result` that refers to those columns; no data is copied to host
memory until you read [rows or a host table](#results).

`geometry_encoding` chooses how each geometry column of the result is
published. `"wkb"` and `"ewkb"` choose from the query's planned column types,
never from its rows, so the query returns the same schema for every input;
`"auto"` does too except where the table notes the rows. GeoArrow names a
column's CRS when that CRS is absent, carries no value, or is a PostGIS SRID.

| `geometry_encoding` | A geometry column is published as |
| --- | --- |
| `"auto"` (default) | Each row keeps its geometry type. Native GeoArrow when GeoArrow names its CRS and the plan proves one geometry type at one dimension. When the plan proves LineString or MultiLineString (Polygon or MultiPolygon) at one dimension, native `geoarrow.multilinestring` (`geoarrow.multipolygon`) only when the published rows' family mask proves no row is a LineString (Polygon), `geoarrow.wkb` otherwise. The mask is conservative: a result with NULL rows, such as a LEFT JOIN's, or a constant can fall back to `geoarrow.wkb` though no row would change type. `geoarrow.wkb` (ISO WKB) for any other column whose CRS GeoArrow names; PostGIS EWKB otherwise |
| `"geoarrow"` | Native GeoArrow. Closed planned family sets spanning several type groups and a CRS GeoArrow cannot name are planner `ResultEncoding` refusals; a CRS that varies by row is a planner `PerValueCrs` refusal. Their classes are in the [Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md). A column whose family or axes the plan leaves open or ambiguous can have a schema that depends on the observed rows; see below. |
| `"wkb"` | `geoarrow.wkb` when GeoArrow names its CRS, EWKB otherwise |
| `"ewkb"` | PostGIS EWKB |

For `"geoarrow"`, rows of several types raise `QueryError`. A result of only
NULL rows is Polygon. A zero-row result of a column decoded from the input
takes the type of the non-NULL rows the query read before a filter dropped
them, whether the read streamed or not: it raises `QueryError` when those
rows mix types, and is Polygon when there are none. For example,
`ST_GeomFromWKB(geom)` over LineString rows that a filter all drops is
LineString. A computed column of zero rows, such as `ST_Envelope` of no row,
has no such row and is Polygon. A NULL constant of an open type raises
`QueryError`. These row-decided failures come from the
native export with `layer` `"native"` and `native_status`
`NATIVE_STATUS["NOT_EXECUTABLE"]`; the native status row in the
[Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md)
gives their refusal class.

`"geoarrow"` publishes a LineString row of a MultiLineString column, and a
Polygon row of a MultiPolygon column, as a one-part Multi geometry; `"auto"`
publishes such a column as `geoarrow.wkb` instead. Native GeoArrow writes
the EMPTY members of a Multi geometry it holds, an EMPTY MultiPoint member as
NaN ordinates and any other as an empty list; which members a geometry read
from a file holds is stated in
[Geometry results](../../../backends/cudf/contracts/geometry-results.md).
The Arrow extension metadata of native GeoArrow and `geoarrow.wkb` names a
PostGIS SRID as `{"crs": "<srid>", "crs_type": "srid"}`, GeoArrow's
identifier into the database's `spatial_ref_sys`, and is `{}` for a column
without a CRS.

Set `CUGEO_GEOMETRY_CUDF_LIBRARY` to your native `libcugeo_geometry_cudf.so`. The optional
`CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST` verifies its backend digest. Run Python
with the interpreter of the conda env the library was built against
(`build/native/env/bin/python` for `tools/build_native.sh`), for example in a
uv environment that `UV_PYTHON` names it for. The library loads the env's
libcurl, which needs the env's OpenSSL; another interpreter's `ssl` module
maps its own `libssl.so.3` first, and on a system OpenSSL older than 3.2 the
load fails with `version OPENSSL_3.2.0 not found`. The same
runtime selection is used by
[cugeo-geometry-query](../../../crates/execution/README.md#run-sql-from-local-files).

## Sessions

```text
cugeo.geometry.Session(device=0, *, device_memory_limit=None, memory_resource=None, decimal_width="precision", device_reserve=None) -> cugeo.geometry.Session
```

A session runs queries on one CUDA device in one cuGeo native context.
Creating the session reads `CUGEO_GEOMETRY_CUDF_LIBRARY` and the optional digest pin
but does not initialize CUDA. Its first query or table registration creates
the native context on the device's primary CUDA context, and every later query
runs in that context. `session.sql(text, *, tables, geometry_encoding="auto")` takes the
same arguments as `cugeo.geometry.sql` and returns a `Result` the same way.

```python
import cugeo.geometry

trips = cugeo.geometry.table_from_file("/data/trips.parquet")
with cugeo.geometry.Session(device=0, device_memory_limit=8 << 30) as session:
    counts = session.sql("SELECT COUNT(*) AS n FROM trips", tables={"trips": trips})
    held = session.retained_device_bytes  # the GPU bytes `counts` holds
print(counts.rows)  # still valid: `counts` keeps the native context
```

| Member | Behavior |
| --- | --- |
| `device` | The CUDA device ordinal. The native context and every GPU allocation of the session's queries and results are on this device. A negative ordinal raises `ValueError`. An ordinal with no CUDA device fails the session's first query with `cugeo.geometry.QueryError`, every attribute `None` and `device_memory_exhausted` `False`, because the query's device memory lookup fails before the native context exists. |
| `device_memory_limit` | `None` or a number of bytes of at least the native library's 1 GiB minimum; a smaller limit raises `ValueError`. See the limit rules below. |
| `memory_resource` | `None` for cuGeo's own device pool, or a device memory resource the session allocates from. See [Your own device memory](#your-own-device-memory). |
| `decimal_width` | The Arrow type of every result's `Decimal` columns in its host and device exports: `"precision"` (decimal64 up to precision 18, decimal128 above) or `"decimal128"` (decimal128 at every precision). Any other value raises `ValueError`. See [Decimal widths](#decimal-widths). |
| `device_reserve` | `None`, a number of bytes from 1 to 2\*\*64 - 1 or `"limit"`: on an integrated device, grow cuGeo's device pool ahead of the session's queries. See [Reserving ahead](#reserving-ahead). A bool or another type raises `TypeError`; an int outside 1 to 2\*\*64 - 1 or another string raises `ValueError`. |
| `device_reservation` | What `device_reserve` did when the session last opened its native context, as a dict, or `None`. See [Reserving ahead](#reserving-ahead). |
| `retained_device_bytes` | GPU bytes held by the session's live results, as the native library reports them. Reading it does not wait for a running query. |
| `closed` | Whether `close()` has run. |
| `close()` | Refuses further queries: a later `sql` call raises `ValueError`. Leaving a `with` block calls it. |

Calls on one session run one at a time; a second thread's call waits for the
first to finish. Separate sessions have separate native contexts and run
independently.

Each `Result` holds a reference to its session's native context. The context
and its GPU memory are freed when the session is closed or garbage-collected
and its last `Result`, and the array of every export taken from one, is
released. An exported schema holds no reference. A
`Result` therefore stays valid after its session is closed, as in the example
above.

Without `device_memory_limit`, which is how `cugeo.geometry.sql`'s default
sessions run, each query sizes its GPU budget from the device's free memory when
the query starts. Live results and their device exports already occupy device
memory, so they leave less for the next query, and so does memory other
processes hold; memory they free becomes available to the next query.

With `device_memory_limit`, the session's first query sizes the native
context's budget once: the device's free memory at that moment, capped by the
limit. The budget covers everything the context holds: the running query, the
columns of live results and their device exports, and the geometry and
indexes of its [prepared geometry](#prepared-geometry) objects. A session
limited to 8 GiB that holds results of 3 GiB has 5 GiB left for its next query.

On an integrated device, whose GPU memory is the host's, the native context
also has a bound read when the context is created: the device's allocatable
memory less a host reserve of max(total / 8, 2 GiB), and at least 1 GiB
([device memory limit](../../../backends/cudf/contracts/device-memory.md#device-memory-limit-every-implementation)).
With or without `device_memory_limit`, a default session included, it caps the
GPU memory the context takes beyond the reserve its memory pool already holds:
the process pool's, or what a caller's allocator reports available, to keep
memory for the host and for cuGeo's host spill. A lending allocation that the
pool serves by growing instead can still pass the bound ("Integrated devices"
in the [device memory limit](../../../backends/cudf/contracts/device-memory.md#device-memory-limit-every-implementation)).

A query that runs out of that budget raises `cugeo.geometry.QueryError` with
`device_memory_exhausted` set to `True`. The native allocation and limit
statuses have their refusal class in the
[Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md).
A query that can read an input in row-range partitions first retries
with smaller partitions and fails only when none is small enough. The error's
`retained_device_bytes` names the bytes the session's live results hold;
release those results and run the query again.

### Device memory between queries

```text
cugeo.geometry.set_device_reserve_policy(policy) -> None
```

cuGeo's device pool keeps the GPU memory a query frees as a reserve for later
allocations. By default it keeps the reserve while the process runs queries,
so a query that starts within one second of the previous one reuses it. Once
the process has run no query in a session without a `memory_resource` for one
second, a background thread returns the
reserve to the device; a session's native context also returns it when it is
destroyed. Only free memory goes back: tables, results and other live memory
stay, and so does the unused part of a pool block that holds them. Memory
freed after that return, such as a result you release later, stays in the
reserve until the process next idles after a query, a session's native context
is destroyed, or the native library needs the memory during a later query. A
query after such a pause has the driver map the returned memory again, which
adds to its time.

An application that owns its process, such as a script or a service that
pauses between queries, can keep the reserve instead:

```python
import cugeo.geometry

cugeo.geometry.set_device_reserve_policy("retain")
```

With `"retain"`, every session of the process keeps the reserve for its later
queries, and the CUDA driver returns it when the process exits. `"release"`
restores the default. The choice applies from the next idle return or end of a
session's native context, in sessions already open too. A library that embeds
cuGeo in another application leaves the policy alone: the reserve stays out of
the device's free memory, so the application's other GPU work and other
processes see it as used.

The reserve counts as free GPU memory for cuGeo under either policy. Each
query's budget, and a session's `device_memory_limit` budget, is sized from
the device's free memory plus the reserve, read together so that a return of
the reserve while they are read does not shrink the budget, and the native
library returns the reserve to the device whenever a query needs the memory.
Sessions with a `memory_resource` take no memory from cuGeo's pool, so the
policy does not affect them: their budgets count the device's free memory plus
what the resource reports it can still lend, never the pool's reserve.

`set_device_reserve_policy` loads the native library that `cugeo.geometry.sql`
loads, checked against `CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST` the same way,
and does not initialize CUDA. A string other than `"release"` or `"retain"`
raises `ValueError` and a non-string raises `TypeError`, before the library
loads. A missing or unloadable library or a digest-pin mismatch raises
`cugeo.geometry.QueryError` with no `layer`. When the native
library refuses the policy, the `QueryError` has `layer` `"native"` and the
refusal's `native_status`: `NATIVE_STATUS["NOT_OPERATIONAL"]` from a library
built without CUDA, and `NATIVE_STATUS["CONTEXT_MISMATCH"]` in a process
forked after the library loaded.

### Reserving ahead

On an integrated device, whose GPU memory is the host's, cuGeo's device pool
takes memory from the host as a query allocates, which the operating system
may have to reclaim page by page. `Session(device_reserve=...)` grows the pool
once, ahead of the session's queries, so a query takes memory the pool already
holds:

```python
import cugeo.geometry

with cugeo.geometry.Session(device_reserve="limit") as session:
    result = session.sql(text, tables=tables)
    print(session.device_reservation)
```

`device_reserve` is a number of bytes or `"limit"`, the limit in force: the
smaller of `device_memory_limit` and the integrated bound above. A larger
number is capped at that limit. The growth is made each time the session opens
its native context, before its first query reads input. On a discrete device
and in a session with a `memory_resource` it reserves nothing.

The memory is the process's pool reserve, not the session's. Under the default
`"release"` policy of `set_device_reserve_policy` the pool keeps it for the
next query and the queries that follow it within one second of each other, and
returns it to the device once the process has run no query in a session
without a `memory_resource` for one second, or
when a session's native context is destroyed. Memory freed after that return,
such as a result released later, stays in the reserve until the process next
idles after a query or a session's native context is destroyed. Under
`"retain"` it stays for later queries, and the rest of the system sees it as
used.

`session.device_reservation` is `None` until the session opens its native
context, without `device_reserve`, and when the native call failed, which also
prints an error record to stderr; the queries run on in each case. The first
call that needs the context opens it: a query (`sql`, `sql_chunked`),
[`prepare_geometry`](#prepared-geometry), or a registration with
[`table_from_arrow`](#arrow-and-result-sources) or
[`table_from_cudf`](#cudf-attribute-sources). Otherwise it is a dict:

| Key | Value |
| --- | --- |
| `outcome` | `"reserved"`; `"not_applicable"` on a discrete device or with a `memory_resource`, nothing reserved; `"refused"` when the device refused the growth, which was trimmed back so the queries grow the pool on demand |
| `requested_bytes` | The number given, or 2**64 - 1 for `"limit"` |
| `target_bytes` | The request capped at the limit in force; 0 when not applicable |
| `reserve_before_bytes`, `reserve_after_bytes` | The pool's free reserve before and after the growth |
| `elapsed_ms` | The growth's time |
| `cuda_status` | The CUDA driver status of a refused growth; 0 otherwise |

### Your own device memory

By default a session's queries, results and device exports take GPU memory
from a stream-ordered pool cuGeo keeps for the process. An application that
already manages GPU memory with RMM can give the session its own resource
instead:

```python
import cugeo.geometry
import rmm

pool = rmm.mr.PoolMemoryResource(rmm.mr.CudaMemoryResource(),
                                 initial_pool_size=2 << 30, maximum_pool_size=16 << 30)
trips = cugeo.geometry.table_from_file("/data/trips.parquet")
with cugeo.geometry.Session(device=0, memory_resource=pool) as session:
    counts = session.sql("SELECT COUNT(*) AS n FROM trips", tables={"trips": trips})
print(counts.rows)
```

The session then allocates every GPU byte it uses from `pool`: the Parquet
columns it reads, each query's working memory, libcudf's temporaries during its
calls, and the columns of its results and their device exports. The temporaries
are the exception when the application made a resource RMM's current device
resource (`rmm.mr.set_current_device_resource`) before the session's first
query: libcudf then allocates them from that resource, and cuGeo does not count
them. cuGeo counts every other byte, so `device_memory_limit`,
`retained_device_bytes` and device exhaustion errors work as they do on
cuGeo's pool. When `pool` cannot allocate and raises `MemoryError`, cuGeo treats
it as an exhausted device: the query retries with smaller partitions where it
can, and otherwise raises `cugeo.geometry.QueryError` with the bytes the
session's live results hold. The [Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md)
gives the native allocation status's refusal class. The session's
native context keeps a reference to `pool` until the session is closed and its
last `Result` and exported array are released, so the pool outlives every
buffer it lent.

`memory_resource` is an RMM `DeviceMemoryResource` on the session's device
(the `rmm-cu13` package; see [RMM versions](#rmm-versions)), a
[`cugeo_device_allocator` capsule](#a-c-allocator-as-a-capsule), or any object
with the same two methods:
`allocate(nbytes, stream)` returns a device pointer as an `int`, and
`deallocate(pointer, nbytes, stream)` frees it. `stream` is the CUDA stream
the memory is used on, an object with `__cuda_stream__` (an RMM `Stream` for an
RMM resource). The memory must be 256-byte-aligned device memory, not managed
memory. cuGeo calls these methods from its own threads, concurrently, and
holds the GIL for each call. Any other exception than `MemoryError` also
refuses the allocation and is reported through `sys.unraisablehook`; a
`KeyboardInterrupt` is kept instead, and the `sql` or `Result` call that was
running raises that same exception once its GPU work ends, whatever the
`SIGINT` handler; one raised while garbage collection released memory is
raised by the next such call. Once cuGeo
passes a buffer to `deallocate`, the session stops counting it, even if the
call raises.

Each query's budget is sized from the device's free memory plus what the
resource can still lend from memory it already holds. For an RMM chain over a
`PoolMemoryResource`, that is the pool's size less the bytes it has lent,
counted by the first `StatisticsResourceAdaptor`, `TrackingResourceAdaptor`
or `LimitingResourceAdaptor` above the pool, or by the session itself when
there is none; a `LimitingResourceAdaptor` also caps it. Count through an
adaptor when other code allocates from the same pool, or the session expects
more room than the pool has and spills when an allocation is refused. Any
other object can report the number from an optional `available_bytes()`
method, returning an `int` or `None`. Without a report, memory the resource
holds in reserve counts as used: a pool that reserves most of the device
leaves each query a small budget, so queries read their inputs in smaller
partitions or raise a device exhaustion error sooner.

### A C allocator as a capsule

An application whose device memory comes from native code, such as its own
pool or an RMM build of another release series, gives the session C callbacks
instead of a Python object. `memory_resource` takes a PyCapsule named
`cugeo_device_allocator` whose pointer is this struct:

```c
typedef struct {
    size_t struct_size; /* sizeof this struct, or more */
    void *state;
    void *(*allocate)(void *state, size_t bytes, size_t alignment, void *stream);
    void (*deallocate)(void *state, void *pointer, size_t bytes,
                       size_t alignment, void *stream);
    int (*available)(void *state, size_t *bytes); /* or NULL */
} cugeo_device_allocator;
```

`allocate` returns `bytes` of device memory on the session's device, aligned to
`alignment` (a power of two) and usable in stream order on `stream`, a
`CUstream` (NULL is CUDA's legacy default stream). It returns NULL to refuse;
cuGeo then spills, retries smaller or raises a device exhaustion error, as
for a `MemoryError` above. A block that is not aligned to `alignment` goes back
through `deallocate` and counts as a refusal. `deallocate` frees a block
`allocate` returned, with the same `bytes` and `alignment`, in stream order on
`stream`; from that call on the session no longer counts the block.
`available`, when it is not NULL, stores the bytes `allocate` can still lend
from memory it already holds and returns 0, the report `available_bytes()`
gives for a Python object; any other return reports nothing. cuGeo calls the
three from its own threads, concurrently, without the GIL, and they must not
call into cuGeo. No `rmm` package is imported, so a capsule works with any
cuGeo build whatever the application's RMM series.

The session copies the struct when it is created and keeps a reference to the
capsule. `close()` drops the session's reference, and each `Result` and
exported array keeps its own until it is released. When the last reference goes, every block
has been freed, so the capsule's destructor is where `state` is freed:

```c
static void destroy(PyObject *capsule) {
    cugeo_device_allocator *allocator =
        PyCapsule_GetPointer(capsule, "cugeo_device_allocator");
    free_my_pool(allocator->state); /* the application's own release */
    free(allocator);
}

/* allocator->state, ->allocate and ->deallocate set by the application */
PyObject *capsule = PyCapsule_New(allocator, "cugeo_device_allocator", destroy);
```

A capsule of another name raises `TypeError`. A `struct_size` smaller than the
struct, or a NULL `allocate` or `deallocate`, raises `ValueError`. Both are
raised by the `Session` constructor.

### RMM versions

A process loads `librmm.so` once, and every library that needs it uses the copy
loaded first. cuGeo's native library and the `rmm` Python package each need the
`librmm.so` of the RMM release series they were built against, such as 26.10 or
26.12, so an RMM resource works only when the two series match.
`cugeo.geometry.build_identity().component("rmm").version` reports cuGeo's
series; install the `rmm-cu13` release with the same major and minor version.

If `rmm` of another series is imported first, cuGeo cannot load its native
library in that process. The first query of every session, and
`cugeo.geometry.build_identity()`, raise `cugeo.geometry.QueryError` with
`conflicting_library` `"librmm.so"` and a non-`None` `refusal_class` before
cuGeo allocates anything. Use the matching RMM release series. If a
cuGeo query runs first, `import rmm` raises rmm's own `ImportError` instead.
A resource written without `rmm`, such as one over CUDA's stream-ordered allocator or a
[capsule](#a-c-allocator-as-a-capsule), loads no `librmm.so` and works with
any cuGeo build.

## Prepared geometry

```text
session.prepare_geometry(table, *, geometry) -> cugeo.geometry.PreparedGeometry
cugeo.geometry.prepare_geometry(table, *, geometry, device=0) -> cugeo.geometry.PreparedGeometry
```

A query over a `Table` reads, decodes and indexes its geometry column every
time it runs. When several queries join against the same Parquet file, such as
a table of zone boundaries, prepare that column once. The session then keeps
the decoded geometry and the region index built over it in GPU memory, and
each later query that names the prepared object uses them:

```python
import cugeo.geometry

zones = cugeo.geometry.table_from_file("/data/zone.parquet")
trips = cugeo.geometry.table_from_file("/data/trip.parquet")
with cugeo.geometry.Session() as session:
    prepared = session.prepare_geometry(zones, geometry="z_boundary")
    query = ("SELECT z.z_name, COUNT(*) AS n FROM trip t JOIN zone z "
             "ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) "
             "GROUP BY z.z_name")
    first = session.sql(query, tables={"trip": trips, "zone": prepared})
    second = session.sql(query, tables={"trip": trips, "zone": prepared})
    print(prepared.stats().geometry_hits)  # 1: the second query decoded nothing
```

`table` is a `Table` that reads a Parquet file or dataset directory, and
`geometry` names its binary WKB geometry column. Preparing creates the session's
native context, as a first query does, and reads nothing. The first query that
reads the whole column decodes it and keeps the decoded geometry for the
object. The first query with a spatial join over every row of the column, in
file order, prepares the region index and keeps it too. A later query that
reads the whole column uses the kept geometry, and one with such a join also
uses the kept index. A query that reads part of the column (a filter on the zone
table, for example) reads and decodes that part, as for a `Table`. Other
columns of the file are read from the file by every query. Results are the
same as with the `Table`.

The module-level function prepares the column in the default session of
`device`, which `cugeo.geometry.sql` on that device uses.

### Identity and lifetime

The object is the identity of what the session keeps. Preparing the same
`Table` twice gives two objects that share nothing, and cuGeo keeps no cache
by path: a `Table` bound in `tables` reads its file afresh.

| Member | Behavior |
| --- | --- |
| `table`, `geometry`, `device` | The `Table`, the column name and the session's CUDA device. |
| `stats()` | A `cugeo.geometry.PreparedGeometryStats`, or `None` once the object is released or its session is closed. It does not wait for a running query. |
| `release()` | Frees the kept geometry and index now. A query running with them keeps them until it returns. |

Garbage collection of the object releases it too, and so does closing its
session. Results read through the object stay valid after it is released. A
later query that names a released object raises `ValueError`. The object
belongs to its session: a query of another session that names it raises
`cugeo.geometry.QueryError` with `stage` `"input_load"` and no refusal class.

The kept geometry and index are GPU memory of the session's native context.
Under `device_memory_limit` they count against the limit. They are not part of
`retained_device_bytes`, which counts results. Kept geometry and indexes
give way to queries that do not use them: an object or table passed to a
query that it does not read, or a registered table's geometry column it does
not project, counts as unused. A query counts what it does not use as free
GPU memory when it sizes its work; without a limit, the first sizing, before
the query is planned, counts only what the query does not name, so an object
or table it names but does not read is not yet counted there. When one of its
GPU allocations would fail, with or without a limit, the session releases
kept state the query does not use and makes the allocation again, in this
order: registered tables before prepared objects, kept indexes before kept
geometry, least recently used first, until enough is released. The spatial
geometry engine's own allocations are not retried this way, so before it
decodes a region input that fits only with that state released, the session
releases as much of it as the input lacks. When an allocation still fails,
or one of the spatial geometry engine's own allocations fails, the query
releases the kept indexes of what it does not use and runs again; if that
releases nothing, or it runs out of memory again, it releases their kept
geometry too and runs again. Only then does it retry in smaller partitions.
An object or column a running query reads keeps its geometry and index, and
a query read in chunks keeps them until its last chunk is read or it is
closed. The next query that uses an object decodes its column again, from
the same files, whose change checks still apply, and prepares its index
again.

| `PreparedGeometryStats` field | Value |
| --- | --- |
| `materialized` | Whether the session holds decoded geometry for the object now: `False` before the first decode and after the geometry was evicted. |
| `decodes` | Loads that read and decoded the column for the object: 1 after the first, and one more for each decode after an eviction. |
| `geometry_hits` | Loads that used the kept geometry instead of reading and decoding the column. A query that binds the object under two names loads it twice. |
| `geometry_evictions` | Kept geometries released for a query that needed the memory. |
| `index_preparations`, `index_hits` | Region indexes prepared and kept for the object, and queries that used a kept index instead of preparing one. |
| `index_evictions` | Kept indexes released for other queries. |
| `index_retained` | Whether an index is kept now. |
| `geometry_device_bytes`, `index_device_bytes` | GPU bytes of the kept geometry and index. |
| `row_count`, `file_count` | Rows and files of the source; a registered table has no files. |

`decodes`, `geometry_hits` and `geometry_evictions` count over the object's
whole life. The other fields describe the decoded geometry the session holds
now: while `materialized` is `False` they read 0 or `False`, and after a
decode that follows an eviction the index counters start again from 0.

### Changed files

When a query decodes the column for the object, cuGeo records each source
file's device, inode, size, modification time and status-change time. Every
later query that names the object checks them first. If a file was replaced,
rewritten, truncated or touched, the query raises `cugeo.geometry.QueryError`
with `native_status` equal to `cugeo.geometry.NATIVE_STATUS["IO_ERROR"]` and
returns no rows; so does every query after it. To read the changed file,
prepare the `Table` again. A write that keeps all five values, or a
filesystem that does not maintain them, goes undetected.

### Errors

`prepare_geometry` raises `TypeError` for a `table` that is not a `Table` or
a `geometry` that is not text, `ValueError` for an empty `geometry` or a
closed session, and `cugeo.geometry.QueryError` with `stage`
`"source_binding"` for a `Table` it cannot prepare:

| `Table` | Failure |
| --- | --- |
| Another reader: Shapefile, FlatGeobuf, OSM PBF, GeoJSON or CSV | The planner refuses the source at `source_binding`; see `UnsupportedFormat` in the [Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md). |
| Reader options | The planner refuses the option; see `UnsupportedOption` in the [Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md). |
| An extension that names no reader | This is not a refusal (`refusal_class` is `None`); name the reader with `format`. |

A `geometry` the file does not have is not checked: no query decodes it for
the object, and `stats().materialized` stays `False`.

## Results

A `cugeo.geometry.Result` refers to the result's columns in GPU memory. Its
schema and row count are read without copying data:

| Attribute | Value |
| --- | --- |
| `columns` | Tuple of column names in SQL output order. Duplicate names are preserved. |
| `types` | Tuple of PostgreSQL type names, such as `"bigint"` or `"text"`. |
| `schema` | Tuple of `(column name, type name)` pairs. |
| `type_metadata` | Tuple of the core's type dictionaries, including nullability, temporal units, and decimal precision/scale. |
| `len(result)` | The number of rows. |

Column types and their nullability are available even when there are no rows
or every value is NULL. For a timestamp measured in microseconds, for example,
the corresponding metadata contains:

```python
{"data": {"kind": "Timestamp", "detail": {"unit": "microsecond"}}, "nullable": True}
```

A `Result` gives its data in these forms:

| Form | Data location | Copy |
| --- | --- | --- |
| `rows`, iteration | Python objects | Device to host once, then one Python object per value |
| `to_arrow()`, `to_pandas()`, `__arrow_c_stream__` | Host memory, columnar | Device to host once, shared by every host form |
| `to_geopandas()` | Host memory: Arrow-backed attributes and Shapely/GEOS geometry objects; NULL has no geometry object | Cached host transfer; geometry objects constructed on each conversion |
| `__arrow_c_device_array__`, `__arrow_c_device_stream__`, `export(stream=...)` | GPU memory | None; the export refers to the result's columns |
| `to_cudf()` | GPU memory | Whatever cuDF's Arrow device import copies |

The first host form you read copies the columns from the GPU to a columnar
host table, which the `Result` keeps. Later host forms read that table.

cuGeo allocates the host table's buffers separately for each result.

### GeoPandas host frame

Use `result.to_geopandas(geometry=None)` to convert an existing retained result
into a host GeoPandas frame. Install the optional host dependencies with
`uv sync --extra geopandas`. This extra pins GeoPandas 1.1.4, Shapely 2.1.2 and
PyArrow 25.0.1. The uv project explicitly overrides cuDF's declared PyArrow
`<24` bound. Conversion also checks the loaded GEOS 3.13.1/C API 1.19.2;
a Shapely source build can load a different GEOS. Importing cuGeo or constructing
a source requires none of these optional packages and initializes no CUDA.

```python
frame = result.to_geopandas()                 # exactly one typed Geometry output
frame = result.to_geopandas(geometry="west")  # choose among multiple outputs
```

Omitting `geometry`, or passing `None`, selects the sole canonical Geometry
output. An explicit selector is an exact text output label. A non-text selector
raises `TypeError`; zero or several candidates without a selector, a missing,
ambiguous or non-Geometry label, and duplicate output labels raise `ValueError`.
Binary and Geography are not candidates. Selection applies to this call only.
A logical frame's `set_geometry(...).collect()` also produces typed Geometry
outputs that this method can select.

cuGeo checks every Geometry output before importing its Arrow representation.
Only XY with absent, unknown or a known uniform authority/full-definition CRS
is admitted. Absent and unknown present as `crs=None`; known declarations use
their full WKT2/PROJJSON meaning in GeoPandas. Opaque and per-value declarations
receive a capability refusal. A row-decided CRS is admitted only when neither
its Arrow metadata nor its EWKB rows name an SRID. cuGeo infers no EPSG code
from a PostGIS label and changes no coordinates.

Conversion checks the actual published Arrow layout, including any publication
promotion, against this qualified consumer profile:

| Published layout | Admitted XY families |
| --- | --- |
| EWKB `large_binary`, `geoarrow.wkb` over `large_binary` | Point, LineString, Polygon, MultiPoint, MultiLineString, MultiPolygon, GeometryCollection |
| Native GeoArrow, struct with nonnullable binary64 x/y fields, nested in nonnullable large lists | Point, Polygon, MultiLineString |

Native LineString fails on all-NULL input; native MultiPoint can lose EMPTY
members; native MultiPolygon can crash on EMPTY members. Native GeometryCollection
is unqualified. These layouts are refused even for zero rows or particular rows
without the problematic values. WKB/EWKB qualification includes nested collections,
NULL, typed EMPTY and EMPTY-member cases against captured PostGIS publication.
This consumer support adds no native geometry decoder; a producer must already
be able to return the requested retained Geometry.

Every Geometry output becomes a geometry array, then the selected label becomes
active. An unsupported non-active output refuses the whole conversion with
`QueryError`, `refusal_class="missing_capability"`, `stage="export"`,
`layer="frontend"`. Unqualified consumer versions and layouts use the same refusal.
Arrow allocation and capacity failures raise `QueryError` with
`refusal_class="resource_limit"`, `stage="export"`, `layer="frontend"` and the
original exception as cause. Allocation failures set `host_memory_exhausted=True`
and SQLSTATE `53000`; capacity failures use `False` and `54000`. Neither sets a
native status, SQL code or device-exhaustion flag. Ordinary `MemoryError` propagates.
Publication keeps each form's [EMPTY-member rules](../../../backends/cudf/contracts/geometry-results.md).

Attributes retain `pandas.ArrowDtype` and the complete
`frame.attrs["arrow_field_metadata"]` mapping described below. Arrays attach by
position: order, duplicates, NULL payload and ordinary columns named `index`
remain intact beside a fresh `RangeIndex(0, len(result))`.
Conversion reuses the result's cached native host table; each Arrow import is
fresh. The returned frame remains readable after the Result, sources, Arrow
wrappers and Session are released. A copied host-rows-only Result cannot export
Arrow and raises `ValueError` without executing another query.

### Rows

`result.rows` is a tuple of row tuples, converted from the host table on first
access. Iterating a result iterates its rows. Row multiplicity and SQL
ordering are preserved.

| SQL value | Python representation |
| --- | --- |
| NULL | `None` |
| Boolean, integer, floating-point, text | `bool`, `int`, `float`, `str` |
| Binary / `bytea` | `bytes` |
| Geometry | `bytes` as `geometry_encoding` publishes it: PostGIS EWKB (the SRID included when nonzero) or ISO WKB; a native GeoArrow column as ISO WKB |
| Exact numeric | Lossless decimal text in a `str` |
| Date | Signed integer days since 1970-01-01 |
| Timestamp or interval | Signed integer ticks; read the unit from `type_metadata` |

Pickling or copying a `Result` (`copy.copy`, `copy.deepcopy`) gives a `Result`
with the same rows that holds no GPU memory. Such a copy has no Arrow exports:
its Arrow methods raise `ValueError`.

### Arrow host table

`result.to_arrow()` returns a `pyarrow.Table` over the host table. The
`pyarrow.Table` holds its own reference to the host buffers, so it stays valid
after the `Result` and its session are released. It requires pyarrow; the
API tests use pyarrow 25.0.1 from the `test` dependency group.

```python
table = result.to_arrow()
frame = result.to_pandas()
```

`to_pandas()` returns a `pandas.DataFrame` whose columns have
`pandas.ArrowDtype` types, so every value, NULL and Arrow type is kept. Geometry
and `bytea` columns both have the type `large_binary[pyarrow]`, and NUMERIC and
`text` both `large_string[pyarrow]`. To tell them apart, read
`frame.attrs["arrow_field_metadata"]`, which maps each column name to its Arrow
field metadata, as listed in the table below. Pandas operations that build a new
frame may not carry `attrs` over.

A result with duplicate column names raises `ValueError`: pandas allows them,
but a label would then select several columns, and the Arrow round trip of
such a frame is ambiguous. `to_pandas()` requires pandas and pyarrow.

On the first Arrow schema request or host copy, cuGeo copies the result's
native schema into host memory. It reads metadata and allocates no GPU
buffers or events. The `Result` keeps that schema for later host copies.

Other Arrow libraries can read the host table through
`result.__arrow_c_stream__()`, an `arrow_array_stream` capsule of the
[Arrow PyCapsule interface](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html)
with one batch. Each call returns a new capsule. `requested_schema` is accepted
but not applied: no export casts.

Host and device exports give each column the same Arrow format, chosen by the
`kind` in its `type_metadata`:

| `kind` | SQL type name | Arrow format |
| --- | --- | --- |
| `Boolean` | `boolean` | `b` |
| `Int32`, `Int64` | `integer`, `bigint` | `i`, `l` |
| `Float64` | `double precision` | `g` |
| `Decimal` | `numeric` | `d:p,s,64` (decimal64) for precision 1 to 18 and `d:p,s` (decimal128) for 19 to 38, with the column's precision and scale; `d:p,s` at every precision in a `decimal_width="decimal128"` session |
| `Numeric` | `numeric` | `U` decimal text, with the field metadata `spatial-cudf.logical-type=numeric` |
| `Text` | `text` | `U` |
| `Binary` | `bytea` | `Z` |
| `Geometry` | `geometry` | by `geometry_encoding`: `Z` EWKB with the field metadata `spatial-cudf.geometry-encoding=ewkb`; `Z` with the `geoarrow.wkb` extension type; or native GeoArrow, `+s` (Point) or `+L` with a `geoarrow.<type>` extension type |
| `Date` | `date` | `tdD` |
| `Timestamp` | `timestamp without time zone` | `tsm:` or `tsu:` |
| `Duration` | `interval` | `tDm` or `tDu` |

### Decimal widths

A `Decimal` column has the precision and scale of its SQL type. `SUM` over a
`bigint` or over a decimal of precision up to 18 is `numeric(38,s)` with the
argument's scale `s`, and `+`, `-` and `*` of decimals widen up to precision
38. A `numeric` without a declared precision, such as `AVG`, is the
`Numeric` text column of the table above.

By default each `Decimal` exports at the width its precision needs:
decimal64 for precision 1 to 18, which is the column's GPU storage, and
decimal128 for 19 to 38. A session created with `decimal_width="decimal128"`
exports every `Decimal` as decimal128, for consumers that read only that
width. A device export of such a session copies each decimal64 column into
decimal128 GPU memory of its own, 16 bytes a row, admitted against the
session's device memory like the export's other buffers and freed with the
export; the query's computation is the same either way. pyarrow, pandas
(`ArrowDtype`) and cuDF read both widths.

```python
with cugeo.geometry.Session(decimal_width="decimal128") as session:
    sums = session.sql("SELECT SUM(fare) AS total FROM trips", tables={"trips": trips})
    sums.to_arrow().schema.field("total").type  # decimal128(38, s), s the scale of fare
```

### Arrow device export

`__arrow_c_device_array__()` returns new `arrow_schema` and
`arrow_device_array` capsules; `__arrow_c_device_stream__()` returns an
`arrow_device_array_stream` capsule with one batch. Both describe the GPU
columns of the result without copying them. Pass the `Result` itself to a
consumer that accepts the Arrow PyCapsule device interface. Both methods
ignore `requested_schema` and raise `NotImplementedError` for any other
keyword argument whose value is not `None`.

These exports are unbound, as the PyCapsule interface requires: the consumer
must make its stream wait on the array's `sync_event` before it reads the
buffers, and must finish every read before it releases the array. The array
capsule holds a reference to the result and its native context until the
consumer releases it, so the result's GPU memory stays allocated even after
the `Result` is garbage-collected. The schema capsule holds only the schema:
a consumer that keeps it, or never releases it, keeps no GPU memory
allocated.

To have cuGeo order the export on your own CUDA stream, bind it:

```python
# my_stream: an int CUDA stream handle, or an object with __cuda_stream__
exported = result.export(stream=my_stream)
schema, array = exported.__arrow_c_device_array__()
```

`stream` is an `int` CUDA stream handle or an object with `__cuda_stream__`, on
the result's device. Before `export` returns, `stream` waits for the result, so
work you queue on `stream` can read the buffers without waiting on `sync_event`.
Releasing the array synchronizes `stream` before cuGeo frees anything, and
`stream` must stay valid until then. A consumer that moves a column out of the
array and releases it after the array must finish its own reads of that column
first; that release does not use `stream`. A stream that is capturing a CUDA
graph raises `cugeo.geometry.QueryError` with `native_status` equal to
`cugeo.geometry.NATIVE_STATUS["INVALID_ARGUMENT"]`. The object `export` returns
hands its capsules over once; a second `__arrow_c_device_array__` call raises
`ValueError`.

### cuDF

`result.to_cudf()` imports the device export with
`pylibcudf.Table.from_arrow` and returns a `cudf.DataFrame` on the GPU. It
requires cudf and pylibcudf built against a libcudf compatible with the native
library's.
A `Decimal` column becomes a `cudf.Decimal64Dtype` or `cudf.Decimal128Dtype`
column, as its Arrow width ([Decimal widths](#decimal-widths)) selects.

The frame's columns are the result's GPU memory, and dropping the frame
releases it. `to_cudf()` binds the export to the CUDA legacy default stream,
as `result.export(stream=...)` does to yours: that stream waits for the result
before cuDF imports it, and the release synchronizes it before cuGeo frees
anything. cuDF queues its work on its default stream, which is the legacy
default stream, or the calling thread's per-thread default stream when
`CUDF_PER_THREAD_STREAM=1`. Synchronizing the legacy default stream also waits
for work queued earlier on every blocking stream, per-thread default streams
included, so dropping the frame waits for the cuDF work that reads it. Work
that reads the frame on a non-blocking stream, such as a pylibcudf call given
such a `stream`, must finish before you drop the frame.

Some results cannot become a `cudf.DataFrame` without losing a column or its
meaning:

- a `bytea` or geometry column: libcudf imports no Arrow binary column;
- an arbitrary-precision NUMERIC column, which cuDF would read as plain
  strings;
- duplicate column names, of which a `cudf.DataFrame` keeps one column.

For these, `to_cudf()` raises `cugeo.geometry.QueryError` before it imports
cudf, with a non-`None` `refusal_class`, `stage` `"export"` and `layer`
`"frontend"`. Pass the `Result` to
another Arrow device consumer instead, or select the columns cuDF can hold.

### Results in chunks

```text
cugeo.geometry.sql_chunked(text, *, tables, device=0, chunk_read_limit=0, geometry_encoding="auto") -> cugeo.geometry.ChunkedResultReader
Session.sql_chunked(text, *, tables, chunk_read_limit=0, geometry_encoding="auto") -> cugeo.geometry.ChunkedResultReader
```

`sql_chunked` runs a query whose result you read a part at a time, as
libcudf's chunked Parquet reader reads a file. Each chunk is a `Result`, so a
streamed join result never has to sit in GPU memory whole:

```python
reader = session.sql_chunked(
    "SELECT t.t_tripkey, z.z_zonekey FROM trip t JOIN zone z "
    "ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
    tables=tables, chunk_read_limit=256 << 20)
while reader.has_next():
    chunk = reader.read_chunk()
    write(chunk.to_arrow())
```

`chunk_read_limit` bounds the GPU bytes of each chunk; a chunk holds at least
one row even when that row alone passes the limit. With 0, a chunk is one
page of the join, or a slice of a sorted result. The first chunk is computed before
`sql_chunked` returns, and each `has_next()` that finds no chunk waiting
computes the next one, on the session's native context and under the
session's lock. Iterating over the reader gives the same chunks.
`read_chunk()` raises `ValueError` when no chunk is left.

Every chunk has the reader's `columns`, `types`, `type_metadata` and Arrow
schema (`reader.__arrow_c_schema__()`). An unordered result's chunks hold
its rows as a multiset; an `ORDER BY` result's chunks hold its rows in
order. A query whose result reads a spatial, equality or KNN join through
filters and projections, with or without an `ORDER BY` (but no `LIMIT`),
streams: `reader.streamed` is true, and each chunk holds at least one row,
or the one chunk holds none for an empty result. Any other query, such as an
aggregate, returns its whole result as the one chunk, and so does a query
whose input cuGeo reads in chunks or in partitions to fit GPU memory (a
Parquet input too large to load whole, or a retry after the GPU ran out):
`reader.streamed` is false, and the whole result must fit in GPU memory.

Under `geometry_encoding="auto"`, a geometry column that the plan proves to
be a LineString or MultiLineString (Polygon or MultiPolygon), such as
`ST_Buffer` of a region, is `geoarrow.wkb` in every chunk of a streamed
result. `sql` gives such a column the Multi GeoArrow type when its rows
allow it, but a chunked read fixes its schema before the first row exists.
Explicit `"geoarrow"` and single-family columns keep their GeoArrow type. An
explicit `"geoarrow"` column whose type the plan leaves to the rows, such as
a decoded column of undeclared families, has no type before the first row,
so its query returns its whole result as the one chunk (`reader.streamed`
is false), with the type the rows decide.

The chunks you hold count against the session's `device_memory_limit` and
GPU memory. When the next chunk does not fit beside them, the read raises
`QueryError`. A native allocation or limit status sets
`device_memory_exhausted` and has its refusal class in the
[Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md).
Release held chunks and start a new reader; a failed read ends this reader,
and each later read raises the same error. A `KeyboardInterrupt` from a Python `memory_resource` during a
read does not end the reader: the read raises it, the chunk it computed stays
unread, and the next read returns that chunk. `close()`, leaving a `with`
block or garbage collection cancels
the work not yet done; chunks already read stay valid. A reader keeps
working after its session is closed.

`reader.__arrow_c_device_stream__()` hands the unread chunks to an Arrow
device stream consumer, one unbound export per `get_next`, as
`Result.__arrow_c_device_array__` exports one. The stream takes the chunks:
the reader is closed afterwards. A failed read or export returns `EIO` from
`get_next`, with the error's message from `get_last_error`, and ends the
stream: every later `get_next` returns `EIO` with the same message.

## cuDF attribute sources

```text
session.table_from_cudf(frame, *, copy, producer_stream=None) -> cugeo.geometry.RegisteredTable
cugeo.geometry.table_from_cudf(frame, *, copy, producer_stream=None, device=0) -> cugeo.geometry.RegisteredTable
```

Register an actual `cudf.DataFrame` for SQL on the selected session. `copy` is
required and must be Boolean. Use `copy=True` when the producer or an alias may
write its buffers later: the snapshot is complete before registration returns.
With `copy=False`, keep borrowed buffers immutable through their final consumer,
including the interval before a deferred dataframe collects.

```python
import cudf
import cugeo.geometry as geo

frame = cudf.DataFrame({"key": [1, 1, 2], "payload": ["a", "b", "c"]},
                       index=[7, 3, 7])
frame = frame.reset_index().rename(columns={"index": "row_label"})
with geo.Session() as session:
    source = session.table_from_cudf(frame, copy=True)
    result = session.sql("SELECT row_label, payload FROM t ORDER BY row_label, payload",
                         tables={"t": source})
    assert result.rows == ((3, "b"), (7, "a"), (7, "c"))
```

Column labels must be unique text. Promote index values into ordinary columns
when they carry meaning, as above; an unpromoted index supplies no query key,
ordering or alignment. Text named `geometry` remains text. This entry point
accepts attributes, with no geometry/Binary WKB declarations or CRS inference.
It preserves NULL separately from NaN and declared decimal precision/scale.
It follows the [column normalization rules](#columns), including exact seconds
to milliseconds and half-even nanoseconds to microseconds for negative ties too.
cuDF represents date inputs as timestamps; registration follows that actual
dtype. Categorical and binary dtypes raise a capability gap during registration.
Other unsupported columns, including timezone-bearing timestamps, retain
capability-gap errors when selected, without casts.

Sliced masked or string columns are copied on the GPU through public producer
APIs before Arrow export; unaffected fixed-width columns keep their borrows.
Those conversions use the producer's current resource and stay producer-owned.
Native importer copies use the selected Session resource and budget and count
in `owned_device_bytes`. That counter excludes producer conversions and buffers.
cuGeo makes no host payload copy during registration. A producer array's public
release runs once under the GIL; borrowed storage and supplied Python stream
objects remain retained until their consumers release them. Source release,
Session closure and retained results follow [Memory and lifetime](#memory-and-lifetime).

`producer_stream=None` uses ordinary cuDF default-stream semantics. An explicit
live integer handle or version 0 `__cuda_stream__` object orders work queued
before handoff onto cuDF's actual default stream, before any export or conversion.
The current CUDA context must agree with the selected Session and is preserved.
Callers retain raw handles and prevent writes after handoff while buffers are
borrowed. Invalid context/device and capture errors retain native status codes
with no refusal class; unsupported columns retain `missing_capability`.

cuDF imports are lazy. The existing locked `test` group selects the
[producer owner-release source build](../../../tools/pylibcudf/README.md).
The `python-api` suite requires actual cuDF/pylibcudf APIs, a matching RAPIDS
series and actual ingress/export tests. Missing packages or producer capability
fail qualification. Each newly built producer artifact needs its own owner
qualification; matching version strings alone do not qualify its bytes.

## Arrow and Result sources

```text
session.table_from_arrow(obj, *, geometry=None, copy=False) -> cugeo.geometry.RegisteredTable
cugeo.geometry.table_from_arrow(obj, *, geometry=None, copy=False, device=0) -> cugeo.geometry.RegisteredTable
```

Registers data already in memory as a source held on the session's GPU. Bind
the returned table in `tables` like a file source. Only the registering
session's queries can read it; the module-level function registers in the
default session of `device`, which `cugeo.geometry.sql` on that device uses.

`obj` is a `Result` of the same session, or an object exposing one of the
Arrow PyCapsule methods. The first of these that `obj` has is used:
`__arrow_c_device_array__`, `__arrow_c_device_stream__`, `__arrow_c_array__`,
`__arrow_c_stream__`. A `pyarrow.Table` and a `pyarrow.RecordBatch` qualify,
as does any Arrow C device producer.

```python
import cugeo.geometry
import pyarrow.parquet as pq

with cugeo.geometry.Session() as session:
    trips = cugeo.geometry.table_from_file("/data/trips.parquet")
    fares = session.sql("SELECT t_tripkey, t_fare, t_pickuploc FROM trips WHERE t_fare > 10",
                        tables={"trips": trips})
    # The Result's GPU columns become a source: no copy to host memory.
    expensive = session.table_from_arrow(fares)
    zones = session.table_from_arrow(pq.read_table("/data/zones.parquet"),
                                     geometry={"z_boundary": "wkb"})
    counts = session.sql(
        "SELECT z.z_name, COUNT(*) FROM e JOIN z "
        "ON ST_Contains(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(e.t_pickuploc)) "
        "GROUP BY z.z_name",
        tables={"e": expensive, "z": zones})
```

### Memory and lifetime

| Input | Result |
| --- | --- |
| A `Result` | The table keeps the Result's GPU columns and gets its own row identity. Text, binary and WKB geometry columns follow the queried libcudf threshold in [Columns](#columns). A column with 64-bit offsets below that threshold gets a 32-bit copy of its offsets, (rows + 1) × 4 bytes counted in `owned_device_bytes`; at or above it, the 64-bit offsets are kept. Its data bytes are not copied. |
| One CUDA record batch | Borrowed: the table reads the producer's buffers, which must not change while the table is alive. With `copy=True` it is copied. |
| Several CUDA batches, a stream, or host memory | Copied into GPU memory the table owns. A stream is read to its end during the call, one batch at a time: each batch is copied and released before the next is read. Without `copy=True`, a stream's first CUDA batch is held until the second is read, since a stream of that one batch borrows it. A host batch is copied in row slices, each sized from the GPU memory the session has free when it starts (under its `device_memory_limit`, if any); a batch that fits is one slice, and a slice the GPU memory refuses is retried in smaller slices. So the copy's peak is one slice plus the rows already copied; each column is then assembled whole beside its slices, as for several batches. The table is the one a whole copy gives, and a batch with one fault is refused as a whole copy refuses it; of a batch with several faults, which one is reported may differ. |

A CUDA batch's `sync_event` is waited on before the batch is read. Each Arrow
release callback the producer handed over runs exactly once: before the call
returns for copied input, and for borrowed input once the table is released
and no running query reads it. The table stays valid after its session is
closed, and `Result`s read from it stay valid after it is released. `release()`
frees its GPU memory immediately; a later query naming it raises `ValueError`.

| Member | Behavior |
| --- | --- |
| `device` | The CUDA device ordinal the table is on. |
| `row_count`, `len(table)` | The number of rows. |
| `owned_device_bytes` | GPU bytes the registration allocated: uploads, copies and normalized columns. Borrowed producer buffers and geometry kept decoded are not counted. |
| `stats()` | A dict of geometry column name to `PreparedGeometryStats`, for each column the table keeps decoded and each column a query has decoded at least once (see [Geometry reuse](#geometry-reuse)); a column whose decodes all failed is not listed. `None` once the table is released or its session is closed. It does not wait for a running query. |
| `release()` | Frees the table's GPU memory, with the geometry and indexes the session keeps for it, now; running queries keep it until they return. |

### Geometry reuse

A registered table is a [prepared geometry](#prepared-geometry) object of its
session. The first query that decodes one of its geometry columns, for
example with `ST_GeomFromWKB(z.z_boundary)`, keeps the decoded geometry in the
session's GPU memory for the table. The first query with a spatial join over
every row of that column, in table order, prepares the region index and keeps
it too. A later query that decodes the column under the same geometry type
and SRID uses the kept geometry, and one with such a join also uses the kept
index. Results are the same as without reuse:

```python
import cugeo.geometry
import pyarrow.parquet as pq

trips = cugeo.geometry.table_from_file("/data/trip.parquet")
with cugeo.geometry.Session() as session:
    zones = session.table_from_arrow(pq.read_table("/data/zone.parquet"),
                                     geometry="z_boundary")
    query = ("SELECT z.z_name, COUNT(*) AS n FROM trip t JOIN zone z "
             "ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) "
             "GROUP BY z.z_name")
    first = session.sql(query, tables={"trip": trips, "zone": zones})
    second = session.sql(query, tables={"trip": trips, "zone": zones})
    print(zones.stats()["z_boundary"].geometry_hits)  # 1: the second query decoded nothing
```

The kept geometry and index follow the table: `release()`, garbage
collection of the table or closing the session frees them, and results read
earlier stay valid. They count against `device_memory_limit` and give way to
other queries as a prepared object's do. The table also keeps its WKB
columns: a query that reads a geometry column raw returns the registered
bytes, and the next query after an eviction decodes the column from them
again.

A native GeoArrow column in planar XY is the exception. Registration decodes
it once, as a query would, and keeps the decoded geometry instead of the WKB,
so `stats()` lists it with `decodes` 0 from the start and no query decodes it.
A query that decodes it as its own layout (Point or region) uses it. A query
that reads it raw gets the ISO WKB of its values, encoded again from the kept
geometry for that query and freed when the query ends. A query that decodes
it otherwise, for example a Point column under a region function, encodes the
WKB again and decodes that, as for any other column. The kept geometry is
never evicted: there is no WKB to decode it from again. It is freed with the
table. A native GeoArrow column with Z or M ordinates keeps its WKB.

A registered table has no change detection. cuGeo never checks whether a
borrowed producer buffer changed, and a buffer must not be written while
the table is alive: after the first query decodes a column, a write to its
buffer is not seen by queries that use the kept geometry, but is seen by
queries that read the column raw. Register with `copy=True` when the
producer may write its buffers later.

### Columns

Columns keep their values in cuGeo's types:

- Booleans become one byte per row.
- Slices and validity bit offsets are applied.
- Text and binary offsets are rebased to zero. When publishing a registered
  column, cuGeo uses 32-bit offsets when its byte count is below libcudf's
  large-strings threshold (`cudf::strings::get_offset64_threshold()`) and
  64-bit offsets at or above it, whatever offset width its Arrow type has.
  Registration copies offsets when their origin, width or alignment needs
  normalization.
- Decimals of precision 1 to 38 with a scale from 0 to their precision become
  DECIMAL64 up to precision 18 and DECIMAL128 above, at their scale. A value
  outside that storage, 64 bits up to precision 18 and 128 bits above, makes
  `table_from_arrow` raise `cugeo.geometry.QueryError`, whatever the Arrow
  decimal width; a NULL value is not checked.
- Timestamps and durations in seconds become milliseconds.
- Timestamps and durations in nanoseconds become microseconds, rounded half to
  even.

Any other column registers too. A query that reads it raises
`cugeo.geometry.QueryError`; see the planner's `CapabilityGap` row in the
[Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md).
This covers decimals of precision above 38 or with a negative scale or one above
their precision, small or unsigned integers, `float32`, nested types and time
zones, and a Result's `numeric` columns of unbounded precision, such as `AVG`.

Arrow `string_view` and `binary_view` columns register from host and CUDA
batches. Registration copies their present values into text and binary columns,
with Int64 offsets when the payload requires them. Registration does not read NULL
payloads. A query can read these columns or leave them unselected. CUDA view
records, validity and payloads must be on the session's device; the final
variadic-size metadata buffer may be in host or device memory.

A planar XY native GeoArrow column whose CRS is unknown or names a PostGIS SRID
registers as Geometry. A CRS names an SRID when it is a fixed
`crs_type: "srid"` CRS, or a CRS object, such as PROJJSON, that carries an
SRID's identifier: `{"id": {"authority": "EPSG", "code": 4326}}` names 4326.
Select the column directly:
`SELECT g FROM t`. Result GeoArrow metadata retains the fixed SRID as canonical
decimal text, such as `{"crs":"4326","crs_type":"srid"}`. Coordinates are
unchanged. An omitted or null `crs` remains unspecified in external metadata;
the decoded SQL geometry has SRID 0. Both `"auto"` and explicit
`geometry_encoding="geoarrow"` publish native GeoArrow. One-argument
`ST_GeomFromWKB(g)` over this Geometry source preserves its SRID, family,
NULL/EMPTY values and row domain.

A `geoarrow.wkb` column whose CRS is unknown or names a PostGIS SRID also
registers as Geometry, of every family, with that SRID; select it directly.
When its CRS is unknown and a record's EWKB header carries an SRID other
than 0, each row keeps its own SRID instead: EWKB publishes it per row, and
ISO WKB and GeoArrow publish the one SRID the published rows carry. A label
outside 0 to 999999, which PostGIS normalizes, raises `QueryError` with
`refusal_class` `"missing_capability"` when a query reads the column. A
row the WKB decoder cannot read, such as a curve, raises `QueryError` when a
query reads the column, and so does a GeometryCollection row read by an
operation that cannot evaluate it. A query that publishes the column
with Z or M rows, such as `SELECT g`, raises `QueryError` with
`refusal_class` `"missing_capability"`. One-argument `ST_GeomFromWKB(g)`
returns the column unchanged.

Binary columns named in `geometry` remain Binary, as does a binary column
with the EWKB metadata of a Result's Arrow export, whose SRID only its rows
carry. `geometry` is a column name, read as ISO WKB, or a mapping of names to
`"wkb"` or `"ewkb"`. Decode these columns with one-argument `ST_GeomFromWKB`,
whose SRID each record's EWKB SRID decides, 0 without one, regardless of
source metadata; rows of different SRIDs raise `QueryError` with
`refusal_class` `"missing_capability"`. Native layouts
outside planar XY, and native or `geoarrow.wkb` columns whose CRS metadata names
no PostGIS SRID, such as `{"crs": "EPSG:4326"}` without
`crs_type: "srid"`, use this binary path too.
An EWKB row whose SRID is neither 0 nor the EPSG code of the column's declared
CRS raises `QueryError` with `native_status` `SRID_MISMATCH`.

A Result's geometry columns register in its published encoding and retain the
CRS its GeoArrow metadata names: native GeoArrow and `geoarrow.wkb` columns
register as Geometry, so the next query reads them with geometry functions
directly. EWKB columns register as Binary. A Result published with
`geometry_encoding="geoarrow"` holds LineString and Polygon rows of a Multi
column promoted to one-part Multi geometries, so a query over the registered
Result can answer `ST_GeometryType` or `GeometryType` differently than the same
expressions in one query: `ST_Buffer` rows that are 11 Polygons and one
MultiPolygon in one query read back as 12 MultiPolygons. `"auto"`, `"wkb"` and
`"ewkb"` keep each row's type.

### Errors

`table_from_arrow` raises `cugeo.geometry.QueryError` with `stage`
`"input_load"`. The native statuses below determine the `refusal_class` through
the [Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md):

| Input | `native_status` |
| --- | --- |
| Arrow `list_view` and `large_list_view`; refused before any buffer is read, with `refusal_class="missing_capability"` | `NOT_EXECUTABLE` |
| Dictionaries, managed memory, a device type other than CPU or CUDA, GeoArrow edges other than planar; refused before any buffer is read | `NOT_EXECUTABLE` |
| More than 2³¹ − 1 rows, or more data than the session's GPU memory holds | `LIMIT_EXCEEDED` or `ALLOCATION_FAILED` |
| A buffer of a CUDA batch in host memory | `RESIDENCY_MISMATCH` |
| A batch on another device | `DEVICE_MISMATCH` |
| A Result or table of another session, or a buffer of another CUDA context | `CONTEXT_MISMATCH` |
| Batches whose structure differs from the schema, or decreasing offsets | `TYPE_MISMATCH` |
| A `geometry` name that is no column, or names a column that is not binary | `INVALID_ARGUMENT` |
| An overflowing second value | `DATETIME_VALUE_OUT_OF_RANGE` |
| A present decimal value outside its stored width (64 bits up to precision 18, 128 bits above) | `NUMERIC_VALUE_OUT_OF_RANGE` |

A producer stream that reports an error raises `QueryError` with its message.

## Build identity


```text
cugeo.geometry.build_identity() -> cugeo.geometry.BuildIdentity
```

Reports the exact native build that `sql` loads, so a measurement or result can
record which cuGeo build produced it. It uses the same bootstrap as `sql`: the
image named by `CUGEO_GEOMETRY_CUDF_LIBRARY`, checked against
`CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST` when that is set. It reads static data
from the image and does not initialize CUDA. The values come from
`cugeo_geometry_cudf_get_build_identity` in
[`cugeo/geometry/cudf/api.h`](../../../backends/cudf/include/cugeo/geometry/cudf/api.h).

| Attribute | Value |
| --- | --- |
| `library` | Canonical path of the loaded `libcugeo_geometry_cudf` image. |
| `contract_digest` | Generated cugeo-geometry-cudf public-header contract, as 64 lowercase hex digits. Discovery checks it before reading native records. |
| `complete_backend_digest` | SHA-256, as 64 lowercase hex digits, over the ten build-input components. This is the value `CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST` pins. |
| `components` | Tuple of `cugeo.geometry.BuildComponent(kind, name, version, identity)` in kind order. |
| `cuda_sdk` | `cugeo.geometry.CudaSdkIdentity`: the cugeo-geometry-cuda SDK the image was built against and binds to. |

The components are, in order: `libcudf`, `rmm`, `cccl`, `cuda-runtime`,
`cuda-toolkit`, `cugeo-geometry-cuda`, `compiler-abi`, `architecture`,
`patch-manifest`, `source-closure`, `cuda-provider`, and `cuda-profile`.
Each `identity` is the SHA-256 of that component's recorded build inputs:
paths, file and tree hashes, versions, and flags. For example, `architecture`
covers the CUDA architectures and compile flags. The ABI exposes these inputs
only as the digest, so only `version` is readable. For the first six
components, `version` is the dependency's version, such as `"26.12.0"` or
`"3.6.0.0"`. The four recipe components report a format tag such as `"v1"`.
The last two report the spatial provider and profile names.

`CudaSdkIdentity` has the fields `version` and `identity`, both from the
`cugeo-geometry-cuda` component; `provider` and `profile`, the versions of the
`cuda-provider` and `cuda-profile` components; and
`qualification_identity`, the `cuda-profile` digest.

`identity.component("cccl")` returns one component by name. `identity.to_dict()`
returns a dictionary that `json.dumps` accepts. Every failure raises
`cugeo.geometry.QueryError`, and no partial identity is ever returned. Failures
include a missing or unloadable library, a `librmm.so` of another series loaded
first (see [RMM versions](#rmm-versions)), a digest-pin mismatch, and an
identity record that breaks the ABI contract or lacks the spatial SDK records.

## Errors

Invalid Python arguments raise `TypeError` or `ValueError` before execution. A
query on a closed session, a session limit below the native minimum, and an
Arrow method of a pickled or copied `Result` raise `ValueError`. Every other
failure of SQL compilation, reader validation, native setup, execution or a
device export raises `cugeo.geometry.QueryError`, a subclass of `RuntimeError`.

Read a `QueryError`'s attributes, not its message, to decide what to do. An
attribute that does not apply is `None`.

| Attribute | Value |
| --- | --- |
| `refusal_class` | The class of a refusal, or `None` for another failure such as a missing file or invalid SQL. The [Errors table](../../../docs/site/guide/reference/errors-refusals-and-diagnostic-fields.md) maps SQL diagnostic codes, planner reasons and native statuses to classes. Use `stage`, `layer` and `native_status` to identify the failure. |
| `stage` | The query step that failed: `"sql_compilation"`, `"dataframe_compilation"`, `"source_binding"`, `"physical_lowering"`, `"program_description"`, `"context_creation"`, `"program_compilation"`, `"input_load"`, `"input_admission"` or `"execution"`; `"host_export"` for the copy to a host table, `"export"` for a device export, `to_cudf()` or `to_geopandas()`. |
| `layer` | The component that raised the failure: `"frontend"` (SQL parsing, SQL and dataframe binding, typing, and the Python conversions), `"planner"` (Rust planning and status-free Rust checks at any query step) or `"native"` (a failure carrying the native library's status). |
| `native_status` | The native library's status code, when it raised the failure. Compare it with `cugeo.geometry.NATIVE_STATUS`, a read-only mapping from status names such as `"ALLOCATION_FAILED"` to codes. |
| `sql_code` | The SQL frontend's diagnostic code name, such as `"TypeMismatch"` or `"DivisionByZero"`, when SQL compilation raised the failure. `None` for other failures. |
| `deciding_origin` | `"binder"` for a canonical diagnostic, `"builder"` for an engine construction error, `"decimal"` for exact construction, or `"coercion"` for typed operand policy; `None` without a common cause. |
| `deciding_code` | The owning variant name, such as `UnsupportedSemanticProperty`, `TypeMismatch` or `MissingInput`. |
| `deciding_subject` | A tagged binder subject: `{"Node":{"Expression":2}}`, `{"Node":{"Relation":0}}`, `{"Node":"Root"}`, or a direct `Relation`, `Expression`, `Field`, `Occurrence` numeric ID or `Text` string. Node and direct IDs remain distinct. |
| `deciding_source` | The binder's `{adapter, location}` object, or `None` if none was supplied. `location` is a string, including `byte:7` for a byte offset. |
| `deciding_payload` | Binder `{detail: string}`; builder `{input: string}` for missing/ambiguous inputs, `{limit: string}` for a limit, or `{}` for another builder error. Decimal `{}`; coercion `{mode, reason, index, types, construction}`. |
| `sqlstate` | The SQLSTATE supplied by the common cause, frontend code, native error or refusal class. `None` when none determines one. A value error carries PostgreSQL's exact SQLSTATE, such as `"22003"`, `"22008"` or `"22012"`. |
| `device_memory_exhausted` | `True` when the native library ran out of GPU memory, or of another extent the memory budget sets. Releasing results or raising `device_memory_limit` can let a retry succeed. `False` otherwise, including for a fixed size limit, which the same query meets again. |
| `host_memory_exhausted` | `True` when host memory ran out: the native library could not get the host memory a step needed, such as page-locked (pinned) memory and its pageable fallback to stage a copy between host and GPU, memory from a context's host allocator, or host memory for the GPU library's own work; also when a `to_geopandas()` Arrow consumer reports an allocation failure. Results the session holds are on the GPU, so releasing them does not help; a retry can succeed once host memory is free. `False` otherwise. |
| `retained_device_bytes` | For a session device-memory exhaustion failure while a query is sized or runs, the GPU bytes the session's live results held; see [Sessions](#sessions). `None` when a session with a `device_memory_limit` finds no free GPU memory to size its context from: the session holds no results yet. |
| `conflicting_library` | `"librmm.so"` when another package loaded a `librmm.so` of another series before cuGeo's native library, which then cannot load in the process. This failure is a refusal with `refusal_class` set; see [RMM versions](#rmm-versions). |

The five `deciding_*` fields are all `None` without a common cause.
SQL compilation supplies binder causes in layer `frontend`. Bound-query
preparation can supply `CachedPlanMismatch` at `source_binding`/`planner`.
The schema also describes Rust builder causes retained by fragment/dataframe
interfaces; `session.sql` and `cugeo-geometry-query` do not produce builder causes.
With a common cause, its classification takes precedence over the coarse SQL code.
For example, XYZ `ST_Area` retains SQL `Unsupported` and layer `frontend`, but
`binder/UnsupportedSemanticProperty` gives `missing_capability` and SQLSTATE `0A000`.
`binder/TypeMismatch` is an Error with no refusal class or inferred SQLSTATE;
it does not by itself establish whether PostgreSQL rejects the request.

`sql_code` and `sqlstate` carry the same values as the command-line query
error record. For example, an out-of-range date literal has `sql_code`
`"DatetimeValueOutOfRange"` and `sqlstate` `"22008"`, as PostgreSQL raises it.
A bare `QueryError("message")` has
both attributes set to `None`. Pickling preserves their values.

A failure the native library raises outside a query step, such as while a
session sets up its device or sizes a query's GPU memory, has `stage` `None`,
`layer` `"native"`, its `native_status`, the `refusal_class` that status has
and the exhaustion flags it sets: a library built without CUDA raises
`NATIVE_STATUS["NOT_OPERATIONAL"]`, and a process forked after the library
loaded raises `NATIVE_STATUS["CONTEXT_MISMATCH"]`. A GPU with no free MiB to
size a context's or a query's GPU memory from has `stage`, `layer` and `native_status`
`None` and `device_memory_exhausted` `True`. It is a refusal with
`refusal_class` set, although it has no native status row in the
Errors table. Its `sqlstate` is `"53200"`, the SQLSTATE of `ALLOCATION_FAILED`.
When a session sizes a query, it also has `retained_device_bytes`;
when a session with a `device_memory_limit` sizes its context, the session
holds no results yet and `retained_device_bytes` is `None`. Any other failure
before a query step, such as a missing `CUGEO_GEOMETRY_CUDF_LIBRARY` or a digest-pin
mismatch, has every attribute set to `None` and `device_memory_exhausted` and
`host_memory_exhausted` set to `False`. The `tables` keys `"trips"` and
`("public", "trips")` together fail at `stage` `"source_binding"` with no
refusal class.

```python
try:
    result = session.sql(text, tables=tables)
except cugeo.geometry.QueryError as error:
    if error.device_memory_exhausted:
        ...  # release held results or raise device_memory_limit, then retry
    elif error.refusal_class is not None:
        ...  # run the query on another engine
    else:
        raise
```


<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FileGDB vector sources

The native source reads ordinary FileGDB vector tables. The independent corpus
at [`tests/fixtures/filegdb`](../../../tests/fixtures/filegdb) retains format
inputs and oracle evidence separately from executable-reader checks.

## Source declaration and schema

A source names one local geodatabase directory and one logical layer. The
shared `FileSource` description is:

```json
{"path":"survey.gdb","format":"filegdb","options":{"layer":"Points"}}
```

Python's existing description shape is
`table_from_file("survey.gdb", format="filegdb", options={"layer": "Points"})`.
Python and CLI binding produce the shared description and use the Rust source
owner. Python contains no reader dispatcher. The CLI selects a layer with
`--filegdb RELATION=PATH LAYER`.

`layer` is a required nonempty string without NUL, matched exactly against
the logical catalog name, including case and Unicode. Do not trim, case-fold,
use display aliases, infer a first layer, accept a physical `a*.gdbtable`
name, or interpret the value as a filesystem path. A feature dataset is a
catalog container; `Points` remains the layer name when its catalog path is
`Survey/Points`. No directory is recursively unioned. An absent or ambiguous
catalog match is an input error. Missing, empty, non-string or unknown options
fail shared source binding with `FileCatalogError::UnsupportedOption` and
its existing `SOURCE_OPTION_REFUSAL` classification. A `.gdb` suffix must be
recognized before generic directory-as-Parquet dispatch. An explicit format
supports a directory with an unconventional suffix.

Discover field names, order, scalar types, nullability and original geometry
metadata from the selected layer. Aliases and domain labels do not replace
stored names or values. Expose the ObjectID under its declared field name
as nonnullable Int64, preserving its positive 32-bit value. A nonspatial table
has no geometry column. A feature class exposes its shape as `geometry`, a
source-owned canonical Geometry field. A stored attribute also named
`geometry` makes that synthetic name ambiguous and must be refused rather
than silently overwriting or renaming an attribute.

Geometry family, axes and CRS enter the existing canonical geometry typing
and native import owner. `ST_GeomFromWKB(geometry)` has its existing Geometry
identity meaning; it preserves the field's CRS and row domain. Direct
projection uses [geometry result encodings](geometry-results.md). There is
no promise of selectable original FileGDB bytes or a CPU WKB conversion.
A Binary field decoded with `ST_GeomFromWKB` remains CRS-free; reader-only
relabeling cannot substitute for a canonical Geometry field.

## Admission and failures

| Input | Outcome |
| --- | --- |
| Ordinary version-3 table and version-3 row-offset index, faithful positive 32-bit ObjectIDs | Admitted format scope |
| Nonspatial table; linear Point, MultiPoint, Polyline and Polygon families, with encoded XY/Z/M ordinates | Admitted decoding scope |
| Authoritative table version 4 with its corresponding index format, or another unrecognized table version | `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, `MissingCapability` |
| CDF or SDC compression; curve segments; multipatches; raster fields; extended field types or temporal precision requiring an unadmitted descriptor | `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, `MissingCapability`, when required |
| Inconsistent table/index versions, truncated required header, invalid field/row span, overflowed varint, inconsistent part counts, invalid text encoding, missing required member, unreadable path or observed source mutation | `CUGEO_GEOMETRY_CUDF_IO_ERROR`, input/I/O failure |
| Actual allocation or representable extent exhaustion | Existing resource status and `ResourceLimit` classification |

The [status taxonomy](statuses.md) owns classification and retry. An
unsupported authoritative version is classified before parsing that version's
body; a short buffer without the required discriminator is corrupt input.
A diagnostic names the source, layer and relevant field or span, but callers
branch on codes. A malformed row is not reclassified as a missing capability.
Check only demanded row values and attributes; catalog and bounds needed to
locate them must still be valid. Optional `.spx`/`.atx` indexes are not
required for reading. Their presence supplies no acceleration claim.

`cugeo_geometry_cudf_filegdb_source_read` accepts `CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED` with a
`cugeo_geometry_cudf_decode_rejections` output, using the installed SDK's
`CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED` capability. Recoverable malformed geometry retains
its ObjectID, attributes and occurrence with an internal NULL placeholder and
`CUGEO_GEOMETRY_CUDF_IO_ERROR` rejection. Shared result demand absorbs excluded errors and
raises demanded ones; a placeholder cannot escape as a successful NULL. Genuine
NULL and typed EMPTY keep their original meanings. Zero options retain strict
decoding. Unsupported meaning, framing, bounds and resource failures stay fatal;
a malformed row cannot hide an unsupported row in either order. A failed
table, geometry or source-mutation check publishes no rejection owner.

Family and axes decoding does not admit a spatial operation over those
values. Existing operation admission still applies, including XY-only
operations and unsupported CRS interpretation. Refuse an operation that
cannot represent the declared meaning; never drop axes, change SRID or
reproject to make it executable. Raster and terrain belong to cugeo-raster.

## Rows, scalars and identity

ObjectID is the logical index slot plus one, not a dense output position or
a physical byte offset. Sparse index blocks, zero/deleted slots and moved
records must preserve row-to-attribute-to-geometry association. Omit deleted
rows; emit each live row once at its authoritative current offset. Keep
ObjectIDs unchanged through chunking and projections. Duplicate payloads
remain separate rows. SQL result order requires `ORDER BY`; decoder part
and vertex sequence remain meaningful independently of result row order.

| Ordinary field | Canonical meaning |
| --- | --- |
| Int16, Int32 | Int32; exact signed value, with lossless Int16 widening |
| Float32, Float64 | Float64; exact finite value and signed zero, with lossless Float32 widening; existing floating SQL semantics apply |
| String, XML | Text in valid UTF-8 with binary comparison; UTF-16LE surrogate pairs represent one Unicode scalar; no normalization or replacement characters |
| Binary | Binary with exact bytes, including empty bytes distinct from NULL |
| GUID, GlobalID | Text in the pinned decoder's brace-delimited, uppercase UUID representation; no byte-order guessing |
| Ordinary low-precision DateTime | Timestamp in milliseconds without time zone, at the field's whole-second precision |

Keep each field's validity independent of its payload. Zero integers, empty
text, empty binary and a date equal to an epoch are values, not NULL. Decode
stored domain codes without applying labels, defaults or automatic values.
Ordinary DateTime stores days from 1899-12-30. The pinned ordinary decoder
rounds represented times to whole seconds; the `dates` corpus retains the
original binary64 day values and captures `.125` seconds rounding down and
`.999` seconds carrying into the next second. Compare exported timestamps
exactly at this precision. Do not infer a timezone or fabricate subsecond
precision from an ordinary field. Extended high-precision temporal types
are outside this admission scope.

Source identity binds the directory, exact logical layer, required catalog
and table/index members, their existing file identities and the schema/CRS
interpretation used by the read. Recheck members at the existing source
mutation boundary. A replaced table, changed schema or changed row-index
member fails rather than pairing old offsets with new bytes. Two layers of
one directory have distinct source identities. No snapshot isolation or
per-query attribution stronger than the existing source owner is promised.

## Geometry, quantization and topology

NULL shape validity is distinct from an encoded typed EMPTY. Preserve family
and encoded dimensions even for EMPTY values. An all-NULL column retains
its declared geometry facts. Preserve repeated vertices, duplicate points,
line direction and multipart boundaries, including encoded EMPTY line
members. Do not infer NULL members from absent coordinate payloads. Polygon
storage describes rings rather than arbitrary collection member validity;
do not invent empty polygon members that the encoding does not distinguish.
A Point's encoded empty sentinel is typed Point EMPTY; zero-point MultiPoint, Polyline and
Polygon shapes are respectively zero-member MultiPoint EMPTY,
MultiLineString EMPTY and MultiPolygon EMPTY. A whole-EMPTY encoding has no
part list and cannot distinguish an input that once had EMPTY members.
The semantic rows use this zero-member interpretation. GDAL's one-EMPTY-member
Polyline/Polygon wrapper is retained separately in `gdal_geometry`, with
`geometry_oracle="zero-part-format-model"` identifying the semantic value.
Nonempty shapes with encoded zero-length parts keep those EMPTY members in
their original positions.

Read origins, scales, tolerances, extents, dimension flags and original CRS
metadata. A coordinate is reconstructed from its integer grid ordinate using
the matching axis's origin and scale. Delta accumulators carry across part
and ring boundaries within a shape; they reset for the next row. Z and M have
their own sequences and grid parameters. No coordinate is clamped or
reprojected. Declared layer axes and observed row axes are separate facts.
The Measures capture has a Point layer declaration and M/ZM row encodings;
discovery must not turn the declaration into an unproved XY-only guarantee.
Preserve row dimensions and leave unobserved axes unknown until inspected.
Unknown CRS remains unknown (SQL SRID 0), while an identified
CRS retains its identifier and original metadata through the canonical
geometry owner. Coordinates keep stored axis order and units; do not swap
longitude and latitude from a CRS label. Nonrepresentable CRS meaning is a
coded operation capability refusal, not an implicit unknown CRS.

Assign polygon holes to their containing exteriors. Preserve islands,
disjoint exteriors, boundaries and multiplicity. Physical ring order or
orientation alone cannot establish containment. The ring-order and
ring-reversed inputs place a hole before its exterior and reverse all
orientations while retaining the same topology. Ring starting vertex,
orientation and ordering of disjoint polygons are not WKB byte contracts.
They may be canonicalized for comparison; line direction and part sequence
are compared without polygon canonicalization.

The baseline input-model comparison uses origins -1000 and scales 1000. Its expected grid coordinates
come from test-owned inputs; the off-grid Point input also records its
quantized value. Comparing that reconstructed value with the GDAL capture
allows absolute error `8 * ulp(1000.0)` per ordinate
(`9.094947017729282e-13` coordinate units). This bounds binary64 division and
addition at the corpus's coordinate/origin magnitudes; it is not a geometry
predicate tolerance or a global grid error allowance. NULL, EMPTY, types,
dimensions, part membership, scalar values, text and IDs compare exactly.

The independent dimensional and topology captures retain exact decoded WKB,
ordered parts/rings, coordinate values and axes. Their comparisons use the
observed binary64 values exactly, including producer quantization; a requested
grid or original input coordinate never replaces a differing observation.
The scale-10 Point retains the decoder's division results for 0.3 and 0.7,
which differ by one ULP from multiplication by the reciprocal. Finite boundary,
coincident-ring, ULP and positive/negative overflow witnesses retain complete
observed ownership, including topologically invalid readable shapes. They
establish those outcomes, not a general robust-predicate guarantee.

Measured fields retain true declared M metadata separately from row axes and
pyogrio's lossy geometry-type labels. Optional Z grid metadata can exist with
HasZ=false, and stored NaN M extents remain unknown rather than becoming
row-derived finite bounds. One measured MultiPoint retains M=-256.25 with
MOrigin=-256 and MScale=8: its final byte 0x42 encodes signed -2 in that
specific record. It is not evidence of absent M. The dimensional GDAL
observations retain their exact EMPTY wrappers and axes: an empty MultiPoint
has no members, while an empty MultiPolygon has one empty Polygon member.
These observations are distinct from the baseline's separate zero-part
semantic model; comparison must preserve the recorded nesting.

## Ownership and GPU boundary

Rust owns source descriptions, schema facts and canonical demand. The
cugeo-geometry-cudf reader owns catalog/field metadata, bounded file reads, row
mapping and cuDF attributes. The cugeo-geometry-cuda generic geometry decoder owns
geometry byte decoding, count/scan/write assembly, topology and native
geometry storage. Reuse its GeoArrow/native import and export contracts;
this document adds no public ABI, provider layout or SDK algorithm.

No host geometry decoding, host WKB round trip, GDAL runtime or Esri runtime
is part of production execution. Keep at most one decoded resident chunk
under the existing reader memory contracts. Input staging and row maps stay
alive until the consuming stream passes their last use; retained geometry
owners outlive the read handle when results still reference them. A refusal
or failure publishes no partial output handle. Index acceleration, prefetch,
tiled decoders and performance thresholds are outside this contract.

## Corpus and independent evidence

[`filegdb_file_fixture.py`](../../../tools/filegdb_file_fixture.py) is the
only writer of [`tests/fixtures/filegdb`](../../../tests/fixtures/filegdb).
`input-model.json` retains original expected rows and geometry; `manifest.json`
records all databases/probes, file hashes, grid, comparison rules and the
capture producer identity. It records no tooling source digests: an edit to a
shared tool leaves `check` passing, and `check` refuses any other manifest
field. `producer-wheels.json`
retains complete extension, bundled library and GDAL/PROJ data inventories
from SHA256-verified Linux wheels already listed in `uv.lock`. The tool pins
that evidence and requires every capture identity field, including GEOS,
and every artifact hash to match one approved locked producer. Both
`GDB_SystemCatalog` and `GDB_Items` are independently captured and checked
for logical name, physical table ID, item kind and feature-dataset path.
Each rows file
retains stable IDs, full attributes, WKB, WKT, coordinates, dimensions and
schema/CRS metadata from independent decoding where available.

Raw mutations are test inputs. Record relocation, UTF-16 conversion,
DateTime day values and polygon ring streams are checked against the original
input model and decoded independently with the locked OpenFileGDB driver.
Supplementary UTF-16 uses the original input and Python's strict Unicode
codec. The pinned GDAL exporter emits invalid UTF-8 for that case: its
`UnicodeDecodeError`, invalid bytes and observed ObjectID are separate
`gdal_export` evidence with status `unavailable`. BMP UTF-16 and supplementary
UTF-8 are successful independent controls. No failed output is repaired or
reported as a passing GDAL row capture.

`unsupported/` contains authoritative version-header admission probes made
from ordinary bytes, not complete valid version-4 datasets. `corrupt/`
contains bounded truncation and out-of-file-offset mutations. Their expected
codes are contract expectations, not GDAL SQL or cuGeo runtime results.
CDF/SDC, valid version-4 sparse datasets and extended temporal captures are
not supplied by this corpus; no external dataset is implied.

`capture-inputs.json` retains the baseline capture provenance and the selected
independent dimensional, nested/boundary topology and scalar observations.
Its pinned digest binds the source manifest hashes, test-owned raw members,
original inputs, actual producer outcomes and full expected observations.
Generation and verification use the same existing locked producer closure.
XML/GlobalID projections retain authoritative tags 12/11, full values and
NULL masks. The controlled writer generates new UUIDs even for requested
NULL or empty UUID inputs; the corpus records those actual identifiers and
their mixed-endian raw bytes, without claiming that the writer preserved the
requested values. Four-byte system-index record spans remain unavailable to
the existing bounded fixture helper; complete system tables and descriptors
are retained instead. The measured internal-EMPTY writer failure remains
separate from successful dimensional and internal-EMPTY captures.

From `cugeo-geometry/` in a fresh clone, install the existing locked oracle
and geometry-comparison closure before checking the retained fixtures:

```bash
uv sync --locked --extra geopandas --no-default-groups --no-install-project
uv run --no-sync python tools/filegdb_file_fixture.py check
```

The merge-tier qualification suite runs the offline check without importing
pyogrio on every architecture. Live independent `generate` and `verify`
qualifications use the locked x86 producer. The retained x86 captures and
separately rounded binary64 arithmetic define the exact answers on every
product architecture. The locked ARM GDAL build contracts floating-point
predicates and can produce different polygon ownership; its live oracle tests
report SKIP with that reason. Offline integrity and product comparisons with
the full retained rows, topology, NULL/EMPTY and scalars remain required on ARM.
Directly requested live generation or verification with that incompatible
producer fails before decoding or publication.

Before decoding, `verify` validates the installed producer's complete artifact
inventory against an approved locked x86 wheel inventory and checks versions
and OpenFileGDB read/write capability. Capture provenance retains its complete
original identity and all locked wheel inventories. Wheel inventory inspection
alone establishes no native execution on that architecture.
Raw ObjectID and encoded EMPTY-member tamper controls run `verify`; updating
a raw file's manifest hash does not replace independent decoding. Shapely
supplies WKT/WKB comparison only; it reads no FileGDB bytes. After the setup
above on x86, regenerate or independently re-decode with:

```bash
uv run --no-sync python tools/filegdb_file_fixture.py generate
uv run --no-sync python tools/filegdb_file_fixture.py verify
```

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Generation downloads the already-locked Linux pyogrio wheels to reproduce
the retained SHA256-verified artifact inventories; it needs access to their
lockfile URLs. It validates the installed producer against its own approved
inventory before writing and independently decoding the test inputs. Merge
checks and independent verification use retained inventories without downloads.
Generation republishes the retained independent raw inputs and observations
after full GDAL re-decode. It preserves their capture identities, UUIDs and
all byte strings. The optional `generate --capture-root PATH` adopts the bounded
completed independent capture bundles after their manifest/hash checks; an
ordinary fresh clone uses its checked-in retained inputs and needs no capture
worktree. `check` verifies captured bytes, producer identity and expected
values offline. No GDAL output repairs an unavailable capture.

PostGIS remains the SQL/spatial oracle. Existing retained
[NULL/EMPTY](../../../crates/execution/tests/fixtures/wkb-emptiness/manifest.json),
[EMPTY members](../../../crates/execution/tests/fixtures/wkb-empty-members/manifest.json),
[temporal](../../../crates/execution/tests/fixtures/temporal-types/manifest.json)
and [SRID](../../../tests/fixtures/srid-label/manifest.json) expectations
apply after import. Seven retained ordinary datetime/ObjectID/NULL rows were
independently exported by GDAL and imported into pinned PostgreSQL/PostGIS.
`temporal-sql.rows.json` and `temporal-sql.schema.json` preserve complete
ordered values, epoch milliseconds, NULLs and exact bigint/timestamp types;
`capture-inputs.json` retains the input/import/projection SQL, reference identity
and verified private-database cleanup. Offline validation checks that evidence
and its relation to the independent GDAL rows without contacting a service.
This is an oracle for those scalar projections, not FileGDB frontend, spatial
predicate, CRS import or installed-reader qualification. The generator never
operates a reference database or derives SQL answers from cuGeo.

Format references: [OpenFileGDB driver](https://gdal.org/en/stable/drivers/vector/openfilegdb.html),
[reverse-engineered layout](https://github.com/rouault/dump_gdbtable/wiki/FGDB-Spec),
and [pinned independent writer](https://github.com/OSGeo/gdal/blob/v3.12.4/ogr/ogrsf_frmts/openfilegdb/filegdbtable_write.cpp).

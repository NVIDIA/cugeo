# OSM PBF source

Native consumers open a local OpenStreetMap PBF file with
`cugeo_geometry_cudf_osm_pbf_source_open` and an exact, nonempty logical layer. For example,
`lines` selects tagged non-area ways, while `multipolygons` selects assembled
area relations followed by standalone area ways. Plain protobuf files and OSM
XML are different formats.

`cugeo_geometry_cudf_osm_pbf_source_get_info` reports the selected layer's row count, schema
size, input bytes and declared family. Column metadata uses
`cugeo_geometry_cudf_parquet_column_info`. Reads take an ordinary-column projection and an
optional dense row range. A null range selects all rows; a zero count selects
none. The geometry request uses the linked cugeo-geometry-cuda identity, kind and
output records. Selecting `geometry` as an ordinary byte column is
`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`.

## Geometry and identity

Coordinates are planar XY longitude/latitude in degrees, SRID 4326. PBF
integer coordinates use the block's granularity and offsets with natural
binary64 arithmetic. Geometry comparisons allow an absolute error of
1e-12 degrees. IDs, strings, NULLs, counts and reference membership are exact.
Internal IDs remain signed 64-bit; `osm_id` and `osm_way_id` expose their exact
decimal strings. Sparse, negative, unsorted and cross-block references use the
same lookup rules. Duplicate source occurrences remain distinct rows; references
resolve to the earliest occurrence in source order.

| Layer | Geometry | Features |
| --- | --- | --- |
| `points` | Point | Nodes with a significant tag |
| `lines` | LineString | Tagged ways outside the closed-area classification |
| `multilinestrings` | MultiLineString | Route and multilinestring relations, with resolved way members in relation order |
| `multipolygons` | MultiPolygon | Boundary and multipolygon relations with nested rings, then remaining tagged area ways |
| `other_relations` | GeometryCollection capability boundary | Nonempty resolved node/way membership; ordinary relation attributes; geometry demand returns `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE` |

Untagged nodes and ways remain available as dependencies. Missing nodes are
omitted from a way; a line needs at least two resolved coordinates. Routes
retain resolved way members when other members are absent. An incomplete area
relation is omitted, leaving its eligible standalone outer ways available.
Area nesting calls the installed SDK [binary64 ring classifier](../../cuda/contracts/ring-classification.md).
The reader retains member chaining, roles and boundary-probe selection.
A ring continues with the first unconsumed member in relation order that has
an endpoint at its current end, forward when that member's first coordinate
matches. Chaining indexes each relation's way endpoints, so `m` members take
O(m log m) work however many of them share an endpoint.
Complete area relations suppress standalone ways with the explicit `outer` role. A
relation with only its type tag inherits attributes from its first tagged,
closed way with the explicit `outer` role while retaining its relation ID and type.

Rows follow source entity order within a layer. Area relations precede
standalone area ways. This ordering does not imply an ordering of IDs. A
projected range preserves the selected source positions. The ordinary table
receives the requested input and row-domain names, or defaults derived from
the source path and layer; its existing native owner mints the table and row
identities. Changing the source file after opening causes `CUGEO_GEOMETRY_CUDF_IO_ERROR`
before a later read publishes outputs.

## Attributes

The fixed schema follows the bundled GDAL 3.12.4 default `osmconf.ini`, whose
SHA256 is `a0e81bb3a04086b2440558774bf41ccd693191e5978d8f7f1be79a0441e5f198`.
Promoted attributes are nullable UTF-8 strings. `lines.z_order` is a non-null
Int32 computed from highway, railway, bridge, tunnel and layer tags. Other
unpromoted, unignored tags use HSTORE escaping in nullable `other_tags`.
Absent attributes are NULL; an explicitly empty string remains an empty
string. Standalone areas set `osm_way_id` and leave `osm_id` NULL; relations do
the reverse. Source metadata enumerates every promoted field.

The default insignificant-node, ignored-tag and closed-way area rules apply.
Custom configuration files and SQL computed-attribute expressions are not
accepted. Snapshot geometry does not apply replication or diff records.

## Device ownership and failures

Host code reads bounded Blob framing and header control metadata. KvikIO
stages coalesced payload ranges. The device decodes raw or zlib Blobs,
protobuf fields, string/tag values, coordinate deltas, ID references and
geometry. Ordinary and DenseNodes messages admit repeated and split packed
fields and unknown fields. Required header features outside `OsmSchema-V0.6`
and `DenseNodes` return `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`. Optional Blob codecs,
including gzip-wrapped `zlib_data`, have the same capability refusal.
Malformed framing, varints, references into string tables, Deflate streams
and checksums return `CUGEO_GEOMETRY_CUDF_IO_ERROR`. Referenced strings must contain valid UTF-8
without NUL bytes, and string-table entry zero must be empty. Violating either
string rule refuses the file with `CUGEO_GEOMETRY_CUDF_IO_ERROR` for every layer.

Allocations use the context's input resource and execution stream. Materialized
cuDF row extents use the existing context/Int32 limits. Actual allocation
exhaustion retains the backend's ResourceLimit status. There is no separate
file-size or batch-size admission limit beyond PBF's Blob/header format bounds.
Area assembly is charged against one work budget per file: 256 ring
coordinates, candidate rings and classified ring edges per way node reference
and relation member. Ring coordinates are charged before they are allocated, so
the file's relation rings hold at most 256 coordinates per way node reference
and relation member. A ring usually costs one probe against each larger
ring of its relation; rings that share boundaries probe further vertices and
edge midpoints. A file over the budget, such as one long way listed as many
members, one ring repeated many times in a relation or a relation with
thousands of inner rings that makes up most of a small file, refuses the
`multipolygons` layer with `CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED` and opens no source. The
other layers do not assemble relation rings.

Open and read calls complete their device work before returning. Source-owned
payload and topology buffers remain device-resident. Returned ordinary tables
and SDK geometry own their storage independently of the source; releasing the
source leaves them usable. Geometry handles are released through
`cugeo_geometry_cudf_spatial_geometry_release`. An error clears output handles and leaves
`geometry_info` unpublished.

Host sources of device reads are the Blob descriptors and the block metadata
vectors. Blob descriptors live in the open state through decode completion;
block metadata lives through the decoder's stream synchronization, including
its count readback. File staging uses `FileStager`'s existing retirement rules.

## Oracle divergences

The generated corpus uses pyogrio 0.13.0, bundled GDAL 3.12.4 and
`OSM_USE_CUSTOM_INDEXING=NO`. The alternative GDAL index supports signed and
unsorted IDs. GDAL and the oracle environment are test infrastructure; they do
not participate in native reads.

GDAL can emit polygon rings with fewer than four coordinates. The pinned
PostGIS `ST_GeomFromWKB` rejects those rings, and the canonical SDK decoder
requires at least four coordinates. Source counts, attributes and identities
remain available. Demanding such a row's geometry returns the common
`CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH` decode status; an attribute-only read or a geometry range
excluding it succeeds. `cugeo_geometry_cudf_osm_pbf_source_read` accepts
`CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED` with a `cugeo_geometry_cudf_decode_rejections` output. It retains
short-ring rows, attributes and occurrences through WKB decode so SQL filters,
unselected CASE arms and LIMIT can exclude their geometry. A demanded rejection
raises `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH`; its NULL placeholder cannot become a successful
NULL value. Zero options retain strict decoding. Four-coordinate degenerate
rings remain admissible. Admission creates no rows for omitted unresolved
members or incomplete areas and leaves framing, string-table and resource
failures at their source boundary. Rejections publish only with a successful
source read after the source-change check.

The valid node at (0,0) is retained in ways and relations. GDAL's node-index
sentinel can omit that vertex; the expected geometry comes from the input
node/member coordinate model. Legal unpacked and split repeated protobuf
fields retain all values. For GDAL parser failures on those encodings, the
oracle records both its observed rows and the rows from the equivalent
canonical packed encoding. A resolved node-only relation remains present after
a zero-member relation; GDAL can incorrectly lose that row through parser state.
Its independent membership model is the same relation read alone.

Deflate distance alphabets with 31 or 32 entries remain admissible when reserved
symbols are unused. Reserved symbols are rejected if decoded. This follows
[RFC 1951](https://www.rfc-editor.org/rfc/rfc1951#section-3.2.7); the expected
bytes in those codec regressions use an independent explicit bitstream model.

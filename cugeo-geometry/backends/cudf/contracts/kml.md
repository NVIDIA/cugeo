# KML sources

`cugeo_geometry_cudf_kml_source_open` binds one local, uncompressed KML file and one logical
layer. A supplied layer name matches exactly. Omitting it succeeds only when
the document contains one layer. A Document with direct Placemarks forms a
layer; each Folder forms another layer containing its direct Placemarks.
Names follow the pinned LIBKML mapping, including filename stems, `LayerN`
defaults and duplicate-name suffixes. Row order is Placemark order within
that layer. Repeated XML IDs and identical features remain separate rows.

The source exposes `id`, `Name`, `description`, scalar ExtendedData fields and
`geometry`. XML `id` is text, independent of the row occurrence. Missing
attributes are NULL; present empty strings remain empty. Text is UTF-8, with
XML entities decoded, line endings normalized and CDATA retained as text.
External entities and DTDs are disabled. Rendering, time and style fields are
outside the exposed schema.

Declared Schema fields use the LIBKML scalar mapping: `int`, `short` and
`ushort` become Int32; `uint` becomes Int64; `float` and `double` become
Float64; `bool` becomes Boolean; `string` becomes Text. SchemaData resolves
local schema references. Only a layer that uses a schema exposes its declared
fields. Other layers discover their Data names as Text. In a schema-bearing
layer, Data supplies existing declared fields; undeclared names add no column.
Numeric fields accept whitespace and numeric prefixes; signed integer
overflow clamps to the storage bounds. Boolean text accepts case-insensitive
`true` and `yes`, or a nonzero integer prefix. Description markup remains
text, with self-closing tags expanded and comments omitted as in LIBKML.

Geometry uses SRID 4326 with longitude, latitude and optional altitude in that
order. No coordinate transformation, terrain lookup or altitude-mode
evaluation runs. Point, LineString, Polygon with holes and homogeneous
MultiGeometry retain their family, member order and ordinates. A Placemark
without geometry is NULL. Empty lines and polygons remain typed EMPTY values.
Point without coordinates remains EMPTY. Coordinate numbers accept numeric
prefixes. A Point takes its first tuple and at most three ordinates, following
LIBKML. Heterogeneous or
nested MultiGeometry retains collection identity in discovery and refuses
when demanded. Models and gx tracks also refuse when their geometry is
demanded. Ordinary-only projections remain usable. Query execution retains
the shared non-XY capability boundary.

Element identity uses namespace bindings, including arbitrary KML prefixes
and nested rebinding. In contrast to LIBKML's treatment of foreign elements
with KML local names, a foreign `Placemark` or `Folder` is not a KML feature
or layer. The [OGC schema](https://schemas.opengis.net/kml/2.2.0/ogckml22.xsd)
defines qualified KML element names. The fixture generator retains the
observed LIBKML rows and derives the expected namespace result through
ElementTree expanded names before independent geometry decoding.
An unbound prefix is rejected under the [Namespaces in XML Prefix Declared
constraint](https://www.w3.org/TR/REC-xml-names/#nsc-NSDeclared), even when LIBKML
reads it. The corpus retains that observation and an independent namespace
parser rejection.

KvikIO stages real file bytes on the context's input resource. Device passes
frame markup, match scopes, resolve namespaces and select feature occurrences.
Namespace scopes, container ancestry and attribute duplicates are each derived
once by sorted passes; each declaration's URI is decoded once and numbered by
its decoded text there, and attributes compare by that number and their raw
local name. Each ExtendedData key's Data or SimpleData name and SchemaData
schema URL is decoded once; distinct keys are found by sorting that decoded
text.
Each Placemark's coordinates are found by one walk of its subtree, so opening
and reading take O(n log n) work in the file size at any nesting depth.
Only compact layer, schema and distinct field-key metadata reaches the host;
its text is read through bounded windows. Projected text and coordinates
decode on the device, which assembles WKB for the shared CugeoGeometryCuda decoder. Geometry
is decoded only when demanded. Source row ranges address occurrences, not
XML IDs. Returned tables and geometry remain readable after source release.
The source retires its retained device storage on its context stream.

`cugeo_geometry_cudf_kml_source_read` accepts `CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED` with a
`cugeo_geometry_cudf_decode_rejections` output. Zero options keep strict decoding. Admission
retains a recoverable invalid-coordinate feature during WKB assembly and a
malformed WKB feature during SDK decode. Both keep their occurrence and
attributes; an internal NULL geometry placeholder carries a rejection, separate
from a Placemark without geometry or a typed EMPTY. The shared result-demand
owner absorbs excluded rejections and raises demanded ones. Conversion faults
retain `CUGEO_GEOMETRY_CUDF_IO_ERROR`; SDK WKB faults retain `CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH`. The native
status encoding preserves both codes in one batch, in either feature order.

Missing or ambiguous layer selection is `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT`. Malformed
XML, namespaces or entity framing and a changed held file are immediate
`CUGEO_GEOMETRY_CUDF_IO_ERROR` failures. Markup recognition inspects each byte a bounded
number of times: a tag ends at the first `<`, a comment at its first `--`, and
processing instructions and CDATA sections take their terminators from the
markup pass. Malformed markup therefore fails in time linear in the file size. Unsupported requested geometry remains
`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, including after an admitted malformed feature.
Allocator exhaustion uses the existing device/host resource statuses. Failed
reads publish no table, geometry or rejection owner. No CPU payload decoder runs.

`tools/kml_file_fixture.py` owns the test inputs, locked LIBKML full rows and
pinned PostGIS consumer answers. Native public-source tests compare complete
ordered geometry and attribute rows, NULLs and duplicate occurrences. Parsed
coordinates use an absolute tolerance of 1e-12 or relative tolerance of 4e-15;
integers, text, types, structure and ordering compare exactly.

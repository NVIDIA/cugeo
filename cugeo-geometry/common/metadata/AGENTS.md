# spatial-metadata

This host-only library interprets GeoParquet footer JSON and GeoArrow extension
metadata into declared geometry facts and dataset declarations. It is shared
by spatial-cudf and cugeo-velox; keep it free of device and engine dependencies.
Adapters own footer acquisition, physical column checks and semantic admission;
spatial-cuda owns geometry validity and spatial-plan owns spatial meaning.

Metadata is a declaration, not proof of valid geometry or topology. An unknown
or empty family declaration must not narrow the family mask. Preserve CRS state
and JSON as defined by each format: an omitted or null GeoArrow CRS is unknown,
not a CRS84 default.

A malformed optional GeoParquet covering shape declines that hint; its parser
and the GeoArrow metadata parser reject malformed JSON. Bounds may still come
from another applicable source, such as native point fields. Preserve the
per-entry-point limits and error contracts in the
public headers. Dataset declarations exclude a column's per-file `bbox` and
a pandas RangeIndex descriptor's per-file `start`, `stop` and `step`; other
members remain part of the declaration.

The [GeoParquet header](include/cugeo/geometry/metadata/geoparquet.h) and
[GeoArrow header](include/cugeo/geometry/metadata/geoarrow.h) define the public
contracts. The [README](README.md) has the host build and test commands.
[Where things go](../../docs/implementation/where-things-go.md#metadata)
maps component files.

# Areal unary union

`derive_unary_union` (`src/providers/geometry_unary_union.hpp`) answers the
reference's scalar `ST_UnaryUnion(geom)` (PostGIS 3.6.4, GEOS 3.14.1) for
every row of a geometry column on its own. `cugeo_geometry_cuda_geometry_derive_device`
reaches it as `CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION`
([geometry-functions.md](geometry-functions.md)), which owns request
validation, identity and SRID checks and the producer wait.

## Rows

Output row `r` is the answer for input row `r`; the output has as many rows
as the input, and no row's answer depends on another row. The selection is
evaluated first: a row whose selected byte is zero is NULL, and nothing else
of it is read.

| Selected input row | Output row |
| --- | --- |
| NULL | NULL |
| XY Polygon or MultiPolygon without a vertex | the input row as stored: its family, state and ringless members (`MULTIPOLYGON(EMPTY, EMPTY)` stays itself) |
| XY Polygon or MultiPolygon with a vertex | the [scalar cascade](grouped-region-union.md#scalar-cascades) of the row alone: a single nonempty polygon as stored, as a Polygon; otherwise the root merge's union |
| any other family, or Z, M or ZM axes | the call fails with `CUGEO_GEOMETRY_CUDA_UNSUPPORTED` |

The reference answers Z and M rows and other families. It drops M: in the
retained captures a nonempty XYZ row's union is XYZ, an XYM row's is XY and
an XYZM row's is XYZ. This operation covers XY areal rows and
refuses the rest as a capability gap, whether or not another row fails.

## Output

The output is an owned region geometry with the caller's identity and SRID.
Its row states, families, dimensions, family and axes masks and ringless
part count are those of the rows it holds; a NULL row is an XY Polygon in
the masks, as in the region gather. Coordinates of copied rows and of a
single polygon are the input's bits; a union's coordinates, part and ring
order follow the cascade's merges ([region-union.md](region-union.md),
ST_Union's ring order, snap-rounding renode). The output refers to no input storage
and stays valid after the input is released.

## Failures

- A selected row outside the operation's scope: `CUGEO_GEOMETRY_CUDA_UNSUPPORTED`, naming
  the least such row, before any union runs.
- A merge the cascade fails on a selected row:
  `CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED`, an evaluation error, naming the
  input row of the least (stage, row, reason) the cascade reports. The
  reference raises `XX000` on the retained cases where the cascade fails.
- A merge over the engine's 2^31-point segment index: `CUGEO_GEOMETRY_CUDA_CAPACITY`.
- Device memory exhaustion: `CUGEO_GEOMETRY_CUDA_CAPACITY`; a CUDA failure:
  `CUGEO_GEOMETRY_CUDA_DEVICE_ERROR`.

A failed call publishes nothing. Every exit retires the context stream before
any buffer it allocated is released, and returns the context's reservations
to what they were.

## Execution

One route pass reads each selected row's state, family and dimension, and
the part and ring offsets of a NONEMPTY row until its second leaf (a polygon
whose shell has a vertex). It writes the cascade's member states (one group
per row) and the gather's row and source maps; one read returns the least
unsupported, the least one-leaf and the least unioned row. A row with one
leaf is the cascade's answer for that leaf alone, so it skips the cascade:
the gather copies its leaf as a Polygon from a view whose rows are the
input's parts. When a row with two or more leaves is unioned, one cascade
runs over the input column with every other row's state NULL, so it reads
no coordinate of a row it does not union. One region gather then copies each
output row from the input, the leaf view or the cascade's output. A column
whose input is a selection-compacted operand (`OperandRows`) is routed
through its storage slots, and a failure names the slot's source row.

`scratch_bytes` is the physical union of the call's temporary buffers at
most simultaneously live (`TemporaryScope`, `src/providers/live_pages.hpp`):
every context buffer the call constructs except the output, which is its
last. A page counts once while any of them pins it, whoever else does.

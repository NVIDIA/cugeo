# ST_Transform stage oracle

`transform_oracle.inc` and `transform_causes.inc` hold pinned PostGIS's
answers for the ST_Transform cases of `tests/live_stage_transform_test.cpp`,
and the JSONL files of [SQL rows](#sql-rows) its answers for the installed
SQL test `InstalledTransform` of `tests/test_cugeo.py`:
the input tables and, for each case, PostGIS's rows or error. They are stored
data. No tool in this repository runs PostGIS to produce or check them;
`manifest.json` records the reference that produced them and the files'
sha256, which `tools/oracle_manifest.py verify` checks offline. A changed or
added case needs new answers captured outside the repository and committed
with their manifest. Each case's `cugeo_geometry_cudf_status` is cuGeo's outcome, not
PostGIS's answer.

## Tables

Each table holds `(id bigint, wkb bytea)` rows read as
`ST_SetSRID(ST_GeomFromWKB(wkb), <srid>)`:

- `geo4326`, `geo32631`, `geo3857`: a Point, a LineString, a Polygon with a
  hole, a two-part MultiPolygon, a NULL row, an EMPTY Point and an EMPTY
  Polygon.
- `geo4326_points`: Points only, a NULL and an EMPTY row among them, so the
  column has Point storage, where a NULL or EMPTY row still occupies a
  coordinate slot.
- `geo4326_domain`: a Point outside the domain of every projection from
  EPSG:4326 (PostGIS raises "transform: Invalid coordinate") beside valid
  rows.
- `geo4326_polar`: a Point at latitude 87, inside PROJ's Web Mercator domain
  and outside cugeo-proj's.
- `geo0`, `geo0_empty`, `geo0_null`: SRID 0.

## Cases

A case is one shape over one table and a target SRID literal (`NULL::int4`
for a NULL target). Each answer was read as
`encode(ST_AsBinary(<value>, 'NDR'), 'hex')`, ordered by `id`:

| Shape | SQL |
| --- | --- |
| `kProject` | `SELECT id, ST_Transform(g, target) FROM t` |
| `kFiltered` | `... WHERE id <> excluded`: the excluded row is never demanded |
| `kCase` | `SELECT id, CASE WHEN id <> excluded THEN ST_Transform(g, target) END FROM t` |
| `kZeroRows` | `... WHERE id < 0` |

A case's outcome is one of:

- PostGIS's rows, ISO WKB as NDR hex, NULL as a null pointer (status
  `CUGEO_GEOMETRY_CUDF_SUCCESS`);
- PostGIS's error, SQLSTATE XX000 with its message, and the `cugeo_geometry_cudf_status`
  cuGeo raises for it with the part of the message cuGeo's holds (all of it
  but PROJ's error number, which cugeo-proj does not report);
- a capability cuGeo refuses where PostGIS answers or raises
  (`CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`): reserved SRIDs at or above 999000, whose
  definitions PostGIS builds itself, and rows outside a cugeo-proj
  implementation bound narrower than PROJ's. PostGIS's rows or error are
  kept as a recorded divergence.

The cases cover EPSG:4326 to and from EPSG:32631 and EPSG:3857 and EPSG:32631
to EPSG:3857 over every family, NULL and EMPTY; Point storage with NULL and
EMPTY rows to EPSG:32646, whose domain excludes longitude 0; the same SRID; a
NULL target; an out-of-domain row excluded by CASE or a filter and selected;
Web Mercator's implementation bound and its domain check, which PROJ shares;
and PostGIS's SRID guards in its order.

## Failure causes

`transform_causes.inc` holds cases whose operation both has a check PROJ
shares and a narrower cugeo-proj bound, so a vertex PROJ rejects and one only
cugeo-proj refuses meet in one operation. Each case is `kProject` over a
table of its own rows. The rows come from two captures of the same pinned
reference, which ran `ST_Transform` on each row by itself. They are kept by
their capture ids, re-encoded from EWKB to ISO WKB without the SRID, which the
table carries:

- `mercator_*`, EPSG:4326 to EPSG:3857: Points at latitude 30 and 31, which
  transform; at latitude 89.5, which PostGIS transforms and Web Mercator's
  bound of 85.0511 degrees refuses; at latitude 90.1, which PROJ rejects; and
  a MultiPolygon with vertices at both 89.5 and 90.1, which PostGIS rejects.
- `utm_pole_polygon`, EPSG:4326 to EPSG:32631: a Polygon with vertices at
  latitude 90.1.
- `utm_inverse` and `nad83_inverse`, EPSG:32631 and EPSG:26918 to EPSG:4326:
  a Polygon and a MultiPolygon, which transform.
- `region_*`, EPSG:4326 to EPSG:4693 and back: Points, a Polygon with a hole
  and a MultiPolygon inside the region the operation's prepared choice
  supports, which transform, and outside it or straddling its edge, which
  PostGIS transforms and cugeo-proj refuses.
- `catalog_2972_to_32636` and `catalog_3313_to_32737`: a GRS 1980 UTM zone 22
  or 21 Point inside that zone's bound, which the WGS 84 UTM zone 36 or 37
  target rejects ("Point outside of projection domain").
- `choice_4211_to_32602`: a Batavia Point that PROJ picks an operation for
  per row. The pick, every operation PROJ's retry then runs and its last
  resort reject it (2050), so cuGeo raises the coordinate error.
- `region_4613_to_32604`: a Segara Point outside the region where PROJ picks
  the selected operation, and `unprepared_5365_to_32631`: a CR05 Point whose
  retry would run an operation cugeo-proj does not prepare. PostGIS raises
  2050 on both; cuGeo refuses them, a recorded divergence.
- `grs80_utm_4489_*` and `grs80_utm_6369_*`, ESRI:54036 (Equal Earth) to a
  GRS 1980 UTM zone 16 or 14: a Point inside the zone and one 10 degrees
  beyond it, which transform; one near the equator about 87 degrees east of the
  central meridian, whose northing PostGIS gives as about 2.2e8 m and
  cugeo-proj's forward northing bound of 1e8 m refuses; and one that the
  inverse Equal Earth places 87 or 99 degrees from the central meridian,
  which PostGIS rejects (2050) past the exact Transverse Mercator easting
  limit.

The domain-family capture recorded PostGIS's SQLSTATE without its message;
cuGeo's message for every coordinate error is "transform: Invalid
coordinate", as cugeo-proj reports no PROJ error number.

## SQL rows

Each JSONL file is lines of one PostGIS capture, kept byte for byte: its
first line is the capture's reference identity record, then one JSON object
per row. Geometries are EWKB hex (SRID 4326 inputs); NULL is `null`.

- `transform_dimension_points.jsonl`: the Point at longitude 3 and latitude
  35 as XY, XYZ with Z `-0`, XYM with M `-9` and XYZM, with PostGIS's
  `ST_Transform(g, 3857)` (`output_ewkb`). cuGeo's WKB route transforms XY
  only; the others are a missing capability, and PostGIS's answers, which
  keep M and give Z `+0`, stay as that gap's reference.
- `transform_predicate_pairs.jsonl`: pairs `a`, `b` for targets 3857 and
  32631 with PostGIS's `ST_Transform(a, target)` and `ST_Transform(b,
  target)` (`a_expected`, `b_expected`), `ST_Intersects` of those and
  `ST_Distance` (`distance_f64be`, big-endian binary64 hex): crossing
  LineStrings, disjoint Points, a Point on the east edge of a square
  (`touching`) and one double east of it (`ulp-outside`), an EMPTY right
  operand and a NULL left one.
- `transform_predicate_dwithin.jsonl`: `ST_DWithin` of those transformed
  pairs at radius 0 (`zero`), at PostGIS's distance (`equal`), one double
  below and above it (`previous`, `next`; above 0 that is the least
  subnormal), and NULL for crossing in 3857.

The test runs `ST_Intersects` over `ST_Transform` and `ST_DWithin` over
`ST_Transform`'s result registered as a source; `ST_DWithin` directly over
two computed operands is a planner capability gap, which it checks. It grades
each answer against an exact rational model at the coordinates cuGeo's
ST_Transform produced, not against PostGIS's boolean:
Transform agrees with PostGIS within 1e-6 target units, and a radius within
one double of the distance is far closer than that. At PostGIS's own
coordinates its `ST_DWithin` answers at `equal` and `next` for `touching`
and `ulp-outside` in 32631 are true where the exact answer is false, the
reference's rounding: the exact distance between PostGIS's coordinates is
about `4.7e-16` m (`touching`) and `2.0e-15` m (`ulp-outside`) above the
radius. Every positive-radius probe lies inside the pair-distance contract's
`ST_DWithin` band, where either answer is accepted; radius 0 and
`ST_Intersects` are exact.

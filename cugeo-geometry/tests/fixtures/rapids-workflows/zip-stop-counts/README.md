<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# ZIP stop-count reference fixture

`complete.sql` selects ZIPs by their supplied `INTPTLON10`/`INTPTLAT10`
representative points, counts source stop rows inside each selected ZIP and
returns selected ZIPs with zero counts. `staged.sql` materializes `selected`,
`memberships`, `grouped` and `final`. The workflow's default case is `CA`;
`NV` and `ZZ` vary the state. Each SQL file takes the declared `state`
parameter as `:'state'`; the stored answers were captured outside the repository
with it set to each state.
Loading the three input tables is setup; geometry columns contain WKB bytea.

Coordinates are EPSG:4326 longitude/latitude degrees. GeoParquet uses XY order
with an explicit WGS 84 PROJJSON CRS; predicates operate on planar geometry.
`ST_Contains`/`ST_Within` exclude exterior and hole boundaries. NULL and EMPTY
stops do not match. Selected NULL/EMPTY ZIP geometries survive with zero counts;
NULL representative coordinates and representative points on state boundaries
do not select a ZIP. No coordinate transformation runs.

All input rows are synthetic. ZIP strings retain leading zeros, and `stop_id`
identifies a source row independently of file order or coordinates. Stops 91
and 12 share coordinates and count separately in two overlapping ZIPs. ZIP
00103 has disjoint parts in CA and NV: its supplied point selects CA, while
its centroid selects NV. ZIP 00105 overlaps CA but its supplied point selects
NV. ZIP 00104 has no stops. State ZZ has EMPTY geometry and declares empty
answers at every stage. Each logical ZIP appears once, including multipart ZIPs.

The JSON answers record PostgreSQL column names/types and complete row bags;
bytea values use PostgreSQL's `\\x` hex representation, and NULL is JSON null.
Compare scalar values exactly and preserve geometry association; these queries
return input WKB unchanged. Ordering is unspecified. `manifest.json` records
input, SQL, parameter and answer hashes, the reference pin, observed reference
versions and the Python/PyArrow versions that wrote the inputs. Host tests use retained
answers and require no reference service or generating runtime version.

Check from the library project:

```bash
uv run python tools/zip_stop_counts_file_fixture.py check
uv run python -m unittest tests.qualification.test_zip_stop_counts_fixture
```

No cuGeo execution, notebook run,
original-data acquisition or performance result is asserted by these assets.

The analytical workflow is translated from RAPIDS cuSpatial's
[ZipCodes_Stops_PiP_cuSpatial.ipynb](https://github.com/rapidsai/cuspatial/blob/126ef134df17350dd7ac9d700dd35555f575b039/notebooks/ZipCodes_Stops_PiP_cuSpatial.ipynb),
by Everett Spackman, Michael Wang, Thomson Comer and Ben Jarmak. The pinned
notebook SHA256 is `6638376220665abd54a61171f4b9a64c0308ea534a4ea1f41865e829e64e339a`.
Zero-based cells 7–14 define inputs/preparation, 15–16 select ZIPs, 20 defines
membership, 23 counts and 24 retains zero counts. The quadtree implementation
and notebook code are not copied. Strict PostGIS boundary semantics define
these answers independently of any upstream boundary behavior. The synthetic
data and SQL are original Apache-2.0 project material under the library
[license](../../../../LICENSE).

## Original data

The notebook downloads three CSV files. Retrieved 2026-11-20:

| File | URL | Bytes | sha256 |
| --- | --- | --- | --- |
| `USA_Zipcodes_2019_Tiger.csv` | <https://data.rapids.ai/cuspatial/benchmark/USA_Zipcodes_2019_Tiger.csv> | 1117973154 | `e9e7022fa6eb1edbe33e722edb4516f859a753d6b259c1c7f3fc7d682717a16f` |
| `USA_States.csv` | <https://data.rapids.ai/cuspatial/benchmark/USA_States.csv> | 6569261 | `a0d0a4e0a6d7f4515e754928f0e5e83bcd7ec6b29ac27af5f396ddcc985cce7d` |
| `USA_Stops_Vertices.csv` | <https://data.rapids.ai/cuspatial/benchmark/USA_Stops_Vertices.csv> | 41676054 | `b8b7181fd9ed1a01b8f4e40663047fef4245e1b5689cc4a52fdc72d56cc86560` |

The notebook attributes the stops and states to OpenStreetMap (ODbL,
OpenStreetMap contributors) and the ZIP boundaries to the US Census Bureau's
TIGER/Line 2019 ZCTA5 shapefile (public data). The stops file carries
OpenStreetMap `osm_id` values; the states file carries Census cartographic
boundary fields (`STATEFP`, `AFFGEOID`, `STUSPS`). Coordinates are EPSG:4326
longitude/latitude. None of the files is bundled here.

Preparing the compute inputs is setup, outside any timed query:

1. Download each file and compare its sha256 with the table.
2. `zips`: keep `ZCTA5CE10` as text, parse `INTPTLON10` and `INTPTLAT10` as
   doubles (they carry an explicit sign), and parse the `WKT` MultiPolygon to
   WKB.
3. `states`: keep `STUSPS` and parse `WKT` to WKB.
4. `stops`: `stop_id` is the file's `fid`, and the point is (`x`, `y`).
5. Write each table as GeoParquet with the schema of the tiny file of the same
   name.

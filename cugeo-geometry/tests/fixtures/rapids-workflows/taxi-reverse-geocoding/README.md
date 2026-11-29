<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Taxi reverse-geocoding reference fixture

`complete.sql` matches each taxi pickup in one selected zone to its nearest
address in that zone and returns the pickup's payload, the address as a street
string and the spherical distance in kilometres. `staged.sql` names the same
work as seven views: `address_zones`, `pickup_zones`, `zone_counts`,
`candidates`, `nearest_address`, `nearest_pickup` and `final`. `final` is the
complete statement's result; `zone_counts` and `nearest_pickup` are the
workflow's other outputs. Loading `zones`, `addresses` and `trips` is setup.
Each SQL file has one `:zone` parameter, a `location_id`; with psql, supply it
as `-v zone=13`.

## Contract

- Coordinates are EPSG:4326 longitude/latitude degrees in XY order. GeoParquet
  carries the WGS 84 PROJJSON CRS and WKB; the queries assign SRID 4326 when
  decoding. No coordinate transformation runs.
- Membership is strict `ST_Contains(zone, point)`: points on a zone's exterior
  or hole boundary, in a hole, NULL or EMPTY match no zone. Every part of a
  MultiPolygon zone participates, and a point matches its zone once.
- Addresses match every zone. Pickups match only zones whose `zone_ordinal`,
  the zone's 0-based row position in the source file, is below 120.
- `zone_counts` keeps every zone once, with its geometry: `address_count` is 0
  for a zone without addresses; `pickup_count` is 0 for a zone of the pickup
  subset without pickups and NULL for a zone outside it.
- `candidates` is every pair of a pickup and an address that match the
  selected zone. `distance_km` is `ST_DistanceSphere(pickup, address,
  6371000.0) / 1000.0`: the great-circle distance on a sphere of radius
  6371 km, the radius and kilometre unit of cuSpatial's `haversine_distance`.
  A planar degree distance or the default spheroid of `geography` gives
  different nearest rows and values.
- `nearest_address` keeps one row per pickup: the smallest `distance_km`, then
  the lower `address_id`. `nearest_pickup` keeps one row per address: the
  smallest `distance_km`, then the lower `trip_id`.
- The street string is `add_number || ' ' || COALESCE(stn_predir, '') || ' '
  || street_name || ' ' || COALESCE(stn_postyp, '')`, with each run of two
  spaces replaced by one, left to right. A NULL `add_number` or `street_name`
  gives a NULL string; a NULL suffix leaves a trailing space.
- Rows are unordered multisets. IDs, integers, text, NULLs and WKB compare
  exactly. `distance_km` compares within `1e-9 * max(|a|, |b|, 1)` km; distinct
  candidate distances of one pickup or address differ by more than that, so
  the tolerance decides no nearest row.

PostgreSQL/PostGIS expresses the whole analytical result in `complete.sql`; no
part of the workflow needs a staged-only form.

[`projected/`](projected/README.md) holds a second form of this workflow. It
transforms the points to UTM zone 18N and finds nearest rows with a planar KNN
join. It is a separate workload with its own inputs, contract and answers.

## Tiny inputs

All rows are synthetic and cuGeo-authored. The files list rows out of ID and
ordinal order, so file position decides nothing.

| Case | `zone` | Shows |
| --- | --- | --- |
| `default` | 13 (ordinal 12) | Hole, boundary, NULL and EMPTY exclusion; addresses 23 and 24 share coordinates and pickup 105 takes 23; pickups 102 and 103 share coordinates and address 22 takes 102; address 25 has no house number; address 22's NULL suffix and address 26's doubled space; pickup 104's spherical nearest (26) is not its planar nearest (33) |
| `variation` | 4 (ordinal 3) | A MultiPolygon zone with one pickup and one address in each part |
| `subset_excluded` | 121 (ordinal 120) | The zone has a pickup and an address, but no pickup matches it: candidate, nearest and final answers are empty |

Zone 1 has no points, and zone 6 has NULL geometry; both keep zero counts.

## Stored answers

`<case>-<stage>.parquet` holds each stage's full typed rows, and
`<case>-complete.parquet` the complete statement's. The pinned PostgreSQL/PostGIS
in `../../reference-environment.json` produced them outside this repository:
`tools/pilot_reference_capture.py` loaded the inputs into a private database and
sent the SQL that `tools/taxi_reverse_geocoding_file_fixture.py`'s
`capture_sql()` renders. `manifest.json` records the reference identity and the
sha256 of every file and of that capture SQL.

`check_assets()` in the same tool reads files only. It checks the answers against
an independent haversine model of the inputs, the tie rule, the complete
pickup/address product of each zone, the source payloads and the expected
memberships, then every digest. Run it with:

```bash
uv run python -m unittest tests.qualification.test_taxi_reverse_geocoding_fixture
```

## Original data

The workflow is translated from RAPIDS cuSpatial's
[Taxi_Dropoff_Reverse_Geocoding.ipynb](https://github.com/rapidsai/cuspatial/blob/126ef134df17350dd7ac9d700dd35555f575b039/notebooks/Taxi_Dropoff_Reverse_Geocoding.ipynb)
by Michael Wang and Thomson Comer (Apache-2.0; notebook sha256
`d3f7200b3733797ab8c8c2ac6ff656bf3db73bb048dcffbcb06df33400b6df92`). Zero-based
cells 3 and 5 load the inputs, 6–8 count zone memberships, 10–14 build the
candidate pairs and nearest rows, 15 builds the street string and 17 attaches
it. No notebook code is copied. The fixture differs from the notebook where the
notebook's answer depends on its implementation:

- The notebook's file name says dropoffs; its code uses `pickup_longitude` and
  `pickup_latitude`. This workflow uses pickups.
- The notebook sets the zone index to `OBJECTID` and assigns counts grouped by
  0-based polygon position, so zone `OBJECTID` *i* receives the count of the
  zone at position *i*, which is `OBJECTID` *i* + 1. This workflow joins counts
  by `location_id`.
- The notebook's `NEIGHBORHOOD_ID = 12` is a polygon position. In the zones file
  below, position 12 is `LocationID` 13, Battery Park City.
- The notebook reads `NAD_r11.txt` while linking NAD release 12, and falls back
  to unseeded random points. Neither is a dataset identity; this fixture uses
  neither.

The notebook names these sources. Retrieved 2026-11-20:

| Source | URL | Bytes | sha256 |
| --- | --- | --- | --- |
| NYC taxi zones, EPSG:2263 shapefile, 263 zones | <https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip> | 1022574 | `f6d711917bb4340f8f644d5366c51665489eb2d426dd1a4a55677721ae5adf17` |
| 2015 yellow taxi trips (archive of `nyc_taxi.csv`, 12748986 rows) | <https://rapidsai-data.s3.us-east-2.amazonaws.com/viz-data/nyc_taxi.tar.gz> | 520437362 | `1f155ec17fe4b27a8cae8bb2b70ab7c9c1b039776a99e18be295f725680be9e3` |
| National Address Database release 12 | <https://nationaladdressdata.s3.amazonaws.com/NAD_r12_TXT.zip> | unavailable: HTTP 403 | none |

The NYC TLC publishes the zones and trips under the
[NYC terms of use](https://www.nyc.gov/home/terms-of-use.page); the U.S.
Department of Transportation publishes the National Address Database under its
[disclaimer](https://www.transportation.gov/mission/open/gis/national-address-database/national-address-database-nad-disclaimer).
None of them is bundled here. The taxi zones file is updated in place, so its
sha256 identifies the retrieved copy.

Preparing the compute inputs is setup, outside any timed query:

1. Download each file and compare its sha256 with the table.
2. `zones`: read the shapefile in file order; `zone_ordinal` is the row
   position, `location_id` is `LocationID`, `zone` is `zone`. Transform the
   geometry from EPSG:2263 to EPSG:4326 longitude/latitude with PROJ, as the
   notebook's GeoPandas `to_crs` does.
3. `trips`: read `nyc_taxi.csv` in file order; `trip_id` is the 0-based data
   row, and the point is (`pickup_longitude`, `pickup_latitude`).
   `pickup_datetime` is `tpep_pickup_datetime`. Rows with coordinates (0, 0)
   stay and match no zone.
4. `addresses`: from a National Address Database release, keep the rows whose
   `State` is `NY`; `address_id` is the 0-based data row of the release file,
   and the point is (`Longitude`, `Latitude`). Coordinates and street fields
   come from the same row, so they stay aligned. The notebook's
   `StN_PreDir`, `StreetName` and `StN_PosTyp` columns must be mapped to the
   release's own column names.
5. Write each table as GeoParquet with the schema of the tiny file of the same
   name.

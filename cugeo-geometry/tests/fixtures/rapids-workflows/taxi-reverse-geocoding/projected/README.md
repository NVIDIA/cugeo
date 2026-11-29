<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Projected taxi reverse-geocoding reference fixture

This is the taxi reverse-geocoding workflow in the form a SQL user writes for a city-sized area.
It projects the points to a local metric CRS and finds nearest neighbours with a KNN join. The
spherical form in the [parent directory](../README.md) is the faithful port of cuSpatial's
notebook. This form is a separate workload with its own inputs and answers, and the two are never
graded against each other.

`complete.sql` matches each taxi pickup in one selected zone to its nearest address in that zone.
It returns the pickup's payload, the address as a street string and the planar distance in
kilometres. `staged.sql` names the same work as eight views: `address_zones`, `pickup_zones`,
`zone_counts`, `projected_addresses`, `projected_pickups`, `nearest_address`, `nearest_pickup` and
`final`. `final` is the complete statement's result. `projected_addresses` and `projected_pickups`
are the coordinate transformation alone. Loading `zones`, `addresses` and `trips` is setup. Each
SQL file has one `:zone` parameter, a `location_id`, used in more than one place; with psql,
supply it as `-v zone=13`.

## Contract

- Inputs are EPSG:4326 longitude/latitude degrees in XY order, as in the spherical form.
  Membership is the spherical form's: strict `ST_Contains(zone, point)` evaluated in EPSG:4326,
  pickups only in zones whose `zone_ordinal` is below 120, and the same `zone_counts`.
- Every matched address and pickup is transformed with `ST_Transform(…, 32618)` to WGS 84 / UTM
  zone 18N, in metres; New York City lies in that zone. Zones are not transformed.
- `nearest_address` keeps one row per pickup of the selected zone: the address of that zone with
  the smallest planar distance, found with `CROSS JOIN LATERAL (… ORDER BY pickup <-> address
  LIMIT 1)`. `nearest_pickup` keeps one row per address in the same way. `distance_km` is
  `ST_Distance` between the projected points / 1000.0. A pickup of a zone without addresses gets
  no row.
- Ties: none. The KNN `ORDER BY` takes one distance key, so no engine can break a tie by ID. The
  inputs are built so that every nearest row is unique: the nearest distance of each pickup and
  address differs from its second nearest by more than the distance tolerance.
  `check_assets()` fails inputs that break this.
- Returned geometry is the source EPSG:4326 point, except in the two projected stages, which
  return the EPSG:32618 point.
- Rows are unordered multisets. IDs, integers, text, NULLs and copied WKB compare exactly.
  `distance_km` compares within `1e-9 * max(|a|, |b|, 1)` km. A projected point compares its WKB
  header exactly and each ordinate within 1e-6 m.

The planar UTM metric is not the spherical form's 6371 km sphere. On this fixture's pairs, the
UTM distance is between 0.16% shorter and 0.22% longer than the spherical one, depending on
direction. Nearest rows can therefore differ between the forms where candidates are nearly
equidistant.

## Tiny inputs

The inputs are the spherical form's synthetic rows with two points moved, so no nearest row ties:
address 24 moves from address 23's point to (-74.0036, 40.7036), and pickup 103 moves from
pickup 102's point to (-74.0068, 40.7135). `zones.parquet` is the spherical form's zones.

| Case | `zone` | Shows |
| --- | --- | --- |
| `default` | 13 (ordinal 12) | Hole, boundary, NULL and EMPTY exclusion; pickup 105 takes address 23 and address 22 takes pickup 102 without a tie; address 25 has no house number; pickup 104's metric nearest (26) is not its nearest in degrees (33) |
| `variation` | 4 (ordinal 3) | A MultiPolygon zone with one pickup and one address in each part |
| `subset_excluded` | 121 (ordinal 120) | The zone has a pickup and an address, but no pickup matches it: nearest and final answers are empty |

## Stored answers

`<case>-<stage>.parquet` holds each stage's full typed rows, and `<case>-complete.parquet` the
complete statement's. The pinned PostgreSQL/PostGIS in `../../../reference-environment.json`
produced them outside this repository. `tools/pilot_reference_capture.py` loaded the inputs into a
private database and sent the SQL that `tools/taxi_projected_file_fixture.py`'s `capture_sql()`
renders. `manifest.json` records the reference identity and the sha256 of every file and of that
capture SQL.

`check_assets()` in the same tool reads files only. It checks the answers against an independent
transverse Mercator model of the inputs (Krüger's series to fourth order in the third flattening),
which agrees with the stored projected ordinates within 2e-8 m. It also checks that no nearest
row ties, the complete set of nearest rows of each zone, the source payloads and the expected
memberships, then every digest. Run it with:

```bash
uv run python -m unittest tests.qualification.test_taxi_projected_fixture
```

`tests/test_taxi_projected_public.py` runs both forms through the GPU and compares every stage
with these answers.

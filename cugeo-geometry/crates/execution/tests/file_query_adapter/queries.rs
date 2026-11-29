// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SQL texts and SqlCatalog fixtures shared by the file-query adapter tests.

use super::*;

pub(crate) const Q2: &str = "SELECT COUNT(*) AS trip_count_in_coconino_county FROM trip t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County' LIMIT 1))";
pub(crate) const Q8: &str = "SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_pickup_count FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.0045) GROUP BY b.b_buildingkey, b.b_name ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC LIMIT 100";
pub(crate) const Q11: &str = "SELECT COUNT(*) AS cross_zone_trip_count FROM trip t JOIN zone pickup_zone ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(pickup_zone.z_boundary)) JOIN zone dropoff_zone ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(dropoff_zone.z_boundary)) WHERE pickup_zone.z_zonekey != dropoff_zone.z_zonekey";
pub(crate) const RENAMED_Q11: &str = "SELECT COUNT(*) AS crossings FROM journey j JOIN district origin ON ST_Within(ST_GeomFromWKB(j.start_wkb), ST_GeomFromWKB(origin.shape_wkb)) JOIN district destination ON ST_Within(ST_GeomFromWKB(j.finish_wkb), ST_GeomFromWKB(destination.shape_wkb)) WHERE origin.district_id != destination.district_id";
pub(crate) const Q4: &str = "SELECT z.z_zonekey, z.z_name, COUNT(*) AS trip_count FROM zone z JOIN (SELECT t.t_pickuploc FROM trip t ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000) top_trips ON ST_Within(ST_GeomFromWKB(top_trips.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey, z.z_name ORDER BY trip_count DESC, z.z_zonekey ASC";
pub(crate) const RENAMED_Q4: &str = "SELECT a.area_id, a.label, COUNT(*) AS visits FROM area a JOIN (SELECT r.origin_wkb FROM ride r ORDER BY r.gratuity DESC, r.ride_id ASC LIMIT 37) chosen ON ST_Within(ST_GeomFromWKB(chosen.origin_wkb), ST_GeomFromWKB(a.shape_wkb)) GROUP BY a.area_id, a.label ORDER BY visits DESC, a.area_id ASC";
pub(crate) const REVERSED_Q4_WITHIN: &str = "SELECT z.z_zonekey, z.z_name, COUNT(*) AS trip_count FROM zone z JOIN (SELECT t.t_pickuploc FROM trip t ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000) top_trips ON ST_Within(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(top_trips.t_pickuploc)) GROUP BY z.z_zonekey, z.z_name ORDER BY trip_count DESC, z.z_zonekey ASC";
pub(crate) const TWO_BOUNDED_SIDES: &str = "SELECT z.z_zonekey, z.z_name, COUNT(*) AS trip_count FROM (SELECT z.z_zonekey, z.z_name, z.z_boundary FROM zone z ORDER BY z.z_zonekey ASC LIMIT 10) z JOIN (SELECT t.t_pickuploc FROM trip t ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000) top_trips ON ST_Within(ST_GeomFromWKB(top_trips.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey, z.z_name ORDER BY trip_count DESC, z.z_zonekey ASC";
pub(crate) const Q6: &str = "SELECT z.z_zonekey, z.z_name, COUNT(t.t_tripkey) AS total_pickups, AVG(t.t_distance) AS avg_distance, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration FROM trip t, zone z WHERE ST_Intersects(ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))'), ST_GeomFromWKB(z.z_boundary)) AND ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey, z.z_name ORDER BY total_pickups DESC, z.z_zonekey ASC";
pub(crate) const RENAMED_Q6: &str = "SELECT r.region_id, r.label, COUNT(j.journey_id) AS starts, AVG(j.length_exact) AS mean_length, AVG(j.ended_at - j.started_at) AS mean_elapsed FROM journey j, region r WHERE ST_Within(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromWKB(r.area_wkb)) AND ST_Intersects(ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))'), ST_GeomFromWKB(r.area_wkb)) GROUP BY r.region_id, r.label ORDER BY starts DESC, r.region_id ASC";
pub(crate) const Q6_UNDETERMINED_SIDES: &str = "SELECT COUNT(t.t_tripkey) AS total_pickups, AVG(t.t_distance) AS avg_distance FROM trip t, zone z WHERE ST_Intersects(ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))'), ST_GeomFromWKB(z.z_boundary)) AND ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
pub(crate) const DUPLICATE_WITHIN_Q6: &str = "SELECT z.z_zonekey, z.z_name, COUNT(t.t_tripkey) AS total_pickups, AVG(t.t_distance) AS avg_distance, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration FROM trip t, zone z WHERE ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) AND ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey, z.z_name ORDER BY total_pickups DESC, z.z_zonekey ASC";
pub(crate) const Q3: &str = include_str!("../fixtures/spatialbench-q3/q3.sql");
pub(crate) const RENAMED_Q3: &str = "SELECT DATE_TRUNC('month', j.departed_at) AS period, COUNT(j.ride_key) AS rides, AVG(j.miles_exact) AS mean_miles, AVG(j.arrived_at - j.departed_at) AS mean_elapsed, AVG(j.charge_exact) AS mean_charge FROM journey j WHERE ST_DWithin(ST_GeomFromWKB(j.origin_blob), ST_GeomFromText('POLYGON((1 1, 9 1, 9 8, 1 8, 1 1))'), 1.25) GROUP BY period ORDER BY period";
pub(crate) const Q3_TWO_WKB_OPERANDS: &str = "SELECT DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, COUNT(t.t_tripkey), AVG(t.t_distance), AVG(t.t_dropofftime - t.t_pickuptime), AVG(t.t_fare) FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc), 0.045) GROUP BY pickup_month ORDER BY pickup_month";
pub(crate) const Q3_POINT_LITERAL: &str = "SELECT DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, COUNT(t.t_tripkey), AVG(t.t_distance), AVG(t.t_dropofftime - t.t_pickuptime), AVG(t.t_fare) FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT(-111.7 34.8)'), 0.045) GROUP BY pickup_month ORDER BY pickup_month";
pub(crate) const Q3_BOUNDED_SORT: &str = "SELECT DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, COUNT(t.t_tripkey), AVG(t.t_distance), AVG(t.t_dropofftime - t.t_pickuptime), AVG(t.t_fare) FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((1 1, 9 1, 9 8, 1 8, 1 1))'), 0.045) GROUP BY pickup_month ORDER BY pickup_month LIMIT 3";
pub(crate) const Q1: &str = include_str!("../fixtures/spatialbench-q1/q1.sql");
pub(crate) const RENAMED_Q1: &str = "SELECT j.journey_id, ST_X(ST_GeomFromWKB(j.origin_blob)) AS longitude, ST_Y(ST_GeomFromWKB(j.origin_blob)) AS latitude, j.departed_at, ST_Distance(ST_GeomFromWKB(j.origin_blob), ST_GeomFromText('POINT (8.25 -4.5)')) AS separation FROM journey j WHERE ST_DWithin(ST_GeomFromWKB(j.origin_blob), ST_GeomFromText('POINT (8.25 -4.5)'), 12.75) ORDER BY separation ASC, j.journey_id ASC LIMIT 7";
pub(crate) const Q1_WRONG_LITERAL_FAMILY: &str = "SELECT t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)), ST_Y(ST_GeomFromWKB(t.t_pickuploc)), t.t_pickuptime, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((0 0, 2 0, 2 2, 0 0))')) AS distance_to_center FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((0 0, 2 0, 2 2, 0 0))'), 0.45) ORDER BY distance_to_center ASC, t.t_tripkey ASC LIMIT 100";
pub(crate) const Q1_DYNAMIC_RADIUS: &str = "SELECT t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)), ST_Y(ST_GeomFromWKB(t.t_pickuploc)), t.t_pickuptime, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (0 0)')) AS distance_to_center FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (0 0)'), t.radius) ORDER BY distance_to_center ASC, t.t_tripkey ASC LIMIT 100";
pub(crate) const Q1_NONCANONICAL_SORT: &str = "SELECT t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)), ST_Y(ST_GeomFromWKB(t.t_pickuploc)), t.t_pickuptime, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (0 0)')) AS distance_to_center FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (0 0)'), 0.45) ORDER BY t.t_tripkey ASC, distance_to_center ASC LIMIT 100";
pub(crate) const Q1_UNBOUNDED_SORT: &str = "SELECT t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)), ST_Y(ST_GeomFromWKB(t.t_pickuploc)), t.t_pickuptime, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (0 0)')) AS distance_to_center FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (0 0)'), 0.45) ORDER BY distance_to_center ASC, t.t_tripkey ASC";
pub(crate) const Q1_AMBIGUOUS_DECODE: &str = "SELECT t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)), ST_Y(ST_GeomFromWKB(t.t_pickuploc)), t.t_pickuptime, ST_Distance(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromText('POINT (0 0)')) AS distance_to_center FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (0 0)'), 0.45) ORDER BY distance_to_center ASC, t.t_tripkey ASC LIMIT 100";
pub(crate) const Q7: &str = include_str!("../fixtures/spatialbench-q7/q7.sql");
pub(crate) const RENAMED_Q7: &str =
    include_str!("../fixtures/spatialbench-q7-local-files/renamed-route-detours.sql");
pub(crate) const Q7_FLAT_TOPOLOGY: &str = "SELECT t.t_tripkey, t.t_distance AS reported_distance_m, ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009 AS line_distance_m, t.t_distance::float8 / NULLIF(ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009, 0) AS detour_ratio FROM trip t ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, t_tripkey ASC LIMIT 100";
pub(crate) const Q7_WRONG_LINEAGE: &str = "WITH trip_lengths AS (SELECT t.t_tripkey, t.t_distance AS reported_distance_m, ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009 AS line_distance_m FROM trip t) SELECT t.t_tripkey, t.reported_distance_m, t.line_distance_m, t.line_distance_m / NULLIF(t.line_distance_m, 0) AS detour_ratio FROM trip_lengths t ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, t_tripkey ASC LIMIT 100";
pub(crate) const Q7_WRONG_SCALE: &str = "WITH trip_lengths AS (SELECT t.t_tripkey, t.t_distance AS reported_distance_m, ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.00009 AS line_distance_m FROM trip t) SELECT t.t_tripkey, t.reported_distance_m, t.line_distance_m, t.reported_distance_m / NULLIF(t.line_distance_m, 0) AS detour_ratio FROM trip_lengths t ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, t_tripkey ASC LIMIT 100";
pub(crate) const Q7_UNGUARDED_DIVISOR: &str = "WITH trip_lengths AS (SELECT t.t_tripkey, t.t_distance AS reported_distance_m, ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009 AS line_distance_m FROM trip t) SELECT t.t_tripkey, t.reported_distance_m, t.line_distance_m, t.reported_distance_m / NULLIF(t.line_distance_m, 1) AS detour_ratio FROM trip_lengths t ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, t_tripkey ASC LIMIT 100";
pub(crate) const Q7_WRONG_OVERLOAD: &str = "WITH trip_lengths AS (SELECT t.t_tripkey, t.t_distance AS reported_distance_m, ST_Length(ST_GeomFromWKB(t.t_pickuploc), ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009 AS line_distance_m FROM trip t) SELECT t.t_tripkey, t.reported_distance_m, t.line_distance_m, t.reported_distance_m / NULLIF(t.line_distance_m, 0) AS detour_ratio FROM trip_lengths t ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, t_tripkey ASC LIMIT 100";
pub(crate) const Q7_WRONG_ORDER: &str = "WITH trip_lengths AS (SELECT t.t_tripkey, t.t_distance AS reported_distance_m, ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009 AS line_distance_m FROM trip t) SELECT t.t_tripkey, t.reported_distance_m, t.line_distance_m, t.reported_distance_m / NULLIF(t.line_distance_m, 0) AS detour_ratio FROM trip_lengths t ORDER BY reported_distance_m DESC, detour_ratio DESC NULLS LAST, t_tripkey ASC LIMIT 100";
pub(crate) const Q7_NO_LIMIT: &str = "WITH trip_lengths AS (SELECT t.t_tripkey, t.t_distance AS reported_distance_m, ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009 AS line_distance_m FROM trip t) SELECT t.t_tripkey, t.reported_distance_m, t.line_distance_m, t.reported_distance_m / NULLIF(t.line_distance_m, 0) AS detour_ratio FROM trip_lengths t ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, t_tripkey ASC";
pub(crate) const RENAMED_Q7_WRONG_NULL_ORDER: &str = "WITH route_metrics AS (SELECT r.observed_m AS meter_reading, ST_Length(ST_MakeLine(ST_GeomFromWKB(r.destination_blob), ST_GeomFromWKB(r.origin_blob))) / 0.000009 AS direct_m, r.ride_identifier AS journey_id FROM journey r) SELECT m.direct_m, m.journey_id, m.meter_reading, m.meter_reading / NULLIF(m.direct_m, 0) AS stretch FROM route_metrics m ORDER BY stretch DESC NULLS LAST, meter_reading DESC NULLS LAST, journey_id ASC LIMIT 100";
pub(crate) const Q9: &str = include_str!("../fixtures/spatialbench-q9/q9.sql");
pub(crate) const RENAMED_Q9: &str =
    include_str!("../fixtures/spatialbench-q9-local-files/renamed-building-overlap.sql");
pub(crate) const Q5: &str = include_str!("../fixtures/spatialbench-q5-local-files/q5.sql");
pub(crate) const RENAMED_Q5: &str =
    include_str!("../fixtures/spatialbench-q5-local-files/renamed-monthly-hull.sql");
pub(crate) const Q12: &str = include_str!("../fixtures/spatialbench-q12/q12.sql");
pub(crate) const RENAMED_Q12: &str =
    include_str!("../fixtures/spatialbench-q12-local-files/renamed-isolated-rides.sql");
pub(crate) const DIRECT_Q12: &str = r#"
WITH query_rows AS (
  SELECT ride_token, ST_GeomFromWKB(source_blob) AS query_geom FROM ride_fact
), target_rows AS (
  SELECT ST_GeomFromWKB(area_blob) AS target_geom FROM area_dimension
), nearest AS (
  SELECT q.ride_token, ST_Distance(q.query_geom, t.target_geom) AS separation
  FROM query_rows q JOIN target_rows t
    ON ST_KNN(q.query_geom, t.target_geom, 3, FALSE)
)
SELECT AVG(separation) AS isolation_score, ride_token AS ride_key
FROM nearest
GROUP BY ride_token
ORDER BY isolation_score DESC, ride_token ASC
LIMIT 37
"#;

pub(crate) fn relation(
    name: &str,
    row_domain: &str,
    columns: impl IntoIterator<Item = SqlColumnSchema>,
) -> SqlRelationSchema {
    let columns: Vec<_> = columns.into_iter().collect();
    let source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    SqlRelationSchema::new("public", name, name, row_domain, columns, source_types)
}

pub(crate) fn q2_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-source-rows",
                [
                    SqlColumnSchema::new("ignored", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new(
                        "t_pickuploc",
                        cugeo_geometry_plan::ValueType::binary(false),
                    ),
                ],
            ),
            relation(
                "zone",
                "zone-source-rows",
                [
                    SqlColumnSchema::new("ignored", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new("z_name", cugeo_geometry_plan::ValueType::text(false)),
                    SqlColumnSchema::new(
                        "z_boundary",
                        cugeo_geometry_plan::ValueType::binary(true),
                    ),
                    SqlColumnSchema::new("unused", cugeo_geometry_plan::ValueType::int64(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn q8_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-source-rows",
                [SqlColumnSchema::new(
                    "t_pickuploc",
                    cugeo_geometry_plan::ValueType::binary(false),
                )],
            ),
            relation(
                "building",
                "building-source-rows",
                [
                    SqlColumnSchema::new(
                        "b_buildingkey",
                        cugeo_geometry_plan::ValueType::int64(false),
                    ),
                    SqlColumnSchema::new("b_name", cugeo_geometry_plan::ValueType::text(false)),
                    SqlColumnSchema::new(
                        "b_boundary",
                        cugeo_geometry_plan::ValueType::binary(false),
                    ),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn q11_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-source-rows",
                [
                    SqlColumnSchema::new("t_tripkey", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new(
                        "t_pickuploc",
                        cugeo_geometry_plan::ValueType::binary(false),
                    ),
                    SqlColumnSchema::new(
                        "t_dropoffloc",
                        cugeo_geometry_plan::ValueType::binary(false),
                    ),
                ],
            ),
            relation(
                "zone",
                "zone-source-rows",
                [
                    SqlColumnSchema::new("z_zonekey", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new(
                        "z_boundary",
                        cugeo_geometry_plan::ValueType::binary(true),
                    ),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q11_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "journey",
                "journey-source-rows",
                [
                    SqlColumnSchema::new(
                        "start_wkb",
                        cugeo_geometry_plan::ValueType::binary(false),
                    ),
                    SqlColumnSchema::new(
                        "finish_wkb",
                        cugeo_geometry_plan::ValueType::binary(false),
                    ),
                ],
            ),
            relation(
                "district",
                "district-source-rows",
                [
                    SqlColumnSchema::new(
                        "district_id",
                        cugeo_geometry_plan::ValueType::int64(false),
                    ),
                    SqlColumnSchema::new("shape_wkb", cugeo_geometry_plan::ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn q4_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-full-domain",
                [
                    SqlColumnSchema::new("t_tripkey", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new("t_tip", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new(
                        "t_pickuploc",
                        cugeo_geometry_plan::ValueType::binary(false),
                    ),
                    SqlColumnSchema::new("unused", cugeo_geometry_plan::ValueType::text(true)),
                ],
            ),
            relation(
                "zone",
                "zone-full-domain",
                [
                    SqlColumnSchema::new("z_zonekey", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new("z_name", cugeo_geometry_plan::ValueType::text(false)),
                    SqlColumnSchema::new(
                        "z_boundary",
                        cugeo_geometry_plan::ValueType::binary(true),
                    ),
                    SqlColumnSchema::new("unused", cugeo_geometry_plan::ValueType::int64(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q4_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "ride",
                "ride-all-rows",
                [
                    SqlColumnSchema::new("ride_id", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new(
                        "origin_wkb",
                        cugeo_geometry_plan::ValueType::binary(false),
                    ),
                    SqlColumnSchema::new("gratuity", cugeo_geometry_plan::ValueType::int64(false)),
                ],
            ),
            relation(
                "area",
                "area-all-rows",
                [
                    SqlColumnSchema::new("area_id", cugeo_geometry_plan::ValueType::int64(false)),
                    SqlColumnSchema::new("label", cugeo_geometry_plan::ValueType::text(false)),
                    SqlColumnSchema::new("shape_wkb", cugeo_geometry_plan::ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn q6_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-source-rows",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(true)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(true)),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new(
                        "t_dropofftime",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, true)),
                ],
            ),
            relation(
                "zone",
                "zone-source-rows",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(true)),
                    SqlColumnSchema::new("z_name", ValueType::text(true)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q6_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "journey",
                "journey-source-rows",
                [
                    SqlColumnSchema::new("journey_id", ValueType::int64(true)),
                    SqlColumnSchema::new("origin_wkb", ValueType::binary(true)),
                    SqlColumnSchema::new(
                        "started_at",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new(
                        "ended_at",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("length_exact", ValueType::decimal(15, 5, true)),
                ],
            ),
            relation(
                "region",
                "region-source-rows",
                [
                    SqlColumnSchema::new("region_id", ValueType::int64(true)),
                    SqlColumnSchema::new("label", ValueType::text(true)),
                    SqlColumnSchema::new("area_wkb", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn q3_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "trip",
            "trip-source-rows",
            [
                SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                SqlColumnSchema::new(
                    "t_pickuptime",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
                SqlColumnSchema::new(
                    "t_dropofftime",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
                SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
                SqlColumnSchema::new("t_fare", ValueType::decimal(15, 5, false)),
                SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q3_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "journey",
            "journey-all-rows",
            [
                SqlColumnSchema::new("ride_key", ValueType::int64(false)),
                SqlColumnSchema::new("origin_blob", ValueType::binary(false)),
                SqlColumnSchema::new(
                    "departed_at",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
                SqlColumnSchema::new(
                    "arrived_at",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
                SqlColumnSchema::new("miles_exact", ValueType::decimal(18, 4, false)),
                SqlColumnSchema::new("charge_exact", ValueType::decimal(12, 2, false)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn q1_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "trip",
            "trip-source-rows",
            [
                SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                SqlColumnSchema::new(
                    "t_pickuptime",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
                SqlColumnSchema::new("radius", ValueType::float64(false)),
                SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q1_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "journey",
            "journey-all-rows",
            [
                SqlColumnSchema::new("journey_id", ValueType::int64(false)),
                SqlColumnSchema::new("origin_blob", ValueType::binary(false)),
                SqlColumnSchema::new(
                    "departed_at",
                    ValueType::timestamp(TimeUnit::Microsecond, false),
                ),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn q7_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "trip",
            "trip-q7-rows",
            [
                SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
                SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn q7_sf1_catalog() -> SqlCatalog {
    let mut columns = vec![SqlColumnSchema::new("t_tripkey", ValueType::int64(false))];
    columns.extend(
        (1..9).map(|ordinal| {
            SqlColumnSchema::new(format!("unused_{ordinal}"), ValueType::int64(true))
        }),
    );
    columns.extend([
        SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
        SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
        SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
    ]);
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation("trip", "sf1-trip-rows", columns)])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q7_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "journey",
            "renamed-q7-rows",
            [
                SqlColumnSchema::new("destination_blob", ValueType::binary(true)),
                SqlColumnSchema::new("observed_m", ValueType::decimal(15, 5, true)),
                SqlColumnSchema::new("ride_identifier", ValueType::int64(true)),
                SqlColumnSchema::new("origin_blob", ValueType::binary(true)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn q7_wrong_key_type_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "trip",
            "trip-q7-rows",
            [
                SqlColumnSchema::new("t_tripkey", ValueType::int32(false)),
                SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
                SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn q9_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "building",
            "building-source-rows",
            [
                SqlColumnSchema::new("b_buildingkey", ValueType::int64(false)),
                SqlColumnSchema::new("unprojected_label", ValueType::text(false)),
                SqlColumnSchema::new("b_boundary", ValueType::binary(false)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q9_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "structure",
            "structure-source-rows",
            [
                SqlColumnSchema::new("shape_blob", ValueType::binary(true)),
                SqlColumnSchema::new("unprojected_label", ValueType::text(true)),
                SqlColumnSchema::new("shape_key", ValueType::int64(true)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn q9_mixed_nullability_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "building",
            "building-source-rows",
            [
                SqlColumnSchema::new("b_buildingkey", ValueType::int64(false)),
                SqlColumnSchema::new("unprojected_label", ValueType::text(false)),
                SqlColumnSchema::new("b_boundary", ValueType::binary(true)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn q9_two_wkb_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "building",
            "building-source-rows",
            [
                SqlColumnSchema::new("b_buildingkey", ValueType::int64(false)),
                SqlColumnSchema::new("alternate_boundary", ValueType::binary(false)),
                SqlColumnSchema::new("b_boundary", ValueType::binary(false)),
            ],
        )])
        .unwrap();
    catalog
}

pub(crate) fn q5_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-q5-rows",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_custkey", ValueType::int64(true)),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("t_dropoffloc", ValueType::binary(true)),
                    SqlColumnSchema::new("unused_trip", ValueType::text(false)),
                ],
            ),
            relation(
                "customer",
                "customer-q5-rows",
                [
                    SqlColumnSchema::new("c_custkey", ValueType::int64(true)),
                    SqlColumnSchema::new("unused_rank", ValueType::int64(false)),
                    SqlColumnSchema::new("c_name", ValueType::text(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q5_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "journey",
                "journey-q5-rows",
                [
                    SqlColumnSchema::new("destination_blob", ValueType::binary(true)),
                    SqlColumnSchema::new("unused_trip_label", ValueType::text(false)),
                    SqlColumnSchema::new(
                        "started_at",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("account_ref", ValueType::int64(true)),
                    SqlColumnSchema::new("journey_id", ValueType::int64(false)),
                ],
            ),
            relation(
                "rider_dim",
                "rider-q5-rows",
                [
                    SqlColumnSchema::new("label_text", ValueType::text(true)),
                    SqlColumnSchema::new("unused_customer_label", ValueType::text(false)),
                    SqlColumnSchema::new("account_id", ValueType::int64(true)),
                    SqlColumnSchema::new("source_rank", ValueType::int64(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn q5_two_wkb_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-q5-rows",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_custkey", ValueType::int64(true)),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("t_dropoffloc", ValueType::binary(true)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(true)),
                ],
            ),
            relation(
                "customer",
                "customer-q5-rows",
                [
                    SqlColumnSchema::new("c_custkey", ValueType::int64(true)),
                    SqlColumnSchema::new("c_name", ValueType::text(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn direct_q5_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-q5-direct-rows",
                [
                    SqlColumnSchema::new("unused_trip_prefix", ValueType::text(false)),
                    SqlColumnSchema::new("t_custkey", ValueType::int64(true)),
                    SqlColumnSchema::new("unused_trip_middle", ValueType::int64(false)),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("unused_trip_flag", ValueType::boolean(false)),
                    SqlColumnSchema::new("t_dropoffloc", ValueType::binary(true)),
                    SqlColumnSchema::new("unused_trip_suffix", ValueType::binary(false)),
                ],
            ),
            relation(
                "customer",
                "customer-q5-direct-rows",
                [
                    SqlColumnSchema::new("unused_customer_prefix", ValueType::text(false)),
                    SqlColumnSchema::new("c_custkey", ValueType::int64(true)),
                    SqlColumnSchema::new("unused_customer_middle", ValueType::binary(false)),
                    SqlColumnSchema::new("c_name", ValueType::text(false)),
                    SqlColumnSchema::new("unused_customer_suffix", ValueType::int64(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn q12_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-q12-rows",
                [
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(true)),
                    SqlColumnSchema::new("unused_trip_label", ValueType::text(false)),
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                ],
            ),
            relation(
                "building",
                "building-q12-rows",
                [
                    SqlColumnSchema::new("b_boundary", ValueType::binary(true)),
                    SqlColumnSchema::new("unused_building_rank", ValueType::int64(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn renamed_q12_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "ride_log",
                "ride-q12-rows",
                [
                    SqlColumnSchema::new("unused_ordinal", ValueType::int64(false)),
                    SqlColumnSchema::new("origin_blob", ValueType::binary(true)),
                    SqlColumnSchema::new("ride_ref", ValueType::int64(true)),
                    SqlColumnSchema::new("unused_label", ValueType::text(false)),
                ],
            ),
            relation(
                "structure_dim",
                "structure-q12-rows",
                [
                    SqlColumnSchema::new("unused_label", ValueType::text(false)),
                    SqlColumnSchema::new("footprint_blob", ValueType::binary(true)),
                    SqlColumnSchema::new("unused_rank", ValueType::int64(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

pub(crate) fn direct_q12_catalog() -> SqlCatalog {
    let unused =
        |ordinal| SqlColumnSchema::new(format!("unused_{ordinal}"), ValueType::int64(true));
    let mut query_fields = (0..12).map(unused).collect::<Vec<_>>();
    query_fields[4] = SqlColumnSchema::new("source_blob", ValueType::binary(true));
    query_fields[11] = SqlColumnSchema::new("ride_token", ValueType::int64(true));
    let mut target_fields = (0..9).map(unused).collect::<Vec<_>>();
    target_fields[7] = SqlColumnSchema::new("area_blob", ValueType::binary(true));
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation("ride_fact", "sparse-query-rows", query_fields),
            relation("area_dimension", "sparse-target-rows", target_fields),
        ])
        .unwrap();
    catalog
}

pub(crate) fn q12_two_query_wkb_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                "trip-q12-rows",
                [
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(true)),
                    SqlColumnSchema::new("t_dropoffloc", ValueType::binary(true)),
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                ],
            ),
            relation(
                "building",
                "building-q12-rows",
                [SqlColumnSchema::new("b_boundary", ValueType::binary(true))],
            ),
        ])
        .unwrap();
    catalog
}

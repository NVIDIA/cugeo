// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 explain test for join inputs that carry another join's PAIRS.
//! Native admission keeps a pair join's page role through Filters,
//! Projects and a constant join (a row side joined to a scalar), and needs
//! a KNN target side and a point×region join's region side resident, while
//! a chained join's paged input is its Point side or, under a topology
//! predicate, region rows probing the resident side's regions. Selection
//! must see the same PAIRS lineage: a constant join over PAIRS is
//! materialized (collected, then resident) as a KNN target or declared
//! region side, or as one of two inputs of an equality join, is observed by
//! the stage when a predicate direction alone would make it the region side,
//! and decides the Point side of a chained join, whichever side of the
//! constant join the scalar is on and for any catalog. CPU only.

use cugeo_geometry_execution::{
    data::c_abi::{CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON},
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{FamilyRequirement, Fusion, GeometryHints, SelectOptions},
};
use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{SqlCatalog, SqlColumnSchema, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn spatialbench() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

/// A catalog unrelated to SpatialBench: rides with a WKB point, and
/// parcels with an Int32 key and a WKB boundary.
fn other() -> SqlCatalog {
    let source = |name: &str, columns: Vec<SqlColumnSchema>| {
        let source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        SqlRelationSchema::new(
            "public",
            name,
            format!("local:{name}"),
            format!("local:{name}:rows"),
            columns,
            source_types,
        )
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            source(
                "ride",
                vec![
                    SqlColumnSchema::new("ride_id", ValueType::int64(false)),
                    SqlColumnSchema::new("origin", ValueType::binary(true)),
                ],
            ),
            source(
                "parcel",
                vec![
                    SqlColumnSchema::new("parcel_no", ValueType::int32(false)),
                    SqlColumnSchema::new("shape", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

type Reads = Vec<(String, Option<FamilyRequirement>)>;

/// The Reads of a plan and how many of its stages are materialized.
type Planned = (Reads, usize);

/// (input, family) of every Read (the `local:` source prefix dropped), in
/// plan order, with fusion on and off
/// (both routes must agree), or the planning error of either.
fn plan(sql: &str, catalog: &SqlCatalog) -> Result<Reads, String> {
    plan_declared(sql, catalog, &GeometryHints::new()).map(|(reads, _)| reads)
}

/// [`plan`] with GeoParquet-declared families, and the number of
/// materialized stages.
fn plan_declared(
    sql: &str,
    catalog: &SqlCatalog,
    hints: &GeometryHints,
) -> Result<Planned, String> {
    let routes = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = SelectOptions::stage_route(fusion);
        config.geometry_hints = hints.clone();
        plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
        .map_err(|error| error.to_string())
        .map(|planned| {
            let plan = planned.selection().stage_plan().unwrap().clone();
            let reads = plan
                .inputs
                .iter()
                .map(|read| {
                    let input = read.input.strip_prefix("local:").unwrap_or(&read.input);
                    (input.to_owned(), read.uniform())
                })
                .collect::<Reads>();
            let materialized = plan
                .stages
                .iter()
                .filter(|stage| stage.materialized)
                .count();
            (reads, materialized)
        })
    });
    let [enabled, disabled] = routes;
    match (&enabled, &disabled) {
        (Ok(a), Ok(b)) => assert_eq!(a, b, "{sql}"),
        (Err(_), Err(_)) => {}
        _ => panic!("{sql}: the routes disagree: {enabled:?} / {disabled:?}"),
    }
    enabled
}

/// Plans `sql` (natively admitted under every input choice) with exactly
/// `expected` materialized stages, and returns its Reads.
fn materialized(sql: &str, catalog: &SqlCatalog, expected: usize) -> Reads {
    materialized_declared(sql, catalog, &GeometryHints::new(), expected)
}

fn materialized_declared(
    sql: &str,
    catalog: &SqlCatalog,
    hints: &GeometryHints,
    expected: usize,
) -> Reads {
    let (reads, count) =
        plan_declared(sql, catalog, hints).unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert_eq!(
        count, expected,
        "{sql}: materialized stages, reads {reads:?}"
    );
    reads
}

/// `pairs` (an equi self-join) joined to a scalar over `scalar_from`, with
/// the scalar on either side, and filtered by a scalar subquery.
fn constant_joined(pairs: &str, key: &str, scalar_from: &str, columns: &str) -> [String; 3] {
    [
        format!("SELECT {columns}, d.m AS m FROM {pairs} CROSS JOIN (SELECT COUNT(*) AS m FROM {scalar_from}) d"),
        format!(
            "SELECT d.m AS m, j.* FROM (SELECT COUNT(*) AS m FROM {scalar_from}) d \
             CROSS JOIN (SELECT {columns} FROM {pairs}) j"
        ),
        format!(
            "SELECT j.* FROM (SELECT {columns} FROM {pairs}) j \
             WHERE j.{key} < (SELECT COUNT(*) FROM {scalar_from})"
        ),
    ]
}

const BUILDINGS: &str = "building b JOIN building b2 ON b.b_buildingkey = b2.b_buildingkey";
const BUILDING_COLUMNS: &str = "b.b_buildingkey AS k, ST_GeomFromWKB(b.b_boundary) AS bg";
const ZONES: &str = "zone z JOIN zone z2 ON z.z_zonekey = z2.z_zonekey";
const ZONE_COLUMNS: &str = "z.z_zonekey AS k, ST_GeomFromWKB(z.z_boundary) AS zg";
const TRIPS: &str = "trip a JOIN trip b ON a.t_tripkey = b.t_tripkey";
const TRIP_COLUMNS: &str = "a.t_tripkey AS k, ST_GeomFromWKB(a.t_pickuploc) AS g";
const PARCELS: &str = "parcel p JOIN parcel p2 ON p.parcel_no = p2.parcel_no";
const PARCEL_COLUMNS: &str = "p.parcel_no AS k, ST_GeomFromWKB(p.shape) AS zg";
const RIDES: &str = "ride r JOIN ride r2 ON r.ride_id = r2.ride_id";
const RIDE_COLUMNS: &str = "r.ride_id AS k, ST_GeomFromWKB(r.origin) AS g";

#[test]
fn knn_target_over_constant_joined_pairs_is_materialized() {
    let catalog = spatialbench();
    let knn = |target: &str| {
        format!(
            "WITH t AS (SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) AS g FROM trip), \
             bb AS ({target}) SELECT COUNT(*) AS n, SUM(bb.k) AS ks \
             FROM t JOIN bb ON ST_KNN(t.g, bb.bg, 3, FALSE)"
        )
    };
    // The PAIRS themselves are materialized as the target; through a
    // constant join too (the trip Point side may then stream).
    for target in [format!("SELECT {BUILDING_COLUMNS} FROM {BUILDINGS}")]
        .into_iter()
        .chain(constant_joined(
            BUILDINGS,
            "k",
            "building bc",
            BUILDING_COLUMNS,
        ))
    {
        let reads = materialized(&knn(&target), &catalog, 1);
        assert!(
            reads.contains(&("trip".to_owned(), Some(FamilyRequirement::Point))),
            "{reads:?}"
        );
    }
    // A resident target joined to a scalar is still a resident target.
    let resident = format!(
        "SELECT {BUILDING_COLUMNS}, d.m AS m FROM building b \
         CROSS JOIN (SELECT COUNT(*) AS m FROM building bc) d"
    );
    let reads = plan(&knn(&resident), &catalog).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        reads.contains(&("trip".to_owned(), Some(FamilyRequirement::Point))),
        "{reads:?}"
    );
}

/// A paged region side is materialized, whether declarations or only the
/// predicate direction make it the region side of a point×region join:
/// once resident, it is an ordinary region side.
#[test]
fn region_side_over_constant_joined_pairs_is_materialized() {
    let within = |points: &str, regions: &str| {
        format!(
            "SELECT COUNT(*) AS n, SUM(zz.k) AS ks FROM {points} \
             JOIN ({regions}) zz ON ST_Within(ST_GeomFromWKB(t.origin_geom), zz.zg)"
        )
    };
    let hints = |declared: [(&str, &str, u32); 2]| -> GeometryHints {
        declared
            .into_iter()
            .map(|(input, column, mask)| ((input.to_owned(), column.to_owned()), mask))
            .collect()
    };
    for (catalog, points, pairs, columns, scalar_from, declared) in [
        (
            spatialbench(),
            "(SELECT t_pickuploc AS origin_geom FROM trip) t",
            ZONES,
            ZONE_COLUMNS,
            "zone zc",
            hints([
                ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
                ("zone", "z_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
            ]),
        ),
        (
            other(),
            "(SELECT origin AS origin_geom FROM ride) t",
            PARCELS,
            PARCEL_COLUMNS,
            "parcel pc",
            hints([
                ("local:ride", "origin", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
                ("local:parcel", "shape", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
            ]),
        ),
    ] {
        for regions in [format!("SELECT {columns} FROM {pairs}")]
            .into_iter()
            .chain(constant_joined(pairs, "k", scalar_from, columns))
        {
            let sql = within(points, &regions);
            let point_read = points
                .split(" FROM ")
                .nth(1)
                .unwrap()
                .split(')')
                .next()
                .unwrap();
            let region_read = pairs.split(' ').next().unwrap();
            for reads in [
                materialized_declared(&sql, &catalog, &declared, 1),
                materialized(&sql, &catalog, 1),
            ] {
                assert!(
                    reads.contains(&(point_read.to_owned(), Some(FamilyRequirement::Point)))
                        && reads
                            .contains(&(region_read.to_owned(), Some(FamilyRequirement::Region))),
                    "{sql}: {reads:?}"
                );
            }
        }
    }
}

/// A chained join's input carrying PAIRS through a constant join is its
/// Point side, as without the constant join (nothing is materialized); when
/// both inputs carry PAIRS and the stage observes undecided families, both
/// are materialized (either may hold regions against the other's Points).
#[test]
fn constant_joined_pairs_are_a_chained_joins_point_side() {
    let intersects = |points: &str, regions: &str, region_geom: &str| {
        format!(
            "SELECT COUNT(*) AS n FROM ({points}) p JOIN {regions} \
             ON ST_Intersects(p.g, {region_geom})"
        )
    };
    for (catalog, pairs, columns, scalar_from, region_read, region) in [
        (
            spatialbench(),
            TRIPS,
            TRIP_COLUMNS,
            "zone zc",
            "zone",
            ("zone z", "ST_GeomFromWKB(z.z_boundary)"),
        ),
        (
            other(),
            RIDES,
            RIDE_COLUMNS,
            "parcel pc",
            "parcel",
            ("parcel q", "ST_GeomFromWKB(q.shape)"),
        ),
    ] {
        let point_read = pairs.split(' ').next().unwrap();
        let expected = |reads: &Reads| {
            assert!(
                reads.contains(&(point_read.to_owned(), Some(FamilyRequirement::Point)))
                    && reads.contains(&(region_read.to_owned(), Some(FamilyRequirement::Region))),
                "{reads:?}"
            );
        };
        let plain = intersects(
            &format!("SELECT {columns} FROM {pairs}"),
            region.0,
            region.1,
        );
        expected(&materialized(&plain, &catalog, 0));
        for points in constant_joined(pairs, "k", scalar_from, columns) {
            let sql = intersects(&points, region.0, region.1);
            expected(&materialized(&sql, &catalog, 0));
        }
    }
    // Both inputs carry PAIRS, directly or through a constant join.
    let catalog = spatialbench();
    let zone_pairs = format!("(SELECT {ZONE_COLUMNS} FROM {ZONES}) zz");
    let [zones_constant, ..] = constant_joined(ZONES, "k", "zone zc", ZONE_COLUMNS);
    let zones_constant = format!("({zones_constant}) zz");
    for points in constant_joined(TRIPS, "k", "zone zc", TRIP_COLUMNS) {
        for regions in [&zone_pairs, &zones_constant] {
            materialized(&intersects(&points, regions, "zz.zg"), &catalog, 2);
        }
    }
}

/// An equality join may read one upstream join's pages and build on the
/// other input; when both inputs carry PAIRS (directly or through a
/// constant join) the right one is materialized and built on.
#[test]
fn equi_join_over_two_pairs_inputs_materializes_one() {
    let equi = |left: &str, right: &str| {
        format!("SELECT COUNT(*) AS n FROM ({left}) x JOIN ({right}) y ON x.k = y.k")
    };
    for (catalog, pairs, columns, scalar_from, plain) in [
        (
            spatialbench(),
            TRIPS,
            TRIP_COLUMNS,
            "zone zc",
            "SELECT z.z_zonekey AS k FROM zone z",
        ),
        (
            other(),
            RIDES,
            RIDE_COLUMNS,
            "parcel pc",
            "SELECT r3.ride_id AS k FROM ride r3",
        ),
    ] {
        let direct = format!("SELECT {columns} FROM {pairs}");
        // One input carries PAIRS: a chained equality join.
        for left in
            [direct.clone()]
                .into_iter()
                .chain(constant_joined(pairs, "k", scalar_from, columns))
        {
            materialized(&equi(&left, plain), &catalog, 0);
        }
        // Both do.
        for left in
            [direct.clone()]
                .into_iter()
                .chain(constant_joined(pairs, "k", scalar_from, columns))
        {
            materialized(&equi(&left, &direct), &catalog, 1);
        }
    }
}

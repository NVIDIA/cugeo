// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 explain test for materialized join inputs: a join input that
//! carries another join's PAIRS where its consumer needs every row at once
//! (a point×region region side, a KNN target, one of two paged Point or
//! region sides, an equality join's build side when both inputs page, every
//! paged side of an ST_DWithin over undecided families) is materialized:
//! its stage carries `CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED`, and native admission
//! accepts the program under every streamed and partitioned input choice.
//! A paged input its consumer can take as pages (a chained join's Point
//! side, region rows probing a resident index, one paged Point side of a
//! grid join) is not materialized. Shapes vary by CTE names, join order,
//! predicate, join kind and consumer, over SpatialBench and an unrelated
//! catalog. CPU only.

use cugeo_geometry_execution::{
    data::c_abi::{
        CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
    },
    data::InputId,
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, GeometryHints, SelectOptions, StageImplementation},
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

/// Stops (WKB Points), districts and lots (WKB regions): no SpatialBench
/// names.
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
                "stop",
                vec![
                    SqlColumnSchema::new("stop_id", ValueType::int64(false)),
                    SqlColumnSchema::new("at", ValueType::binary(true)),
                ],
            ),
            source(
                "district",
                vec![
                    SqlColumnSchema::new("district_no", ValueType::int32(false)),
                    SqlColumnSchema::new("area", ValueType::binary(true)),
                ],
            ),
            source(
                "lot",
                vec![
                    SqlColumnSchema::new("lot_id", ValueType::int64(false)),
                    SqlColumnSchema::new("outline", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

/// Declared families (as GeoParquet metadata or column statistics give
/// them): Points and Polygons.
fn declared(catalog: &SqlCatalog) -> GeometryHints {
    let spatialbench = [
        ("trip", "t_pickuploc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("trip", "t_dropoffloc", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("zone", "z_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ("building", "b_boundary", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ("local:stop", "at", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("local:district", "area", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ("local:lot", "outline", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
    ];
    let _ = catalog;
    spatialbench
        .into_iter()
        .map(|(input, column, mask)| ((input.to_owned(), column.to_owned()), mask))
        .collect()
}

/// The implementations of the materialized stages under declared families,
/// with fusion on and off (both must plan, natively admitted under every
/// input choice, and materialize the same stages). Undeclared, the query
/// must plan and be natively admitted too (the stage then observes the
/// families, and may materialize more).
fn materialized(sql: &str, catalog: &SqlCatalog) -> Vec<StageImplementation> {
    let plan = |fusion: Fusion, hints: &GeometryHints| {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = SelectOptions::stage_route(fusion);
        config.geometry_hints = hints.clone();
        let planned = plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap_or_else(|error| panic!("{fusion:?}: {sql}: {error}"));
        cugeo_geometry_cases::assert_native_admits(sql, &planned);
        let plan = planned.selection().stage_plan().unwrap().clone();
        plan.stages
            .iter()
            .filter(|stage| stage.materialized)
            .map(|stage| stage.implementation)
            .collect::<Vec<_>>()
    };
    let hints = declared(catalog);
    let [enabled, disabled] =
        [Fusion::Enabled, Fusion::Disabled].map(|fusion| plan(fusion, &hints));
    assert_eq!(enabled, disabled, "{sql}");
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        plan(fusion, &GeometryHints::new());
    }
    enabled
}

const ZB: &str = "ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))";
const PICKUP: &str = "ST_GeomFromWKB(t.t_pickuploc)";
const BOUNDARY: &str = "ST_GeomFromWKB(b.b_boundary)";
const COUNTIES: &str = "z.z_region = 'US-AZ' AND z.z_subtype = 'county'";

/// The tier-2 case `nv-multi-zone-building-trip` and its rewrites: the
/// building side of the trip join is the zone/building join's PAIRS.
#[test]
fn a_region_side_over_pairs_is_materialized() {
    let catalog = spatialbench();
    let cases = [
        // As written.
        format!(
            "SELECT z.z_zonekey, COUNT(*) AS pickups_near_buildings FROM zone z \
             JOIN building b ON {ZB} \
             JOIN trip t ON ST_DWithin({PICKUP}, {BOUNDARY}, 0.001) \
             WHERE {COUNTIES} GROUP BY z.z_zonekey \
             ORDER BY pickups_near_buildings DESC, z.z_zonekey ASC"
        ),
        // A renamed CTE projecting the building geometry.
        format!(
            "WITH footprints AS (SELECT z.z_zonekey AS county, {BOUNDARY} AS shape \
             FROM zone z JOIN building b ON {ZB} WHERE {COUNTIES}) \
             SELECT f.county, COUNT(*) AS n FROM trip t \
             JOIN footprints f ON ST_DWithin({PICKUP}, f.shape, 0.001) \
             GROUP BY f.county ORDER BY n DESC, f.county"
        ),
        // The trip input first, the zone/building join nested on the right.
        format!(
            "SELECT z.z_zonekey, COUNT(*) AS n FROM trip t \
             JOIN (zone z JOIN building b ON {ZB}) \
             ON ST_DWithin({BOUNDARY}, {PICKUP}, 0.001) \
             WHERE {COUNTIES} GROUP BY z.z_zonekey"
        ),
        // The buildings joined to the zones in the other order.
        format!(
            "SELECT z.z_zonekey, COUNT(*) AS n FROM building b \
             JOIN zone z ON ST_Intersects(ST_GeomFromWKB(z.z_boundary), {BOUNDARY}) \
             JOIN trip t ON ST_DWithin({PICKUP}, {BOUNDARY}, 0.001) \
             WHERE {COUNTIES} GROUP BY z.z_zonekey"
        ),
        // A topology predicate instead of the distance.
        format!(
            "SELECT z.z_zonekey, COUNT(*) AS n FROM zone z JOIN building b ON {ZB} \
             JOIN trip t ON ST_Intersects({PICKUP}, {BOUNDARY}) \
             WHERE {COUNTIES} GROUP BY z.z_zonekey"
        ),
        format!(
            "SELECT b.b_buildingkey, t.t_tripkey FROM zone z JOIN building b ON {ZB} \
             JOIN trip t ON ST_Within({PICKUP}, {BOUNDARY}) WHERE {COUNTIES}"
        ),
        // A LEFT join preserving the trips.
        format!(
            "SELECT t.t_tripkey, f.k FROM trip t LEFT JOIN \
             (SELECT b.b_buildingkey AS k, {BOUNDARY} AS g FROM zone z JOIN building b ON {ZB} \
              WHERE {COUNTIES}) f ON ST_DWithin({PICKUP}, f.g, 0.001)"
        ),
    ];
    for sql in &cases {
        let stages = materialized(sql, &catalog);
        assert_eq!(stages.len(), 1, "{sql}: {stages:?}");
        assert!(
            matches!(
                stages[0],
                StageImplementation::SpatialJoin | StageImplementation::Project
            ),
            "{sql}: {stages:?}"
        );
    }
    // The same shape over another catalog.
    let sql = "WITH lots_in AS (SELECT d.district_no AS d, ST_GeomFromWKB(l.outline) AS o \
               FROM district d JOIN lot l \
               ON ST_Intersects(ST_GeomFromWKB(l.outline), ST_GeomFromWKB(d.area))) \
               SELECT x.d, COUNT(*) AS n FROM stop s \
               JOIN lots_in x ON ST_DWithin(ST_GeomFromWKB(s.at), x.o, 5.0) GROUP BY x.d";
    assert_eq!(
        materialized(sql, &other()),
        [StageImplementation::Project],
        "{sql}"
    );
    // The trips joined to the buildings first: the paged buildings probe the
    // resident zones' index, so nothing is materialized.
    let sql = format!(
        "SELECT z.z_zonekey, COUNT(*) AS n FROM trip t \
         JOIN building b ON ST_DWithin({PICKUP}, {BOUNDARY}, 0.001) \
         JOIN zone z ON {ZB} WHERE {COUNTIES} GROUP BY z.z_zonekey"
    );
    assert_eq!(materialized(&sql, &catalog), [], "{sql}");
}

/// A paged Point side is materialized where its consumer reads all of it:
/// a KNN target, or one of two paged sides of a Point x Point ST_DWithin.
/// One paged Point side probes the other side's grid as pages.
#[test]
fn a_point_side_over_pairs_is_materialized_where_it_must_be_resident() {
    let catalog = spatialbench();
    let zone_trips = format!(
        "SELECT t.t_tripkey AS k, {PICKUP} AS g FROM trip t \
         JOIN zone z ON ST_Within({PICKUP}, ST_GeomFromWKB(z.z_boundary)) WHERE {COUNTIES}"
    );
    // KNN target.
    let sql = format!(
        "WITH p AS ({zone_trips}) SELECT b.b_buildingkey, COUNT(*) AS n FROM building b \
         JOIN p ON ST_KNN({BOUNDARY}, p.g, 3, FALSE) GROUP BY b.b_buildingkey"
    );
    assert_eq!(materialized(&sql, &catalog).len(), 1, "{sql}");
    // Two paged Point sides.
    let sql = format!(
        "WITH a AS ({zone_trips}), c AS ({zone_trips}) SELECT a.k, COUNT(*) AS n \
         FROM a JOIN c ON ST_DWithin(a.g, c.g, 0.01) GROUP BY a.k"
    );
    assert_eq!(materialized(&sql, &catalog).len(), 1, "{sql}");
    // One paged Point side: it probes the dropoffs' grid page by page.
    let sql = format!(
        "WITH a AS ({zone_trips}) SELECT a.k, COUNT(*) AS n FROM trip d \
         JOIN a ON ST_DWithin(ST_GeomFromWKB(d.t_dropoffloc), a.g, 0.01) GROUP BY a.k"
    );
    assert_eq!(materialized(&sql, &catalog), [], "{sql}");
    // A chained point-in-region join reads the paged Points as pages.
    let sql = format!(
        "WITH a AS ({zone_trips}) SELECT b.b_buildingkey, COUNT(*) AS n FROM a \
         JOIN building b ON ST_Within(a.g, {BOUNDARY}) GROUP BY b.b_buildingkey"
    );
    assert_eq!(materialized(&sql, &catalog), [], "{sql}");
}

/// Two paged inputs of one join: the right one is materialized, for an
/// equality join (its build side), two region sides and two sides an
/// ST_DWithin pairs.
#[test]
fn one_of_two_paged_inputs_is_materialized() {
    let catalog = spatialbench();
    let footprints = format!(
        "SELECT z.z_zonekey AS zk, b.b_buildingkey AS bk, {BOUNDARY} AS g \
         FROM zone z JOIN building b ON {ZB} WHERE {COUNTIES}"
    );
    let pickups = format!(
        "SELECT z.z_zonekey AS zk, t.t_tripkey AS tk FROM trip t \
         JOIN zone z ON ST_Within({PICKUP}, ST_GeomFromWKB(z.z_boundary))"
    );
    for sql in [
        // Equality join of two joins' PAIRS, both orders.
        format!(
            "WITH f AS ({footprints}), p AS ({pickups}) SELECT f.zk, COUNT(*) AS n \
             FROM f JOIN p ON f.zk = p.zk GROUP BY f.zk"
        ),
        format!(
            "WITH f AS ({footprints}), p AS ({pickups}) SELECT p.zk, COUNT(*) AS n \
             FROM p JOIN f ON p.zk = f.zk GROUP BY p.zk"
        ),
        // Two paged region sides.
        format!(
            "WITH f AS ({footprints}), h AS ({footprints}) SELECT f.bk, COUNT(*) AS n \
             FROM f JOIN h ON ST_Intersects(f.g, h.g) GROUP BY f.bk"
        ),
        format!(
            "WITH f AS ({footprints}), h AS ({footprints}) SELECT f.bk, COUNT(*) AS n \
             FROM f JOIN h ON ST_DWithin(f.g, h.g, 0.001) GROUP BY f.bk"
        ),
    ] {
        assert_eq!(materialized(&sql, &catalog).len(), 1, "{sql}");
    }
    // One paged input: the other is the build side, nothing is materialized.
    let sql = format!(
        "WITH p AS ({pickups}) SELECT z.z_name, COUNT(*) AS n FROM p \
         JOIN zone z ON p.zk = z.z_zonekey GROUP BY z.z_name"
    );
    assert_eq!(materialized(&sql, &catalog), [], "{sql}");
}

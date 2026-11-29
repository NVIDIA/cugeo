// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_cases::native_admission;
use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
            CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
        },
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement::{self, Any, Point},
        Fusion, GeometryHints, SelectOptions, Selection, StageImplementation as I,
    },
};
use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{SqlCatalog, SqlColumnSchema, SqlRelationSchema};
use std::collections::BTreeMap;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

const TRIPS: &str = "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, \
     ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t)";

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

/// A catalog unrelated to SpatialBench: rides with two WKB Point columns
/// and a WKB footprint, and depots with one WKB Point column.
fn rides() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            {
                let columns: Vec<_> = (vec![
                    SqlColumnSchema::new("ride_id", ValueType::int64(false)),
                    SqlColumnSchema::new("rider", ValueType::int32(true)),
                    SqlColumnSchema::new("radius", ValueType::float64(true)),
                    SqlColumnSchema::new("origin", ValueType::binary(true)),
                    SqlColumnSchema::new("dest", ValueType::binary(true)),
                    SqlColumnSchema::new("footprint", ValueType::binary(true)),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new(
                    "public",
                    "rides",
                    "rides",
                    "rides-rows",
                    columns,
                    source_types,
                )
            },
            {
                let columns: Vec<_> = (vec![
                    SqlColumnSchema::new("depot_id", ValueType::int64(false)),
                    SqlColumnSchema::new("site", ValueType::binary(true)),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new(
                    "public",
                    "depots",
                    "depots",
                    "depots-rows",
                    columns,
                    source_types,
                )
            },
        ])
        .unwrap();
    catalog
}

/// GeoParquet-declared families of the rides and depots columns.
fn declared() -> GeometryHints {
    [
        ("rides", "origin", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("rides", "dest", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
        ("rides", "footprint", CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON),
        ("depots", "site", CUGEO_GEOMETRY_CUDF_FAMILY_POINT),
    ]
    .into_iter()
    .map(|(table, column, mask)| ((table.to_owned(), column.to_owned()), mask))
    .collect()
}

fn select(sql: &str, catalog: &SqlCatalog, hints: &GeometryHints) -> Result<Selection, String> {
    let mut routes = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.geometry_hints = hints.clone();
        config.select = SelectOptions::stage_route(fusion);
        plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
        .map(|planned| planned.selection().clone())
        .map_err(|error| error.to_string())
    });
    // No fused stage claims these shapes: both routes select the same.
    assert_eq!(
        routes[0].as_ref().map(Selection::summary),
        routes[1].as_ref().map(Selection::summary),
        "{sql}"
    );
    std::mem::replace(&mut routes[0], Err(String::new()))
}

fn trips(sql: &str) -> Result<Selection, String> {
    select(sql, &spatialbench(), &GeometryHints::new())
}

fn implementations(selection: &Selection) -> Vec<I> {
    selection
        .stage_plan()
        .map(|plan| plan.stages.iter().map(|s| s.implementation).collect())
        .unwrap_or_default()
}

/// (input, uniform family, streamed) of every Read.
fn reads(selection: &Selection) -> Vec<(String, Option<FamilyRequirement>, bool)> {
    selection
        .stage_plan()
        .unwrap_or_else(|| panic!("not a stage plan: {}", selection.explain_json()))
        .inputs
        .iter()
        .map(|read| (read.input.clone(), read.uniform(), read.streamed))
        .collect()
}

fn planned(sql: &str, selection: Result<Selection, String>) -> Selection {
    selection.unwrap_or_else(|error| panic!("{sql}: {error}"))
}

/// An ST_DWithin beside an equality key, in ON or in WHERE, over a CTE
/// joined to itself or two Reads of one table, with renamed columns, other
/// radii, NOT and a NULL radius: the EQUI_JOIN runs, and the DWithin is
/// its per-pair residual or a FILTER over its PAIRS. No evidence decides the
/// operand families, so they decode with the family-discovering decode
/// (`Any`) where the residual reads them, and the residual observes Point x
/// Point or point×region per pair.
#[test]
fn keyed_point_dwithin_runs_as_the_equality_join() {
    let undecided = [
        format!("{TRIPS} SELECT COUNT(*) AS n FROM s a JOIN s b ON a.k = b.k WHERE ST_DWithin(a.g, b.h, 0.05)"),
        format!("{TRIPS} SELECT COUNT(*) AS n FROM s a JOIN s b ON a.k = b.k AND ST_DWithin(b.h, a.g, 1e-3)"),
        format!(
            "{TRIPS} SELECT a.c, COUNT(*) AS n FROM s a JOIN s b ON a.c = b.c AND a.k <> b.k \
             WHERE ST_DWithin(a.h, b.g, 0.01) AND a.c < 200 GROUP BY a.c ORDER BY n DESC, a.c LIMIT 20"
        ),
        format!(
            "{TRIPS} SELECT COUNT(*) AS n FROM s a JOIN s b ON a.k = b.k \
             WHERE ST_DWithin(a.g, b.h, CAST(NULL AS DOUBLE PRECISION))"
        ),
        "SELECT COUNT(*) AS n, SUM(x.t_fare) AS fare FROM trip x JOIN trip y ON x.t_tripkey = y.t_tripkey \
         WHERE ST_DWithin(ST_GeomFromWKB(y.t_dropoffloc), ST_GeomFromWKB(x.t_pickuploc), 0.02) AND x.t_fare > 5"
            .to_owned(),
    ];
    for sql in &undecided {
        let selection = planned(sql, trips(sql));
        let stages = implementations(&selection);
        assert!(stages.contains(&I::EquiJoin), "{sql}: {stages:?}");
        assert!(!stages.contains(&I::SpatialJoin), "{sql}: {stages:?}");
        assert!(
            reads(&selection)
                .iter()
                .all(|(input, family, streamed)| input == "trip"
                    && *family == Some(Any)
                    && !streamed),
            "{sql}: {:?}",
            reads(&selection)
        );
    }
    // Another catalog, renamed columns: the same selection.
    let sql = "SELECT p.rider, COUNT(*) AS n FROM rides p JOIN rides q ON p.rider = q.rider \
               AND p.ride_id < q.ride_id AND ST_DWithin(ST_GeomFromWKB(p.dest), \
               ST_GeomFromWKB(q.origin), 250.0) GROUP BY p.rider ORDER BY n DESC, p.rider LIMIT 7";
    let selection = planned(sql, select(sql, &rides(), &GeometryHints::new()));
    assert!(implementations(&selection).contains(&I::EquiJoin), "{sql}");
    assert!(
        !implementations(&selection).contains(&I::SpatialJoin),
        "{sql}"
    );
}

/// Declared GeoParquet Point columns make both operands Points: two decodes
/// of one source column share the family, and the pair is Point x Point,
/// never one Point and one region side. A DWithin against a literal Point
/// measures any family, so it is no family evidence for a join operand: both
/// decodes discover the family the data holds, which they share.
#[test]
fn point_evidence_makes_both_operands_points() {
    let sql = "SELECT COUNT(*) AS repeat_pairs FROM trip a JOIN trip c ON a.t_custkey = c.t_custkey \
               AND a.t_tripkey < c.t_tripkey AND ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), \
               ST_GeomFromWKB(c.t_pickuploc), 0.001) WHERE ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), \
               ST_GeomFromText('POINT (-111.7610 34.8697)'), 1.0)";
    let selection = planned(sql, trips(sql));
    assert!(implementations(&selection).contains(&I::EquiJoin), "{sql}");
    assert_eq!(
        reads(&selection),
        [
            ("trip".to_owned(), Some(Any), false),
            ("trip".to_owned(), Some(Any), false)
        ],
        "{sql}"
    );
    let sql = "SELECT COUNT(*) AS n FROM rides p JOIN rides q ON p.ride_id = q.ride_id \
               WHERE ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.dest), 10.0)";
    let selection = planned(sql, select(sql, &rides(), &declared()));
    assert!(implementations(&selection).contains(&I::EquiJoin), "{sql}");
    assert!(
        reads(&selection)
            .iter()
            .all(|(_, family, _)| *family == Some(Point)),
        "{sql}: {:?}",
        reads(&selection)
    );
}

/// Two columns of one row, and ST_Distance between two per-row Points over
/// rows (in a Filter) or over an EQUI_JOIN's PAIRS (a WHERE conjunct the
/// join takes as its residual, a Project or an aggregate): evaluated pair by
/// pair; the Read decodes Points and streams when nothing else keeps it
/// resident.
#[test]
fn per_row_point_pairs_evaluate_pair_by_pair() {
    for sql in [
        "SELECT COUNT(*) AS n FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), \
         ST_GeomFromWKB(t.t_dropoffloc), 0.001)",
        "SELECT COUNT(*) AS n FROM trip t WHERE NOT ST_DWithin(ST_GeomFromWKB(t.t_dropoffloc), \
         ST_GeomFromWKB(t.t_pickuploc), 0.5) AND t.t_fare > 3",
        "SELECT COUNT(*) AS n FROM trip t WHERE ST_Distance(ST_GeomFromWKB(t.t_pickuploc), \
         ST_GeomFromWKB(t.t_dropoffloc)) < 0.01",
    ] {
        let selection = planned(sql, trips(sql));
        assert!(implementations(&selection).contains(&I::Filter), "{sql}");
        assert_eq!(
            reads(&selection),
            [("trip".to_owned(), Some(Point), true)],
            "{sql}"
        );
    }
    for (sql, consumer) in [
        (
            format!("{TRIPS} SELECT COUNT(*) AS n FROM s a JOIN s b ON a.k = b.k WHERE ST_Distance(a.g, b.h) < 0.05"),
            I::EquiJoin,
        ),
        (
            format!("{TRIPS} SELECT a.k, ST_Distance(a.g, b.h) AS d FROM s a JOIN s b ON a.k = b.k WHERE a.k < 2000 ORDER BY a.k"),
            I::Project,
        ),
        (
            format!(
                "{TRIPS} SELECT a.c, COUNT(*) AS n, AVG(ST_Distance(a.g, b.h)) AS d FROM s a JOIN s b \
                 ON a.k = b.k WHERE a.c < 50 GROUP BY a.c ORDER BY a.c"
            ),
            I::Project,
        ),
        (
            format!("{TRIPS} SELECT COUNT(*) AS n FROM s a JOIN s b ON a.k = b.k WHERE NOT ST_DWithin(a.g, b.h, 0.05)"),
            I::EquiJoin,
        ),
    ] {
        let selection = planned(&sql, trips(&sql));
        let stages = implementations(&selection);
        let join = stages.iter().position(|s| *s == I::EquiJoin);
        assert!(
            join.is_some_and(|join| stages[join..].contains(&consumer)),
            "{sql}: {stages:?}"
        );
        assert_eq!(
            reads(&selection),
            [("trip".to_owned(), Some(Point), false)],
            "{sql}"
        );
    }
    // Over rows, a Project's same-row distance is the generic Project's.
    let sql = "SELECT t.t_tripkey, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), \
               ST_GeomFromWKB(t.t_dropoffloc)) AS d FROM trip t ORDER BY d DESC, t.t_tripkey LIMIT 5";
    let selection = planned(sql, trips(sql));
    assert!(implementations(&selection).contains(&I::Project), "{sql}");
}

/// An ST_DWithin join with no equality key whose sides are two Points, or
/// two decodes of one source column (one family): a CTE joined to itself,
/// two Reads of one table with an inequality residual, renamed columns,
/// operands in either order, a NULL radius, a LEFT join and declared
/// Points
/// of two columns. The SPATIAL_JOIN runs; it grids one side's Points and
/// probes the other's, observing the families, so undecided columns decode
/// with the family-discovering decode and neither side streams.
#[test]
fn keyless_point_dwithin_joins_run_as_the_spatial_join() {
    for sql in [
        format!("{TRIPS} SELECT COUNT(*) AS n FROM s a JOIN s b ON ST_DWithin(a.g, b.g, 0.0001) WHERE a.k < 2000 AND b.k < 2000"),
        format!("{TRIPS} SELECT COUNT(*) AS n FROM s a JOIN s b ON ST_DWithin(a.g, b.h, 0.001) WHERE a.k < 3000 AND b.k < 3000"),
        format!("{TRIPS} SELECT a.k, b.k, ST_Distance(a.g, b.h) AS d FROM s a JOIN s b ON ST_DWithin(b.h, a.g, 0.01) AND a.f > b.f"),
        format!("{TRIPS} SELECT COUNT(*) AS n FROM s a JOIN s b ON ST_DWithin(a.g, b.g, NULL)"),
        format!("{TRIPS} SELECT a.k, b.k FROM s a LEFT JOIN s b ON ST_DWithin(a.g, b.h, 0.001)"),
        "SELECT COUNT(*) AS n FROM trip a JOIN trip b ON a.t_tripkey < b.t_tripkey AND \
         ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_pickuploc), 0.001)"
            .to_owned(),
    ] {
        let selection = planned(&sql, select(&sql, &spatialbench(), &GeometryHints::new()));
        assert!(
            implementations(&selection).contains(&I::SpatialJoin),
            "{sql}"
        );
        assert!(
            reads(&selection).iter().all(|(_, _, streamed)| !streamed),
            "{sql}"
        );
    }
    let sql = "SELECT COUNT(*) AS n FROM rides p JOIN rides q \
               ON ST_DWithin(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.dest), 10.0)";
    let selection = planned(sql, select(sql, &rides(), &declared()));
    assert!(
        implementations(&selection).contains(&I::SpatialJoin),
        "{sql}"
    );
}

/// A keyless Point×Point ST_DWithin join whose operand columns are decided
/// Points and read different inputs: the SPATIAL_JOIN grids one side and
/// probes the other, so the probe side streams (the left one when both can;
/// the other one when a second Read, a constant or a KNN target keeps one
/// resident) and the grid side is a resident Point decode. INNER and LEFT,
/// operands in either order, residuals, projections, aggregates and
/// distances over the pairs. One input on both sides (two Reads) and
/// undecided families stay resident.
#[test]
fn keyless_point_dwithin_joins_stream_the_probe_side() {
    let site = "ST_GeomFromWKB(d.site)";
    let origin = "ST_GeomFromWKB(p.origin)";
    let streamed = |sql: &str| -> Vec<(String, bool)> {
        let selection = planned(sql, select(sql, &rides(), &declared()));
        assert!(
            implementations(&selection).contains(&I::SpatialJoin),
            "{sql}"
        );
        // The Reads that decode geometry (a scalar subquery's need not).
        let decoded: Vec<_> = reads(&selection)
            .into_iter()
            .filter(|(_, family, _)| family.is_some())
            .collect();
        assert!(
            decoded.iter().all(|(_, family, _)| *family == Some(Point)),
            "{sql}: {decoded:?}"
        );
        decoded
            .into_iter()
            .map(|(input, _, streamed)| (input, streamed))
            .collect()
    };
    // The grid side may also be partitioned unless it is a LEFT join's
    // preserved side or its input has another Read.
    let partitionable = |sql: &str, input: &str| {
        let selection = planned(sql, select(sql, &rides(), &declared()));
        selection.stage_plan().unwrap().partitionable(input)
    };
    let left_streams = |sql: String, left: &str, right: &str| {
        let mut reads = streamed(&sql);
        reads.sort();
        let mut expected = vec![(left.to_owned(), true), (right.to_owned(), false)];
        expected.sort();
        assert_eq!(reads, expected, "{sql}");
        assert!(partitionable(&sql, right), "{sql}");
        assert!(!partitionable(&sql, left), "{sql}");
    };
    for (from, left, right) in [
        ("rides p JOIN depots d", "rides", "depots"),
        ("depots d JOIN rides p", "depots", "rides"),
        ("rides p LEFT JOIN depots d", "rides", "depots"),
        ("depots d LEFT JOIN rides p", "depots", "rides"),
    ] {
        for condition in [
            format!("ST_DWithin({origin}, {site}, 10.0)"),
            format!("ST_DWithin({site}, {origin}, 0.0)"),
            format!("ST_DWithin({origin}, {site}, 2.5) AND p.ride_id > d.depot_id"),
            format!("ST_DWithin({site}, {origin}, CAST(NULL AS DOUBLE PRECISION))"),
        ] {
            left_streams(
                format!("SELECT COUNT(*) AS n FROM {from} ON {condition}"),
                left,
                right,
            );
            left_streams(
                format!(
                    "SELECT p.ride_id, d.depot_id, ST_Distance({origin}, {site}) AS m \
                     FROM {from} ON {condition} WHERE p.rider > 3"
                ),
                left,
                right,
            );
            left_streams(
                format!(
                    "SELECT d.depot_id, COUNT(p.ride_id) AS n FROM {from} ON {condition} \
                     GROUP BY d.depot_id ORDER BY n DESC, d.depot_id LIMIT 5"
                ),
                left,
                right,
            );
        }
    }
    // The left side cannot stream beside the other Read of its input, which
    // the scan does not narrow: the right one streams and the left is the
    // grid, which a second Read keeps whole.
    let sql = format!(
        "SELECT COUNT(*) AS n FROM rides p JOIN depots d ON ST_DWithin({origin}, {site}, 1.0) \
         WHERE p.ride_id < (SELECT MAX(r.ride_id) FROM rides r)"
    );
    let mut sides = streamed(&sql);
    sides.sort();
    assert_eq!(
        sides,
        [("depots".to_owned(), true), ("rides".to_owned(), false)],
        "{sql}"
    );
    assert!(!partitionable(&sql, "rides") && !partitionable(&sql, "depots"));
    // A derived Point (ST_X evidence) on one side, declared on the other.
    let sql = format!(
        "SELECT COUNT(*) AS n FROM rides p JOIN depots d ON ST_DWithin({origin}, {site}, 1.0) \
         WHERE ST_X({origin}) > 0"
    );
    let only_site: GeometryHints = declared()
        .into_iter()
        .filter(|((table, _), _)| table == "depots")
        .collect();
    let selection = planned(&sql, select(&sql, &rides(), &only_site));
    let mut derived = reads(&selection);
    derived.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        derived,
        [
            ("depots".to_owned(), Some(Point), false),
            ("rides".to_owned(), Some(Point), true)
        ],
        "{sql}"
    );
    // One input on both sides, and undecided families: resident.
    for (sql, catalog, hints) in [
        (
            format!(
                "SELECT COUNT(*) AS n FROM rides p JOIN rides q \
                 ON ST_DWithin({origin}, ST_GeomFromWKB(q.dest), 10.0)"
            ),
            rides(),
            declared(),
        ),
        (
            format!("SELECT COUNT(*) AS n FROM rides p JOIN depots d ON ST_DWithin({origin}, {site}, 10.0)"),
            rides(),
            GeometryHints::new(),
        ),
    ] {
        let selection = planned(&sql, select(&sql, &catalog, &hints));
        assert!(
            reads(&selection).iter().all(|(_, _, streamed)| !streamed),
            "{sql}: {:?}",
            reads(&selection)
        );
    }
}

/// ST_DWithin and ST_Distance measure any two families pair by pair: a
/// per-pair DWithin of two declared regions (an equality join's residual)
/// and a distance with a region operand plan, and a keyless DWithin join of
/// two decodes of one region column is a SPATIAL_JOIN whose stage observes
/// the families.
#[test]
fn point_pairs_of_any_family_plan() {
    let sql = "SELECT COUNT(*) AS n FROM rides p JOIN rides q ON p.ride_id = q.ride_id \
               WHERE ST_DWithin(ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(q.footprint), 10.0)";
    let selection = planned(sql, select(sql, &rides(), &declared()));
    assert!(implementations(&selection).contains(&I::EquiJoin), "{sql}");
    let sql = "SELECT COUNT(*) AS n FROM rides p WHERE \
               ST_Distance(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(p.footprint)) < 3.0";
    assert!(
        matches!(select(sql, &rides(), &declared()), Ok(Selection::Stage(_))),
        "{sql}"
    );
    for sql in [
        "SELECT COUNT(*) AS n FROM rides p JOIN rides q ON p.ride_id < q.ride_id \
         AND ST_DWithin(ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(q.footprint), 10.0)",
        "SELECT COUNT(*) AS n FROM rides p LEFT JOIN rides q \
         ON ST_DWithin(ST_GeomFromWKB(q.footprint), ST_GeomFromWKB(p.footprint), 0.0)",
    ] {
        let selection = planned(sql, select(sql, &rides(), &declared()));
        assert!(
            implementations(&selection).contains(&I::SpatialJoin),
            "{sql}"
        );
    }
}

#[test]
fn declared_region_row_distance_uses_generic_project_at_every_placement() {
    for arguments in [
        "ST_GeomFromWKB(p.origin), ST_GeomFromWKB(p.footprint)",
        "ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(p.origin)",
        "ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(p.footprint)",
    ] {
        for expression in [
            format!("ST_Distance({arguments})"),
            format!("CASE WHEN p.rider > 0 THEN ST_Distance({arguments}) ELSE NULL::double precision END"),
        ] {
            let sql = format!("SELECT p.ride_id, {expression} AS metric FROM rides p ORDER BY p.ride_id");
            let selection = planned(&sql, select(&sql, &rides(), &declared()));
            assert!(implementations(&selection).contains(&I::Project), "{sql}");
        }
    }
}

/// Two keyless Point×Point joins whose grid sides read one input: an outer
/// join and one inside a grouped subquery joined to it, the second with a
/// filtered grid side and either operand order. Each join scans its own
/// grid, and the stage runtime binds one partition scan at a time, so the
/// shared grid input stays resident (never partitioned) and the query still
/// plans; native admission refuses that input partitioned before any device
/// work. The same query with one join (its grid read once) stays
/// partitionable.
#[test]
fn grid_sides_of_two_joins_stay_resident() {
    let origin = "ST_GeomFromWKB(p.origin)";
    let site = "ST_GeomFromWKB(d.site)";
    for (inner, filter) in [
        (
            "ST_DWithin(ST_GeomFromWKB(q.dest), ST_GeomFromWKB(e.site), 5.0)",
            "",
        ),
        (
            "ST_DWithin(ST_GeomFromWKB(e.site), ST_GeomFromWKB(q.origin), 2.5)",
            "WHERE e.depot_id > 3",
        ),
    ] {
        let sql = format!(
            "SELECT p.ride_id, d.depot_id, s.n FROM rides p \
             JOIN depots d ON ST_DWithin({origin}, {site}, 10.0) \
             JOIN (SELECT e.depot_id AS k, COUNT(*) AS n FROM rides q JOIN depots e ON {inner} \
             {filter} GROUP BY e.depot_id) s ON s.k = d.depot_id"
        );
        let selection = planned(&sql, select(&sql, &rides(), &declared()));
        let plan = selection.stage_plan().unwrap();
        let joins: Vec<_> = plan
            .stages
            .iter()
            .filter(|stage| stage.implementation == I::SpatialJoin)
            .collect();
        assert_eq!(joins.len(), 2, "{sql}");
        // Each depots Read is the grid side of its own join.
        let grids: Vec<_> = plan.reads("depots").map(|read| read.grid).collect();
        assert_eq!(grids.len(), 2, "{sql}");
        for (grid, join) in grids.iter().zip(&joins) {
            assert!(
                grid.is_some_and(|grid| join.relations.contains(&grid)),
                "{sql}: {grids:?}"
            );
        }
        assert!(
            !plan.partitionable("rides") && !plan.partitionable("depots"),
            "{sql}"
        );
        // Native admission agrees: depots partitioned is refused.
        let mut config = FileQueryConfig::new(rides());
        config.geometry_hints = declared();
        config.select = SelectOptions::stage_route(Fusion::Enabled);
        let query = plan_file_query(
            &sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        )
        .unwrap();
        assert_eq!(query.partitionable_input(), None, "{sql}");
        let depots: Vec<_> = plan.reads("depots").map(|read| read.read).collect();
        let refusal =
            native_admission(&query.descriptor().descriptor(), &[], &[&depots]).expect_err(&sql);
        assert!(
            refusal.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
                && refusal.message.contains(
                    "SPATIAL_JOIN: a partitioned side of a SPATIAL_JOIN or KNN_JOIN is read \
                     by no other partitioned consumer"
                ),
            "{sql}: {refusal}"
        );
    }
    let sql = format!(
        "SELECT d.depot_id, COUNT(*) AS n FROM rides p \
         JOIN depots d ON ST_DWithin({origin}, {site}, 10.0) GROUP BY d.depot_id"
    );
    let selection = planned(&sql, select(&sql, &rides(), &declared()));
    assert!(
        selection.stage_plan().unwrap().partitionable("depots"),
        "{sql}"
    );
}

/// Fields of a relation the planner proves holds zero or one row (a LIMIT 1
/// or LIMIT 0, under a Sort or a Window or not; a CONSTANT_JOIN or KNN join
/// of two such relations) are one-row operands: ST_Length(ST_MakeLine(a, b)),
/// ST_Distance, ST_DWithin, the topology predicates and an ST_Buffer of a
/// per-row distance over them plan on the default and forced-generic
/// routes, with and without declared families, and native admission accepts
/// each program. Two decoded columns of the zero-or-one relation's own Read,
/// in its Project, run in that generic Project.
#[test]
fn zero_or_one_relation_fields_are_one_row_operands() {
    let o = "ST_GeomFromWKB(origin)";
    let d = "ST_GeomFromWKB(dest)";
    let f = "ST_GeomFromWKB(footprint)";
    let one = |columns: &str, limit: u32| {
        format!("(SELECT ride_id, {columns} FROM rides ORDER BY ride_id LIMIT {limit}) s")
    };
    let metrics = [
        format!("SELECT ST_Length(ST_MakeLine({o}, {o})) / 1000 AS r FROM rides ORDER BY ride_id LIMIT 1"),
        format!("SELECT ST_Length(ST_MakeLine({o}, {d})) AS r FROM rides ORDER BY ride_id LIMIT 0"),
        format!("SELECT ST_Distance({o}, {d}) AS r FROM rides ORDER BY ride_id DESC LIMIT 1"),
        format!(
            "SELECT ST_Length(ST_MakeLine(a, b)) AS l, ST_Distance(a, b) AS d FROM {}",
            one(&format!("{o} AS a, {d} AS b"), 1)
        ),
    ];
    for sql in &metrics {
        for hints in [GeometryHints::new(), declared()] {
            let selection = planned(sql, select(sql, &rides(), &hints));
            assert!(
                implementations(&selection).contains(&I::Project),
                "{sql}: {}",
                selection.explain_json()
            );
        }
    }
    let others = [
        format!("SELECT ST_DWithin(a, b, 1.0) AS w, ST_Intersects(a, b) AS i FROM {}", one(&format!("{o} AS a, {d} AS b"), 1)),
        format!("SELECT ST_Intersects(a, b) AS i FROM {}", one(&format!("{f} AS a, {o} AS b"), 1)),
        format!("SELECT ST_Distance(a, ST_GeomFromText('POINT (0 0)')) AS d FROM {}", one(&format!("{o} AS a"), 1)),
        format!("SELECT ST_Contains(ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 0))'), a) AS c FROM {}", one(&format!("{o} AS a"), 0)),
        format!("SELECT COUNT(*) AS n FROM {} WHERE ST_DWithin(a, b, 1.0)", one(&format!("{o} AS a, {d} AS b"), 1)),
        format!(
            "SELECT ST_Length(ST_MakeLine(x.a, y.b)) AS l, ST_Distance(x.a, y.b) AS d, \
             ST_Intersects(x.a, y.b) AS i FROM (SELECT {o} AS a FROM rides ORDER BY ride_id LIMIT 1) x, \
             (SELECT {d} AS b FROM rides ORDER BY ride_id DESC LIMIT 1) y"
        ),
        format!(
            "SELECT ST_Area(ST_Buffer(a, w)) AS r FROM \
             (SELECT {o} AS a, CAST(rider AS DOUBLE PRECISION) AS w FROM rides ORDER BY ride_id LIMIT 1) s"
        ),
        format!(
            "SELECT ST_Contains(x.a, y.b) AS c FROM (SELECT {f} AS a FROM rides ORDER BY ride_id LIMIT 1) x, \
             (SELECT {o} AS b FROM rides ORDER BY ride_id DESC LIMIT 1) y"
        ),
        format!(
            "SELECT ST_Area(ST_Buffer(x.a, CAST(y.r AS DOUBLE PRECISION))) AS s FROM \
             (SELECT {o} AS a FROM rides ORDER BY ride_id LIMIT 1) x JOIN \
             (SELECT {d} AS b, rider AS r FROM rides ORDER BY ride_id LIMIT 1) y ON ST_KNN(x.a, y.b, 1, FALSE)"
        ),
        format!(
            "SELECT ST_Distance(x.a, x.c) AS d, ST_Intersects(x.e, x.a) AS i FROM \
             (SELECT {o} AS a, {d} AS c, {f} AS e FROM rides ORDER BY ride_id LIMIT 1) x, \
             (SELECT {o} AS b FROM rides ORDER BY ride_id DESC LIMIT 1) y"
        ),
        format!(
            "SELECT ST_Area(ST_Buffer(y.b, CAST(y.n AS DOUBLE PRECISION))) AS r FROM \
             (SELECT b, row_number() OVER () AS n FROM (SELECT {d} AS b FROM rides ORDER BY ride_id LIMIT 1) z) y"
        ),
    ];
    for sql in &others {
        for hints in [GeometryHints::new(), declared()] {
            planned(sql, select(sql, &rides(), &hints));
        }
    }
}

/// A CONSTANT_JOIN of two zero-or-one relations broadcasts its right side,
/// as native does: the left side is a row side and decodes as a table's
/// rows would beside the same broadcast value, while the broadcast side
/// decodes as a constant (`Any`).
#[test]
fn zero_or_one_join_broadcasts_its_right_side() {
    let broadcast =
        "(SELECT ST_GeomFromWKB(origin) AS b FROM rides ORDER BY ride_id DESC LIMIT 1) y";
    let one_row = "(SELECT ST_GeomFromWKB(footprint) AS a FROM rides ORDER BY ride_id LIMIT 1) x";
    let table = "(SELECT ST_GeomFromWKB(footprint) AS a FROM rides) x";
    let families = |sql: &str| -> BTreeMap<String, FamilyRequirement> {
        planned(sql, select(sql, &rides(), &GeometryHints::new()))
            .stage_plan()
            .unwrap()
            .inputs
            .iter()
            .flat_map(|read| read.families.clone())
            .collect()
    };
    for items in [
        "ST_Contains(x.a, y.b) AS c",
        "ST_Area(x.a) AS c, ST_X(y.b) AS e",
    ] {
        let sql = format!("SELECT {items} FROM {one_row}, {broadcast}");
        let decoded = families(&sql);
        assert_eq!(decoded.get("origin"), Some(&Any), "{sql}: {decoded:?}");
        assert_eq!(
            decoded,
            families(&format!("SELECT {items} FROM {table}, {broadcast}")),
            "{sql}"
        );
    }
}

/// A scalar subquery's value stays a broadcast constant through a Window:
/// it is a constant ST_Buffer distance, and a constant region of a
/// predicate over the window's rows.
#[test]
fn broadcast_values_pass_through_a_window() {
    for sql in [
        "SELECT t.n, ST_Area(ST_Buffer(ST_GeomFromWKB(t.origin), t.w)) AS a FROM \
         (SELECT origin, (SELECT CAST(MAX(rider) AS DOUBLE PRECISION) FROM rides) AS w, \
         row_number() OVER () AS n FROM rides) t",
        "SELECT t.n, ST_Contains(t.g, ST_GeomFromWKB(t.origin)) AS c FROM \
         (SELECT origin, (SELECT ST_GeomFromWKB(footprint) FROM rides ORDER BY ride_id LIMIT 1) AS g, \
         row_number() OVER () AS n FROM rides) t",
    ] {
        for hints in [GeometryHints::new(), declared()] {
            planned(sql, select(sql, &rides(), &hints));
        }
    }
}

/// A constant ST_MakeLine end (a literal, a one-row relation's Point
/// broadcast to every row) is the same Point on every row: the metric plans
/// on both routes and native admission accepts it.
#[test]
fn constant_make_line_ends_plan() {
    let o = "ST_GeomFromWKB(origin)";
    for sql in [
        format!("SELECT ride_id, ST_Length(ST_MakeLine({o}, ST_GeomFromText('POINT (0 0)'))) AS l FROM rides"),
        format!("SELECT ride_id, ST_Length(ST_MakeLine(ST_GeomFromText('POINT (0 0)'), {o})) AS l FROM rides"),
        format!(
            "SELECT r.ride_id, ST_Length(ST_MakeLine({o}, s.b)) AS l FROM rides r, \
             (SELECT ST_GeomFromWKB(dest) AS b FROM rides ORDER BY ride_id LIMIT 1) s"
        ),
    ] {
        for hints in [GeometryHints::new(), declared()] {
            planned(&sql, select(&sql, &rides(), &hints));
        }
    }
}

/// A metric over an equality join's PAIRS, cross-joined with a one-row
/// relation that is broadcast to them, reads PAIRS through the CONSTANT_JOIN's
/// row side: the generic evaluator measures it.
#[test]
fn metric_over_pairs_beside_a_broadcast_side_is_generic() {
    let sql = "SELECT ST_Length(ST_MakeLine(ST_GeomFromWKB(r.origin), ST_GeomFromWKB(r.dest))) AS l, s.n \
               FROM rides r JOIN depots d ON r.ride_id = d.depot_id \
               CROSS JOIN (SELECT ride_id AS n FROM rides ORDER BY ride_id LIMIT 1) s";
    for hints in [GeometryHints::new(), declared()] {
        let selection = planned(sql, select(sql, &rides(), &hints));
        assert!(
            implementations(&selection).iter().all(|i| !i.is_fused()),
            "{sql}: {}",
            selection.explain_json()
        );
    }
}

#[test]
fn nullable_radius_columns_plan_in_projections_filters_and_keyed_pairs() {
    for operands in [
        "ST_GeomFromWKB(p.origin), ST_GeomFromText('POINT (2 1)')",
        "ST_GeomFromText('POINT (2 1)'), ST_GeomFromWKB(p.footprint)",
        "ST_GeomFromWKB(p.origin), ST_GeomFromWKB(p.footprint)",
        "ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(p.footprint)",
    ] {
        let predicate = format!("ST_DWithin({operands}, p.radius)");
        for sql in [
            format!("SELECT p.ride_id, {predicate} AS nearby FROM rides p ORDER BY p.ride_id"),
            format!("SELECT p.ride_id FROM rides p WHERE {predicate}"),
            format!("SELECT CASE WHEN p.rider > 0 THEN {predicate} ELSE NULL END FROM rides p"),
            format!("SELECT * FROM (SELECT p.ride_id, {predicate} AS nearby FROM rides p) s WHERE s.ride_id > 5"),
        ] {
            planned(&sql, select(&sql, &rides(), &declared()));
        }
    }
    let sql = "SELECT p.ride_id FROM rides p JOIN rides q ON p.rider = q.rider \
               WHERE ST_DWithin(ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(q.footprint), p.radius)";
    planned(sql, select(sql, &rides(), &declared()));
    let sql = "SELECT p.ride_id, ST_DWithin(ST_GeomFromWKB(p.footprint), \
               ST_GeomFromText('POINT (2 1)'), p.r) FROM \
               (SELECT *, CASE WHEN rider > 0 THEN radius ELSE NULL::float8 END AS r FROM rides) p";
    planned(sql, select(sql, &rides(), &declared()));
}

#[test]
fn projected_radius_columns_remain_admitted_inside_case() {
    let sql = "SELECT p.ride_id, CASE WHEN p.ride_id <> 1 THEN \
               ST_DWithin(ST_GeomFromWKB(p.footprint), ST_GeomFromText('POINT (2 1)'), p.r) ELSE false END \
               FROM (SELECT *, CASE WHEN ride_id = 1 THEN -1.0::float8 ELSE 1.5 END AS r FROM rides) p";
    planned(sql, select(sql, &rides(), &declared()));
}

#[test]
fn column_radius_is_a_residual_of_a_topology_join() {
    for operands in [
        "ST_GeomFromWKB(p.footprint), ST_GeomFromWKB(q.footprint)",
        "ST_GeomFromWKB(q.footprint), ST_GeomFromWKB(p.footprint)",
    ] {
        for radius in ["p.radius", "q.radius", "p.ride_id * -1.0"] {
            let within = format!("ST_DWithin({operands}, {radius})");
            let intersects = format!("ST_Intersects({operands})");
            for condition in [
                format!("{within} AND {intersects}"),
                format!("{intersects} AND {within}"),
            ] {
                for sql in [
                    format!("SELECT p.ride_id, q.ride_id FROM rides p JOIN rides q ON {condition}"),
                    format!("SELECT p.ride_id, q.ride_id FROM rides p LEFT JOIN rides q ON {condition}"),
                    format!("SELECT p.ride_id FROM rides p WHERE EXISTS (SELECT 1 FROM rides q WHERE {condition})"),
                ] {
                    planned(&sql, select(&sql, &rides(), &declared()));
                }
            }
        }
    }
}

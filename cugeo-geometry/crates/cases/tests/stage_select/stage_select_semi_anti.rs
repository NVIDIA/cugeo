// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, StageImplementation as I, StagePlan},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

const T: &str = "ST_GeomFromWKB(t.t_pickuploc)";
const Z: &str = "ST_GeomFromWKB(z.z_boundary)";
const B: &str = "ST_GeomFromWKB(b.b_boundary)";

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn plan(sql: &str, fusion: Fusion) -> StagePlan {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let mut config = FileQueryConfig::new(catalog);
    config.select = SelectOptions::stage_route(fusion);
    let planned = plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .unwrap_or_else(|error| panic!("{sql}: {error}"));
    planned
        .selection()
        .stage_plan()
        .unwrap_or_else(|| panic!("{sql}: not a stage plan"))
        .clone()
}

/// (implementation, join, residuals) of every join stage, the same under
/// both fusion settings.
fn joins(sql: &str) -> Vec<(I, String, String)> {
    let [enabled, disabled] = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        plan(sql, fusion)
            .stages
            .iter()
            .filter(|stage| stage.parameters.contains_key("join"))
            .map(|stage| {
                (
                    stage.implementation,
                    stage.parameters["join"].clone(),
                    stage.parameters["residuals"].clone(),
                )
            })
            .collect::<Vec<_>>()
    });
    assert_eq!(enabled, disabled, "{sql}");
    enabled
}

fn one(implementation: I, join: &str, residuals: &str) -> Vec<(I, String, String)> {
    vec![(implementation, join.to_owned(), residuals.to_owned())]
}

/// Whether `input`'s Read streams in `sql`'s plan with fusion on.
fn streamed(sql: &str, input: &str) -> bool {
    plan(sql, Fusion::Enabled)
        .inputs
        .iter()
        .find(|read| read.input == input)
        .unwrap_or_else(|| panic!("{sql}: no {input} read"))
        .streamed
}

#[test]
fn equality_correlation_is_a_semi_or_anti_equi_join() {
    for (not, join) in [("", "semi"), ("NOT ", "anti")] {
        let sql = format!(
            "SELECT c.c_name FROM customer c \
             WHERE {not}EXISTS (SELECT 1 FROM trip t WHERE t.t_custkey = c.c_custkey)"
        );
        assert_eq!(joins(&sql), one(I::EquiJoin, join, "0"), "{sql}");
        // A non-key correlated conjunct is a residual.
        let sql = format!(
            "SELECT c.c_name FROM customer c WHERE {not}EXISTS (SELECT 1 FROM trip t \
             WHERE t.t_custkey = c.c_custkey AND t.t_tripkey > c.c_custkey)"
        );
        assert_eq!(joins(&sql), one(I::EquiJoin, join, "1"), "{sql}");
    }
    // IN and = ANY are semi joins on the written comparison.
    for sql in [
        "SELECT c.c_name FROM customer c WHERE c.c_custkey IN (SELECT t.t_custkey FROM trip t)",
        "SELECT c.c_name FROM customer c WHERE c.c_custkey = ANY (SELECT t.t_custkey FROM trip t)",
    ] {
        assert_eq!(joins(sql), one(I::EquiJoin, "semi", "0"), "{sql}");
    }
}

#[test]
fn correlated_not_in_is_one_anti_join_per_unknown_case() {
    // Declared non-nullable values need no NULL anti joins.
    let sql = "SELECT c.c_name FROM customer c WHERE c.c_custkey NOT IN \
               (SELECT t.t_custkey FROM trip t WHERE t.t_driverkey = c.c_custkey)";
    assert_eq!(joins(sql), one(I::EquiJoin, "anti", "0"), "{sql}");
    // Nullable values: also remove the rows whose value is NULL (a
    // residual beside the correlated key) and every row correlated with a
    // NULL subquery value (a filter below the join).
    let sql = "SELECT c.c_name FROM customer c \
               WHERE CASE WHEN c.c_custkey > 3 THEN c.c_custkey END NOT IN \
               (SELECT CASE WHEN t.t_tripkey > 5 THEN t.t_custkey END FROM trip t \
               WHERE t.t_driverkey = c.c_custkey)";
    let mut expected = one(I::EquiJoin, "anti", "0");
    expected.extend(one(I::EquiJoin, "anti", "1"));
    expected.extend(one(I::EquiJoin, "anti", "0"));
    assert_eq!(joins(sql), expected, "{sql}");
}

#[test]
fn spatial_correlation_is_a_semi_or_anti_spatial_join() {
    for (not, join) in [("", "semi"), ("NOT ", "anti")] {
        // The preserved side holds Points.
        let sql = format!(
            "SELECT COUNT(*) AS n FROM trip t WHERE {not}EXISTS (SELECT 1 FROM zone z \
             WHERE z.z_subtype = 'county' AND ST_Within({T}, {Z}))"
        );
        assert_eq!(joins(&sql), one(I::SpatialJoin, join, "0"), "{sql}");
        assert!(streamed(&sql, "trip"), "{sql}");
        // The preserved side holds regions.
        let sql = format!(
            "SELECT z.z_zonekey FROM zone z \
             WHERE {not}EXISTS (SELECT 1 FROM trip t WHERE ST_Contains({Z}, {T}))"
        );
        assert_eq!(joins(&sql), one(I::SpatialJoin, join, "0"), "{sql}");
        // ST_DWithin, with a residual.
        let sql = format!(
            "SELECT COUNT(*) AS n FROM building b WHERE {not}EXISTS (SELECT 1 FROM trip t \
             WHERE ST_DWithin({T}, {B}, 0.001) AND t.t_tripkey > b.b_buildingkey)"
        );
        assert_eq!(joins(&sql), one(I::SpatialJoin, join, "1"), "{sql}");
    }
}

#[test]
fn semi_and_anti_region_counts_plan_a_join_and_an_aggregate() {
    // A count per zone of zones with a pickup is a SPATIAL_JOIN then an
    // AGGREGATE: the SEMI or ANTI join's rows are zones, each once.
    for not in ["", "NOT "] {
        let sql = format!(
            "SELECT z.z_subtype, COUNT(*) AS n FROM zone z \
             WHERE {not}EXISTS (SELECT 1 FROM trip t WHERE ST_Within({T}, {Z})) \
             GROUP BY z.z_subtype ORDER BY n DESC LIMIT 5"
        );
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let implementations: Vec<I> = plan(&sql, fusion)
                .stages
                .iter()
                .map(|stage| stage.implementation)
                .collect();
            assert!(
                implementations.contains(&I::SpatialJoin)
                    && implementations.contains(&I::Aggregate),
                "{sql}: {implementations:?}"
            );
        }
    }
}

#[test]
fn semi_and_anti_joins_compose_with_each_other_and_inner_joins() {
    let sql = format!(
        "SELECT c.c_name, t.t_tripkey FROM customer c JOIN trip t ON t.t_custkey = c.c_custkey \
         WHERE EXISTS (SELECT 1 FROM zone z WHERE ST_Within({T}, {Z})) \
         AND NOT EXISTS (SELECT 1 FROM building b WHERE ST_DWithin({T}, {B}, 0.001))"
    );
    let mut observed: Vec<String> = joins(&sql).into_iter().map(|(_, join, _)| join).collect();
    observed.sort();
    assert_eq!(observed, ["anti", "inner", "semi"], "{sql}");
}

/// Computed correlations use the SPATIAL_JOIN filtering path (semi-anti-joins.md).
#[test]
fn computed_region_correlations_are_spatial_joins() {
    for not in ["", "NOT "] {
        for sql in [
            format!("SELECT z.z_zonekey, z.z_subtype, ST_Buffer({Z}, 0.25) AS g FROM zone z WHERE {not}EXISTS (SELECT 1 FROM building b WHERE ST_Contains(ST_Buffer({B}, 0.5), ST_Buffer({Z}, 0.25)))"),
            format!("WITH a AS (SELECT z.z_zonekey AS id, z.z_subtype AS payload, ST_Buffer({Z}, 0.25) AS g FROM zone z), b AS (SELECT ST_Buffer({B}, 0.5) AS g FROM building b) SELECT a.* FROM a WHERE {not}EXISTS (SELECT 1 FROM b WHERE ST_Within(a.g, b.g))"),
        ] {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                assert!(plan(&sql, fusion).stages.iter().any(|stage|
                    stage.implementation == I::SpatialJoin), "{sql}");
            }
        }
    }
}

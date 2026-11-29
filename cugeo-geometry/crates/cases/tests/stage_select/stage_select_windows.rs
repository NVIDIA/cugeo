// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 planning of window functions (CPU only): every window
//! specification of a SELECT is its own WINDOW stage, and relations above a
//! WINDOW (another WINDOW, a Sort by a key the select list drops, a Filter)
//! read its outputs; both fusion settings admit the same plans. Geometry
//! ORDER BY keys plan in Sort, Top-K and window ORDER BY.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, Selection},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// The stage implementations of `sql`, or its refusal; fusion on and off agree
/// on admission.
fn select(sql: &str) -> Result<Vec<String>, String> {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let routes = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = SelectOptions::stage_route(fusion);
        let planned = plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5c; 32] },
        )
        .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
        .map_err(|error| error.to_string())?;
        match planned.selection() {
            Selection::Stage(plan) => Ok(plan
                .stages
                .iter()
                .map(|stage| format!("{:?}", stage.implementation))
                .collect::<Vec<_>>()),
            Selection::NotExecutable(refusal) => Err(refusal.to_string()),
        }
    });
    assert_eq!(routes[0].is_ok(), routes[1].is_ok(), "{sql}");
    routes.into_iter().next().unwrap()
}

fn windows(stages: &[String]) -> usize {
    stages
        .iter()
        .filter(|stage| stage.as_str() == "Window")
        .count()
}

#[test]
fn every_specification_is_a_window_stage() {
    for (sql, count) in [
        ("SELECT t_tripkey, SUM(t_fare) OVER (PARTITION BY t_driverkey), COUNT(*) OVER () FROM trip", 2),
        (
            "SELECT t_tripkey, ROW_NUMBER() OVER (ORDER BY t_tripkey DESC), \
             RANK() OVER (PARTITION BY t_custkey ORDER BY t_fare), LAG(t_tip) OVER (ORDER BY t_pickuptime, t_tripkey) \
             FROM trip",
            3,
        ),
        // A Sort by a key the select list drops, above the WINDOW.
        ("SELECT t_driverkey, SUM(t_fare) OVER (PARTITION BY t_driverkey) FROM trip ORDER BY t_tripkey", 1),
        (
            "SELECT t_driverkey, SUM(t_fare) OVER (PARTITION BY t_driverkey) FROM trip \
             ORDER BY t_tripkey DESC LIMIT 7",
            1,
        ),
        // A window over another window's output.
        (
            "WITH a AS (SELECT t_tripkey, t_driverkey, ROW_NUMBER() OVER (PARTITION BY t_driverkey \
             ORDER BY t_tripkey) AS rn FROM trip) \
             SELECT t_tripkey, SUM(rn) OVER (PARTITION BY t_driverkey ORDER BY rn DESC), \
             LAG(rn, 1, 0) OVER (ORDER BY t_tripkey) FROM a",
            3,
        ),
        // Date values (LAG, FIRST_VALUE, MIN/MAX) are carried.
        (
            "WITH d AS (SELECT t_tripkey, t_driverkey, CAST(DATE '2024-01-01' + 1 AS date) AS day FROM trip) \
             SELECT t_tripkey, LAG(day) OVER (ORDER BY t_tripkey), MIN(day) OVER (PARTITION BY t_driverkey), \
             FIRST_VALUE(day) OVER (ORDER BY t_tripkey) FROM d",
            2,
        ),
    ] {
        let stages = select(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert_eq!(windows(&stages), count, "{sql}: {stages:?}");
    }
}

/// FILTER over a float8 argument folds into a case_when argument (the CASE
/// vocabulary selects between float8 values too).
#[test]
fn float8_filter_folds() {
    let stages = select(
        "SELECT t_driverkey, MIN(t_fare::float8) FILTER (WHERE t_tip > 1), \
         SUM(t_fare::float8) FILTER (WHERE t_tip < 1) FROM trip GROUP BY t_driverkey",
    )
    .unwrap_or_else(|error| panic!("{error}"));
    assert!(
        stages.iter().any(|stage| stage.contains("Aggregate")),
        "{stages:?}"
    );
}

#[test]
fn geometry_order_keys_plan() {
    for sql in [
        "SELECT t.t_tripkey FROM trip t ORDER BY ST_GeomFromWKB(t.t_pickuploc), t.t_tripkey LIMIT 10",
        "WITH r AS (SELECT t_tripkey AS id, ST_GeomFromWKB(t_dropoffloc) AS g FROM trip) \
         SELECT id FROM r ORDER BY g DESC NULLS FIRST, id",
        "SELECT b_buildingkey FROM building \
         ORDER BY ST_Centroid(ST_GeomFromWKB(b_boundary)), b_buildingkey LIMIT 5",
        "SELECT z_zonekey, ROW_NUMBER() OVER (ORDER BY ST_GeomFromWKB(z_boundary) DESC, z_zonekey), \
         RANK() OVER (PARTITION BY z_country ORDER BY ST_Envelope(ST_GeomFromWKB(z_boundary))) FROM zone",
        "SELECT t.t_tripkey, c.c_name FROM trip t JOIN customer c ON t.t_custkey = c.c_custkey \
         ORDER BY ST_GeomFromWKB(t.t_dropoffloc), t.t_tripkey LIMIT 3",
    ] {
        select(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
    }
    let refused = select(
        "SELECT z_zonekey, COUNT(*) OVER (PARTITION BY ST_GeomFromWKB(z_boundary)) FROM zone",
    );
    assert!(refused.is_err(), "{refused:?}");
}

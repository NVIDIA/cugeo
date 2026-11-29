// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 admission of aggregate DISTINCT and FILTER (CPU only). Normalize
//! folds FILTER into a CASE argument and moves DISTINCT into a grouping below
//! the aggregate; what neither rewrite can express is refused by Select as a
//! missing implementation, never as unsupported meaning.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig, FileQueryError},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions},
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
fn select(sql: &str) -> Result<Vec<String>, FileQueryError> {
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
        .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))?;
        let plan = planned
            .selection()
            .stage_plan()
            .expect("a planned query has a stage plan");
        Ok(plan
            .stages
            .iter()
            .map(|stage| format!("{:?}", stage.implementation))
            .collect::<Vec<_>>())
    });
    assert_eq!(routes[0].is_ok(), routes[1].is_ok(), "{sql}");
    routes.into_iter().next().unwrap()
}

fn aggregates(stages: &[String]) -> usize {
    stages
        .iter()
        .filter(|stage| stage.contains("Aggregate"))
        .count()
}

#[test]
fn count_distinct_groups_below_the_aggregate() {
    for sql in [
        "SELECT t.t_driverkey, COUNT(DISTINCT t.t_custkey) AS c FROM trip t GROUP BY t.t_driverkey",
        "SELECT COUNT(DISTINCT t_custkey) FROM trip",
        "SELECT t_driverkey, COUNT(DISTINCT t_custkey), SUM(DISTINCT t_custkey), AVG(DISTINCT t_custkey) \
         FROM trip GROUP BY t_driverkey",
        "SELECT COUNT(DISTINCT t_custkey + 1) FROM trip",
        "SELECT COUNT(DISTINCT t_fare::float8), SUM(DISTINCT t_fare::float8) FROM trip",
        "SELECT z.z_zonekey, COUNT(DISTINCT t.t_custkey) AS customers FROM trip t JOIN zone z \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
         GROUP BY z.z_zonekey ORDER BY customers DESC, z.z_zonekey LIMIT 20",
    ] {
        let stages = select(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert!(aggregates(&stages) >= 2, "{sql}: {stages:?}");
    }
}

#[test]
fn min_max_distinct_is_the_plain_aggregate() {
    let stages = select("SELECT MIN(DISTINCT t_fare), MAX(DISTINCT t_fare) FROM trip").unwrap();
    assert_eq!(aggregates(&stages), 1, "{stages:?}");
}

#[test]
fn filter_folds_into_the_argument() {
    for sql in [
        "SELECT COUNT(*) FILTER (WHERE t_fare > 10) FROM trip",
        "SELECT t_driverkey, SUM(t_fare) FILTER (WHERE t_tip > 1), COUNT(t_tip) FILTER (WHERE t_fare IS NULL), \
         MAX(t_tip) FILTER (WHERE t_fare < 5) FROM trip GROUP BY t_driverkey",
        "SELECT COUNT(DISTINCT t_custkey) FILTER (WHERE t_fare > 10) FROM trip",
        "SELECT AVG(t_fare) FILTER (WHERE NULL) FROM trip",
    ] {
        let stages = select(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert!(aggregates(&stages) >= 1, "{sql}: {stages:?}");
    }
}

#[test]
fn inexpressible_modifiers_are_missing_capability() {
    for (sql, needle) in [
        (
            "SELECT COUNT(DISTINCT t_custkey), COUNT(DISTINCT t_driverkey) FROM trip",
            "DISTINCT",
        ),
        (
            "SELECT COUNT(DISTINCT t_custkey), COUNT(*) FROM trip",
            "DISTINCT",
        ),
        (
            "SELECT COUNT(DISTINCT t_dropofftime - t_pickuptime) FROM trip",
            "DISTINCT",
        ),
    ] {
        let error = select(sql).expect_err(sql);
        let refusal = cugeo_geometry_cases::select_refusal(sql, &error);
        assert_eq!(refusal.subject, "AGGREGATE", "{sql}: {error}");
        assert!(refusal.reason.contains(needle), "{sql}: {error}");
    }
}

#[test]
fn modifiers_on_non_aggregates_are_errors() {
    for sql in [
        "SELECT abs(DISTINCT t_fare) FROM trip",
        "SELECT ST_X(ST_GeomFromWKB(t_pickuploc)) FILTER (WHERE true) FROM trip",
        "SELECT COUNT(*) FILTER (WHERE t_fare) FROM trip",
    ] {
        select(sql).expect_err(sql);
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 Select cases for ST_Envelope over an ST_Collect aggregate.
//!
//! Owns: that a collection read only as ST_Envelope's operand plans as the
//! generic AGGREGATE, keyless or grouped, beside other aggregates, under a
//! HAVING and feeding later stages, on the fused and generic routes, with
//! native admission agreeing; that its members decode for an every-family
//! consumer refusing Z and M records; and that ST_ConvexHull readers of a
//! collection carry the VALUE terms that admit the AGGREGATE's hull-members
//! strategy.
//! Does not own: the GPU results (`collect_envelope` stage oracle and the
//! pilot parcel and site workflows). CPU only: no GPU, no data files.

use cugeo_geometry_cases::native_stage_strategies;
use cugeo_geometry_execution::{
    data::{
        c_abi::{CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_DEMAND_VALUE},
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig, FileQueryError, PlannedFileQuery},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement, Fusion, SelectOptions, StageImplementation as I,
    },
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

fn planned(sql: &str, fusion: Fusion) -> Result<PlannedFileQuery<()>, FileQueryError> {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let mut config = FileQueryConfig::new(catalog);
    config.select = SelectOptions::stage_route(fusion);
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
}

const BOUNDS: &str = "ST_Envelope(ST_Collect(ST_GeomFromWKB(z.z_boundary, 0)))";

#[test]
fn collection_inputs_register_all_family_consumers() {
    for consumer in [
        "ST_AsText(c)",
        "ST_Area(ST_ConvexHull(c))",
        "ST_Envelope(c)",
    ] {
        let sql = format!(
            "SELECT {consumer} FROM \
             (SELECT ST_Collect(ST_GeomFromWKB(t.t_pickuploc)) AS c FROM trip t) q"
        );
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let planned = planned(&sql, fusion).unwrap();
            let plan = planned.selection().stage_plan().unwrap();
            let tables = plan.tables();
            let trip = tables.iter().find(|table| table.input == "trip").unwrap();
            let consumers = trip.consumers("t_pickuploc").unwrap();
            assert!(
                consumers.split('|').any(|c| c == "spatial:collect"),
                "{sql}: {consumers}"
            );
        }
    }
}

#[test]
fn collection_inputs_discover_undeclared_families() {
    for consumer in [
        "ST_AsText(c)",
        "ST_Area(ST_ConvexHull(c))",
        "ST_ConvexHull(c)",
    ] {
        let sql = format!(
            "SELECT {consumer} FROM \
             (SELECT ST_Collect(ST_GeomFromWKB(t.t_pickuploc)) AS c FROM trip t) q"
        );
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let planned = planned(&sql, fusion).unwrap();
            let plan = planned.selection().stage_plan().unwrap();
            assert_eq!(
                plan.input("trip").unwrap().family("t_pickuploc"),
                Some(FamilyRequirement::Any),
                "{sql} {fusion:?}"
            );
        }
    }
}

/// A collection read only as ST_ConvexHull's operand, through a subquery's
/// PROJECT, a HAVING FILTER or an outer PROJECT, plans as the generic
/// AGGREGATE carrying a VALUE term per ST_ConvexHull, and native admission
/// runs it under its hull-members strategy; beside an ST_Envelope of the
/// collection it runs DEFAULT. The forced-generic route derives the same
/// terms, so its AGGREGATE runs the same strategy.
#[test]
fn point_collection_hull_reads_are_value_demand() {
    let collected = "ST_Collect(ST_GeomFromWKB(t.t_pickuploc))";
    for (sql, hulls, strategy) in [
        (
            format!(
                "SELECT ST_Area(ST_ConvexHull(c)) + 1 AS a FROM \
                     (SELECT {collected} AS c FROM trip t) q"
            ),
            1,
            "HULL_MEMBERS",
        ),
        (
            format!(
                "SELECT ST_Envelope({collected}) AS e, \
                     ST_Area(ST_ConvexHull({collected})) AS a FROM trip t"
            ),
            1,
            "DEFAULT",
        ),
        (
            format!(
                "SELECT t.t_vehiclekey, ST_AsText(ST_ConvexHull({collected})) AS h \
                     FROM trip t GROUP BY t.t_vehiclekey \
                     HAVING ST_Area(ST_ConvexHull({collected})) > 0 ORDER BY t.t_vehiclekey"
            ),
            2,
            "HULL_MEMBERS",
        ),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let planned = planned(&sql, fusion).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let plan = planned.selection().stage_plan().unwrap();
            assert!(
                plan.stages
                    .iter()
                    .all(|stage| !stage.implementation.is_fused()),
                "{sql}: {plan:?}"
            );
            let owned = planned.descriptor();
            let names = owned.operation_name_bytes();
            // The AGGREGATE, a relational operation, has no operation name.
            let hull_terms = owned
                .demands()
                .iter()
                .filter(|term| {
                    term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_VALUE
                        && names[term.producer as usize].is_empty()
                        && names[term.consumer as usize] == b"spatial:convex_hull"
                })
                .count();
            assert_eq!(hull_terms, hulls, "{sql} {fusion:?}");
            let stages = native_stage_strategies(&owned.descriptor())
                .unwrap_or_else(|refusal| panic!("{sql}: {refusal}"));
            let aggregate = stages
                .iter()
                .find(|stage| stage.implementation == "AGGREGATE")
                .unwrap_or_else(|| panic!("{sql}: no AGGREGATE"));
            assert_eq!(aggregate.strategy, strategy, "{sql} {fusion:?}");
        }
    }
}

#[test]
fn envelope_of_a_collection_plans_as_the_generic_aggregate() {
    let collected = "ST_Collect(ST_GeomFromWKB(z.z_boundary, 0))";
    for sql in [
        format!("SELECT {BOUNDS} AS geom FROM zone z"),
        format!(
            "SELECT {BOUNDS} AS geom FROM zone z \
             WHERE z.z_boundary IS NOT NULL AND NOT ST_IsEmpty(ST_GeomFromWKB(z.z_boundary, 0))"
        ),
        format!(
            "SELECT z.z_region, {BOUNDS} AS geom, COUNT(*) AS n FROM zone z GROUP BY z.z_region"
        ),
        format!(
            "SELECT z.z_region, ST_XMin({BOUNDS}) AS x FROM zone z GROUP BY z.z_region \
             HAVING ST_YMax({BOUNDS}) > 0 ORDER BY x DESC LIMIT 3"
        ),
        format!(
            "SELECT ST_Envelope(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(z.z_boundary)))) AS geom, \
             ST_Envelope({collected}) AS again FROM zone z"
        ),
        // The pilot's bounds feeding its study-area constructor.
        format!(
            "WITH bounds AS (SELECT {BOUNDS} AS geom FROM zone z), \
             parameters AS (SELECT 0.2::double precision AS f) \
             SELECT ST_MakeEnvelope(ST_XMin(geom) + (ST_XMax(geom) - ST_XMin(geom)) * f, \
                 ST_YMin(geom) + (ST_YMax(geom) - ST_YMin(geom)) * f, \
                 ST_XMax(geom) - (ST_XMax(geom) - ST_XMin(geom)) * f, \
                 ST_YMax(geom) - (ST_YMax(geom) - ST_YMin(geom)) * f, 0) AS geom \
             FROM bounds CROSS JOIN parameters"
        ),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let planned = planned(&sql, fusion).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let plan = planned.selection().stage_plan().unwrap();
            assert!(
                plan.stages.iter().any(|s| s.implementation == I::Aggregate),
                "{sql}: {plan:?}"
            );
            // Reject Z/M at decode to preserve ST_Collect's dimension check.
            let tables = plan.tables();
            let zone = tables.iter().find(|t| t.input == "zone").unwrap();
            let consumers = zone.consumers("z_boundary").unwrap_or_default();
            assert!(
                consumers.split('|').any(|c| c == "spatial:collect"),
                "{sql}: {consumers}"
            );
            assert!(zone.keeps_axes("z_boundary"), "{sql}");
        }
    }
}

#[test]
fn other_reads_of_a_collection_select_a_plan() {
    let collected = "ST_Collect(ST_GeomFromWKB(z.z_boundary, 0))";
    for sql in [
        format!("SELECT {collected} AS c FROM zone z"),
        format!("SELECT ST_AsText({collected}) AS c FROM zone z"),
        format!("SELECT ST_Envelope(ST_Buffer({collected}, 1.0)) AS c FROM zone z"),
        format!("SELECT {BOUNDS} AS e, ST_Area({collected}) AS a FROM zone z"),
        format!("SELECT c FROM (SELECT {collected} AS c FROM zone z) s"),
        format!("SELECT ST_Envelope(c) AS e FROM (SELECT {collected} AS c FROM zone z) s"),
        format!(
            "SELECT {BOUNDS} AS e, ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(z.z_boundary)))) \
             AS a FROM zone z"
        ),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            planned(&sql, fusion).unwrap_or_else(|error| panic!("{sql}: {error}"));
        }
    }
    // Forced-generic executes each operation separately.
    let hull = "SELECT ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(t.t_pickuploc)))) AS a \
                FROM trip t";
    let planned = planned(hull, Fusion::Disabled).unwrap();
    let plan = planned.selection().stage_plan().unwrap();
    assert!(
        plan.stages.iter().any(|s| s.implementation == I::Aggregate),
        "{plan:?}"
    );
}

/// Native admission accepts an ST_Collect output that a call other than
/// ST_Envelope reads: ST_Envelope(collection) beside
/// ST_Centroid(ST_Envelope(collection)), the first Envelope renamed to the
/// Centroid's operation.
#[test]
fn native_admission_accepts_another_reader_of_a_collection() {
    use cugeo_geometry_execution::data::c_abi::*;
    let sql = format!("SELECT {BOUNDS} AS e, ST_Centroid({BOUNDS}) AS c FROM zone z");
    let planned = planned(&sql, Fusion::Disabled).unwrap();
    let owned = planned.descriptor();
    let names = owned.operation_name_bytes();
    let call = |name: &[u8]| names.iter().position(|n| *n == name).unwrap();
    let (envelope, centroid) = (call(b"spatial:envelope"), call(b"spatial:centroid"));
    let operand = owned.references()[owned.operations()[envelope].reference_offset as usize].id;
    assert!(owned
        .operations()
        .iter()
        .any(|op| op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_FIELD && op.subject_id == operand));
    let mut operations = owned.operations().to_vec();
    operations[envelope].semantic_name = operations[centroid].semantic_name;
    let mut descriptor = owned.descriptor();
    descriptor.operations = operations.as_ptr();
    cugeo_geometry_cases::native_admission(&descriptor, &[], &[]).unwrap();
}

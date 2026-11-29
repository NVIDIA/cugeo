// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_cases::{native_admission, NativeRefusal};
use cugeo_geometry_execution::{
    data::{
        c_abi::{CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE},
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig, PlannedFileQuery},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, StageImplementation as I},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};
use std::path::PathBuf;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

pub(crate) fn case_sql(id: &str) -> String {
    let root = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases");
    for family in std::fs::read_dir(root).unwrap() {
        let dir = family.unwrap().path().join(id);
        if dir.is_dir() {
            return std::fs::read_to_string(dir.join("query.sql")).unwrap();
        }
    }
    panic!("no case {id}")
}

/// `sql` planned on the generic route, which keeps every KNN_JOIN.
fn planned(sql: &str) -> PlannedFileQuery<()> {
    planned_with(sql, Fusion::Disabled)
}

pub(crate) fn planned_with(sql: &str, fusion: Fusion) -> PlannedFileQuery<()> {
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
    .unwrap_or_else(|error| panic!("{sql}: {error}"));
    cugeo_geometry_cases::assert_native_admits(sql, &planned);
    planned
}

/// Native admission of `planned` with every Read of `input` in partitions.
pub(crate) fn admission(planned: &PlannedFileQuery<()>, input: &str) -> Result<(), NativeRefusal> {
    let plan = planned.selection().stage_plan().unwrap();
    let reads: Vec<_> = plan.reads(input).map(|read| read.read).collect();
    assert!(!reads.is_empty(), "no Read of {input}");
    native_admission(&planned.descriptor().descriptor(), &[], &[&reads])
}

pub(crate) fn stages_of(planned: &PlannedFileQuery<()>, implementation: I) -> usize {
    let plan = planned.selection().stage_plan().unwrap();
    plan.stages
        .iter()
        .filter(|stage| stage.implementation == implementation)
        .count()
}

fn knn_joins(planned: &PlannedFileQuery<()>) -> usize {
    stages_of(planned, I::KnnJoin)
}

/// Refused with CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE by the stage `stage` names.
pub(crate) fn expect_refused_by(
    planned: &PlannedFileQuery<()>,
    input: &str,
    stage: &str,
    reason: &str,
) {
    let refusal = admission(planned, input).expect_err(input);
    assert!(
        refusal.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
            && refusal.message.contains(stage)
            && refusal.message.contains(reason),
        "{input}: {refusal}"
    );
}

/// The refusal of a partitioned input that two joins would scan at once.
pub(crate) const SHARED: &str =
    "a partitioned side of a SPATIAL_JOIN or KNN_JOIN is read by no other partitioned consumer";

fn expect_refused(planned: &PlannedFileQuery<()>, input: &str, reason: &str) {
    expect_refused_by(planned, input, "KNN_JOIN", reason);
}

/// knn-k10 on the generic route: trip, the target, is admitted in
/// partitions; building, the query side, is refused.
#[test]
fn a_partitioned_knn_query_side_is_refused() {
    let planned = planned(&case_sql("nv-knn-building-to-pickups-k10"));
    assert_eq!(knn_joins(&planned), 1);
    assert_eq!(admission(&planned, "trip"), Ok(()));
    expect_refused(
        &planned,
        "building",
        "a partitioned side is the target side of a KNN join only",
    );
}

/// The nearest building to each dropoff of the trips a zone join pairs: the
/// KNN_JOIN's query side is the SPATIAL_JOIN's pages, so its target is
/// refused in partitions.
#[test]
fn a_partitioned_knn_target_beside_a_paged_query_side_is_refused() {
    let planned = planned(&case_sql("nv-multi-pickup-zone-dropoff-knn"));
    assert_eq!(knn_joins(&planned), 1);
    expect_refused(
        &planned,
        "building",
        "a partitioned side is joined to an upstream join's page",
    );
}

/// Two KNN_JOINs, each over its own Read of trip, whose targets are two
/// Reads of building: building in partitions would be scanned by both joins
/// at once, and is refused. Either join alone takes it.
#[test]
fn a_partitioned_knn_target_shared_with_another_join_is_refused() {
    let nearest = |column: &str| {
        format!(
            "SELECT t.t_tripkey AS k, b.b_buildingkey AS bk FROM trip t JOIN building b \
             ON ST_KNN(ST_GeomFromWKB(t.{column}), ST_GeomFromWKB(b.b_boundary), 1, FALSE)"
        )
    };
    let pickup = nearest("t_pickuploc");
    let sql = format!(
        "WITH p AS ({pickup}), d AS ({}) \
         SELECT p.k, p.bk AS pickup_building, d.bk AS dropoff_building \
         FROM p JOIN d ON p.k = d.k",
        nearest("t_dropoffloc")
    );
    let shared = planned(&sql);
    assert_eq!(knn_joins(&shared), 2, "{sql}");
    expect_refused(&shared, "building", SHARED);
    assert_eq!(admission(&planned(&pickup), "building"), Ok(()));
}

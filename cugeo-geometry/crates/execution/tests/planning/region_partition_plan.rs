// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]
//! Tier-0 partitionable region and KNN target inputs (CPU only: no GPU, no
//! data files).
//!
//! Which SpatialBench inputs Select lets the runtime read as
//! row-range partitions (`StagePlan::partitionable`).

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, StageImplementation, StagePlan},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");
const Q4: &str = "SELECT z.z_zonekey, z.z_name, COUNT(*) AS trip_count FROM zone z JOIN (SELECT t.t_pickuploc FROM trip t ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000) top_trips ON ST_Within(ST_GeomFromWKB(top_trips.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey, z.z_name ORDER BY trip_count DESC, z.z_zonekey ASC";
const Q6: &str = include_str!("../fixtures/spatialbench-q6/q6.sql");
const Q10: &str = include_str!("../fixtures/spatialbench-q10/q10.sql");
const Q11: &str = "SELECT COUNT(*) AS cross_zone_trip_count FROM trip t JOIN zone pickup_zone ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(pickup_zone.z_boundary)) JOIN zone dropoff_zone ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(dropoff_zone.z_boundary)) WHERE pickup_zone.z_zonekey != dropoff_zone.z_zonekey";
const Q2: &str = "SELECT COUNT(*) AS trip_count_in_coconino_county FROM trip t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County' LIMIT 1))";
const Q8: &str = "SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_pickup_count FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.0045) GROUP BY b.b_buildingkey, b.b_name ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC LIMIT 100";

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn plan(sql: &str) -> StagePlan {
    plan_with(sql, Fusion::Enabled)
}

fn plan_with(sql: &str, fusion: Fusion) -> StagePlan {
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
    planned
        .selection()
        .stage_plan()
        .unwrap_or_else(|| panic!("{sql}: {}", planned.selection().explain_json()))
        .clone()
}

/// The region input of an INNER Point×region SPATIAL_JOIN is partitionable,
/// also through a FILTER (Q6), with a bounded Point side (Q4) and as a LEFT
/// join's preserved side (Q10); the streamed Point input never is.
#[test]
fn region_inputs_are_partitionable() {
    for (name, sql) in [("q4", Q4), ("q6", Q6), ("q10", Q10), ("q8", Q8)] {
        let plan = plan(sql);
        let region = if name == "q8" { "building" } else { "zone" };
        assert!(
            plan.partitionable(region),
            "{name}: {}",
            serde_json::to_string_pretty(&plan).unwrap()
        );
        assert!(!plan.partitionable("trip"), "{name}");
    }
}

/// A scalar constant side is not a region input: it is not partitionable.
#[test]
fn other_region_readers_are_not_partitionable() {
    let q2 = plan(Q2);
    assert!(!q2.partitionable("zone"));
    assert!(!q2.partitionable("trip"));
    assert!(!plan(Q6).partitionable("building"));
}

/// The region side of a CONSTANT_JOIN (zones crossed with the first trip
/// key) is partitionable only while its constant side is resident: derived
/// from a streamed input it is not, and neither is an input that the
/// SPATIAL_JOIN reads other than as its region input.
#[test]
fn partitioned_rows_need_a_resident_constant_and_the_region_side() {
    const CROSSED: &str = "SELECT z.z_zonekey, COUNT(*) AS c FROM trip t JOIN (SELECT zz.z_zonekey, zz.z_boundary FROM zone zz CROSS JOIN (SELECT t2.t_tripkey FROM trip t2 ORDER BY t2.t_tripkey LIMIT 1) one) z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey";
    let resident = plan(CROSSED);
    assert!(resident
        .stages
        .iter()
        .any(|stage| stage.implementation == StageImplementation::ConstantJoin));
    assert!(resident.partitionable("zone"));

    let mut streamed = resident.clone();
    for read in &mut streamed.inputs {
        read.streamed = read.input == "trip" && read.families.is_empty();
    }
    assert!(!streamed.partitionable("zone"));

    let mut point_side = resident.clone();
    for stage in &mut point_side.stages {
        if stage.implementation == StageImplementation::SpatialJoin {
            stage.parameters.insert("region", "trip".to_owned());
        }
    }
    assert!(!point_side.partitionable("zone"));
}

/// One region table read as the region side of two joins (Q11, also over a
/// filtered Point input) stays resident: the runtime holds one partition
/// scan at a time. Two region tables, each the region side of one of the
/// joins, may each be partitioned.
#[test]
fn a_region_table_of_two_joins_stays_resident() {
    for sql in [Q11.to_owned(), format!("{Q11} AND t.t_tripkey < 1000")] {
        let plan = plan(&sql);
        assert!(!plan.partitionable("zone"), "{sql}");
        assert!(!plan.partitionable("trip"), "{sql}");
    }

    const MIXED: &str = "SELECT COUNT(*) AS n FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) JOIN building b ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary)) WHERE z.z_zonekey != b.b_buildingkey";
    let mixed = plan(MIXED);
    assert!(mixed.partitionable("zone"));
    assert!(mixed.partitionable("building"));
}

fn case_sql(path: &str) -> String {
    let file = format!(
        "{}/../../tools/spatialbench_generalization/cases/{path}/query.sql",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read_to_string(&file).unwrap_or_else(|error| panic!("{file}: {error}"))
}

/// A KNN target input is partitionable and its query input is not: trip
/// under knn-k10's KNN_JOIN on the forced-generic and default routes,
/// building as the target of filtered zone and trip queries. The target
/// stays resident when the query side is another join's pairs and when one
/// input is both sides.
#[test]
fn knn_target_inputs_are_partitionable() {
    let knn_k10 = case_sql("novel-knn/nv-knn-building-to-pickups-k10");
    let generic = plan_with(&knn_k10, Fusion::Disabled);
    assert!(generic
        .stages
        .iter()
        .any(|stage| stage.implementation == StageImplementation::KnnJoin));
    assert!(generic.partitionable("trip"));
    assert!(!generic.partitionable("building"));
    let fused = plan(&knn_k10);
    assert!(fused
        .stages
        .iter()
        .any(|stage| stage.implementation == StageImplementation::KnnJoin));
    assert!(fused.partitionable("trip"));
    assert!(!fused.partitionable("building"));
    for path in [
        "novel-knn/nv-knn-zone-to-building-k1",
        "novel-knn/nv-knn-trip-1nn-building-filtered",
    ] {
        let plan = plan(&case_sql(path));
        assert!(plan.partitionable("building"), "{path}");
        assert!(
            !plan.partitionable("zone") && !plan.partitionable("trip"),
            "{path}"
        );
    }
    for (path, target) in [
        (
            "novel-multiway/nv-multi-pickup-zone-dropoff-knn",
            "building",
        ),
        ("novel-knn/nv-knn-building-self-k2", "building"),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let plan = plan_with(&case_sql(path), fusion);
            assert!(!plan.partitionable(target), "{path} {fusion:?}");
        }
    }
}

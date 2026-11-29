// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::stage_select_knn_partitions::{
    admission, case_sql, expect_refused_by, planned_with, stages_of, SHARED,
};
use cugeo_geometry_cases::native_admission;
use cugeo_geometry_execution::{
    data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
    planning::physical::select::{Fusion, StageImplementation as I},
};

const PICKUP: &str = "ST_GeomFromWKB(t.t_pickuploc)";
const DROPOFF: &str = "ST_GeomFromWKB(t.t_dropoffloc)";
const BOUNDARY: &str = "ST_GeomFromWKB(z.z_boundary)";

/// An INNER Point×region join on the generic route, by predicate and operand
/// order, with and without a FILTER over the zone, emitting pairs or zone
/// counts: zone, the region side, is partitionable and admitted in
/// partitions; trip, the Point side, is not offered. A symmetric
/// ST_Intersects or ST_DWithin decides its sides by the zone grouping key
/// only.
#[test]
fn an_inner_point_region_joins_region_side_is_partitionable() {
    let directed = [
        format!("ST_Within({PICKUP}, {BOUNDARY})"),
        format!("ST_Contains({BOUNDARY}, {DROPOFF})"),
    ];
    let symmetric = [
        format!("ST_Intersects({BOUNDARY}, {PICKUP})"),
        format!("ST_DWithin({DROPOFF}, {BOUNDARY}, 0.01)"),
    ];
    for on in directed.iter().chain(&symmetric) {
        for filter in ["", "WHERE z.z_subtype = 'county'"] {
            let mut queries = vec![format!(
                "SELECT z.z_zonekey, COUNT(*) AS n FROM trip t JOIN zone z ON {on} \
                 {filter} GROUP BY z.z_zonekey"
            )];
            if !symmetric.contains(on) {
                queries.push(format!(
                    "SELECT t.t_tripkey, z.z_name FROM zone z JOIN trip t ON {on} {filter}"
                ));
            }
            for sql in queries {
                let planned = planned_with(&sql, Fusion::Disabled);
                assert_eq!(stages_of(&planned, I::SpatialJoin), 1, "{sql}");
                let plan = planned.selection().stage_plan().unwrap();
                assert!(plan.partitionable("zone"), "{sql}");
                assert!(!plan.partitionable("trip"), "{sql}");
                assert_eq!(admission(&planned, "zone"), Ok(()), "{sql}");
            }
        }
    }
}

/// A join whose sides its stage observes at run time (a symmetric
/// predicate with nothing deciding them) offers neither input.
#[test]
fn an_observed_joins_sides_are_not_partitioned() {
    for on in [
        format!("ST_Intersects({BOUNDARY}, {PICKUP})"),
        format!("ST_DWithin({DROPOFF}, {BOUNDARY}, 0.01)"),
    ] {
        let sql = format!("SELECT t.t_tripkey, z.z_name FROM zone z JOIN trip t ON {on}");
        let planned = planned_with(&sql, Fusion::Disabled);
        let plan = planned.selection().stage_plan().unwrap();
        let join = plan
            .stages
            .iter()
            .find(|stage| stage.implementation == I::SpatialJoin)
            .unwrap();
        assert_eq!(join.parameters["orientation"], "observed", "{sql}");
        assert!(
            !plan.partitionable("zone") && !plan.partitionable("trip"),
            "{sql}"
        );
    }
}

/// A LEFT join preserving its Point side keeps the region side resident:
/// Select offers neither input, and native admission refuses zone in
/// partitions. A LEFT join preserving its region side offers that side, and
/// native admission admits it in partitions.
#[test]
fn a_left_joins_region_side_is_partitioned_only_when_preserved() {
    let point_preserved = format!(
        "SELECT t.t_tripkey, z.z_zonekey FROM trip t LEFT JOIN zone z \
         ON ST_Within({PICKUP}, {BOUNDARY})"
    );
    let planned = planned_with(&point_preserved, Fusion::Disabled);
    assert_eq!(stages_of(&planned, I::SpatialJoin), 1);
    let plan = planned.selection().stage_plan().unwrap();
    assert!(!plan.partitionable("zone") && !plan.partitionable("trip"));
    expect_refused_by(
        &planned,
        "zone",
        "SPATIAL_JOIN",
        "a partitioned side is the grid of a Point x Point ST_DWithin join, the region side of \
         an INNER Point x region join or the preserved region side of a LEFT one only",
    );
    let region_preserved = format!(
        "SELECT z.z_zonekey, COUNT(t.t_tripkey) AS n FROM zone z LEFT JOIN trip t \
         ON ST_Contains({BOUNDARY}, {PICKUP}) GROUP BY z.z_zonekey"
    );
    for fusion in [Fusion::Disabled, Fusion::Enabled] {
        let planned = planned_with(&region_preserved, fusion);
        assert_eq!(stages_of(&planned, I::SpatialJoin), 1);
        let plan = planned.selection().stage_plan().unwrap();
        assert!(plan.partitionable("zone") && !plan.partitionable("trip"));
        admission(&planned, "zone").unwrap_or_else(|refusal| panic!("{refusal}"));
    }
}

/// nv-multi-cross-zone-by-driver-region: two Reads of zone, the region sides
/// of two chained INNER joins; the second join's Point side is the first
/// join's pages, which derive from the first Read. Their one table is not
/// partitionable, and native admission refuses it in partitions (both joins
/// would scan it at once); either Read alone is admitted, the second with
/// that page as its Point side. Each Read bound to its own partitioned
/// table is refused too, in either order: the second join's Point side
/// derives from the first join's scan.
#[test]
fn either_zone_read_of_the_cross_zone_query_is_admitted_alone() {
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let planned = planned_with(&case_sql("nv-multi-cross-zone-by-driver-region"), fusion);
        assert_eq!(stages_of(&planned, I::SpatialJoin), 2);
        assert_eq!(stages_of(&planned, I::EquiJoin), 1);
        let plan = planned.selection().stage_plan().unwrap();
        assert!(!plan.partitionable("zone"));
        expect_refused_by(&planned, "zone", "SPATIAL_JOIN", SHARED);
        let descriptor = planned.descriptor().descriptor();
        let reads: Vec<_> = plan.reads("zone").map(|read| read.read).collect();
        assert_eq!(reads.len(), 2);
        for (first, second) in [(reads[0], reads[1]), (reads[1], reads[0])] {
            let refusal = native_admission(&descriptor, &[], &[&[first], &[second]])
                .expect_err("two partitioned zone tables");
            assert!(
                refusal.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
                    && refusal.message.contains("SPATIAL_JOIN")
                    && refusal.message.contains(
                        "the other side of a partitioned join side reads no partitioned input"
                    ),
                "{first:?}, {second:?}: {refusal}"
            );
        }
        for read in reads {
            assert_eq!(
                native_admission(&descriptor, &[], &[&[read]]),
                Ok(()),
                "{read:?}"
            );
            let streamed: Vec<_> = plan.reads("trip").map(|read| read.read).collect();
            assert_eq!(
                native_admission(&descriptor, &streamed, &[&[read]]),
                Ok(()),
                "{read:?} beside streamed trip"
            );
        }
    }
}

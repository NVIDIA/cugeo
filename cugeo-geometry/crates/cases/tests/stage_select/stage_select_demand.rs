// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Consumer demand terms Select derives, row by row of the propagation table
//! (`select/consumer_demand.rs`): PROJECT passes every kind, FILTER passes
//! only VALUE, an AGGREGATE consumes REDUCE and passes BOUND only for a
//! producer that reduces into it, any other operator, a shared relation and
//! a materialized relation stop every kind, and the forced-generic route
//! derives none. Each planned program is natively admitted, which binds
//! every term. CPU only.

use crate::AnySource;
use cugeo_geometry_execution::{
    data::c_abi::{CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_DEMAND_VALUE},
    file_query::{plan_file_query, FileQueryConfig},
    planning::physical::select::{DemandKind, Fusion, SelectOptions, StagePlan},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

fn plan(sql: &str, fusion: Fusion) -> StagePlan {
    planned(sql, fusion).0
}

/// The stage plan and each lowered position's physical operation kind.
fn planned(sql: &str, fusion: Fusion) -> (StagePlan, Vec<String>) {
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
    let kinds = planned
        .physical()
        .graph()
        .stages()
        .iter()
        .map(|stage| format!("{:?}", stage.operations()[0].kind()))
        .collect();
    let plan = planned
        .selection()
        .stage_plan()
        .unwrap_or_else(|| panic!("{sql}: not a stage plan"))
        .clone();
    (plan, kinds)
}

/// The VALUE terms of the default route's program, each as (producer,
/// consumer) operation names (`spatial:distance`; empty for a relational
/// operation). Native admission binds and checks every term (`plan`).
fn value_terms(sql: &str) -> Vec<(String, String)> {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let planned = plan_file_query(
        sql,
        &FileQueryConfig::new(catalog),
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .unwrap_or_else(|error| panic!("{sql}: {error}"));
    let owned = planned.descriptor();
    let names = owned.operation_name_bytes();
    let name = |index: u64| String::from_utf8_lossy(names[index as usize]).into_owned();
    owned
        .demands()
        .iter()
        .filter(|term| term.kind == CUGEO_GEOMETRY_CUDF_DEMAND_VALUE)
        .map(|term| (name(term.producer), name(term.consumer)))
        .collect()
}

/// The VALUE terms whose producer is a KNN join operation.
fn knn_value_terms(sql: &str) -> usize {
    let (plan, kinds) = planned(sql, Fusion::Enabled);
    plan.stages
        .iter()
        .flat_map(|stage| &stage.demands)
        .filter(|term| term.kind == DemandKind::Value && kinds[term.producer] == "KnnJoin")
        .count()
}

/// Every term of the default route as `PRODUCER_STAGE KIND CONSUMER_STAGE`,
/// stages by implementation name, in stage and term order.
fn terms(sql: &str) -> Vec<String> {
    let plan = plan(sql, Fusion::Enabled);
    let stage_of = |position: usize| {
        plan.stages
            .iter()
            .find(|stage| stage.lowered_operations.contains(&position))
            .map(|stage| stage.implementation.name())
            .unwrap()
    };
    let mut terms = Vec::new();
    for stage in &plan.stages {
        for term in &stage.demands {
            assert_eq!(stage_of(term.producer), stage.implementation.name());
            terms.push(format!(
                "{} {} {}",
                stage.implementation.name(),
                term.kind.name(),
                stage_of(term.consumer)
            ));
        }
    }
    terms.dedup();
    terms
}

/// Every stopped propagation of the default route as `KIND reason`.
fn stops(sql: &str) -> Vec<String> {
    plan(sql, Fusion::Enabled)
        .demand_stops
        .iter()
        .map(|stop| format!("{} {}", stop.kind.name(), stop.reason))
        .collect()
}

/// PROJECT passes REDUCE and BOUND; the AGGREGATE is REDUCE's consumer and
/// passes BOUND for a producer that reduces into it; TOP_K is BOUND's.
#[test]
fn project_passes_reduce_and_bound_to_their_consumers() {
    let sql = "SELECT k, COUNT(*) AS n FROM (SELECT t_custkey AS k, t_fare FROM trip) s \
               GROUP BY k ORDER BY n DESC, k LIMIT 5";
    assert_eq!(
        terms(sql),
        [
            "READ REDUCE AGGREGATE",
            "READ BOUND TOP_K",
            "PROJECT REDUCE AGGREGATE",
            "PROJECT BOUND TOP_K",
            "AGGREGATE BOUND TOP_K",
            "PROJECT BOUND TOP_K",
        ]
    );
}

/// FILTER stops REDUCE and BOUND, and the stop is recorded; VALUE passes it.
#[test]
fn filter_stops_reduce_and_bound_and_passes_value() {
    let sql = "SELECT t_custkey, COUNT(*) FROM trip WHERE t_tip > 0 GROUP BY t_custkey";
    let found = terms(sql);
    assert!(
        !found.iter().any(|term| term.starts_with("READ REDUCE")),
        "{found:?}"
    );
    assert!(
        stops(sql).contains(&"REDUCE stops at FILTER".to_owned()),
        "{:?}",
        stops(sql)
    );
    // q1-x-extra-filter's shape: the DWithin conjunct's operands are re-read
    // by the projected ST_Distance two stages later, through the PROJECT.
    let sql = "SELECT t.t_tripkey, \
               ST_Distance(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromText('POINT (1 2)')) AS d \
               FROM trip t \
               WHERE ST_DWithin(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromText('POINT (1 2)'), 3) \
               AND t.t_fare > 5 ORDER BY d, t.t_tripkey LIMIT 7";
    let found = terms(sql);
    for term in [
        "FILTER BOUND TOP_K",
        "FILTER VALUE PROJECT",
        "PROJECT BOUND TOP_K",
    ] {
        assert!(found.contains(&term.to_owned()), "{term}: {found:?}");
    }
}

/// Each stage of `sql` on `fusion`'s route as native admission plans it,
/// through the CPU bridge: `IMPLEMENTATION STRATEGY`.
fn strategies(sql: &str, fusion: Fusion) -> Vec<String> {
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
    cugeo_geometry_cases::native_stage_strategies(&planned.descriptor().descriptor())
        .unwrap_or_else(|refusal| panic!("{sql}: {refusal}"))
        .into_iter()
        .map(|stage| format!("{} {}", stage.implementation, stage.strategy))
        .collect()
}

/// A FILTER whose top-level ST_DWithin conjunct a VALUE term binds to a later
/// ST_Distance of the same two operands, in either order, runs
/// POINT_METRIC_SCAN, a residual conjunct included. Under OR and for an
/// ST_Distance of other operands it runs DEFAULT.
#[test]
fn a_dwithin_conjunct_hands_its_distance_to_st_distance() {
    let query = |distance: &str, condition: &str| {
        format!(
            "SELECT t.t_tripkey, {distance} AS d FROM trip t WHERE {condition} \
             ORDER BY d, t.t_tripkey LIMIT 7"
        )
    };
    let pickup = "ST_GeomFromWKB(t.t_pickuploc)";
    let center = "ST_GeomFromText('POINT (1 2)')";
    let within = format!("ST_DWithin({pickup}, {center}, 3)");
    let scan = "FILTER POINT_METRIC_SCAN".to_owned();
    for (distance, condition, fusion, expected) in [
        (
            format!("ST_Distance({pickup}, {center})"),
            format!("{within} AND t.t_fare > 5"),
            Fusion::Enabled,
            true,
        ),
        (
            format!("ST_Distance({center}, {pickup})"),
            format!("t.t_fare > 5 AND {within}"),
            Fusion::Enabled,
            true,
        ),
        (
            format!("ST_Distance({pickup}, {center})"),
            within.clone(),
            Fusion::Enabled,
            true,
        ),
        (
            format!("ST_Distance({pickup}, {center})"),
            format!("{within} OR t.t_fare > 5"),
            Fusion::Enabled,
            false,
        ),
        (
            format!("ST_Distance(ST_GeomFromWKB(t.t_dropoffloc), {center})"),
            within.clone(),
            Fusion::Enabled,
            false,
        ),
        (
            format!("ST_Distance({pickup}, ST_GeomFromText('POINT (1 3)'))"),
            within.clone(),
            Fusion::Enabled,
            false,
        ),
    ] {
        let sql = query(&distance, &condition);
        let found = strategies(&sql, fusion);
        assert_eq!(found.contains(&scan), expected, "{sql}: {found:?}");
        assert!(
            found.contains(&"FILTER DEFAULT".to_owned()) != expected,
            "{sql}: {found:?}"
        );
    }
}

/// The AGGREGATE stops BOUND for a producer that does not reduce into it
/// (here, the AGGREGATE's own consumer chain holds a second AGGREGATE) and
/// stops VALUE.
#[test]
fn aggregate_stops_value_and_unreduced_bound() {
    let sql = "SELECT c, COUNT(*) AS n FROM (SELECT t_custkey, COUNT(*) AS c FROM trip \
               GROUP BY t_custkey) s GROUP BY c ORDER BY n DESC, c LIMIT 3";
    let found = terms(sql);
    assert_eq!(
        found
            .iter()
            .filter(|term| term.starts_with("READ"))
            .collect::<Vec<_>>(),
        ["READ REDUCE AGGREGATE"]
    );
    assert!(
        stops(sql)
            .contains(&"BOUND stops at an AGGREGATE whose groups it does not reduce".to_owned()),
        "{:?}",
        stops(sql)
    );
}

/// SORT, LIMIT and joins are "any other operator": they stop every kind.
#[test]
fn other_operators_stop_every_kind() {
    let sql = "SELECT t_custkey, COUNT(*) FROM (SELECT * FROM trip ORDER BY t_fare LIMIT 50) s \
               GROUP BY t_custkey";
    let found = terms(sql);
    assert!(
        !found.iter().any(|term| term.starts_with("READ REDUCE")),
        "{found:?}"
    );
    assert!(
        stops(sql)
            .iter()
            .any(|stop| stop == "REDUCE stops at TOP_K" || stop == "REDUCE stops at LIMIT"),
        "{:?}",
        stops(sql)
    );
    // A join is the last producer: its inputs get no term through it.
    let sql = "SELECT z.z_name, COUNT(*) FROM trip t JOIN zone z \
               ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
               WHERE t.t_tip > 1 GROUP BY z.z_name";
    let found = terms(sql);
    assert!(
        !found.iter().any(|term| term.starts_with("READ REDUCE")),
        "{found:?}"
    );
}

/// Two sides of a self-join of one CTE hold the same values in different
/// rows: `ST_X(b.g)` re-reads no operand of `ST_DWithin(a.g, b.h, ..)`, and
/// `a.c = x.gc` re-reads no operand of `a.c = b.c`, so Select claims no VALUE
/// term between them (native refuses such a claim).
#[test]
fn self_join_sides_are_not_the_same_operand() {
    let cte = "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, \
               ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t)";
    let sql = format!(
        "{cte} SELECT COUNT(*) AS n FROM s a JOIN s b ON ST_DWithin(a.g, b.h, 0.01) \
         JOIN zone z ON ST_KNN(ST_Point(ST_X(b.g), ST_Y(b.g)), \
         ST_Centroid(ST_GeomFromWKB(z.z_boundary)), 3, FALSE)"
    );
    assert!(
        !terms(&sql).contains(&"SPATIAL_JOIN VALUE KNN_JOIN".to_owned()),
        "{:?}",
        terms(&sql)
    );
    let sql = format!(
        "{cte} SELECT COUNT(*) AS n FROM s a JOIN s b ON a.c = b.c \
         JOIN (SELECT sx.c AS gc, COUNT(*) AS m FROM s sx GROUP BY sx.c) x ON a.c = x.gc"
    );
    assert!(
        !terms(&sql).contains(&"EQUI_JOIN VALUE EQUI_JOIN".to_owned()),
        "{:?}",
        terms(&sql)
    );
}

/// A relation two stages read stops every kind, and the stop is recorded.
#[test]
fn a_shared_relation_stops_every_kind() {
    let sql = "WITH c AS (SELECT t_custkey AS k FROM trip) \
               SELECT a.k, COUNT(*) FROM c a JOIN c b ON a.k = b.k GROUP BY a.k";
    let plan = plan(sql, Fusion::Enabled);
    let mut readers = vec![0; plan.stages.len()];
    for stage in &plan.stages {
        for input in &stage.inputs {
            readers[*input] += 1;
        }
    }
    let shared: Vec<_> = (0..plan.stages.len()).filter(|s| readers[*s] > 1).collect();
    assert!(!shared.is_empty(), "no stage has two readers");
    for stage in shared {
        let subject = *plan.stages[stage].relations.last().unwrap();
        assert!(
            plan.demand_stops.iter().any(|stop| stop.subject == subject
                && stop.reason == "stops at a relation with more than one consumer"),
            "stage {stage}: {:?}",
            plan.demand_stops
        );
    }
}

/// A materialized relation stops every kind.
#[test]
fn a_materialized_relation_stops_every_kind() {
    // The building side of the trip join is another join's PAIRS, held whole.
    let sql = "SELECT t.t_tripkey, COUNT(*) FROM zone z JOIN building b \
               ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary)) \
               JOIN trip t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) \
               WHERE z.z_region = 'US-AZ' AND z.z_subtype = 'county' GROUP BY t.t_tripkey";
    assert!(
        stops(sql).contains(&"REDUCE stops at a materialized relation".to_owned()),
        "{:?}",
        stops(sql)
    );
}

/// The KNN join's operands, re-read by a later ST_Distance through a
/// PROJECT and a FILTER, in either operand order, bind a VALUE term; an
/// ST_Distance of other operands does not.
#[test]
fn knn_distance_reads_its_join_through_value() {
    for (first, second) in [("z", "b"), ("b", "z")] {
        let sql = format!(
            "SELECT z.z_zonekey, b.b_buildingkey, \
             ST_Distance(ST_GeomFromWKB({first}.{first}_boundary), \
                         ST_GeomFromWKB({second}.{second}_boundary)) AS d \
             FROM zone z JOIN building b \
             ON ST_KNN(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary), 2, FALSE) \
             WHERE b.b_buildingkey > 10 ORDER BY z.z_zonekey, b.b_buildingkey",
            first = first,
            second = second
        );
        assert!(
            terms(&sql).contains(&"KNN_JOIN VALUE PROJECT".to_owned()),
            "{first},{second}: {:?}",
            terms(&sql)
        );
        assert_eq!(knn_value_terms(&sql), 1, "{first},{second}");
    }
    let sql = "SELECT z.z_zonekey, \
               ST_Distance(ST_GeomFromWKB(z.z_boundary), ST_GeomFromText('POINT (0 0)')) AS d \
               FROM zone z JOIN building b \
               ON ST_KNN(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary), 2, FALSE)";
    assert_eq!(knn_value_terms(sql), 0);
    // A distance of one join operand to itself is no read of the join's
    // distance: Select claims none (native refuses such a claim).
    for side in ["z.z_boundary", "b.b_boundary"] {
        let sql = format!(
            "SELECT z.z_zonekey, \
             ST_Distance(ST_GeomFromWKB({side}), ST_GeomFromWKB({side})) AS d \
             FROM zone z JOIN building b \
             ON ST_KNN(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary), 2, FALSE)"
        );
        assert_eq!(knn_value_terms(&sql), 0, "{side}");
    }
}

/// A producer's operand that is itself a projected field (a CTE column)
/// is re-read by a later call of the same field: the KNN join's distance
/// through a filtered CTE, and a DWithin scan's distance through a projected
/// CTE. A call of another column, or of the operand's source column under
/// another name, is no re-read.
#[test]
fn operands_that_are_projected_fields_keep_their_value_terms() {
    let knn = "WITH near AS (SELECT t.t_tripkey, t.t_pickuploc FROM trip t \
               WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (1 2)'), 0.45)) \
               SELECT n.t_tripkey, b.b_buildingkey, \
               ST_Distance(ST_GeomFromWKB(n.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) AS d \
               FROM near n JOIN building b \
               ON ST_KNN(ST_GeomFromWKB(n.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 1, FALSE) \
               ORDER BY d, n.t_tripkey LIMIT 100";
    assert_eq!(knn_value_terms(knn), 1, "{:?}", value_terms(knn));
    let distance = |column: &str| {
        format!(
            "WITH s AS (SELECT t_tripkey AS id, t_pickuploc AS g, t_dropoffloc AS h, t_fare AS f \
             FROM trip) SELECT id, ST_Distance(ST_GeomFromWKB({column}), \
             ST_GeomFromText('POINT (1 2)')) AS d FROM s \
             WHERE ST_DWithin(ST_GeomFromWKB(g), ST_GeomFromText('POINT (1 2)'), 3) AND f > 5 \
             ORDER BY d, id LIMIT 7"
        )
    };
    let reuse = |sql: &str| {
        value_terms(sql)
            .iter()
            .filter(|(p, c)| p == "spatial:dwithin" && c == "spatial:distance")
            .count()
    };
    assert_eq!(
        reuse(&distance("g")),
        1,
        "{:?}",
        value_terms(&distance("g"))
    );
    assert_eq!(
        reuse(&distance("h")),
        0,
        "{:?}",
        value_terms(&distance("h"))
    );
}

/// A WINDOW passes an earlier WINDOW's function values on unchanged: a call
/// reading one is no read of the later WINDOW's output. Each program is
/// natively admitted, which refuses a false VALUE claim.
#[test]
fn a_window_does_not_compute_the_values_it_passes_on() {
    for sql in [
        "SELECT t_tripkey FROM (SELECT t_tripkey, \
         row_number() OVER (ORDER BY t_tripkey) - 1 AS position, \
         GREATEST(count(*) OVER () / 48, 1) AS step FROM trip) s \
         WHERE position % step = 0 AND position / step < 48",
        "SELECT t_tripkey, LAG(t_fare) OVER (PARTITION BY t_custkey ORDER BY t_tripkey), \
         MIN(t_fare) OVER (PARTITION BY t_custkey), \
         t_fare - LAG(t_fare) OVER (PARTITION BY t_custkey ORDER BY t_fare, t_tripkey), \
         RANK() OVER (ORDER BY t_fare DESC) FROM trip",
    ] {
        value_terms(sql);
    }
}

/// The forced-generic route derives the terms and stops the default route
/// derives where the default plan has no fused stage.
#[test]
fn forced_generic_route_derives_the_default_demand() {
    for sql in [
        "SELECT k, COUNT(*) AS n FROM (SELECT t_custkey AS k FROM trip) s GROUP BY k \
         ORDER BY n DESC LIMIT 5",
        "SELECT t_custkey, COUNT(*) FROM trip WHERE t_tip > 0 GROUP BY t_custkey",
        "SELECT z.z_zonekey, ST_Distance(ST_GeomFromWKB(z.z_boundary), \
         ST_GeomFromWKB(b.b_boundary)) AS d FROM zone z JOIN building b \
         ON ST_KNN(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary), 1, FALSE)",
    ] {
        let default = plan(sql, Fusion::Enabled);
        assert!(
            default
                .stages
                .iter()
                .all(|stage| !stage.implementation.is_fused()),
            "{sql}"
        );
        assert!(!terms(sql).is_empty(), "{sql}");
        let generic = plan(sql, Fusion::Disabled);
        assert_eq!(generic.stages, default.stages, "{sql}");
        assert_eq!(generic.demand_stops, default.demand_stops, "{sql}");
    }
}

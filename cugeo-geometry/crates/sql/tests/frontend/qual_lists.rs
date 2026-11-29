// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{BoundExprKind, BoundRelationKind, OccurrenceId, PlanGraph};
use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

fn graph(sql: &str) -> PlanGraph {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    match compile(sql, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan.graph().clone(),
        other => panic!("{sql}: {other:?}"),
    }
}

/// The conjunct count of each Filter directly or transitively over the Read
/// of `input`, innermost first.
fn filters_over(graph: &PlanGraph, input: &str) -> Vec<usize> {
    let read = graph
        .relations
        .iter()
        .find(|r| matches!(&r.kind, BoundRelationKind::Read { input: i, .. } if i == input))
        .unwrap()
        .id;
    let conjuncts = |condition: OccurrenceId| {
        let mut count = 0;
        let mut pending = vec![condition];
        while let Some(id) = pending.pop() {
            match &graph.expressions[id.0 as usize].kind {
                BoundExprKind::Call {
                    operation,
                    arguments,
                    ..
                } if *operation == cugeo_geometry_plan::catalog::Operation::And => {
                    pending.extend(arguments)
                }
                _ => count += 1,
            }
        }
        count
    };
    let mut out = Vec::new();
    let mut below = read;
    while let Some((id, condition)) = graph.relations.iter().find_map(|r| match r.kind {
        BoundRelationKind::Filter { input, condition } if input == below => Some((r.id, condition)),
        _ => None,
    }) {
        out.push(conjuncts(condition));
        below = id;
    }
    out
}

#[test]
fn conjuncts_placed_on_one_input_form_one_qual_list() {
    // The ON conjunct over trip reaches trip in one round and the WHERE
    // conjunct over trip in a later one: both end in one Filter.
    for sql in [
        "SELECT t.t_tripkey FROM trip t \
         JOIN customer c ON t.t_custkey = c.c_custkey AND t.t_tripkey / t.t_driverkey > 0 \
         JOIN driver d ON t.t_driverkey = d.d_driverkey WHERE t.t_driverkey <> 0",
        "SELECT t.t_tripkey FROM trip t \
         JOIN customer c ON t.t_custkey = c.c_custkey AND t.t_driverkey <> 0 \
         JOIN driver d ON t.t_driverkey = d.d_driverkey \
         WHERE t.t_tripkey / t.t_driverkey > 0 AND t.t_fare > 0",
    ] {
        let graph = graph(sql);
        let filters = filters_over(&graph, "trip");
        assert_eq!(filters.len(), 1, "{sql}: {filters:?}");
        assert!(filters[0] >= 2, "{sql}: {filters:?}");
    }
}

#[test]
fn on_and_where_conjuncts_of_one_join_share_a_filter() {
    let graph = graph(
        "SELECT t.t_tripkey FROM trip t JOIN customer c \
         ON t.t_custkey = c.c_custkey AND t.t_fare > 0 \
         WHERE t.t_tip / t.t_fare > 1 AND c.c_custkey > 3",
    );
    assert_eq!(filters_over(&graph, "trip"), vec![2]);
    assert_eq!(filters_over(&graph, "customer"), vec![1]);
}

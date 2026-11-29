// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `*` and `q.*` over a relation with no columns expand to no output columns,
//! as PostgreSQL does, and the rows of the relation survive: the plan of
//! `SELECT * FROM (SELECT FROM t) z` has the rows of `t`, and a consumer such
//! as `count(*)` reads them. The statements' names and the rejected forms are
//! checked against the pinned reference in `default_names`.
//!
//! Owns: the plan of a star over zero columns and the diagnostic codes of the
//! stars that name no relation. Does not own: the output names (`default_names`).

use cugeo_geometry_plan::{BoundRelationKind, PlanGraph, RelationId, RowIdentity};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlLimits, SqlRelationSchema, SqlSourceProfile,
    SqlSubject, SqlTypeKey,
};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

/// The SpatialBench relations and `zero_columns`, which has no columns.
fn catalog() -> SqlCatalog {
    let mut relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    relations.push(SqlRelationSchema::new(
        "public",
        "zero_columns",
        "zero_columns",
        "zero_columns:rows",
        [],
        SqlSourceProfile {
            text: SqlTypeKey::new("pg_catalog", "text"),
            geometry: SqlTypeKey::new("public", "geometry"),
        }
        .columns(&[]),
    ));
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

fn graph(sql: &str) -> PlanGraph {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan.graph().clone(),
        other => panic!("{sql}: {other:?}"),
    }
}

fn relation(graph: &PlanGraph, id: RelationId) -> &cugeo_geometry_plan::BoundRelation {
    graph.relations.iter().find(|r| r.id == id).unwrap()
}

/// The source of the rows `id` carries: a Read's input, or `unit`.
fn row_source(graph: &PlanGraph, id: RelationId) -> String {
    match &relation(graph, id).row_identity {
        RowIdentity::Unit { .. } => "unit".into(),
        RowIdentity::Source { input, .. } => input.clone(),
        RowIdentity::Preserve { input } => row_source(graph, *input),
        other => panic!("unexpected row identity {other:?}"),
    }
}

fn root(graph: &PlanGraph) -> RelationId {
    match graph.root {
        cugeo_geometry_plan::BoundRoot::Relation { relation } => relation,
        _ => panic!("a relation result has a relation root"),
    }
}

/// A star over a relation with no columns is an empty Project of that
/// relation, so the result has no fields and the rows of the relation.
#[test]
fn a_star_over_zero_columns_projects_the_rows_of_its_relation() {
    let cases = [
        ("SELECT * FROM (SELECT FROM trip) z", "trip"),
        ("SELECT z.* FROM (SELECT FROM trip) z", "trip"),
        (
            "SELECT * FROM (SELECT * FROM (SELECT FROM trip) z) y",
            "trip",
        ),
        ("WITH c AS (SELECT FROM trip) SELECT * FROM c", "trip"),
        ("SELECT * FROM zero_columns", "zero_columns"),
        ("SELECT zero_columns.* FROM zero_columns", "zero_columns"),
        (
            "SELECT public.zero_columns.* FROM zero_columns",
            "zero_columns",
        ),
        ("SELECT z.* FROM zero_columns z", "zero_columns"),
        ("SELECT * FROM (SELECT) z", "unit"),
    ];
    for (sql, source) in cases {
        let graph = graph(sql);
        assert!(graph.result.fields.is_empty(), "{sql}");
        let root = relation(&graph, root(&graph));
        assert!(root.fields.is_empty(), "{sql}");
        assert!(
            matches!(&root.kind, BoundRelationKind::Project { expressions, .. } if expressions.is_empty()),
            "{sql}: {:?}",
            root.kind
        );
        assert_eq!(row_source(&graph, root.id), source, "{sql}");
    }
}

/// A consumer of the star reads the relation's rows: `count(*)` aggregates a
/// relation that carries the rows of `trip`.
#[test]
fn a_consumer_of_a_star_over_zero_columns_reads_the_rows_of_its_relation() {
    let graph = graph("SELECT count(*) FROM (SELECT * FROM (SELECT FROM trip) z) y");
    let aggregates: Vec<_> = graph
        .relations
        .iter()
        .filter_map(|r| match &r.kind {
            BoundRelationKind::Aggregate { input, .. } => Some(*input),
            _ => None,
        })
        .collect();
    assert_eq!(aggregates.len(), 1);
    assert_eq!(row_source(&graph, aggregates[0]), "trip");
}

fn refusal(sql: &str) -> (SqlCode, SqlSubject) {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) => (diagnostic.code, diagnostic.subject),
        other => panic!("{sql}: {other:?}"),
    }
}

/// A star that names no relation of its query level raises `InvalidName`
/// whether or not the level has columns.
#[test]
fn a_star_that_names_no_relation_is_an_invalid_name() {
    let star = |qualifier: &[&str]| {
        SqlSubject::Star(qualifier.iter().map(|part| part.to_string()).collect())
    };
    for (sql, subject) in [
        ("SELECT *", star(&[])),
        ("SELECT q.*", star(&["q"])),
        ("SELECT q.* FROM trip", star(&["q"])),
        ("SELECT q.* FROM (SELECT) z", star(&["q"])),
        (
            "SELECT z.* FROM ((SELECT) z JOIN trip ON true) j",
            star(&["z"]),
        ),
        (
            "SELECT zero_columns.* FROM zero_columns z",
            star(&["zero_columns"]),
        ),
    ] {
        assert_eq!(refusal(sql), (SqlCode::InvalidName, subject), "{sql}");
    }
}

/// `SELECT DISTINCT` over no columns is a syntax error in PostgreSQL (42601).
#[test]
fn distinct_over_no_columns_is_a_syntax_error() {
    for sql in [
        "SELECT DISTINCT * FROM (SELECT) z",
        "SELECT DISTINCT * FROM (SELECT FROM trip) z",
        "SELECT DISTINCT z.* FROM zero_columns z",
    ] {
        assert_eq!(refusal(sql).0, SqlCode::Syntax, "{sql}");
    }
}

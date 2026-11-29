// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Guards and select lists that read computed derived-table and CTE items
//! (CPU only).
//!
//! Owns: a WHERE over a derived table or single-reference CTE whose guard
//! reads a computed select-list item inside a CASE arm, COALESCE or Boolean connective
//! binds as the direct query with that item's expression written in the WHERE; the
//! select list then sees only kept rows. A guard whose every conjunct reads
//! every computed item on every row, and Window, Limit, shared and
//! computed-Sort frontiers, keep the guard above the select list. A select
//! list that reads a computed item only conditionally binds as the direct
//! query; one that reads every computed item on every row, a CTE read
//! twice, or the select list of a window or grouped subquery, which
//! PostgreSQL does not pull up, keeps the inner select list. Chains of
//! either merge in one rewrite round.
//!
//! Does not own: source-only guards (`normalize_reads_merges`) or
//! execution.

use cugeo_geometry_plan::{
    BoundExprKind, BoundRelationKind, CanonicalPlan, EvaluationDomain, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};

fn table(name: &str, columns: Vec<SqlColumnSchema>) -> SqlRelationSchema {
    let types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    SqlRelationSchema::new(
        "public",
        name,
        format!("local:{name}"),
        format!("{name}:rows"),
        columns,
        types,
    )
}

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            table(
                "outer_rows",
                vec![
                    SqlColumnSchema::new("o_id", ValueType::int64(true)),
                    SqlColumnSchema::new("q_id", ValueType::int64(true)),
                ],
            ),
            table(
                "qa",
                vec![
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("k", ValueType::int32(true)),
                    SqlColumnSchema::new("a", ValueType::int32(true)),
                    SqlColumnSchema::new("b", ValueType::int32(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn plan(sql: &str, catalog: &SqlCatalog) -> CanonicalPlan {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan,
        other => panic!("{sql}: {other:?}"),
    }
}

const V: &str = "1.0::double precision / (o_id::double precision - 2.0::double precision)";

/// Derived spellings and the direct spelling each binds as.
fn pairs() -> Vec<(String, String)> {
    let derived = |inner: &str, guard: &str| {
        format!("SELECT o_id, q_id, v FROM (SELECT o_id, q_id, {inner} AS v FROM outer_rows) d WHERE {guard} ORDER BY o_id")
    };
    let direct = |guard: &str| {
        format!(
            "SELECT o_id, q_id, {V} AS v FROM outer_rows WHERE {} ORDER BY o_id",
            guard.replace('v', &format!("({V})"))
        )
    };
    let mut pairs: Vec<_> = [
        "o_id <> 2 AND v > 0",
        "v > 0 AND o_id <> 2",
        "o_id = 2 OR v > 0",
        "CASE WHEN o_id = 2 THEN true ELSE v > 0 END",
        "CASE WHEN o_id = 2 THEN NULL::boolean ELSE v > 0 END",
        "CASE WHEN o_id = 2 THEN false WHEN v < 0 THEN v < -0.5 ELSE q_id IS NULL OR v > 0.4 END",
        "COALESCE(q_id::double precision, v) > 0",
        "o_id <> 2 AND COALESCE(q_id::double precision, 1.0::double precision, v) > 0",
    ]
    .into_iter()
    .map(|guard| (derived(V, guard), direct(guard)))
    .collect();
    // Renamed derived table, aliases and source columns.
    pairs.push((
        format!("SELECT x AS o_id, y AS q_id, w AS v FROM (SELECT o_id AS x, q_id AS y, {V} AS w FROM outer_rows) renamed WHERE x <> 2 AND w > 0 ORDER BY x"),
        direct("o_id <> 2 AND v > 0"),
    ));
    // Chained derived tables and a single-reference CTE.
    pairs.push((
        format!("SELECT o_id, q_id, v FROM (SELECT * FROM (SELECT o_id, q_id, {V} AS v FROM outer_rows) a) b WHERE o_id <> 2 AND v > 0 ORDER BY o_id"),
        direct("o_id <> 2 AND v > 0"),
    ));
    pairs.push((
        format!("SELECT o_id, q_id, v FROM (SELECT * FROM (SELECT o_id, q_id, {V} AS v FROM outer_rows) a WHERE v IS NOT NULL) b WHERE o_id <> 2 ORDER BY o_id"),
        direct("v IS NOT NULL AND o_id <> 2"),
    ));
    pairs.push((
        format!("WITH d AS (SELECT o_id, q_id, {V} AS v FROM outer_rows) SELECT o_id, q_id, v FROM d WHERE o_id <> 2 AND v > 0 ORDER BY o_id"),
        direct("o_id <> 2 AND v > 0"),
    ));
    pairs.push((
        format!("WITH d AS (SELECT o_id, q_id, {V} AS v FROM outer_rows) SELECT o_id, q_id, v FROM d WHERE COALESCE(q_id::double precision, v) > 0 ORDER BY o_id"),
        direct("COALESCE(q_id::double precision, v) > 0"),
    ));
    pairs
}

#[test]
fn alias_guards_bind_as_their_direct_spelling() {
    let catalog = catalog();
    for (derived, direct) in pairs() {
        let (derived_plan, direct_plan) = (plan(&derived, &catalog), plan(&direct, &catalog));
        assert!(
            derived_plan.semantically_equivalent(&direct_plan),
            "{derived}\n{}\n  is not bound like\n{direct}\n{}",
            derived_plan.explain(),
            direct_plan.explain()
        );
    }
}

/// The relation each division is evaluated over, for every division.
fn division_inputs(plan: &CanonicalPlan) -> Vec<&BoundRelationKind> {
    let graph = plan.graph();
    graph
        .expressions
        .iter()
        .filter(|e| {
            matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: cugeo_geometry_plan::catalog::Operation::Divide,
                    ..
                }
            )
        })
        .map(|e| {
            let EvaluationDomain::Rows { relation } = e.domain else {
                panic!("row-local division")
            };
            &graph
                .relations
                .iter()
                .find(|r| r.id == relation)
                .unwrap()
                .kind
        })
        .collect()
}

#[test]
fn alias_guards_keep_strict_reads_and_window_limit_shared_and_computed_sort_frontiers() {
    let catalog = catalog();
    let common = format!("SELECT o_id, q_id, v FROM (SELECT o_id, q_id, {V} AS v FROM outer_rows) d WHERE v > 0 OR v IS NULL ORDER BY o_id");
    for sql in [
        common.as_str(),
        // The guard reads the only computed item on every row.
        "SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa) d WHERE q > 0",
        "SELECT id, q FROM (SELECT id, b, a / b AS q FROM qa) d WHERE CASE WHEN q > 0 THEN true ELSE b IS NULL OR q IS NULL END",
        // A computed item is not a partition-clause column.
        "SELECT id, q, rn FROM (SELECT id, b, a / b AS q, b + 0 AS c, row_number() OVER (PARTITION BY b ORDER BY id) AS rn FROM qa) d WHERE c <> 0 ORDER BY id",
        "SELECT id, q FROM (SELECT id, b, a / b AS q, b + 0 AS c FROM qa LIMIT 12) d WHERE c <> 0",
        "SELECT id, q FROM (SELECT id, b, a / b AS q, b + 0 AS c FROM qa ORDER BY q) d WHERE c <> 0",
        "WITH s AS (SELECT id, b, a / b AS q, b + 0 AS c FROM qa) SELECT x.id, y.q FROM s x JOIN s y ON x.id = y.id WHERE x.c <> 0",
    ] {
        let plan = plan(sql, &catalog);
        assert!(
            division_inputs(&plan)
                .iter()
                .all(|kind| !matches!(kind, BoundRelationKind::Filter { .. })),
            "the guard must stay above this select list: {sql}\n{}",
            plan.explain()
        );
    }
    // Over a passthrough-key Sort the computed guard still narrows.
    let sorted = plan(
        "SELECT id, q FROM (SELECT id, b, a / b AS q, b + 0 AS c FROM qa ORDER BY id) d WHERE c <> 0 ORDER BY id",
        &catalog,
    );
    assert!(
        division_inputs(&sorted)
            .iter()
            .any(|kind| matches!(kind, BoundRelationKind::Filter { .. })),
        "{}",
        sorted.explain()
    );
}

/// Whether some Project reads another Project.
fn chained(plan: &CanonicalPlan) -> bool {
    let graph = plan.graph();
    graph.relations.iter().any(|r| match r.kind {
        BoundRelationKind::Project { input, .. } => graph
            .relations
            .iter()
            .any(|i| i.id == input && matches!(i.kind, BoundRelationKind::Project { .. })),
        _ => false,
    })
}

#[test]
fn conditional_consumers_bind_as_their_direct_spelling() {
    let catalog = catalog();
    let derived = |items: &str| {
        format!("SELECT o_id, {items} FROM (SELECT o_id, q_id, {V} AS v FROM outer_rows) d ORDER BY o_id")
    };
    let direct = |items: &str| {
        format!(
            "SELECT o_id, {} FROM outer_rows ORDER BY o_id",
            items.replace("v ", &format!("({V}) "))
        )
    };
    let mut pairs: Vec<(String, String)> = [
        "CASE WHEN o_id <> 2 THEN v ELSE NULL::double precision END AS v",
        "CASE WHEN o_id = 2 THEN NULL::double precision ELSE v END AS v",
        "CASE WHEN o_id <> 2 AND v > 0 THEN o_id ELSE 0 END AS p",
        "CASE WHEN o_id = 2 OR v > 0 THEN q_id END AS p",
        "CASE WHEN CASE WHEN o_id = 2 THEN NULL::boolean ELSE true END THEN v END AS v",
        "CASE WHEN o_id = 2 THEN NULL::double precision WHEN o_id > 3 THEN v + v ELSE v END AS v",
        "CASE WHEN o_id <> 2 THEN v + v END AS a, CASE WHEN o_id > 3 THEN v END AS b",
        "CASE WHEN o_id IN (1, 3) THEN v END AS v",
    ]
    .into_iter()
    .map(|items| (derived(items), direct(items)))
    .collect();
    let coalesced = |v: &str| format!("COALESCE(q_id::double precision, {v}) AS v");
    pairs.extend([
        (derived(&coalesced("v")), direct(&coalesced(&format!("({V})")))),
        (
            format!("WITH d AS (SELECT o_id, q_id, {V} AS v FROM outer_rows) SELECT o_id, {} FROM d ORDER BY o_id", coalesced("v")),
            direct(&coalesced(&format!("({V})"))),
        ),
    ]);
    let reproducer = "CASE WHEN o_id <> 2 THEN v ELSE NULL::double precision END AS v";
    // The issue's spelling, a chained derived table, a renamed derived table
    // and a single-reference CTE.
    pairs.extend([
        format!("SELECT d.o_id, CASE WHEN d.o_id <> 2 THEN d.v ELSE NULL::double precision END AS v FROM (SELECT o.o_id, {V} AS v FROM outer_rows o) d ORDER BY d.o_id"),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN w - 1.0::double precision END AS v FROM (SELECT o_id, v + 1.0::double precision AS w FROM (SELECT o_id, {V} AS v FROM outer_rows) d) e ORDER BY o_id"),
        format!("SELECT x AS o_id, CASE WHEN x <> 2 THEN w ELSE NULL::double precision END AS v FROM (SELECT o_id AS x, {V} AS w FROM outer_rows) renamed ORDER BY x"),
        format!("WITH d AS (SELECT o_id, {V} AS v FROM outer_rows) SELECT o_id, CASE WHEN o_id <> 2 THEN v ELSE NULL::double precision END AS v FROM d ORDER BY o_id"),
    ]
    .into_iter()
    .zip([
        direct(reproducer),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN (({V}) + 1.0::double precision) - 1.0::double precision END AS v FROM outer_rows ORDER BY o_id"),
        direct(reproducer),
        direct(reproducer),
    ]));
    for (derived, direct) in pairs {
        let (derived_plan, direct_plan) = (plan(&derived, &catalog), plan(&direct, &catalog));
        assert!(
            !chained(&derived_plan),
            "{derived}\n{}",
            derived_plan.explain()
        );
        assert!(
            derived_plan.semantically_equivalent(&direct_plan),
            "{derived}\n{}\n  is not bound like\n{direct}\n{}",
            derived_plan.explain(),
            direct_plan.explain()
        );
    }
}

#[test]
fn a_simple_subquery_over_a_window_subquery_is_pulled_up() {
    let catalog = catalog();
    let w = "(SELECT o_id, row_number() OVER (PARTITION BY o_id ORDER BY o_id) AS rn FROM outer_rows) w";
    let derived = plan(
        &format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS v FROM (SELECT o_id, {V} AS v FROM {w}) d ORDER BY o_id"),
        &catalog,
    );
    let direct = plan(
        &format!("SELECT o_id, CASE WHEN o_id <> 2 THEN {V} END AS v FROM {w} ORDER BY o_id"),
        &catalog,
    );
    assert!(
        derived.semantically_equivalent(&direct),
        "{}
  is not bound like
{}",
        derived.explain(),
        direct.explain()
    );
    // The division is evaluated by the CASE above the window subquery's
    // select list, not in it.
    assert!(
        division_inputs(&derived)
            .iter()
            .all(|kind| matches!(kind, BoundRelationKind::Project { .. })),
        "{}",
        derived.explain()
    );
}

#[test]
fn strict_shared_and_unpulled_consumers_keep_the_select_list() {
    let catalog = catalog();
    let d = format!("(SELECT o_id, q_id, {V} AS v FROM outer_rows) d");
    for sql in [
        format!("SELECT o_id, v + 1.0::double precision AS w FROM {d}"),
        format!("SELECT o_id, CASE WHEN v > 0 THEN 1 ELSE 0 END AS p FROM {d}"),
        format!("SELECT o_id, v, CASE WHEN o_id <> 2 THEN v END AS w FROM {d}"),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS w, v > 0 AS p FROM {d}"),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS w, NULLIF(v, 1.0::double precision) AS n FROM {d}"),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS w, v IN (1.0::double precision, o_id::double precision) AS i FROM {d}"),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS w, v > 0 AND v < 1 AS p FROM {d}"),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS w, v > 0 OR v < 1 AS p FROM {d}"),
        // PostgreSQL does not pull up a window or grouped subquery.
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS w, rn FROM (SELECT o_id, {V} AS v, row_number() OVER (PARTITION BY o_id ORDER BY o_id) AS rn FROM outer_rows) d"),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS w, c FROM (SELECT o_id, count(*) AS c, {V} AS v FROM outer_rows GROUP BY o_id) d"),
        format!("SELECT o_id, CASE WHEN o_id <> 2 THEN v END AS w, c FROM (SELECT o_id, count(*) AS c, {V} AS v FROM outer_rows GROUP BY o_id HAVING count(*) > 0) d"),
    ] {
        let plan = plan(&sql, &catalog);
        assert!(chained(&plan), "{sql}\n{}", plan.explain());
        assert_eq!(division_inputs(&plan).len(), 1, "{sql}\n{}", plan.explain());
    }
    // A CTE read twice keeps one select list for both readers.
    let shared = plan(
        &format!("WITH d AS (SELECT o_id, {V} AS v FROM outer_rows) SELECT a.o_id, CASE WHEN a.o_id <> 2 THEN b.v END AS v FROM d a JOIN d b ON a.o_id = b.o_id"),
        &catalog,
    );
    assert_eq!(division_inputs(&shared).len(), 1, "{}", shared.explain());
    assert!(
        division_inputs(&shared)
            .iter()
            .all(|kind| matches!(kind, BoundRelationKind::Read { .. })),
        "{}",
        shared.explain()
    );
}

#[test]
fn conditional_consumer_chains_merge_in_one_round() {
    let catalog = catalog();
    // More merges than the 128 rewrite rounds binding allows, within every
    // frontend budget: two chains of `depth` CTEs over the computed `c`,
    // each `nesting` derived tables deep, every 5th CTE a CASE that reads
    // the level below only where `k` is not 2, every other level passing
    // `c` through.
    let (depth, nesting) = (14, 4);
    let mut ctes = Vec::new();
    for side in ["l", "r"] {
        ctes.push(format!(
            "{side}0 AS (SELECT o_id AS k, {V} AS c FROM outer_rows)"
        ));
        for cte in 1..=depth {
            let c = if cte % 5 == 4 {
                "CASE WHEN k <> 2 THEN c END AS c"
            } else {
                "c"
            };
            let mut body = format!("SELECT k, {c} FROM {side}{}", cte - 1);
            for q in 0..nesting {
                body = format!("SELECT k, c FROM ({body}) q{q}");
            }
            ctes.push(format!("{side}{cte} AS ({body})"));
        }
    }
    let sql = format!(
        "WITH {} SELECT a.k, a.c AS x, b.c AS y FROM l{depth} a JOIN r{depth} b ON a.k = b.k",
        ctes.join(", ")
    );
    let plan = plan(&sql, &catalog);
    assert!(!chained(&plan), "{}", plan.explain());
    assert_eq!(division_inputs(&plan).len(), 2);
}

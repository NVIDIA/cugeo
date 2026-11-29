// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL lowering of predicate subqueries: `EXISTS`, `IN`, `op ANY` and
//! `op ALL` and their negations, decorrelated into SEMI and ANTI joins.
//!
//! Owns: the canonical plan shapes those spellings bind to (join kinds and
//! counts, PostgreSQL's three-valued `NOT IN` / `ALL` NULL joins, the
//! key-free scalar EXISTS, `LIMIT 0` inside a subquery), and the precise
//! refusals of correlation the decorrelation does not cover. Does not own:
//! results (the PostgreSQL-oracle file fixture and its live test own those)
//! or physical join selection (`cugeo-geometry-cases` admission tests).
use cugeo_geometry_plan::catalog::Operation;
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    let table = |name: &str, columns: Vec<SqlColumnSchema>| {
        let source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        SqlRelationSchema::new(
            "public",
            name,
            name,
            format!("{name}:rows"),
            columns,
            source_types,
        )
    };
    catalog
        .register_relations([
            table(
                "so",
                vec![
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("k", ValueType::int32(true)),
                    SqlColumnSchema::new("nk", ValueType::int32(false)),
                    SqlColumnSchema::new("v", ValueType::int64(true)),
                    SqlColumnSchema::new("g", ValueType::binary(true)),
                ],
            ),
            table(
                "si",
                vec![
                    SqlColumnSchema::new("k", ValueType::int32(true)),
                    SqlColumnSchema::new("nk", ValueType::int32(false)),
                    SqlColumnSchema::new("v", ValueType::int64(true)),
                    SqlColumnSchema::new("g", ValueType::binary(true)),
                ],
            ),
            table(
                "st",
                vec![
                    SqlColumnSchema::new("k", ValueType::int32(true)),
                    SqlColumnSchema::new("w", ValueType::int64(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn ok(sql: &str) -> CompiledSql {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:#?}"),
    }
}

/// The refusal of `sql`, which must be an unsupported-meaning diagnostic
/// whose detail contains `detail`.
fn refused(sql: &str, detail: &str) {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) => {
            assert_eq!(d.code, SqlCode::Unsupported, "{sql}: {d:#?}");
            assert!(d.detail.contains(detail), "{sql}: {d:#?}");
        }
        other => panic!("expected a refusal: {sql}: {other:#?}"),
    }
}

fn same(left: &str, right: &str) {
    assert!(
        ok(left).plan.semantically_equivalent(&ok(right).plan),
        "{left}\n  is not bound like\n{right}"
    );
}

fn joins(sql: &str, kind: JoinKind) -> usize {
    ok(sql)
        .plan
        .graph()
        .relations
        .iter()
        .filter(|r| matches!(&r.kind, BoundRelationKind::Join { join, .. } if *join == kind))
        .count()
}

fn relations(sql: &str, f: impl Fn(&BoundRelationKind) -> bool) -> usize {
    ok(sql)
        .plan
        .graph()
        .relations
        .iter()
        .filter(|r| f(&r.kind))
        .count()
}

fn calls(sql: &str, operation: Operation) -> usize {
    ok(sql)
        .plan
        .graph()
        .expressions
        .iter()
        .filter(
            |e| matches!(&e.kind, BoundExprKind::Call { operation: op, .. } if *op == operation),
        )
        .count()
}

const EXISTS_EQUAL: &str =
    "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i WHERE i.k = o.k)";

#[test]
fn exists_is_one_semi_join_and_not_exists_one_anti_join() {
    assert_eq!(joins(EXISTS_EQUAL, JoinKind::Semi), 1);
    assert_eq!(joins(EXISTS_EQUAL, JoinKind::Anti), 0);
    let not = "SELECT o.id FROM so o WHERE NOT EXISTS (SELECT 1 FROM si i WHERE i.k = o.k)";
    assert_eq!(joins(not, JoinKind::Anti), 1);
    assert_eq!(joins(not, JoinKind::Semi), 0);
    // NOTs compose by parity.
    same(
        "SELECT o.id FROM so o WHERE NOT NOT EXISTS (SELECT 1 FROM si i WHERE i.k = o.k)",
        EXISTS_EQUAL,
    );
    // The SELECT list of an EXISTS subquery is not evaluated.
    same(
        "SELECT o.id FROM so o WHERE EXISTS (SELECT i.v, i.g FROM si i WHERE i.k = o.k)",
        EXISTS_EQUAL,
    );
}

#[test]
fn semi_and_anti_joins_keep_only_the_outer_fields() {
    let compiled = ok(EXISTS_EQUAL);
    let graph = compiled.plan.graph();
    for relation in &graph.relations {
        if let BoundRelationKind::Join {
            left,
            join: JoinKind::Semi,
            ..
        } = &relation.kind
        {
            let left = graph.relations.iter().find(|r| r.id == *left).unwrap();
            assert_eq!(relation.fields.len(), left.fields.len());
            assert_eq!(relation.active_geometry, left.active_geometry);
        }
    }
    assert_eq!(graph.result.fields.len(), 1);
}

#[test]
fn in_and_any_are_the_same_semi_join() {
    let in_ = "SELECT o.id FROM so o WHERE o.k IN (SELECT i.k FROM si i)";
    assert_eq!(joins(in_, JoinKind::Semi), 1);
    same(
        in_,
        "SELECT o.id FROM so o WHERE o.k = ANY (SELECT i.k FROM si i)",
    );
    // Correlated IN adds the subquery's correlated conjuncts.
    let correlated = "SELECT o.id FROM so o WHERE o.k IN (SELECT i.k FROM si i WHERE i.v = o.v)";
    assert_eq!(joins(correlated, JoinKind::Semi), 1);
    // Other comparisons are admitted.
    assert_eq!(
        joins(
            "SELECT o.id FROM so o WHERE o.v < ANY (SELECT i.v FROM si i)",
            JoinKind::Semi
        ),
        1
    );
    // A row IN compares each column.
    assert_eq!(
        joins(
            "SELECT o.id FROM so o WHERE (o.k, o.v) IN (SELECT i.k, i.v FROM si i)",
            JoinKind::Semi
        ),
        1
    );
}

fn scalars(sql: &str) -> usize {
    relations(sql, |k| matches!(k, BoundRelationKind::Scalarize { .. }))
}

#[test]
fn not_in_adds_a_null_test_per_nullable_side() {
    // Both sides nullable: an anti join on the comparison, then removal of
    // the rows whose tested value is NULL and of every row when a subquery
    // value is NULL (either makes the predicate UNKNOWN). Uncorrelated,
    // those read one side each, so they are scalar EXISTS tests.
    let both = "SELECT o.id FROM so o WHERE o.k NOT IN (SELECT i.k FROM si i)";
    assert_eq!(joins(both, JoinKind::Anti), 1);
    assert_eq!(joins(both, JoinKind::Semi), 0);
    assert_eq!(scalars(both), 2);
    // `<> ALL` is the same anti join on the comparison's failure
    // (`NOT (x <> s)`, which is UNKNOWN exactly where `x = s` is).
    let all = "SELECT o.id FROM so o WHERE o.k <> ALL (SELECT i.k FROM si i)";
    assert_eq!(joins(all, JoinKind::Anti), 1);
    assert_eq!(scalars(all), 2);
    same(
        both,
        "SELECT o.id FROM so o WHERE NOT (o.k = ANY (SELECT i.k FROM si i))",
    );
    // Correlated, each NULL case is one more anti join on the correlated rows.
    let correlated =
        "SELECT o.id FROM so o WHERE o.k NOT IN (SELECT i.k FROM si i WHERE i.v = o.v)";
    assert_eq!(joins(correlated, JoinKind::Anti), 3);
    assert_eq!(scalars(correlated), 0);
    // One nullable side.
    for sql in [
        "SELECT o.id FROM so o WHERE o.nk NOT IN (SELECT i.k FROM si i WHERE i.v = o.v)",
        "SELECT o.id FROM so o WHERE o.k NOT IN (SELECT i.nk FROM si i WHERE i.v = o.v)",
    ] {
        assert_eq!(joins(sql, JoinKind::Anti), 2, "{sql}");
    }
    // Neither: one anti join on the comparison.
    let neither = "SELECT o.id FROM so o WHERE o.nk NOT IN (SELECT i.nk FROM si i)";
    assert_eq!(joins(neither, JoinKind::Anti), 1);
    assert_eq!(scalars(neither), 0);
}

#[test]
fn all_is_an_anti_join_on_the_negated_comparison() {
    let all = "SELECT o.id FROM so o WHERE o.nk > ALL (SELECT i.nk FROM si i)";
    assert_eq!(joins(all, JoinKind::Anti), 1);
    assert_eq!(calls(all, Operation::Not), 1);
    // A negated ALL is a semi join on a FALSE comparison.
    let not_all = "SELECT o.id FROM so o WHERE NOT (o.nk > ALL (SELECT i.nk FROM si i))";
    assert_eq!(joins(not_all, JoinKind::Semi), 1);
    assert_eq!(joins(not_all, JoinKind::Anti), 0);
}

#[test]
fn spatial_correlation_is_the_join_condition() {
    let sql = "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i \
               WHERE ST_DWithin(ST_GeomFromWKB(i.g), ST_GeomFromWKB(o.g), 1.5) AND i.v > o.v)";
    assert_eq!(joins(sql, JoinKind::Semi), 1);
    assert_eq!(calls(sql, Operation::DWithin), 1);
    let anti = "SELECT o.id FROM so o WHERE NOT EXISTS (SELECT 1 FROM si i \
                WHERE ST_Within(ST_GeomFromWKB(o.g), ST_GeomFromWKB(i.g)))";
    assert_eq!(joins(anti, JoinKind::Anti), 1);
    assert_eq!(calls(anti, Operation::Contains), 1);
}

#[test]
fn subquery_local_conjuncts_filter_its_input() {
    // `i.v > 3` reads only the subquery: a filter below the join.
    let sql = "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i, st t \
               WHERE i.k = o.k AND i.v > 3 AND t.k = i.k)";
    assert_eq!(joins(sql, JoinKind::Semi), 1);
    assert_eq!(joins(sql, JoinKind::Inner), 1);
    assert!(relations(sql, |k| matches!(k, BoundRelationKind::Filter { .. })) >= 1);
}

#[test]
fn key_free_exists_is_a_scalar_test() {
    // Uncorrelated, or correlated only by outer-only conjuncts: the
    // subquery is counted once and the outer rows filtered by the result.
    for sql in [
        "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i WHERE i.v > 3)",
        "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i WHERE o.v > 3)",
        "SELECT o.id, EXISTS (SELECT 1 FROM si i) AS e FROM so o",
    ] {
        assert_eq!(joins(sql, JoinKind::Semi), 0, "{sql}");
        assert_eq!(
            relations(sql, |k| matches!(k, BoundRelationKind::Scalarize { .. })),
            1,
            "{sql}"
        );
    }
}

#[test]
fn limit_zero_empties_the_subquery_and_other_limits_are_irrelevant() {
    let zero = "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i WHERE i.k = o.k LIMIT 0)";
    assert_eq!(
        relations(zero, |k| matches!(
            k,
            BoundRelationKind::Limit { count: 0, .. }
        )),
        1
    );
    same(
        "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i WHERE i.k = o.k LIMIT 1)",
        EXISTS_EQUAL,
    );
}

#[test]
fn grouping_ordering_and_limits_compose_above() {
    let sql = "SELECT o.k, count(*) AS n FROM so o \
               WHERE EXISTS (SELECT 1 FROM si i WHERE i.k = o.k) AND o.v > 0 \
               GROUP BY o.k ORDER BY n DESC LIMIT 3";
    assert_eq!(joins(sql, JoinKind::Semi), 1);
    assert_eq!(
        relations(sql, |k| matches!(k, BoundRelationKind::Aggregate { .. })),
        1
    );
    // A grouped or limited uncorrelated subquery is bound whole.
    for sql in [
        "SELECT o.id FROM so o WHERE o.k IN (SELECT i.k FROM si i GROUP BY i.k HAVING count(*) > 1)",
        "SELECT o.id FROM so o WHERE o.k NOT IN (SELECT i.k FROM si i ORDER BY i.k LIMIT 2)",
    ] {
        assert_eq!(
            joins(sql, JoinKind::Semi) + joins(sql, JoinKind::Anti),
            1,
            "{sql}"
        );
    }
}

#[test]
fn an_aggregate_subquery_has_one_row_whatever_its_where_keeps() {
    // PostgreSQL: `SELECT count(*) ... WHERE <nothing matches>` is one row,
    // so EXISTS over it is TRUE. The subquery is bound whole (an Aggregate
    // under the scalar EXISTS), never decorrelated as its FROM and WHERE.
    for sql in [
        "SELECT o.id FROM so o WHERE EXISTS (SELECT count(*) FROM si i WHERE i.v < 0)",
        "SELECT o.id FROM so o WHERE NOT EXISTS (SELECT max(i.v) + 1 FROM si i WHERE i.v < 0)",
    ] {
        assert_eq!(
            relations(sql, |k| matches!(k, BoundRelationKind::Aggregate { .. })),
            2,
            "{sql}: the subquery's aggregate and the EXISTS count"
        );
    }
    for sql in [
        "SELECT o.id FROM so o WHERE EXISTS (SELECT count(*) FROM si i WHERE i.k = o.k)",
        "SELECT o.id FROM so o WHERE o.v IN (SELECT max(i.v) FROM si i WHERE i.k = o.k)",
    ] {
        refused(
            sql,
            "a correlated subquery is admitted only over FROM and WHERE",
        );
    }
}

#[test]
fn nested_predicate_subqueries_decorrelate_level_by_level() {
    let sql = "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i WHERE i.k = o.k \
               AND NOT EXISTS (SELECT 1 FROM st t WHERE t.k = i.k))";
    assert_eq!(joins(sql, JoinKind::Semi), 1);
    assert_eq!(joins(sql, JoinKind::Anti), 1);
}

#[test]
fn correlation_outside_the_decorrelated_forms_is_refused() {
    refused(
        "SELECT o.id FROM so o WHERE o.v > 3 OR EXISTS (SELECT 1 FROM si i WHERE i.k = o.k)",
        "a correlated EXISTS is admitted only as a top-level WHERE conjunct",
    );
    refused(
        "SELECT o.id, EXISTS (SELECT 1 FROM si i WHERE i.k = o.k) AS e FROM so o",
        "a correlated EXISTS is admitted only as a top-level WHERE conjunct",
    );
    refused(
        "SELECT o.id, (SELECT max(i.v) FROM si i WHERE i.k = o.k) AS m FROM so o",
        "correlated scalar subqueries are not admitted",
    );
    refused(
        "SELECT o.id FROM so o WHERE o.k IN (SELECT i.k FROM si i WHERE i.v = o.v GROUP BY i.k)",
        "a correlated subquery is admitted only over FROM and WHERE",
    );
    refused(
        "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i WHERE i.k = o.k \
         AND EXISTS (SELECT 1 FROM st t WHERE t.k = o.k))",
        "a subquery may reference only the query immediately enclosing it",
    );
    refused(
        "SELECT o.id FROM so o WHERE EXISTS (SELECT 1 FROM si i \
         WHERE i.k = (SELECT max(t.k) FROM st t) + o.k)",
        "a correlated WHERE conjunct containing a subquery is not admitted",
    );
}

#[test]
fn in_outside_a_where_conjunct_is_refused() {
    refused(
        "SELECT o.id, o.k IN (SELECT i.k FROM si i) AS e FROM so o",
        "IN/ANY/ALL subqueries are admitted only as top-level WHERE conjuncts",
    );
    refused(
        "SELECT o.id FROM so o WHERE o.v > 3 OR o.k IN (SELECT i.k FROM si i)",
        "IN/ANY/ALL subqueries are admitted only as top-level WHERE conjuncts",
    );
}

#[test]
fn row_not_in_over_nullable_values_is_refused() {
    refused(
        "SELECT o.id FROM so o WHERE (o.k, o.v) NOT IN (SELECT i.k, i.v FROM si i)",
        "a row-valued NOT IN / ALL subquery over nullable values is not admitted",
    );
    assert_eq!(
        joins(
            "SELECT o.id FROM so o WHERE (o.id, o.nk) NOT IN (SELECT i.nk, i.nk FROM si i)",
            JoinKind::Anti
        ),
        1
    );
}

#[test]
fn the_tested_value_is_any_outer_expression() {
    // Its columns resolve in the enclosing query even where the subquery
    // has a column of the same name (`k`, `v`).
    for sql in [
        "SELECT o.id FROM so o WHERE CASE WHEN o.v > 3 THEN o.k END IN (SELECT i.k FROM si i)",
        "SELECT o.id FROM so o WHERE COALESCE(k, nk) IN (SELECT i.k FROM si i)",
        "SELECT o.id FROM so o WHERE (o.k + 1, CAST(o.v AS bigint)) IN (SELECT i.k, i.v FROM si i)",
    ] {
        assert_eq!(joins(sql, JoinKind::Semi), 1, "{sql}");
    }
    same(
        "SELECT o.id FROM so o WHERE k IN (SELECT i.k FROM si i)",
        "SELECT o.id FROM so o WHERE o.k IN (SELECT i.k FROM si i)",
    );
    refused(
        "SELECT o.id FROM so o WHERE (o.k, (SELECT 1)) IN (SELECT i.k, i.nk FROM si i)",
        "a subquery inside the value an IN/ANY/ALL subquery tests is not admitted",
    );
}

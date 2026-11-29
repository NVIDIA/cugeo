// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL lowering of null-safe comparison and conditional vocabulary:
//! `IS [NOT] DISTINCT FROM`, the Boolean tests (`IS [NOT] TRUE|FALSE|UNKNOWN`),
//! simple `CASE`, `GREATEST` and `LEAST`, and the typing of untyped `NULL`
//! operands.
//!
//! Owns: frontend spellings and their canonical plan shapes and refusals.
//! Does not own: execution (the PostgreSQL-oracle file fixture and the live
//! test own results) or binder overload rules (`cugeo-geometry-plan` tests).
use cugeo_geometry_plan::catalog::Operation;
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = (vec![
                SqlColumnSchema::new("id", ValueType::int64(false)),
                SqlColumnSchema::new("b", ValueType::boolean(true)),
                SqlColumnSchema::new("nb", ValueType::boolean(false)),
                SqlColumnSchema::new("i4", ValueType::int32(true)),
                SqlColumnSchema::new("i8", ValueType::int64(true)),
                SqlColumnSchema::new("f8", ValueType::float64(true)),
                SqlColumnSchema::new("t", ValueType::text(true)),
                SqlColumnSchema::new("g", ValueType::binary(true)),
                SqlColumnSchema::new("d", ValueType::date(true)),
                SqlColumnSchema::new("nd", ValueType::date(false)),
            ])
            .into_iter()
            .collect();
            let source_types = cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .columns(&columns);
            SqlRelationSchema::new("public", "vals", "vals", "vals:rows", columns, source_types)
        }])
        .unwrap();
    catalog
}

fn ok(sql: &str) -> CompiledSql {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:#?}"),
    }
}

fn bad(sql: &str) -> SqlDiagnostic {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d,
        CompileOutcome::Compiled(_) => panic!("expected rejection: {sql}"),
    }
}

fn same(left: &str, right: &str) {
    assert!(
        ok(left).plan.semantically_equivalent(&ok(right).plan),
        "{left}\n  is not bound like\n{right}"
    );
}

fn count(sql: &str, operation: Operation) -> usize {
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

fn result_types(sql: &str) -> Vec<ValueType> {
    ok(sql)
        .plan
        .graph()
        .result
        .fields
        .iter()
        .map(|field| field.value_type.clone())
        .collect()
}

#[test]
fn is_not_distinct_from_is_a_non_null_boolean() {
    let sql = "SELECT i4 IS NOT DISTINCT FROM i8 AS same FROM vals";
    assert_eq!(count(sql, Operation::NotDistinct), 1);
    assert_eq!(result_types(sql), vec![ValueType::boolean(false)]);
    // IS DISTINCT FROM is its negation.
    same(
        "SELECT i4 IS DISTINCT FROM i8 AS same FROM vals",
        "SELECT NOT (i4 IS NOT DISTINCT FROM i8) AS same FROM vals",
    );
    // Non-nullable operands need no null-safe operator.
    assert_eq!(
        count(
            "SELECT id IS NOT DISTINCT FROM id + 1 AS same FROM vals",
            Operation::NotDistinct
        ),
        0
    );
    // A NULL operand is a null test of the other side.
    same(
        "SELECT i4 IS NOT DISTINCT FROM NULL AS same FROM vals",
        "SELECT i4 IS NULL AS same FROM vals",
    );
}

#[test]
fn dates_compare_for_equality() {
    assert_eq!(
        count("SELECT d = nd AS same FROM vals", Operation::Equal),
        1
    );
    assert_eq!(
        count(
            "SELECT d IS NOT DISTINCT FROM nd AS same FROM vals",
            Operation::NotDistinct
        ),
        1
    );
    ok("SELECT id FROM vals WHERE d IN (nd)");
    // A date is not an integer or a timestamp.
    bad("SELECT d = id AS same FROM vals");
}

#[test]
fn boolean_tests_are_null_safe_comparisons_with_constants() {
    for (test, spelled) in [
        ("b IS TRUE", "b IS NOT DISTINCT FROM true"),
        ("b IS FALSE", "b IS NOT DISTINCT FROM false"),
        ("b IS NOT TRUE", "NOT (b IS NOT DISTINCT FROM true)"),
        ("b IS NOT FALSE", "NOT (b IS NOT DISTINCT FROM false)"),
        ("b IS UNKNOWN", "b IS NULL"),
        ("b IS NOT UNKNOWN", "NOT (b IS NULL)"),
        ("(i4 > 1) IS TRUE", "(i4 > 1) IS NOT DISTINCT FROM true"),
        ("NULL IS TRUE", "NULL::boolean IS NOT DISTINCT FROM true"),
    ] {
        let sql = format!("SELECT {test} AS v FROM vals");
        same(&sql, &format!("SELECT {spelled} AS v FROM vals"));
        assert_eq!(result_types(&sql), vec![ValueType::boolean(false)], "{sql}");
    }
    // A non-nullable operand is an ordinary equality.
    assert_eq!(
        count("SELECT nb IS TRUE AS v FROM vals", Operation::NotDistinct),
        0
    );
    // Over aggregates, in HAVING and in filters.
    ok("SELECT t, count(*) AS n FROM vals GROUP BY t \
        HAVING bool_and(b) IS TRUE OR bool_or(b) IS UNKNOWN");
    ok("SELECT id FROM vals WHERE (i4 > 2) IS NOT FALSE");
    // The operand must be Boolean.
    bad("SELECT i4 IS TRUE AS v FROM vals");
}

#[test]
fn simple_case_compares_the_subject_with_each_when() {
    same(
        "SELECT CASE i4 WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'many' END AS v FROM vals",
        "SELECT CASE WHEN i4 = 1 THEN 'one' WHEN i4 = 2 THEN 'two' ELSE 'many' END AS v \
         FROM vals",
    );
    // A NULL WHEN value never matches, even a NULL subject.
    same(
        "SELECT CASE i4 WHEN NULL THEN 'null' ELSE 'other' END AS v FROM vals",
        "SELECT CASE WHEN i4 = NULL::int4 THEN 'null' ELSE 'other' END AS v FROM vals",
    );
    same(
        "SELECT CASE NULL::int4 WHEN 1 THEN 'one' END AS v FROM vals",
        "SELECT CASE WHEN NULL::int4 = 1 THEN 'one' END AS v FROM vals",
    );
    // WHEN values take the ordinary `=` overloads, including widening.
    ok("SELECT CASE i4 WHEN 3000000000 THEN 1 ELSE 0 END AS v FROM vals");
    ok("SELECT CASE t WHEN 'a' THEN i4 WHEN 'b' THEN i8 END AS v FROM vals");
    ok("SELECT CASE f8 WHEN 0 THEN NULL ELSE 1 / f8 END AS v FROM vals");
    // An aggregate subject is found by aggregate collection.
    ok("SELECT t, CASE sum(i8) WHEN 0 THEN 'zero' ELSE 'some' END AS v FROM vals GROUP BY t");
    ok("SELECT t FROM vals GROUP BY t HAVING CASE count(*) WHEN 1 THEN true ELSE false END");
    // No `=` between the subject and a WHEN value.
    bad("SELECT CASE t WHEN 1 THEN 'x' END AS v FROM vals");
}

#[test]
fn untyped_nulls_take_the_type_of_their_peers() {
    for (sql, expected) in [
        (
            "SELECT coalesce(NULL, i4 / 1.0) AS v FROM vals",
            "SELECT i4 / 1.0 AS v FROM vals",
        ),
        (
            "SELECT coalesce(NULL, i8 * 2, NULL) AS v FROM vals",
            "SELECT i8 * 2 AS v FROM vals",
        ),
        (
            "SELECT CASE WHEN b THEN NULL ELSE i4 / 1.0 END AS v FROM vals",
            "SELECT i4 / 1.0 AS v FROM vals",
        ),
    ] {
        assert_eq!(
            result_types(sql)[0].data,
            result_types(expected)[0].data,
            "{sql}"
        );
    }
    // Comparison operands with one untyped NULL.
    for sql in [
        "SELECT NULL = i4 / 1.0 AS v FROM vals",
        "SELECT i8 * 2 < NULL AS v FROM vals",
        "SELECT NULL IS NOT DISTINCT FROM t AS v FROM vals",
    ] {
        assert_eq!(result_types(sql).len(), 1, "{sql}");
    }
}

#[test]
fn greatest_and_least_lower_to_one_call_over_their_arguments() {
    for (function, operation) in [
        ("greatest", Operation::Greatest),
        ("least", Operation::Least),
    ] {
        for arguments in ["i4, i8", "i4, i8, 2, f8", "f8, f8, f8, f8, f8"] {
            let sql = format!("SELECT {function}({arguments}) AS v FROM vals");
            assert_eq!(count(&sql, operation), 1, "{sql}");
        }
    }
    // Every argument adds the same expressions, so the plan is linear in
    // the argument count.
    let size = |arguments: usize| {
        let list = vec!["i8"; arguments].join(", ");
        ok(&format!("SELECT greatest({list}) AS v FROM vals"))
            .plan
            .graph()
            .expressions
            .len()
    };
    let step = size(3) - size(2);
    for arguments in [8, 32, 128] {
        assert_eq!(
            size(arguments),
            size(2) + (arguments - 2) * step,
            "{arguments}"
        );
    }
    // NULL literal arguments are ignored, as PostgreSQL ignores NULL values.
    same(
        "SELECT greatest(NULL, i4, NULL) AS v FROM vals",
        "SELECT i4 AS v FROM vals",
    );
    same(
        "SELECT least(i4, NULL::int4, i8) AS v FROM vals",
        "SELECT least(i4, i8) AS v FROM vals",
    );
    // A single argument is the result, whatever its type.
    same(
        "SELECT greatest(t) AS v FROM vals",
        "SELECT t AS v FROM vals",
    );
    // Only NULL arguments give a NULL of the common type (text without one).
    assert_eq!(
        result_types("SELECT greatest(NULL, NULL) AS v FROM vals")[0].data,
        ValueType::text(true).data
    );
    assert_eq!(
        result_types("SELECT least(NULL::int8, NULL) AS v FROM vals")[0].data,
        DataType::Int64
    );
}

#[test]
fn greatest_and_least_resolve_their_common_type_as_coalesce_does() {
    for (arguments, expected) in [
        ("i4, i4", DataType::Int32),
        ("i4, i8", DataType::Int64),
        ("i4, 3", DataType::Int32),
        ("i4, f8", DataType::Float64),
        ("i8, 1.5, i4", DataType::Numeric),
        ("f8, 1, NULL", DataType::Float64),
        ("d, d", DataType::Date),
    ] {
        for function in ["greatest", "least"] {
            let sql = format!("SELECT {function}({arguments}) AS v FROM vals");
            let coalesced = format!("SELECT coalesce({arguments}) AS v FROM vals");
            assert_eq!(result_types(&sql)[0].data, expected, "{sql}");
            assert_eq!(
                result_types(&sql)[0].data,
                result_types(&coalesced)[0].data,
                "{sql}"
            );
        }
    }
    // NULL only when every argument is.
    assert!(!result_types("SELECT greatest(id, 1) AS v FROM vals")[0].nullable);
    assert!(!result_types("SELECT least(i4, 1) AS v FROM vals")[0].nullable);
    assert!(result_types("SELECT least(i4, i8) AS v FROM vals")[0].nullable);
}

#[test]
fn greatest_and_least_compose_with_relational_clauses() {
    ok("SELECT id FROM vals WHERE greatest(i4, i8) > 2 AND least(f8, 1.5) < 1");
    ok("SELECT t, max(greatest(i4, i8)) AS m, sum(least(i4, 0)) AS s FROM vals GROUP BY t");
    ok("SELECT t, greatest(sum(i4), 0) AS m FROM vals GROUP BY t");
    ok("SELECT greatest(i4, i8) AS k FROM vals ORDER BY k DESC, id LIMIT 3");
    ok("SELECT greatest(i4, i8) AS k FROM vals ORDER BY least(i4, i8), id");
    ok("SELECT DISTINCT greatest(i4, i8) AS k FROM vals");
    // A parameter takes the type of the arguments beside it.
    ok("SELECT least($1, i8) AS k FROM vals");
    ok("SELECT t, count(*) FROM vals GROUP BY t HAVING max(greatest(i4, i8)) > 1");
}

#[test]
fn greatest_and_least_refuse_what_postgresql_refuses_or_the_ordering_lacks() {
    for sql in [
        "SELECT greatest(i4, t) AS v FROM vals",
        "SELECT least(d, i4) AS v FROM vals",
        "SELECT greatest(b, i8) AS v FROM vals",
    ] {
        let diagnostic = bad(sql);
        assert_eq!(
            diagnostic.code,
            SqlCode::TypeMismatch,
            "{sql}: {diagnostic:?}"
        );
    }
    // Types PostgreSQL orders that no ordering contract here covers are a
    // capability gap, not invalid SQL.
    for sql in [
        "SELECT greatest(t, 'a') AS v FROM vals",
        "SELECT least(b, nb) AS v FROM vals",
    ] {
        let diagnostic = bad(sql);
        assert_eq!(
            diagnostic.code,
            SqlCode::Unsupported,
            "{sql}: {diagnostic:?}"
        );
    }
}

#[test]
fn select_distinct_over_ungroupable_types_is_unsupported() {
    for sql in [
        "SELECT DISTINCT g FROM vals",
        "SELECT DISTINCT i4, g FROM vals",
    ] {
        let diagnostic = bad(sql);
        assert_eq!(
            diagnostic.code,
            SqlCode::Unsupported,
            "{sql}: {diagnostic:?}"
        );
        assert_eq!(
            diagnostic.subject,
            SqlSubject::Text("SELECT DISTINCT".into()),
            "{sql}: {diagnostic:?}"
        );
    }
    ok("SELECT DISTINCT i4, t, b FROM vals");
    // float8 keys group under PostgreSQL's float8 equality.
    ok("SELECT DISTINCT f8 FROM vals");
    ok("SELECT DISTINCT i4, coalesce(f8, 0) AS d FROM vals");
}

/// `SELECT <projection> AS v FROM wide` over a non-null int8 `id` and `n`
/// nullable int8 columns `c0` .. `c<n-1>`, compiled.
fn wide(n: usize, projection: &str) -> CompiledSql {
    let mut catalog = SqlCatalog::default();
    let mut columns = vec![SqlColumnSchema::new("id", ValueType::int64(false))];
    columns.extend((0..n).map(|k| SqlColumnSchema::new(format!("c{k}"), ValueType::int64(true))));
    let source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "wide",
            "wide",
            "wide:rows",
            columns,
            source_types,
        )])
        .unwrap();
    let sql = format!("SELECT {projection} AS v FROM wide");
    match compile(&sql, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:#?}"),
    }
}

/// The bound occurrence of the projected `v`.
fn projected(graph: &PlanGraph) -> &BoundExpression {
    let occurrence = graph
        .relations
        .iter()
        .flat_map(|relation| &relation.fields)
        .find_map(|field| match field.lineage {
            FieldLineage::Expression { occurrence } if field.field.name == "v" => Some(occurrence),
            _ => None,
        })
        .expect("the projected value");
    graph
        .expressions
        .iter()
        .find(|e| e.id == occurrence)
        .expect("a bound occurrence")
}

/// The source column names an occurrence reads, by the input fields' names.
fn column_names(graph: &PlanGraph) -> std::collections::BTreeMap<FieldId, &str> {
    graph
        .relations
        .iter()
        .flat_map(|relation| &relation.fields)
        .filter(|field| matches!(field.lineage, FieldLineage::Input { .. }))
        .map(|field| (field.field.id, field.field.name.as_str()))
        .collect()
}

/// COALESCE of any width is one `core:coalesce` over its arguments in
/// written order (PostgreSQL's evaluation order), with the arguments' type,
/// nullable only when every argument is; no CASE expresses it.
#[test]
fn coalesce_of_any_width_is_one_ordered_n_ary_call() {
    for n in [2, 3, 70, 127, 128, 1000] {
        let arguments: Vec<_> = (0..n).map(|k| format!("c{k}")).collect();
        let compiled = wide(n, &format!("COALESCE({})", arguments.join(", ")));
        let graph = compiled.plan.graph();
        let result = projected(graph);
        let BoundExprKind::Call {
            operation: Operation::Coalesce,
            overload,
            arguments: operands,
            ..
        } = &result.kind
        else {
            panic!("COALESCE of {n}: {:?}", result.kind);
        };
        assert_eq!(overload, "coalesce_value", "COALESCE of {n}");
        assert_eq!(result.value_type, ValueType::int64(true), "COALESCE of {n}");
        let names = column_names(graph);
        let read: Vec<_> = operands
            .iter()
            .map(|operand| {
                match &graph
                    .expressions
                    .iter()
                    .find(|e| e.id == *operand)
                    .unwrap()
                    .kind
                {
                    BoundExprKind::Field { field } => names[field],
                    other => panic!("COALESCE of {n}: operand {other:?}"),
                }
            })
            .collect();
        assert_eq!(read, arguments, "COALESCE of {n}: operand order");
        assert!(
            !graph.expressions.iter().any(|e| matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: Operation::CaseWhen,
                    ..
                }
            )),
            "COALESCE of {n} lowers to no CASE"
        );
    }
}

/// One non-null argument makes COALESCE non-null wherever it stands; NULL
/// constants are dropped, so one remaining argument is itself.
#[test]
fn coalesce_nullability_and_null_constants_follow_postgresql() {
    for projection in [
        "COALESCE(c0, id)",
        "COALESCE(id, c0, c1)",
        "COALESCE(c0, c1, id, NULL)",
    ] {
        let compiled = wide(2, projection);
        let result = projected(compiled.plan.graph());
        assert!(
            matches!(
                result.kind,
                BoundExprKind::Call {
                    operation: Operation::Coalesce,
                    ..
                }
            ),
            "{projection}: {:?}",
            result.kind
        );
        assert_eq!(result.value_type, ValueType::int64(false), "{projection}");
    }
    for projection in ["COALESCE(c0)", "COALESCE(NULL, c0, NULL)"] {
        let compiled = wide(1, projection);
        let graph = compiled.plan.graph();
        let result = projected(graph);
        let BoundExprKind::Field { field } = result.kind else {
            panic!("{projection}: {:?}", result.kind);
        };
        assert_eq!(column_names(graph)[&field], "c0", "{projection}");
    }
    // The frontend reads the same nullability: IS NOT DISTINCT FROM over two
    // operands that cannot be NULL is plain equality.
    for (projection, operation) in [
        ("COALESCE(c0, id) IS NOT DISTINCT FROM id", Operation::Equal),
        (
            "COALESCE(c0, c1) IS NOT DISTINCT FROM id",
            Operation::NotDistinct,
        ),
    ] {
        let compiled = wide(2, projection);
        let result = projected(compiled.plan.graph());
        assert!(
            matches!(&result.kind, BoundExprKind::Call { operation: bound, .. } if *bound == operation),
            "{projection}: {:?}",
            result.kind
        );
    }
}

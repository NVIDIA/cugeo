// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Constant int4/int8 values fold exactly. Arithmetic faults are deferred
//! to row demand, independently of PostgreSQL planning-time exceptions.
//! Strict NULLs, result widths and generic parameter metadata are preserved.
use cugeo_geometry_plan::{
    BoundExprKind, DataType, DiagnosticCode, FieldLineage, Literal, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits,
    SqlRelationSchema, SqlTypeKey,
};

fn catalog() -> SqlCatalog {
    let columns = vec![
        SqlColumnSchema::new("k", ValueType::int64(false)),
        SqlColumnSchema::new("x", ValueType::float64(true)),
    ];
    let types = cugeo_geometry_sql::SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "text"),
        geometry: SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations(["t", "e"].map(|name| {
            SqlRelationSchema::new(
                "public",
                name,
                format!("local:{name}"),
                format!("local:{name}:rows"),
                columns.clone(),
                types.clone(),
            )
        }))
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:?}"),
    }
}

/// PostgreSQL's data exceptions of constant integer arithmetic: the SQL code,
/// binder code and SQLSTATE of each.
type DataError = (SqlCode, DiagnosticCode, &'static str);
const DIVISION_BY_ZERO: DataError = (
    SqlCode::DivisionByZero,
    DiagnosticCode::DivisionByZero,
    "22012",
);
const OUT_OF_RANGE: DataError = (
    SqlCode::NumericValueOutOfRange,
    DiagnosticCode::NumericValueOutOfRange,
    "22003",
);

/// The reference planning exception is deferred until execution demands it.
fn deferred_error(sql: &str, catalog: &SqlCatalog, (code, binder, sqlstate): DataError) {
    assert_eq!(code.sqlstate(), Some(sqlstate));
    assert_eq!(format!("{code:?}"), format!("{binder:?}"));
    let plan = compiled(sql, catalog);
    assert!(
        !plan.plan.graph().result.fields.is_empty(),
        "{sql}: PostgreSQL {sqlstate}"
    );
}

fn result_literal(compiled: &CompiledSql, index: usize) -> Option<(Literal, ValueType)> {
    let graph = compiled.plan.graph();
    let mut field = graph.result.fields[index].id;
    loop {
        let lineage = &graph
            .relations
            .iter()
            .flat_map(|relation| &relation.fields)
            .find(|candidate| candidate.field.id == field)?
            .lineage;
        let FieldLineage::Expression { occurrence } = lineage else {
            return None;
        };
        let expression = graph
            .expressions
            .iter()
            .find(|candidate| candidate.id == *occurrence)?;
        match &expression.kind {
            BoundExprKind::Literal { value } => {
                return Some((value.clone(), expression.value_type.clone()));
            }
            BoundExprKind::Field { field: source } => field = *source,
            _ => return None,
        }
    }
}

#[test]
fn constant_division_errors_are_deferred_to_row_demand() {
    let catalog = catalog();
    for sql in [
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / 0 END AS v FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1::int8 / 0::int8 END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / 0::int8 END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1::int8 / 0 END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 2147483648 / 0 END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / (1 - 1) END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / (1 + -1) END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE (1 + 1) / 0 END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / (0 * 1) END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / (2 % 2) END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / (2 % 0) END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / NULLIF(0, 1) END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / COALESCE(0, 1) END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / (CASE WHEN true THEN 0 ELSE 1 END) END FROM t",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / (1 / 2) END FROM t",
        "SELECT k, CASE WHEN (NULL::int4 / 0) IS NULL THEN 1 / 0 ELSE k END FROM t",
        "SELECT k FROM t WHERE CASE WHEN k > 0 THEN true ELSE 1 / 0 > 0 END",
        "SELECT 1 / 0",
        "SELECT 1::int8 / 0::int8",
        "SELECT 1 / 0 FROM e",
        "SELECT 1 / 0 FROM t WHERE false",
        "SELECT 1 / 0 FROM t WHERE k < 0",
        "SELECT 1 / 0 FROM t LIMIT 0",
        "SELECT sum(1 / 0) FROM e",
        "SELECT k, CASE WHEN true THEN 1 / 0 ELSE k END FROM t",
        "SELECT k, CASE WHEN false THEN k ELSE 1 / 0 END FROM t",
        "SELECT k, CASE WHEN 1 / 0 = 0 THEN k ELSE 0 END FROM t",
        "SELECT k FROM t WHERE 1 / 0 = 0 AND false",
        "SELECT k, COALESCE(k, 1 / 0) FROM t",
        "SELECT k, COALESCE(NULL::int4, 1 / 0) FROM t",
        "SELECT k, COALESCE(k::float8, 1 / 0::float8) FROM t",
    ] {
        deferred_error(sql, &catalog, DIVISION_BY_ZERO);
    }
}

#[test]
fn integer_bounds_and_exact_values_follow_result_width() {
    let catalog = catalog();
    for (sql, expected) in [
        ("SELECT (-2147483648)::int4 / -1", OUT_OF_RANGE),
        ("SELECT -2147483648 / -1", OUT_OF_RANGE),
        ("SELECT -9223372036854775808 / -1", OUT_OF_RANGE),
        ("SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / ((-2147483648)::int4 - 1) END FROM t", OUT_OF_RANGE),
        ("SELECT k, CASE WHEN k > 0 THEN k ELSE 1 / (2147483647 - -1) END FROM t", OUT_OF_RANGE),
        ("SELECT k, CASE WHEN k > 0 THEN k ELSE 1::int8 / ((-9223372036854775807)::int8 - 2) END FROM t", OUT_OF_RANGE),
        ("SELECT k, CASE WHEN k > 0 THEN k ELSE (2147483647 + 1) / 1 END FROM t", OUT_OF_RANGE),
        ("SELECT NULL::int4 / (2147483647 + 1)", OUT_OF_RANGE),
        ("SELECT NULL::int4 / ((-2147483648)::int4 - 1)", OUT_OF_RANGE),
        ("SELECT NULL::int4 / (1 / 0)", DIVISION_BY_ZERO),
        ("SELECT NULL::int4 / (2 % 0)", DIVISION_BY_ZERO),
        ("SELECT NULL::int4 / (1 / (1 / 2))", DIVISION_BY_ZERO),
        ("SELECT NULL::int4 / (2147483647 + (1 + 0))", OUT_OF_RANGE),
    ] {
        deferred_error(sql, &catalog, expected);
    }
    for (sql, expected, data) in [
        ("SELECT 7 / 2", Literal::Int32(3), DataType::Int32),
        ("SELECT -7 / 2", Literal::Int32(-3), DataType::Int32),
        ("SELECT 7 / -2", Literal::Int32(-3), DataType::Int32),
        ("SELECT -7 / -2", Literal::Int32(3), DataType::Int32),
        ("SELECT 1 / (1 + 1)", Literal::Int32(0), DataType::Int32),
        ("SELECT 8 / (2 * 1)", Literal::Int32(4), DataType::Int32),
        ("SELECT 7 / (5 % 2)", Literal::Int32(7), DataType::Int32),
        (
            "SELECT 8 / NULLIF(2, 0)",
            Literal::Int32(4),
            DataType::Int32,
        ),
        (
            "SELECT 8 / COALESCE(NULL::int4, 2)",
            Literal::Int32(4),
            DataType::Int32,
        ),
        (
            "SELECT 8 / (CASE WHEN true THEN 2 ELSE 0 END)",
            Literal::Int32(4),
            DataType::Int32,
        ),
        (
            "SELECT 8 / (CASE WHEN 1 + 1 = 2 THEN 2 ELSE 0 END)",
            Literal::Int32(4),
            DataType::Int32,
        ),
        (
            "SELECT 7::int8 / 2::int8",
            Literal::Int64(3),
            DataType::Int64,
        ),
        (
            "SELECT 2147483648 / 2",
            Literal::Int64(1073741824),
            DataType::Int64,
        ),
        ("SELECT 1 / 2::int8", Literal::Int64(0), DataType::Int64),
        (
            "SELECT 1::int8 / (1::int8 + 1::int8)",
            Literal::Int64(0),
            DataType::Int64,
        ),
        (
            "SELECT 1::int8 / (2147483647::int8 + 1)",
            Literal::Int64(0),
            DataType::Int64,
        ),
        (
            "SELECT (-2147483648)::int4 / (-1)::int8",
            Literal::Int64(2147483648),
            DataType::Int64,
        ),
        (
            "SELECT 9223372036854775807::int8 / -1",
            Literal::Int64(-9223372036854775807),
            DataType::Int64,
        ),
    ] {
        let result = compiled(sql, &catalog);
        assert_eq!(
            result.plan.graph().result.fields[0].value_type.data,
            data,
            "{sql}"
        );
        assert_eq!(
            result_literal(&result, 0).map(|(value, _)| value),
            Some(expected),
            "{sql}"
        );
    }
}

#[test]
fn constant_integer_faults_remain_executable() {
    let catalog = catalog();
    for (sql, expected) in [
        ("SELECT 2147483647 + 1", OUT_OF_RANGE),
        ("SELECT 5 % 0", DIVISION_BY_ZERO),
        ("SELECT 2147483647 * 2", OUT_OF_RANGE),
        ("SELECT (-9223372036854775807)::int8 - 2", OUT_OF_RANGE),
    ] {
        deferred_error(sql, &catalog, expected);
    }
}

#[test]
fn strict_nulls_and_constant_conditions_preserve_demand() {
    let catalog = catalog();
    for (sql, data) in [
        ("SELECT NULL::int4 / 0", DataType::Int32),
        ("SELECT 1 / NULL::int4", DataType::Int32),
        ("SELECT NULL / 0", DataType::Int32),
        ("SELECT NULL::int8 / 0", DataType::Int64),
        ("SELECT 1 / NULL::int8", DataType::Int64),
        ("SELECT k / NULL::int8 FROM t", DataType::Int64),
    ] {
        let result = compiled(sql, &catalog);
        assert_eq!(
            result.plan.graph().result.fields[0].value_type.data,
            data,
            "{sql}"
        );
        assert!(
            result.plan.graph().result.fields[0].value_type.nullable,
            "{sql}"
        );
        assert_eq!(
            result_literal(&result, 0),
            Some((
                Literal::Null,
                ValueType {
                    data,
                    nullable: true
                }
            )),
            "{sql}"
        );
    }
    for (sql, data) in [
        ("SELECT k, 1 / NULLIF(0, 0) AS v FROM t", DataType::Int32),
        ("SELECT k, k / NULLIF(0, 0) AS v FROM t", DataType::Int64),
    ] {
        let result = compiled(sql, &catalog);
        assert_eq!(
            result.plan.graph().result.fields[1].value_type.data,
            data,
            "{sql}"
        );
        assert!(
            result.plan.graph().result.fields[1].value_type.nullable,
            "{sql}"
        );
    }
    for sql in [
        "SELECT k, CASE WHEN true THEN k ELSE 1 / 0 END FROM t",
        "SELECT k, CASE WHEN false THEN 1 / 0 ELSE k END FROM t",
        "SELECT k, CASE WHEN NULL::bool THEN 1 / 0 ELSE k END FROM t",
        "SELECT k, CASE WHEN 1 = 1 THEN k ELSE 1 / 0 END FROM t",
        "SELECT k, CASE WHEN 1::int8 = 2::int8 THEN 1 / 0 ELSE k END FROM t",
        "SELECT k FROM t WHERE false AND 1 / 0 > 0",
        "SELECT k FROM t WHERE true OR 1 / 0 > 0",
        "SELECT k, CASE WHEN k > 0 THEN k WHEN true THEN 1 ELSE 1 / 0 END FROM t",
        "SELECT k, CASE WHEN (NULL::int4 / 0) IS NULL THEN k ELSE 1 / 0 END FROM t",
        "SELECT k, CASE WHEN true THEN k ELSE NULL::int4 / (2147483647 + 1) END FROM t",
        "SELECT k, CASE WHEN true THEN k ELSE NULL::int4 / (1 / (1 / 2)) END FROM t",
        "SELECT k, CASE WHEN true THEN k ELSE NULL::int4 / (2147483647 + (1 + 0)) END FROM t",
        "SELECT 1 / (k - k) FROM t WHERE false",
        "SELECT 1 / (NULL::int4 - k) FROM t WHERE false",
        "SELECT 1 / (0 * k) FROM t WHERE false",
        "SELECT k, COALESCE(k, 1, 1 / 0) FROM t",
        "SELECT k, COALESCE(1, 1 / 0) FROM t",
        "SELECT k, COALESCE(NULL::int4, k, 2, 1 / 0) FROM t",
        "SELECT k, COALESCE(k::float8, 1::float8, 1 / 0::float8) FROM t",
        "SELECT k, COALESCE(floor(2::float8), 1 / 0::float8) FROM t",
    ] {
        compiled(sql, &catalog);
    }
}

#[test]
fn generic_parameters_are_not_folding_constants() {
    for declared in [false, true] {
        let mut catalog = catalog();
        if declared {
            catalog.parameters.insert(1, ValueType::boolean(true));
            catalog
                .parameter_types
                .insert(1, SqlTypeKey::new("pg_catalog", "bool"));
        }
        for sql in [
            "SELECT k, CASE WHEN $1 THEN k ELSE 1 / 0 END FROM t",
            "SELECT k, CASE WHEN $1 THEN k ELSE 1 / 0 END FROM e",
            "SELECT k, CASE WHEN $1 THEN k ELSE 1 / 0 END FROM t LIMIT 0",
        ] {
            deferred_error(sql, &catalog, DIVISION_BY_ZERO);
        }
        for sql in [
            "SELECT k, CASE WHEN $1 OR 2 > 1 THEN k ELSE 1 / 0 END FROM t",
            "SELECT k, CASE WHEN $1 AND 2 < 1 THEN 1 / 0 ELSE k END FROM t",
        ] {
            compiled(sql, &catalog);
        }
    }
    let mut catalog = catalog();
    catalog.parameters.insert(1, ValueType::int32(true));
    catalog
        .parameter_types
        .insert(1, SqlTypeKey::new("pg_catalog", "int4"));
    compiled("SELECT 1 / $1 FROM t", &catalog);
    compiled("SELECT $1 / 0 FROM t", &catalog);
    compiled(
        "SELECT k, CASE WHEN k > 0 THEN k ELSE $1 / 0 END FROM t",
        &catalog,
    );
    deferred_error(
        "SELECT k, CASE WHEN $1 > 0 THEN k ELSE 1 / 0 END FROM t",
        &catalog,
        DIVISION_BY_ZERO,
    );
    let mut catalog = self::catalog();
    catalog.parameters.insert(1, ValueType::int64(true));
    catalog
        .parameter_types
        .insert(1, SqlTypeKey::new("pg_catalog", "int8"));
    deferred_error(
        "SELECT k, CASE WHEN k > $1 THEN k ELSE 1 / 0 END FROM t",
        &catalog,
        DIVISION_BY_ZERO,
    );
    for sql in [
        "SELECT k, k / 0 AS v FROM t",
        "SELECT k, k / 0 AS v FROM t WHERE k < 0",
        "SELECT k, CASE WHEN k > 0 THEN k ELSE k / 0 END AS v FROM t",
        "SELECT k, 1 / $1 AS v FROM t",
    ] {
        compiled(sql, &catalog);
    }
}

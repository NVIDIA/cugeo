// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL operator resolution of binary `+ - * / %` over the SpatialBench
//! schema: int4/int8 arithmetic keeps the wider integer type, an integer
//! beside a numeric is cast to numeric exactly, numeric results carry
//! PostgreSQL's scales, and a float8 operand makes the operator float8
//! whatever the other operand's syntax (a column, a constant or a scalar
//! subquery).
//!
//! Owns: the overloads, operand conversions and result types the frontend
//! binds. Does not own: the overload table (cugeo_geometry_plan::arithmetic, unit
//! tested there) or evaluation (the native exact arithmetic tests).

use cugeo_geometry_plan::{catalog::Operation, BoundExprKind, CanonicalPlan, DataType, Literal};
use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

fn plan(sql: &str) -> CanonicalPlan {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    match compile(sql, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan,
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            panic!("{sql}: {diagnostic:?}")
        }
    }
}

/// (overload, operand types, result type) of every call of `operation`.
fn calls(plan: &CanonicalPlan, operation: Operation) -> Vec<(String, Vec<DataType>, DataType)> {
    let graph = plan.graph();
    graph
        .expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: op,
                overload,
                arguments,
                ..
            } if *op == operation => Some((
                overload.clone(),
                arguments
                    .iter()
                    .map(|a| graph.expressions[a.0 as usize].value_type.data.clone())
                    .collect(),
                expression.value_type.data.clone(),
            )),
            _ => None,
        })
        .collect()
}

fn decimal(precision: u8, scale: u8) -> DataType {
    DataType::Decimal { precision, scale }
}

const FARE: DataType = DataType::Decimal {
    precision: 15,
    scale: 5,
};

fn expect(
    sql: &str,
    operation: Operation,
    overload: &str,
    operands: &[DataType],
    result: DataType,
) {
    let found = calls(&plan(sql), operation);
    assert!(
        found.contains(&(overload.to_owned(), operands.to_vec(), result.clone())),
        "{sql}: {found:?}"
    );
}

#[test]
fn integer_and_decimal_results_follow_postgresql() {
    let int8 = DataType::Int64;
    expect(
        "SELECT t.t_tripkey * t.t_custkey + t.t_driverkey AS v FROM trip t",
        Operation::Multiply,
        "int64_int64",
        &[int8.clone(), int8.clone()],
        int8.clone(),
    );
    expect(
        "SELECT COUNT(*) + (SELECT COUNT(*) FROM zone z) AS n FROM trip t",
        Operation::Add,
        "int64_int64",
        &[int8.clone(), int8.clone()],
        int8.clone(),
    );
    expect(
        "SELECT t.t_fare * t.t_tip AS p FROM trip t",
        Operation::Multiply,
        "decimal_decimal",
        &[FARE, FARE],
        decimal(30, 10),
    );
    expect(
        "SELECT MIN(t.t_fare) + 20 AS m FROM trip t",
        Operation::Add,
        "decimal_decimal",
        &[FARE, decimal(2, 0)],
        decimal(16, 5),
    );
    expect(
        "SELECT t.t_totalamount - t.t_fare AS r FROM trip t",
        Operation::Subtract,
        "decimal_decimal",
        &[FARE, FARE],
        decimal(16, 5),
    );
}

/// An int4 constant beside an int8 operand is the int8 constant, as
/// PostgreSQL folds the cast; an int8 column beside a numeric is cast to
/// Decimal(19,0) exactly.
#[test]
fn integer_operands_are_promoted_exactly() {
    let bound = plan("SELECT t.t_tripkey FROM trip t WHERE t.t_tripkey % 1000 = 0");
    let graph = bound.graph();
    let divisor = graph
        .expressions
        .iter()
        .find_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: Operation::Modulo,
                arguments,
                ..
            } => Some(&graph.expressions[arguments[1].0 as usize].kind),
            _ => None,
        });
    assert!(
        matches!(
            divisor,
            Some(BoundExprKind::Literal {
                value: Literal::Int64(1000),
                ..
            })
        ),
        "{divisor:?}"
    );
    let bound = plan("SELECT t.t_fare / t.t_custkey AS q, t.t_fare % t.t_custkey AS m FROM trip t");
    let casts = calls(&bound, Operation::ToDecimal);
    assert!(
        !casts.is_empty()
            && casts.iter().all(|cast| *cast
                == (
                    "integer_to_decimal".to_owned(),
                    vec![DataType::Int64],
                    decimal(19, 0)
                )),
        "{casts:?}"
    );
    assert!(calls(&bound, Operation::Divide).contains(&(
        "numeric_numeric".to_owned(),
        vec![FARE, decimal(19, 0)],
        DataType::Numeric
    )));
    assert!(calls(&bound, Operation::Modulo).contains(&(
        "decimal_decimal".to_owned(),
        vec![FARE, decimal(19, 0)],
        decimal(15, 5)
    )));
}

/// AVG over int4/int8 is numeric, also inside a scalar subquery, and a
/// numeric average is an operand of `%`, `/` and `+`.
#[test]
fn integer_averages_are_numeric_operands() {
    expect(
        "SELECT t.t_custkey AS c, AVG(t.t_fare) % 7 AS m FROM trip t GROUP BY t.t_custkey",
        Operation::Modulo,
        "numeric_numeric",
        &[DataType::Numeric, decimal(1, 0)],
        DataType::Numeric,
    );
    expect(
        "SELECT t.t_custkey % 10 AS b, AVG(t.t_tripkey) / 3 AS q FROM trip t GROUP BY t.t_custkey % 10",
        Operation::Divide,
        "numeric_numeric",
        &[DataType::Numeric, decimal(1, 0)],
        DataType::Numeric,
    );
    let bound = plan(
        "SELECT COUNT(*) AS n FROM trip t WHERE t.t_tripkey > (SELECT AVG(u.t_tripkey) FROM trip u)",
    );
    assert!(
        calls(&bound, Operation::ToNumeric)
            .iter()
            .any(|(_, operands, _)| operands == &[DataType::Int64]),
        "{:?}",
        calls(&bound, Operation::ToNumeric)
    );
}

/// A float8 operand makes `+ - *` float8 arithmetic: a scalar subquery's
/// numeric average and an integer column are cast to float8.
#[test]
fn float8_beside_any_numeric_operand_is_float8_arithmetic() {
    let points = "WITH s AS (SELECT t.t_tripkey AS k, t.t_fare AS f, \
                  ST_GeomFromWKB(t.t_pickuploc) AS g FROM trip t)";
    for sql in [
        format!("{points} SELECT ST_X(s.g) - (SELECT AVG(u.f) FROM s u) AS d FROM s"),
        format!("{points} SELECT (SELECT AVG(u.k) FROM s u) + ST_Y(s.g) AS d FROM s"),
        format!("{points} SELECT ST_X(s.g) + s.k AS d FROM s"),
        format!("{points} SELECT ST_X(s.g) * s.k AS d FROM s"),
        format!("{points} SELECT s.f * ST_X(s.g) AS d FROM s"),
        format!("{points} SELECT ST_X(s.g) * (SELECT AVG(u.k) FROM s u) AS d FROM s"),
    ] {
        let bound = plan(&sql);
        let arithmetic: Vec<_> = [Operation::Add, Operation::Subtract, Operation::Multiply]
            .into_iter()
            .flat_map(|operation| calls(&bound, operation))
            .collect();
        assert!(
            arithmetic.iter().any(|(_, operands, result)| operands
                == &[DataType::Float64, DataType::Float64]
                && *result == DataType::Float64),
            "{sql}: {arithmetic:?}"
        );
        assert!(
            !calls(&bound, Operation::ToFloat64).is_empty(),
            "{sql}: no float8 cast"
        );
    }
}

/// A CASE whose WHEN tests a divisor for zero keeps an integer or numeric
/// ELSE division exact: PostgreSQL divides in the operands' type (int8 `/`
/// truncates) and only then converts the CASE value to float8.
#[test]
fn zero_guarded_case_division_keeps_the_operand_type() {
    for (sql, result) in [
        (
            "SELECT CASE WHEN t.t_custkey = 0 THEN CAST(0 AS float8) \
             ELSE t.t_tripkey / t.t_custkey END AS q FROM trip t",
            DataType::Int64,
        ),
        (
            "SELECT CASE WHEN t.t_tip = 0 THEN CAST(0 AS float8) \
             ELSE t.t_fare / t.t_tip END AS q FROM trip t",
            DataType::Numeric,
        ),
    ] {
        let divisions = calls(&plan(sql), Operation::Divide);
        assert!(
            !divisions.is_empty() && divisions.iter().all(|(_, _, ty)| *ty == result),
            "{sql}: {divisions:?}"
        );
        assert!(
            calls(&plan(sql), Operation::NullIf).is_empty(),
            "{sql}: the divisor is not rewritten"
        );
    }
}

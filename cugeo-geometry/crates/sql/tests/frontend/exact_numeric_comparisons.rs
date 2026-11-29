// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Comparisons of an unconstrained Numeric (`avg` over an exact argument)
//! with a declared Decimal, under PostgreSQL's numeric promotion: both are
//! numeric, so `=`, `<`, `<=`, `>`, `>=` compare exact values with the
//! catalog's `numeric` overload. A typed Float64 peer selects the admitted Numeric-to-float8
//! conversion; incompatible PostgreSQL categories retain type mismatches.

use cugeo_geometry_plan::{catalog::Operation, BoundExprKind, CanonicalPlan, DataType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlLimits, SqlRelationSchema,
};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

fn plan(sql: &str) -> CanonicalPlan {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan,
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            panic!("{sql}: {diagnostic:?}")
        }
    }
}

fn refusal(sql: &str) -> SqlCode {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(_) => panic!("{sql}: compiled"),
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic.code
        }
    }
}

/// (operation, overload, operand types) of every comparison in the plan.
fn comparisons(plan: &CanonicalPlan) -> Vec<(Operation, String, Vec<DataType>)> {
    let graph = plan.graph();
    graph
        .expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation:
                    operation @ (Operation::Equal | Operation::LessThan | Operation::LessEqual),
                overload,
                arguments,
                ..
            } => Some((
                *operation,
                overload.clone(),
                arguments
                    .iter()
                    .map(|a| graph.expressions[a.0 as usize].value_type.data.clone())
                    .collect(),
            )),
            _ => None,
        })
        .collect()
}

const FARE: DataType = DataType::Decimal {
    precision: 15,
    scale: 5,
};

const POINTS: &str = "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, \
     ST_GeomFromWKB(t.t_pickuploc) AS g FROM trip t)";

/// A Decimal column against a scalar subquery's average, in every
/// direction and operator: one exact `numeric` comparison (`a > b` is
/// `b < a`, `a >= b` is `b <= a`).
#[test]
fn decimal_compares_with_a_numeric_average() {
    let average = "(SELECT AVG(u.f) FROM s u)";
    for (predicate, operation, operands) in [
        (
            format!("s.f > {average}"),
            Operation::LessThan,
            [DataType::Numeric, FARE],
        ),
        (
            format!("s.f < {average}"),
            Operation::LessThan,
            [FARE, DataType::Numeric],
        ),
        (
            format!("{average} <= s.f"),
            Operation::LessEqual,
            [DataType::Numeric, FARE],
        ),
        (
            format!("s.f >= {average}"),
            Operation::LessEqual,
            [DataType::Numeric, FARE],
        ),
        (
            format!("s.f = {average}"),
            Operation::Equal,
            [FARE, DataType::Numeric],
        ),
    ] {
        let sql = format!("{POINTS} SELECT COUNT(*) AS n FROM s WHERE {predicate} AND s.c < 5000");
        let found = comparisons(&plan(&sql));
        assert!(
            found.contains(&(operation, "numeric".to_owned(), operands.to_vec())),
            "{sql}: {found:?}"
        );
    }
}

/// The SpatialBench-shaped repro: a spatial join filtered by a Decimal above
/// the scalar subquery's average compiles.
#[test]
fn spatial_join_filtered_above_the_average_compiles() {
    let sql = format!(
        "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n, SUM(s.f) AS fares FROM s JOIN zone z \
         ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) \
         WHERE s.f > (SELECT AVG(u.f) FROM s u) AND s.c < 5000 \
         GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50"
    );
    let found = comparisons(&plan(&sql));
    assert!(found.contains(&(
        Operation::LessThan,
        "numeric".to_owned(),
        vec![DataType::Numeric, FARE]
    )));
}

/// A grouped average against integer and decimal constants: the constants
/// become exact decimals, the comparison is `numeric`.
#[test]
fn numeric_average_compares_with_exact_constants() {
    for literal in ["10", "12.5", "-3"] {
        let sql = format!(
            "SELECT t.t_custkey AS c, AVG(t.t_fare) AS a FROM trip t GROUP BY t.t_custkey \
             HAVING AVG(t.t_fare) > {literal} ORDER BY c LIMIT 5"
        );
        let found = comparisons(&plan(&sql));
        assert!(
            found.iter().any(
                |(operation, overload, operands)| *operation == Operation::LessThan
                    && overload == "numeric"
                    && operands.contains(&DataType::Numeric)
                    && operands
                        .iter()
                        .any(|data| matches!(data, DataType::Decimal { .. }))
            ),
            "{sql}: {found:?}"
        );
    }
    // Decimal-only comparisons keep the `decimal` overload.
    let found = comparisons(&plan(
        "SELECT COUNT(*) AS n FROM trip t WHERE t.t_fare > t.t_tip",
    ));
    assert_eq!(
        found,
        vec![(Operation::LessThan, "decimal".to_owned(), vec![FARE, FARE])]
    );
}

/// float8 against numeric is PostgreSQL's float8 comparison, but no catalog
/// conversion takes Numeric to float8: unsupported, not a mismatch. Text
/// against numeric has no PostgreSQL operator: a type mismatch.
#[test]
fn numeric_comparisons_outside_the_catalog_are_refused() {
    assert_eq!(
        refusal(
            "SELECT COUNT(*) AS n FROM trip t, customer c WHERE c.c_name > \
             (SELECT AVG(u.t_fare) FROM trip u)"
        ),
        SqlCode::TypeMismatch
    );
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

/// PostgreSQL compares int4/int8 with an exact numeric as numeric (an exact
/// cast), and an exact numeric with float8 as float8 (numeric_float8).
#[test]
fn integers_and_float8_compare_with_exact_numerics_after_promotion() {
    for sql in [
        "SELECT COUNT(*) AS n FROM trip t WHERE t.t_tripkey > t.t_fare".to_owned(),
        "SELECT COUNT(*) AS n FROM trip t WHERE t.t_custkey > (SELECT AVG(u.t_fare) FROM trip u)"
            .to_owned(),
        format!("{POINTS} SELECT COUNT(*) AS n FROM s WHERE s.k = s.f"),
    ] {
        let bound = plan(&sql);
        let promoted = calls(&bound, Operation::ToNumeric);
        assert_eq!(promoted.len(), 1, "{sql}");
        assert_eq!(promoted[0].0, "integer_to_numeric", "{sql}");
        assert_eq!(promoted[0].2, DataType::Numeric, "{sql}");
        let compared = comparisons(&bound);
        assert!(
            compared
                .iter()
                .any(|(_, overload, types)| overload == "numeric"
                    && types.contains(&DataType::Numeric)),
            "{sql}: {compared:?}"
        );
    }
    // An integer constant is an exact numeric constant, not a conversion.
    let bound = plan("SELECT COUNT(*) AS n FROM trip t WHERE t.t_custkey < 2.5");
    assert_eq!(calls(&bound, Operation::ToNumeric).len(), 1);
    for sql in [
        format!("{POINTS} SELECT COUNT(*) AS n FROM s WHERE ST_X(s.g) > (SELECT AVG(u.f) FROM s u)"),
        format!("{POINTS} SELECT COUNT(*) AS n FROM s, (SELECT AVG(u.f) AS m FROM s u) a WHERE ST_Y(s.g) <= a.m"),
    ] {
        let bound = plan(&sql);
        let converted = calls(&bound, Operation::ToFloat64);
        assert!(
            converted
                .iter()
                .any(|(_, types, result)| types == &[DataType::Numeric]
                    && *result == DataType::Float64),
            "{sql}: {converted:?}"
        );
    }
}

/// int4/int8 `/` and `%` keep the integer type (int4 with int8 widens);
/// numeric `%` over Decimals has the larger scale and the smaller integer
/// part, and an integer or numeric constant operand is an exact constant.
#[test]
fn exact_division_and_remainder_bind_postgresql_overloads() {
    let int8 = || DataType::Int64;
    for (sql, operation, overload, operands, result) in [
        (
            "SELECT t.t_tripkey % 7 AS m FROM trip t",
            Operation::Modulo,
            "int64_int64",
            vec![int8(), int8()],
            int8(),
        ),
        (
            "SELECT t.t_tripkey FROM trip t WHERE t.t_custkey / t.t_tripkey = 0",
            Operation::Divide,
            "int64_int64",
            vec![int8(), int8()],
            int8(),
        ),
        (
            "SELECT t.t_fare % 3 AS m FROM trip t",
            Operation::Modulo,
            "decimal_decimal",
            vec![
                FARE,
                DataType::Decimal {
                    precision: 1,
                    scale: 0,
                },
            ],
            DataType::Decimal {
                precision: 6,
                scale: 5,
            },
        ),
        (
            "SELECT t.t_tripkey FROM trip t WHERE t.t_fare % 2.5 > t.t_distance % t.t_fare",
            Operation::Modulo,
            "decimal_decimal",
            vec![
                FARE,
                DataType::Decimal {
                    precision: 2,
                    scale: 1,
                },
            ],
            DataType::Decimal {
                precision: 6,
                scale: 5,
            },
        ),
    ] {
        let found = calls(&plan(sql), operation);
        assert!(
            found.contains(&(overload.to_owned(), operands.clone(), result.clone())),
            "{sql}: {found:?}"
        );
    }
}

#[test]
fn division_and_remainder_outside_the_overloads() {
    // Invalid in PostgreSQL: no float8 or text `%` operator exists.
    for sql in [
        format!("{POINTS} SELECT COUNT(*) AS n FROM s WHERE ST_X(s.g) % 2 > 1"),
        "SELECT COUNT(*) AS n FROM zone z WHERE z.z_name % 2 = 1".to_owned(),
    ] {
        assert_eq!(refusal(&sql), SqlCode::TypeMismatch, "{sql}");
    }
}

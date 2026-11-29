// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{catalog::Operation, BoundExprKind, DiagnosticCode, Literal, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = ([
                SqlColumnSchema::new("k", ValueType::int64(false)),
                SqlColumnSchema::new("x", ValueType::float64(true)),
            ])
            .into_iter()
            .collect();
            let source_types = cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .columns(&columns);
            SqlRelationSchema::new(
                "public",
                "t",
                "local:t",
                "local:t:rows",
                columns,
                source_types,
            )
        }])
        .unwrap();
    catalog
}

/// The Float64 literals of the compiled plan, and whether any float8
/// arithmetic call is left.
fn folded(sql: &str) -> (Vec<Option<f64>>, bool) {
    let compiled = match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        CompileOutcome::NeedsBindings(d) | CompileOutcome::Invalid(d) => {
            panic!("{sql}: {:?} {}", d.code, d.detail)
        }
    };
    let graph = compiled.plan.graph();
    let mut literals = Vec::new();
    let mut arithmetic = false;
    for expression in &graph.expressions {
        match &expression.kind {
            BoundExprKind::Literal {
                value: Literal::Float64(bits),
            } => literals.push(Some(f64::from_bits(*bits))),
            BoundExprKind::Literal {
                value: Literal::Null,
            } if expression.value_type == ValueType::float64(true) => literals.push(None),
            BoundExprKind::Call {
                operation:
                    Operation::Add
                    | Operation::Subtract
                    | Operation::Multiply
                    | Operation::Divide
                    | Operation::NullIf,
                ..
            } => arithmetic = true,
            _ => {}
        }
    }
    (literals, arithmetic)
}

/// PostgreSQL's data exceptions of constant float8 arithmetic: the SQL code,
/// binder code and SQLSTATE of each.
const DIVISION_BY_ZERO: (SqlCode, DiagnosticCode, &str) = (
    SqlCode::DivisionByZero,
    DiagnosticCode::DivisionByZero,
    "22012",
);
const OUT_OF_RANGE: (SqlCode, DiagnosticCode, &str) = (
    SqlCode::NumericValueOutOfRange,
    DiagnosticCode::NumericValueOutOfRange,
    "22003",
);

/// PostgreSQL's recorded planning error differs from cuGeo's deferred body.
/// Returns whether arithmetic remains in the executable plan.
fn assert_deferred(sql: &str, reference: (SqlCode, DiagnosticCode, &str)) -> bool {
    assert_deferred_with_catalog(sql, &catalog(), reference)
}

fn assert_deferred_with_catalog(
    sql: &str,
    catalog: &SqlCatalog,
    (code, binder, sqlstate): (SqlCode, DiagnosticCode, &str),
) -> bool {
    assert_eq!(code.sqlstate(), Some(sqlstate));
    assert_eq!(format!("{code:?}"), format!("{binder:?}"));
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan.graph().expressions.iter().any(|e| {
            matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: Operation::Add
                        | Operation::Subtract
                        | Operation::Multiply
                        | Operation::Divide
                        | Operation::Modulo,
                    ..
                }
            )
        }),
        other => panic!("{sql}: expected deferred arithmetic, PostgreSQL {sqlstate}; {other:?}"),
    }
}

#[test]
fn parameter_conditions_defer_constant_errors() {
    for declared in [false, true] {
        let mut catalog = catalog();
        let mut empty = catalog.tables[0].clone();
        empty.name = "e".into();
        empty.declaration.name = "local:e".into();
        empty.declaration.row_domain = "local:e:rows".into();
        catalog.tables.push(empty);
        if declared {
            catalog.parameters.insert(1, ValueType::boolean(true));
            catalog
                .parameter_types
                .insert(1, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bool"));
        }
        for sql in [
            "SELECT k, CASE WHEN $1 THEN x ELSE 1::float8 / 0::float8 END AS v FROM t ORDER BY k",
            "SELECT k, CASE WHEN $1 THEN x ELSE 1::float8 / 0::float8 END AS v FROM e ORDER BY k",
            "SELECT k, CASE WHEN $1 THEN x ELSE 1::float8 / 0::float8 END AS v FROM t ORDER BY k LIMIT 0",
            "SELECT k FROM t WHERE $1 AND 1::float8 / 0::float8 > 0::float8 ORDER BY k",
            "SELECT k FROM t WHERE $1 OR 1::float8 / 0::float8 > 0::float8 ORDER BY k",
        ] {
            assert_deferred_with_catalog(sql, &catalog, DIVISION_BY_ZERO);
        }
    }
}

const OVERFLOW: &str = "1.7e308::float8 + 1.7e308::float8";

fn check_decimal_exponents(expression: impl Fn(&str) -> String) {
    for exponent in [
        "-9223372036854775808",
        "9223372036854775807",
        "-9223372036854775809",
        "9223372036854775808",
        "-1001",
        "1001",
    ] {
        for mantissa in ["1", "0"] {
            let sql = format!("SELECT {}", expression(&format!("{mantissa}e{exponent}")));
            assert!(
                matches!(
                    compile(&sql, &catalog(), &SqlLimits::default()),
                    CompileOutcome::Invalid(d) if d.code == SqlCode::Unsupported
                ),
                "{sql}"
            );
        }
    }
    for literal in ["0e-1000", "0e1000", "25e-3", "1.5e2", "1e-39", "1e39"] {
        let sql = format!("SELECT {}", expression(literal));
        assert!(
            matches!(
                compile(&sql, &catalog(), &SqlLimits::default()),
                CompileOutcome::Compiled(_)
            ),
            "{sql}"
        );
    }
}

#[test]
fn arithmetic_decimal_exponents_are_bounded_without_panicking() {
    check_decimal_exponents(|literal| format!("1::float8 + {literal}"));
}

#[test]
fn nullif_decimal_exponents_are_bounded_without_panicking() {
    check_decimal_exponents(|literal| format!("NULLIF(1::float8, {literal})"));
}

#[test]
fn constant_arithmetic_folds_to_its_float8_value() {
    for (expression, value) in [
        ("1.5::float8 + 2.25::float8", Some(3.75)),
        ("1.5::float8 * 2.25::float8", Some(3.375)),
        ("-0.0::float8 * 2::float8", Some(-0.0)),
        ("'Infinity'::float8 * 0::float8", Some(f64::NAN)),
        ("'NaN'::float8 * 0::float8", Some(f64::NAN)),
        ("1e-300::float8 * 1e-20::float8", Some(1e-320)),
        ("1.5::float8 - 2.25::float8", Some(-0.75)),
        ("1::float8 / 3::float8", Some(1.0 / 3.0)),
        ("0.1::float8 + 0.2::float8", Some(0.1 + 0.2)),
        ("NULLIF(2::float8, 2::float8)", None),
        ("NULLIF(-0.0::float8, 0::float8)", None),
        ("NULLIF(3::float8, 0::float8)", Some(3.0)),
        ("'NaN'::float8 + 1::float8", Some(f64::NAN)),
        ("'Infinity'::float8 + 1::float8", Some(f64::INFINITY)),
        ("'Infinity'::float8 - 'Infinity'::float8", Some(f64::NAN)),
        ("1::float8 / 'Infinity'::float8", Some(0.0)),
        ("0::float8 / 1e300::float8", Some(0.0)),
        ("'NaN'::float8 / 0::float8", Some(f64::NAN)),
    ] {
        let sql = format!("SELECT k, {expression} AS v FROM t");
        let (literals, arithmetic) = folded(&sql);
        assert!(!arithmetic, "{sql}: arithmetic left");
        let found = literals.iter().any(|literal| match (literal, value) {
            (Some(a), Some(b)) => a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            (None, None) => true,
            _ => false,
        });
        assert!(found, "{sql}: {literals:?} lacks {value:?}");
    }
}

/// Strict arithmetic with a constant NULL operand is NULL, whatever the
/// other operand; `x / NULLIF(0, 0)` divides by NULL.
#[test]
fn a_constant_null_operand_folds_strict_arithmetic_to_null() {
    for expression in [
        "x + NULL::float8",
        "x * NULL::float8",
        "NULL::float8 - x",
        "x / NULLIF(0::float8, 0::float8)",
        "NULL::float8 / 0::float8",
        "1::float8 / NULL::float8",
    ] {
        let sql = format!("SELECT k, {expression} AS v FROM t");
        let (literals, arithmetic) = folded(&sql);
        assert!(!arithmetic, "{sql}: arithmetic left");
        assert!(literals.contains(&None), "{sql}: {literals:?}");
    }
    // A row operand alone is never folded.
    let (_, arithmetic) = folded("SELECT k, x + 1::float8 AS v FROM t");
    assert!(arithmetic);
}

#[test]
fn constant_overflow_and_underflow_remain_executable_calls() {
    for (expression, expected) in [
        (OVERFLOW, OUT_OF_RANGE),
        ("-1.7e308::float8 - 1.7e308::float8", OUT_OF_RANGE),
        ("1e300::float8 / 1e-300::float8", OUT_OF_RANGE),
        ("1e-300::float8 / 1e300::float8", OUT_OF_RANGE),
        ("1::float8 / 0::float8", DIVISION_BY_ZERO),
        ("0::float8 / -0.0::float8", DIVISION_BY_ZERO),
        // Row demand selects the arithmetic body at execution.
        (
            &format!("CASE WHEN x = 0 THEN 0.0 ELSE {OVERFLOW} END"),
            OUT_OF_RANGE,
        ),
        (
            &format!("CASE WHEN x = 0 THEN {OVERFLOW} ELSE 0.0 END"),
            OUT_OF_RANGE,
        ),
        (
            "CASE WHEN x = 0 THEN 1::float8 / 0::float8 ELSE x END",
            DIVISION_BY_ZERO,
        ),
        (
            "CASE WHEN x = 0 THEN x ELSE 1::float8 / 0::float8 END",
            DIVISION_BY_ZERO,
        ),
        (&format!("x / NULLIF({OVERFLOW}, 0::float8)"), OUT_OF_RANGE),
    ] {
        let sql = format!("SELECT k, {expression} AS v FROM t WHERE k < 0");
        assert_deferred(&sql, expected);
    }
    let overflow = "1.7e308::float8 * 2::float8";
    for (expression, message) in [
        (overflow.to_owned(), "value out of range: overflow"),
        (
            "1e-300::float8 * 1e-300::float8".into(),
            "value out of range: underflow",
        ),
        (
            "1.7e308::float8 + 1.7e308::float8".into(),
            "value out of range: overflow",
        ),
        (
            "-1.7e308::float8 - 1.7e308::float8".into(),
            "value out of range: overflow",
        ),
        (
            "1e300::float8 / 1e-300::float8".into(),
            "value out of range: overflow",
        ),
        (
            "1e-300::float8 / 1e300::float8".into(),
            "value out of range: underflow",
        ),
        (
            format!("CASE WHEN x = 0 THEN 0.0 ELSE {overflow} END"),
            "value out of range: overflow",
        ),
        (
            format!("CASE WHEN x = 0 THEN {overflow} ELSE 0.0 END"),
            "value out of range: overflow",
        ),
        (
            format!("x / NULLIF({overflow}, 0::float8)"),
            "value out of range: overflow",
        ),
    ] {
        let sql = format!("SELECT k, {expression} AS v FROM t WHERE k < 0");
        let retained = assert_deferred(&sql, OUT_OF_RANGE);
        assert!(
            retained,
            "{sql}: PostgreSQL {message}; retain the arithmetic body"
        );
    }
}

/// What a constant condition leaves unevaluated is not folded, so it cannot
/// fail planning.
#[test]
fn unevaluated_constant_arithmetic_does_not_fail_planning() {
    for overflow in [OVERFLOW, "1.7e308::float8 * 2::float8"] {
        for expression in [
            "CASE WHEN TRUE THEN x ELSE 1::float8 / 0::float8 END".into(),
            "CASE WHEN FALSE THEN 1::float8 / 0::float8 ELSE x END".into(),
            format!("CASE WHEN TRUE THEN 1.0 ELSE {overflow} END"),
            format!("CASE WHEN FALSE THEN {overflow} ELSE 1.0 END"),
            format!("CASE WHEN NULL::boolean THEN {overflow} ELSE 1.0 END"),
            format!("CASE WHEN 1::float8 = 2::float8 THEN {overflow} ELSE x END"),
            format!("CASE WHEN x = 0 THEN 1.0 WHEN 1 = 1 THEN 2.0 ELSE {overflow} END"),
            format!("CASE WHEN 2 > 1 THEN 1.0 ELSE {overflow} END"),
            format!("CASE WHEN 1::int8 = 1 THEN 1.0 ELSE {overflow} END"),
            format!("CASE WHEN 1 IN (1, 2) THEN 1.0 ELSE {overflow} END"),
        ] {
            let sql = format!("SELECT k, {expression} AS v FROM t");
            folded(&sql);
        }
        for condition in [
            "FALSE AND 1::float8 / 0::float8 > 0::float8".into(),
            "TRUE OR 1::float8 / 0::float8 > 0::float8".into(),
            format!("FALSE AND ({overflow}) > 0::float8"),
            format!("TRUE OR ({overflow}) > 0::float8"),
            format!("2 > 1 OR ({overflow}) > 0::float8"),
        ] {
            folded(&format!("SELECT k FROM t WHERE {condition}"));
        }
        // A decisive operand can absorb the error in either order.
        let retained = assert_deferred(
            &format!("SELECT k FROM t WHERE ({overflow}) > 0::float8 AND FALSE"),
            OUT_OF_RANGE,
        );
        assert!(
            retained,
            "a decisive operand must leave error demand to execution"
        );
    }
}

#[test]
fn composite_conditions_prune_constant_errors_under_generic_planning() {
    let mut failures = Vec::new();
    for declared in [false, true] {
        for (sql, data, name) in [
            ("SELECT k, CASE WHEN $1 OR 2 > 1 THEN x ELSE 1::float8 / 0::float8 END AS v FROM t", ValueType::boolean(true), "bool"),
            ("SELECT k, CASE WHEN 2 > 1 OR $1 THEN x ELSE 1::float8 / 0::float8 END AS v FROM t", ValueType::boolean(true), "bool"),
            ("SELECT k, CASE WHEN $1 OR 1 IN (1, 2) THEN x ELSE 1::float8 / 0::float8 END AS v FROM t", ValueType::boolean(true), "bool"),
            ("SELECT k, CASE WHEN $1 AND 2 < 1 THEN 1::float8 / 0::float8 ELSE x END AS v FROM t", ValueType::boolean(true), "bool"),
            ("SELECT k, CASE WHEN $1 AND 1 > 2 THEN 1::float8 / 0::float8 ELSE x END AS v FROM t", ValueType::boolean(true), "bool"),
            ("SELECT k, CASE WHEN $1 = NULL::float8 THEN 1::float8 / 0::float8 ELSE x END AS v FROM t", ValueType::float64(true), "float8"),
            ("SELECT k, CASE WHEN $1 < NULL::float8 THEN 1::float8 / 0::float8 ELSE x END AS v FROM t", ValueType::float64(true), "float8"),
            ("SELECT k FROM t WHERE ($1 OR 2 > 1) OR 1::float8 / 0::float8 > 0::float8", ValueType::boolean(true), "bool"),
            ("SELECT k FROM t WHERE ($1 AND 1 > 2) AND 1::float8 / 0::float8 > 0::float8", ValueType::boolean(true), "bool"),
        ] {
            let mut catalog = catalog();
            if declared {
                catalog.parameters.insert(1, data);
                catalog.parameter_types.insert(1, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", name));
            }
            if !matches!(compile(sql, &catalog, &SqlLimits::default()), CompileOutcome::Compiled(_)) {
                failures.push(format!("{sql}, declared={declared}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    folded(
        "SELECT k, CASE WHEN x = NULL::float8 THEN 1::float8 / 0::float8 ELSE x END AS v FROM t",
    );
}

#[test]
fn composite_conditions_preserve_deferred_errors_and_pruned_arms() {
    for (condition, then_raises, parameter, error) in [
        ("$1 OR 2 > 1", false, "bool", false),
        ("$1 OR 2 < 1", false, "bool", true),
        ("2 > 1 OR $1", false, "bool", false),
        ("2 < 1 OR $1", false, "bool", true),
        ("$1 OR 1 < 2", false, "bool", false),
        ("$1 OR 1 > 2", false, "bool", true),
        ("1 < 2 OR $1", false, "bool", false),
        ("1 > 2 OR $1", false, "bool", true),
        ("$1 OR 1 IN (1, 2)", false, "bool", false),
        ("$1 OR 1 IN (2, 3)", false, "bool", true),
        ("1 IN (1, 2) OR $1", false, "bool", false),
        ("1 IN (2, 3) OR $1", false, "bool", true),
        ("$1 AND 2 < 1", true, "bool", false),
        ("$1 AND 2 > 1", true, "bool", true),
        ("2 < 1 AND $1", true, "bool", false),
        ("2 > 1 AND $1", true, "bool", true),
        ("$1 AND 1 > 2", true, "bool", false),
        ("$1 AND 1 < 2", true, "bool", true),
        ("1 > 2 AND $1", true, "bool", false),
        ("1 < 2 AND $1", true, "bool", true),
        ("$1 AND 1 IN (2, 3)", true, "bool", false),
        ("$1 AND 1 IN (1, 2)", true, "bool", true),
        ("1 IN (2, 3) AND $1", true, "bool", false),
        ("1 IN (1, 2) AND $1", true, "bool", true),
        ("NOT ($1 OR 2 > 1)", true, "bool", false),
        ("NOT ($1 OR 2 < 1)", true, "bool", true),
        ("NOT ($1 OR 1 IN (1, 2))", true, "bool", false),
        ("NOT ($1 OR 1 IN (2, 3))", true, "bool", true),
        ("NOT ($1 AND 2 < 1)", false, "bool", false),
        ("NOT ($1 AND 2 > 1)", false, "bool", true),
        ("NOT ($1 AND 1 IN (2, 3))", false, "bool", false),
        ("NOT ($1 AND 1 IN (1, 2))", false, "bool", true),
        ("$1", false, "bool", true),
        ("$1", true, "bool", true),
        ("NOT $1", false, "bool", true),
        ("NOT $1", true, "bool", true),
        ("$1 AND NULL::bool", true, "bool", true),
        ("$1 AND NULL::bool", false, "bool", true),
        ("NULL::bool AND $1", true, "bool", true),
        ("NULL::bool AND $1", false, "bool", true),
        ("$1 OR NULL::bool", true, "bool", true),
        ("$1 OR NULL::bool", false, "bool", true),
        ("NULL::bool OR $1", true, "bool", true),
        ("NULL::bool OR $1", false, "bool", true),
        ("$1 = NULL::float8", true, "float8", false),
        ("$1 = NULL::float8", false, "float8", true),
        ("NULL::float8 = $1", true, "float8", false),
        ("NULL::float8 = $1", false, "float8", true),
        ("$1 < NULL::float8", true, "float8", false),
        ("$1 < NULL::float8", false, "float8", true),
        ("$1 <= NULL::float8", true, "float8", false),
        ("$1 <= NULL::float8", false, "float8", true),
        ("$1 = 1::float8", true, "float8", true),
        ("$1 < 0::float8", true, "float8", true),
        ("$1 <= 0::float8", true, "float8", true),
        ("x = NULL::float8", true, "", false),
        ("x = NULL::float8", false, "", true),
        ("x < NULL::float8", true, "", false),
        ("x < NULL::float8", false, "", true),
        ("x <= NULL::float8", true, "", false),
        ("x <= NULL::float8", false, "", true),
        ("x = 1.5::float8", true, "", true),
        ("x < 0::float8", true, "", true),
        ("x > 0::float8 OR 2 > 1", false, "", false),
        ("x > 0::float8 OR 2 < 1", false, "", true),
        ("x > 0::float8 AND 2 < 1", true, "", false),
        ("x > 0::float8 AND 2 > 1", true, "", true),
    ] {
        for table in ["t", "e"] {
            for declared in [false, true] {
                if parameter.is_empty() && declared {
                    continue;
                }
                let mut catalog = catalog();
                let mut empty = catalog.tables[0].clone();
                empty.name = "e".into();
                empty.declaration.name = "local:e".into();
                empty.declaration.row_domain = "local:e:rows".into();
                catalog.tables.push(empty);
                if declared {
                    catalog.parameters.insert(
                        1,
                        if parameter == "bool" {
                            ValueType::boolean(true)
                        } else {
                            ValueType::float64(true)
                        },
                    );
                    catalog.parameter_types.insert(
                        1,
                        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", parameter),
                    );
                }
                let division = "1::float8 / 0::float8";
                let (yes, no) = if then_raises {
                    (division, "x")
                } else {
                    ("x", division)
                };
                let sql = format!("SELECT k, CASE WHEN {condition} THEN {yes} ELSE {no} END AS v FROM {table} ORDER BY k");
                if error {
                    assert_deferred_with_catalog(&sql, &catalog, DIVISION_BY_ZERO);
                } else {
                    assert!(
                        matches!(
                            compile(&sql, &catalog, &SqlLimits::default()),
                            CompileOutcome::Compiled(_)
                        ),
                        "{sql}, declared={declared}"
                    );
                }
            }
        }
    }
    for (condition, error) in [
        ("($1 OR 2 > 1) OR 1::float8 / 0::float8 > 0::float8", false),
        ("($1 OR 2 < 1) OR 1::float8 / 0::float8 > 0::float8", true),
        ("$1 OR 2 > 1 OR 1::float8 / 0::float8 > 0::float8", false),
        ("$1 OR 2 < 1 OR 1::float8 / 0::float8 > 0::float8", true),
        (
            "($1 AND 1 > 2) AND 1::float8 / 0::float8 > 0::float8",
            false,
        ),
        ("($1 AND 1 < 2) AND 1::float8 / 0::float8 > 0::float8", true),
        ("$1 AND 1 > 2 AND 1::float8 / 0::float8 > 0::float8", false),
        ("$1 AND 1 < 2 AND 1::float8 / 0::float8 > 0::float8", true),
    ] {
        for table in ["t", "e"] {
            for declared in [false, true] {
                let mut catalog = catalog();
                let mut empty = catalog.tables[0].clone();
                empty.name = "e".into();
                empty.declaration.name = "local:e".into();
                empty.declaration.row_domain = "local:e:rows".into();
                catalog.tables.push(empty);
                if declared {
                    catalog.parameters.insert(1, ValueType::boolean(true));
                    catalog
                        .parameter_types
                        .insert(1, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bool"));
                }
                let sql = format!("SELECT k FROM {table} WHERE {condition} ORDER BY k");
                if error {
                    assert_deferred_with_catalog(&sql, &catalog, DIVISION_BY_ZERO);
                } else {
                    assert!(
                        matches!(
                            compile(&sql, &catalog, &SqlLimits::default()),
                            CompileOutcome::Compiled(_)
                        ),
                        "{sql}, declared={declared}"
                    );
                }
            }
        }
    }
}

fn literal_field_catalog() -> SqlCatalog {
    use cugeo_geometry_plan::{Family, TimeUnit};
    let mut catalog = SqlCatalog::default();
    let zone = vec![
        SqlColumnSchema::new("zone_id", ValueType::int64(true)),
        SqlColumnSchema::new("name", ValueType::text(true)),
        SqlColumnSchema::new("boundary", ValueType::geometry(Family::all(), true)),
    ];
    for (name, columns) in [
        ("zone_k", zone.clone()),
        ("zone_k0", zone),
        (
            "customer",
            vec![
                SqlColumnSchema::new("c_custkey", ValueType::int64(true)),
                SqlColumnSchema::new("ignored_rank", ValueType::int64(false)),
                SqlColumnSchema::new("c_name", ValueType::text(false)),
                SqlColumnSchema::new("customer_case", ValueType::text(false)),
            ],
        ),
        (
            "items",
            vec![
                SqlColumnSchema::new("i_key", ValueType::int32(true)),
                SqlColumnSchema::new("i_owner", ValueType::int32(true)),
                SqlColumnSchema::new("i_flag", ValueType::boolean(true)),
                SqlColumnSchema::new("i_count", ValueType::int64(true)),
                SqlColumnSchema::new("i_score", ValueType::float64(true)),
                SqlColumnSchema::new("i_label", ValueType::text(true)),
                SqlColumnSchema::new("i_blob", ValueType::binary(true)),
                SqlColumnSchema::new(
                    "i_seen_us",
                    ValueType::timestamp(TimeUnit::Microsecond, true),
                ),
                SqlColumnSchema::new(
                    "i_seen_ms",
                    ValueType::timestamp(TimeUnit::Millisecond, true),
                ),
            ],
        ),
    ] {
        let source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&columns);
        catalog
            .register_relations([SqlRelationSchema::new(
                "public",
                name,
                name,
                format!("{name}:rows"),
                columns,
                source_types,
            )])
            .unwrap();
    }
    catalog
}

// Constant provenance preserves statement Describe and defers arithmetic faults.
#[test]
fn constant_field_zone_division_is_deferred() {
    assert_deferred_with_catalog(
        "WITH parameters AS (SELECT 0.0::double precision AS d) SELECT z.zone_id, 1.0::float8 / p.d FROM zone_k z CROSS JOIN parameters p",
        &literal_field_catalog(),
        DIVISION_BY_ZERO,
    );
}

#[test]
fn constant_field_empty_zone_division_is_deferred() {
    assert_deferred_with_catalog(
        "WITH parameters AS (SELECT 0.0::double precision AS d) SELECT z.zone_id, 1.0::float8 / p.d FROM zone_k0 z CROSS JOIN parameters p",
        &literal_field_catalog(),
        DIVISION_BY_ZERO,
    );
}

#[test]
fn constant_field_empty_customer_division_is_deferred() {
    assert_deferred_with_catalog(
        "WITH parameters AS (SELECT 0.0::double precision AS d)\nSELECT c.c_custkey, 1.0::float8 / p.d AS q FROM customer c CROSS JOIN parameters p",
        &literal_field_catalog(),
        DIVISION_BY_ZERO,
    );
}

#[test]
fn constant_field_row_dependent_division_retains_describe_metadata() {
    let catalog = literal_field_catalog();
    let sql = "WITH parameters AS (SELECT 0.0::double precision AS d)\nSELECT i.i_key, i.i_score / p.d AS q FROM items i CROSS JOIN parameters p";
    let CompileOutcome::Compiled(compiled) = compile(sql, &catalog, &SqlLimits::default()) else {
        panic!("row-dependent division must compile");
    };
    assert!(compiled.metadata_is_current(&catalog));
    assert!(compiled.parameter_types().is_empty());
    assert_eq!(
        compiled
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| (field.name.as_str(), field.value_type.clone()))
            .collect::<Vec<_>>(),
        vec![
            ("i_key", ValueType::int32(true)),
            ("q", ValueType::float64(true))
        ]
    );
    assert_eq!(
        compiled.result_columns(),
        [
            cugeo_geometry_sql::SqlResultColumn {
                sql_type: Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int4")),
                typmod: -1
            },
            cugeo_geometry_sql::SqlResultColumn {
                sql_type: Some(cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "float8")),
                typmod: -1
            },
        ]
    );
    assert!(compiled
        .plan
        .graph()
        .expressions
        .iter()
        .any(|expression| matches!(
            expression.kind,
            BoundExprKind::Call {
                operation: Operation::Divide,
                ..
            }
        )));
}

// The literal-condition demand rules also apply when Project/INNER forwarding
// carries the deciding operand. Generic parameters retain their execution demand.
#[test]
fn constant_field_conditions_preserve_lazy_and_parameter_demand() {
    for expression in [
        "CASE WHEN p.b THEN x ELSE 1::float8 / p.d END",
        "CASE WHEN NOT p.b THEN 1::float8 / p.d ELSE x END",
        "CASE WHEN p.d = 0::float8 THEN x ELSE 1::float8 / p.d END",
        "CASE WHEN $1 OR p.b THEN x ELSE 1::float8 / p.d END",
        "CASE WHEN floor(p.d) = 0::float8 THEN x ELSE 1::float8 / p.d END",
    ] {
        folded(&format!(
            "WITH p AS (SELECT true AS b, 0::float8 AS d) SELECT {expression} FROM t CROSS JOIN p"
        ));
    }
    for condition in [
        "NOT p.b AND 1::float8 / p.d > 0::float8",
        "p.b OR 1::float8 / p.d > 0::float8",
    ] {
        folded(&format!("WITH p AS (SELECT true AS b, 0::float8 AS d) SELECT k FROM t CROSS JOIN p WHERE {condition}"));
    }
    for sql in [
        "WITH p AS (SELECT true AS b, 0::float8 AS d) SELECT CASE WHEN p.b THEN 1::float8 / p.d ELSE x END FROM t CROSS JOIN p",
        "WITH p AS (SELECT 0::float8 AS d) SELECT CASE WHEN $1 THEN x ELSE 1::float8 / p.d END FROM t CROSS JOIN p",
        "WITH p AS (SELECT 0::float8 AS d) SELECT CASE WHEN p.d = 0::float8 THEN 1::float8 / p.d ELSE x END FROM t CROSS JOIN p",
    ] {
        assert_deferred(sql, DIVISION_BY_ZERO);
    }
    for sql in [
        "WITH p AS (SELECT $1::float8 AS d) SELECT 1::float8 / p.d FROM t CROSS JOIN p",
        "WITH p AS (SELECT x AS d FROM t LIMIT 1) SELECT 1::float8 / p.d FROM p",
        "WITH p AS (SELECT 0::float8 AS d) SELECT 1::float8 / p.d FROM t LEFT JOIN p ON false",
        "WITH p AS (SELECT NULL::float8 AS d) SELECT 1::float8 / p.d FROM t LEFT JOIN p ON false",
        "WITH p AS (SELECT 0::float8 AS d) SELECT a.d, b.d FROM p a CROSS JOIN p b",
        "WITH p AS (SELECT 0::float8 AS d) SELECT 1::float8 / a.d, b.d FROM p a CROSS JOIN p b",
        "SELECT k FROM (WITH p AS (SELECT 0::float8 AS d) SELECT k, 1::float8 / p.d AS unread FROM t CROSS JOIN p) s",
    ] {
        folded(sql);
    }
    let (literals, arithmetic) =
        folded("WITH p AS (SELECT NULL::float8 AS d) SELECT x / p.d FROM t CROSS JOIN p");
    assert!(!arithmetic);
    assert!(literals.contains(&None));
}

#[test]
fn constant_field_query_boundaries_survive_pruning() {
    for sql in [
        "WITH p AS (WITH q AS (SELECT 0.0::float8 AS d) SELECT d FROM q) SELECT k, 1.0::float8 / p.d FROM t CROSS JOIN p",
        "SELECT s.k, 1.0::float8 / s.d FROM (WITH p AS (SELECT 0.0::float8 AS d) SELECT t.k, p.d FROM t CROSS JOIN p) s",
        "WITH p AS (WITH q AS (SELECT 0 AS d) SELECT d FROM q) SELECT k, 1 / p.d FROM t CROSS JOIN p",
        "WITH p AS (WITH q AS (SELECT 1 AS one) SELECT 0.0::float8 AS d FROM q) SELECT t.k, 1.0::float8 / p.d FROM t CROSS JOIN p",
        "SELECT t.k, 1.0::float8 / s.d FROM t CROSS JOIN (WITH q AS (SELECT 1 AS one) SELECT 0.0::float8 AS d FROM q) s",
        "WITH p AS (SELECT 0.0::float8 AS d) SELECT s.k, s.q FROM (SELECT t.k, 1.0::float8 / p.d AS q, (SELECT d FROM p) AS u FROM t CROSS JOIN p) s",
        "WITH p AS (SELECT 0.0::float8 AS d) SELECT t.k, 1.0::float8 / p.d AS q FROM t CROSS JOIN p CROSS JOIN (SELECT (SELECT d FROM p) AS u) w",
        "WITH p AS (SELECT 0.0::float8 AS d) SELECT s.k, s.q, s.u FROM (SELECT t.k, 1.0::float8 / p.d AS q, (SELECT d FROM p) AS u FROM t CROSS JOIN p) s",
    ] {
        assert!(folded(sql).1, "{sql}: retained division");
    }
    assert_deferred("SELECT s.k, 1.0::float8 / s.d FROM (SELECT t.k, p.d FROM t CROSS JOIN (SELECT 0.0::float8 AS d) p) s", DIVISION_BY_ZERO);
}

#[test]
fn constant_field_captured_integer_geometry_and_replay_contracts() {
    let catalog = catalog();
    for (sql_type, ty) in [
        ("int4", ValueType::int32(false)),
        ("int8", ValueType::int64(false)),
    ] {
        assert_deferred(&format!("WITH p AS (SELECT 0::{sql_type} AS d) SELECT 1::{sql_type} / p.d AS q FROM t CROSS JOIN p"), DIVISION_BY_ZERO);
        for (divisor, numerator, nullable) in [("2", "(-7)", false), ("NULL", "1", true)] {
            let sql = format!("WITH p AS (SELECT {divisor}::{sql_type} AS d) SELECT {numerator}::{sql_type} / p.d AS q FROM t CROSS JOIN p");
            let mut expected = ty.clone();
            expected.nullable = nullable;
            assert_field_metadata(&sql, &catalog, expected, "pg_catalog", sql_type);
        }
    }
    let mut geometry = ValueType::geometry(cugeo_geometry_plan::Family::all(), true);
    if let cugeo_geometry_plan::DataType::Geometry(g) = &mut geometry.data {
        use cugeo_geometry_plan::Axes::*;
        g.axes = [XY, XYZ, XYM, XYZM].into();
    }
    assert_field_metadata("WITH p AS (SELECT NULL::geometry AS g) SELECT ST_Transform(p.g,0) AS q FROM t CROSS JOIN p", &catalog, geometry, "public", "geometry");
    assert_field_metadata("WITH p AS (SELECT 1.5::float8 AS x) SELECT ST_MakePoint(p.x,2.0::float8) AS q FROM t CROSS JOIN p", &catalog, cugeo_geometry_plan::geometry_wkt_literal_type("POINT (1.5 2)").unwrap(), "public", "geometry");
    assert_deferred("WITH p AS (SELECT 0.0::float8 AS d) SELECT (SELECT 1.0::float8 / d FROM p) AS q, count(*) FROM t", DIVISION_BY_ZERO);
}

fn assert_field_metadata(sql: &str, catalog: &SqlCatalog, ty: ValueType, schema: &str, name: &str) {
    let CompileOutcome::Compiled(compiled) = compile(sql, catalog, &SqlLimits::default()) else {
        panic!("{sql}: expected compiled")
    };
    assert!(compiled.metadata_is_current(catalog));
    assert!(compiled.parameter_types().is_empty());
    assert_eq!(
        compiled
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.value_type.clone()))
            .collect::<Vec<_>>(),
        [("q", ty)]
    );
    assert_eq!(
        compiled.result_columns(),
        [cugeo_geometry_sql::SqlResultColumn {
            sql_type: Some(cugeo_geometry_sql::SqlTypeKey::new(schema, name)),
            typmod: -1
        }]
    );
}

#[test]
fn constant_field_metadata_identity_retains_planning_boundary() {
    let catalog = catalog();
    let CompileOutcome::Compiled(mut compiled) =
        compile("SELECT 1 AS q", &catalog, &SqlLimits::default())
    else {
        panic!("literal compile")
    };
    let mut input = compiled.plan.to_wire().normalized;
    input.relations.last_mut().unwrap().literal_boundary = true;
    let cugeo_geometry_plan::BindingOutcome::Bound { plan, .. } = cugeo_geometry_plan::bind(
        &input,
        &compiled.declarations,
        &catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("boundary bind")
    };
    assert!(compiled.plan.semantically_equivalent(&plan));
    assert_eq!(compiled.plan.plan_fingerprint(), plan.plan_fingerprint());
    assert!(compiled.metadata_is_current(&catalog));
    compiled.plan = plan;
    assert!(!compiled.metadata_is_current(&catalog));
}

#[test]
fn constant_field_source_sharing_respects_lexical_cte_bindings() {
    let sql = "WITH p AS (SELECT 1 AS outer_value), q AS (WITH p AS (SELECT 2 AS inner_value) SELECT inner_value FROM p) SELECT a.outer_value, b.inner_value FROM p a CROSS JOIN q b";
    let CompileOutcome::Compiled(compiled) = compile(sql, &catalog(), &SqlLimits::default()) else {
        panic!("lexical CTE bindings")
    };
    let input = compiled.plan.to_wire().normalized;
    for name in ["outer_value", "inner_value"] {
        let definition = input.relations.iter().find(|r| matches!(&r.kind, cugeo_geometry_plan::RelationKind::Project { expressions, .. } if expressions.iter().any(|e| e.name == name && input.expressions.iter().any(|x| x.id == e.expression && matches!(x.kind, cugeo_geometry_plan::ExprKind::Literal { .. }))))).unwrap();
        assert!(
            !definition.literal_boundary,
            "{name}: distinct resolved bindings"
        );
    }
}

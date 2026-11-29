// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `text || text` and replace(text, text, text): their canonical calls and
//! result types, the operands PostgreSQL resolves as text, and the refusal
//! class of every other operand type. Values are checked against PostgreSQL
//! by the `text-functions` live fixture.

use crate::common;
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

fn compiled(sql: &str) -> CompiledSql {
    match compile(sql, &common::catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(value) => value,
        other => panic!("{sql}: {other:#?}"),
    }
}

fn refused(sql: &str) -> SqlCode {
    match compile(sql, &common::catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d.code,
        other => panic!("expected a refusal of {sql}: {other:#?}"),
    }
}

/// Each call of `operation` in `v`: its result type and its operand types.
fn calls(v: &CompiledSql, operation: catalog::Operation) -> Vec<(ValueType, Vec<ValueType>)> {
    let expressions = &v.plan.graph().expressions;
    expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: called,
                arguments,
                ..
            } if *called == operation => Some((
                expression.value_type.clone(),
                arguments
                    .iter()
                    .map(|argument| expressions[argument.0 as usize].value_type.clone())
                    .collect(),
            )),
            _ => None,
        })
        .collect()
}

#[test]
fn concatenation_binds_text_and_unknown_operands() {
    let v = compiled(
        "SELECT label || label, label || 'x', 'a' || 'b', NULL || label, id::text || ' ' || label \
         FROM points",
    );
    let concat = calls(&v, catalog::Operation::TextConcat);
    assert_eq!(concat.len(), 6, "{concat:?}");
    for (result, operands) in &concat {
        assert_eq!(operands.len(), 2);
        assert!(operands
            .iter()
            .all(|operand| matches!(operand.data, DataType::Text { .. })));
        assert_eq!(
            *result,
            ValueType::text(operands.iter().any(|operand| operand.nullable))
        );
    }
    assert!(concat.contains(&(ValueType::text(false), vec![ValueType::text(false); 2])));
    let text = Some(SqlTypeKey::new("pg_catalog", "text"));
    assert!(v
        .result_columns()
        .iter()
        .all(|column| column.sql_type == text));
}

#[test]
fn replace_binds_three_text_operands() {
    let v = compiled(
        "SELECT replace(label, '  ', ' '), replace(label, label, NULL), replace('abc', 'b', 'c'), \
         replace(label || 'x', 'x', label) FROM points",
    );
    let replace = calls(&v, catalog::Operation::Replace);
    assert_eq!(replace.len(), 4, "{replace:?}");
    for (result, operands) in &replace {
        assert_eq!(operands.len(), 3);
        assert!(operands
            .iter()
            .all(|operand| matches!(operand.data, DataType::Text { .. })));
        assert_eq!(
            *result,
            ValueType::text(operands.iter().any(|operand| operand.nullable))
        );
    }
    for sql in [
        "SELECT id FROM points WHERE replace(label, 'a', '') = 'b'",
        "SELECT label || 'x', count(*) FROM points GROUP BY label || 'x'",
        "SELECT CASE WHEN flag THEN label || '+' ELSE replace(label, 'a', 'b') END FROM points",
        "SELECT COALESCE(label || 'x', 'none') FROM points",
    ] {
        compiled(sql);
    }
}

/// PostgreSQL resolves `bigint || unknown` as `anynonarray || text`, which is
/// not admitted; replace has no overload over integer or bytea operands, nor
/// a two-argument one.
#[test]
fn other_operand_types_refuse_as_the_reference_resolves_them() {
    for (sql, code) in [
        ("SELECT id || 'x' FROM points", SqlCode::UnadmittedFunction),
        ("SELECT 'x' || n FROM points", SqlCode::UnadmittedFunction),
        (
            "SELECT label || flag FROM points",
            SqlCode::UnadmittedFunction,
        ),
        (
            "SELECT replace(id, 'a', 'b') FROM points",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT replace(label, 'a', 1) FROM points",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT replace(label, 'a') FROM points",
            SqlCode::UndefinedFunction,
        ),
    ] {
        assert_eq!(refused(sql), code, "{sql}");
    }
}

#[cfg(feature = "reference")]
#[test]
fn reference_emits_the_catalog_operator_and_function() {
    let catalog = common::catalog();
    let v = compiled("SELECT replace(label || 'x', 'x', 'y') FROM points");
    let sql = reference::emit_compiled(&v, &catalog, 100_000).unwrap();
    assert!(sql.contains("OPERATOR(pg_catalog.||)"), "{sql}");
    assert!(sql.contains("pg_catalog.replace("), "{sql}");
}
/// Untyped parameters of `||` and replace take PostgreSQL's types: the
/// parameter and result types the pinned reference gave each statement
/// under PREPARE (`tests/fixtures/text-parameters/cases.json`).
#[test]
fn parameters_resolve_as_the_reference_prepares_them() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/text-parameters/cases.json");
    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = cases.as_array().unwrap();
    assert!(!cases.is_empty());
    let name = |key: &SqlTypeKey| {
        assert_eq!(key.schema, "pg_catalog");
        key.name.clone()
    };
    for case in cases {
        let sql = case["sql"].as_str().unwrap();
        let v = compiled(sql);
        let expected = |field: &str| -> Vec<String> {
            case[field]
                .as_array()
                .unwrap()
                .iter()
                .map(|ty| ty.as_str().unwrap().to_owned())
                .collect()
        };
        let parameters: Vec<_> = (1..=v.parameter_types().len())
            .map(|number| name(&v.parameter_types()[&number.to_string()]))
            .collect();
        assert_eq!(parameters, expected("parameter_types"), "{sql}");
        let results: Vec<_> = v
            .result_columns()
            .iter()
            .map(|column| name(column.sql_type.as_ref().unwrap()))
            .collect();
        assert_eq!(results, expected("result_types"), "{sql}");
    }
}

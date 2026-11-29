// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Constant text read as integer, bigint, double precision, numeric or
//! boolean is refused exactly where PostgreSQL's input function refuses it,
//! with its code: invalid syntax is `InvalidTextRepresentation` (SQLSTATE
//! 22P02) and a value past the type's range is `NumericValueOutOfRange`
//! (22003), in the order the input function decides them. Such text keeps
//! its code in every expression position that coerces it, LIMIT, OFFSET,
//! SRID and function arguments included, never a capability gap, also where
//! the construct itself is one (`= ANY (ARRAY[...])`, OFFSET, functions with
//! no admitted contract, float8 `*`, Boolean ordering), as its valid twin
//! shows: it compiles or is refused as a missing capability or an
//! unsupported meaning. Beside arguments of mismatched types invalid text
//! yields to their `TypeMismatch` (42804), or to the 42883 of an operator or
//! function that takes none of them. Text cast in a ROWS or RANGE frame
//! offset is read by the cast type's input function before the offset's own
//! type check and coercion, whatever the ORDER BY key type. Integer, bigint
//! and Boolean input is read as PostgreSQL reads it: text it accepts
//! compiles. Float8 and numeric text PostgreSQL accepts compiles or, outside
//! the admitted literal subset, is refused as a missing capability or an
//! unsupported meaning.
//! Unquoted numeric constants are never invalid text. Each verdict is the
//! pinned reference's, stored in the `literal-input` fixture (CPU only).
//!
//! Owns: the refusal of integer, float8, numeric and Boolean constant text
//! its input function rejects. Does not own: date, timestamp and interval
//! input (`tests/frontend/temporal_types.rs`).

use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlColumnSchema, SqlDiagnostic, SqlLimits,
    SqlRelationSchema, SqlTypeKey,
};

const FIXTURE: &str = include_str!("../fixtures/literal-input/cases.json");

#[derive(serde::Deserialize)]
struct Fixture {
    columns: Vec<Column>,
    lexical: Vec<Lexical>,
    constants: Vec<Constant>,
    positions: Vec<Position>,
    casts: Vec<Refusal>,
    precedence: Vec<Refusal>,
}

#[derive(serde::Deserialize)]
struct Refusal {
    sql: String,
    sqlstate: String,
}

#[derive(serde::Deserialize)]
struct Constant {
    sql: String,
    sqlstate: Option<String>,
}

#[derive(serde::Deserialize)]
struct Column {
    name: String,
    r#type: String,
}

#[derive(serde::Deserialize)]
struct Lexical {
    r#type: String,
    text: String,
    sqlstate: Option<String>,
}

#[derive(serde::Deserialize)]
struct Position {
    sql: String,
    sqlstate: String,
    valid: String,
}

fn fixture() -> Fixture {
    serde_json::from_str(FIXTURE).unwrap()
}

/// The canonical type and qualified base identity of each reference column
/// type.
fn column_type(postgres_type: &str) -> (ValueType, &'static str) {
    match postgres_type {
        "integer" => (ValueType::int32(true), "int4"),
        "bigint" => (ValueType::int64(true), "int8"),
        "double precision" => (ValueType::float64(true), "float8"),
        "numeric" => (ValueType::numeric(true), "numeric"),
        "boolean" => (ValueType::boolean(true), "bool"),
        other => panic!("no ValueType is recorded for {other}"),
    }
}

fn catalog(fixture: &Fixture) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    let columns: Vec<_> = fixture
        .columns
        .iter()
        .map(|column| SqlColumnSchema::new(&column.name, column_type(&column.r#type).0))
        .collect();
    let source_types = fixture
        .columns
        .iter()
        .map(|column| {
            let base = column_type(&column.r#type).1;
            (column.name.clone(), SqlTypeKey::new("pg_catalog", base))
        })
        .collect();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "t",
            "t",
            "t:rows",
            columns,
            source_types,
        )])
        .unwrap();
    catalog
}

fn outcome(sql: &str, catalog: &SqlCatalog) -> Result<(), SqlDiagnostic> {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(_) => Ok(()),
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            Err(diagnostic)
        }
    }
}

/// The SqlCodes of a reference SQLSTATE this test records: 42883 is the
/// frontend's `TypeMismatch` where it types the operands itself.
fn codes_of(sqlstate: &str) -> &'static [SqlCode] {
    match sqlstate {
        "22P02" => &[SqlCode::InvalidTextRepresentation],
        "22003" => &[SqlCode::NumericValueOutOfRange],
        "42804" => &[SqlCode::TypeMismatch],
        "42883" => &[SqlCode::UndefinedFunction, SqlCode::TypeMismatch],
        other => panic!("no SqlCode is recorded for SQLSTATE {other}"),
    }
}

/// Whether `code` refuses valid SQL as a missing capability or an
/// unsupported meaning.
fn capability(code: SqlCode) -> bool {
    matches!(
        code,
        SqlCode::Unsupported
            | SqlCode::UnadmittedType
            | SqlCode::UnadmittedForm
            | SqlCode::UnadmittedFunction
    )
}

/// Whether the frontend reads every text of `postgres_type` as PostgreSQL's
/// input function does, with no admitted subset.
fn complete_input(postgres_type: &str) -> bool {
    matches!(postgres_type, "integer" | "bigint" | "boolean")
}

/// `result` for SQL PostgreSQL accepts (`None`) or rejects as out of range
/// (`22003`), where the admitted literal subset may not include it: never
/// invalid text.
fn assert_not_invalid(sql: &str, sqlstate: Option<&str>, result: Result<(), SqlDiagnostic>) {
    match (sqlstate, result) {
        (None, Ok(())) => {}
        (None, Err(diagnostic)) => {
            assert!(capability(diagnostic.code), "{sql:?}: {diagnostic:?}")
        }
        (Some("22003"), result) => {
            let diagnostic = result.expect_err(sql);
            assert!(
                diagnostic.code == SqlCode::NumericValueOutOfRange || capability(diagnostic.code),
                "{sql:?}: {diagnostic:?}"
            );
        }
        (Some(other), _) => panic!("{sql:?}: no verdict is recorded for SQLSTATE {other}"),
    }
}

// Tier: every merge.
#[test]
fn constant_text_is_refused_with_the_code_of_postgresql_input() {
    let fixture = fixture();
    let catalog = catalog(&fixture);
    assert!(!fixture.lexical.is_empty());
    for case in &fixture.lexical {
        let sql = format!(
            "SELECT '{}'::{}",
            case.text.replace('\'', "''"),
            case.r#type
        );
        let result = outcome(&sql, &catalog);
        match case.sqlstate.as_deref() {
            Some(sqlstate) => {
                let diagnostic = result.expect_err(&sql);
                assert!(
                    codes_of(sqlstate).contains(&diagnostic.code),
                    "{sql:?}: {diagnostic:?}"
                );
                if diagnostic.code == SqlCode::InvalidTextRepresentation {
                    assert_eq!(diagnostic.code.sqlstate(), Some(sqlstate), "{sql:?}");
                }
            }
            None if complete_input(&case.r#type) => {
                if let Err(diagnostic) = result {
                    panic!("{sql:?}: {diagnostic:?}");
                }
            }
            None => assert_not_invalid(&sql, None, result),
        }
    }
}

// Tier: every merge.
#[test]
fn unquoted_numeric_constants_are_never_invalid_text() {
    let fixture = fixture();
    let catalog = catalog(&fixture);
    assert!(!fixture.constants.is_empty());
    for case in &fixture.constants {
        let result = outcome(&case.sql, &catalog);
        assert_not_invalid(&case.sql, case.sqlstate.as_deref(), result);
    }
}

// Tier: every merge.
#[test]
fn refused_text_keeps_its_code_in_every_expression_position() {
    let fixture = fixture();
    let catalog = catalog(&fixture);
    assert!(!fixture.positions.is_empty());
    for case in &fixture.positions {
        if let Err(diagnostic) = outcome(&case.valid, &catalog) {
            assert!(
                capability(diagnostic.code),
                "{}: {diagnostic:?}",
                case.valid
            );
        }
        let diagnostic = outcome(&case.sql, &catalog).expect_err(&case.sql);
        assert!(
            codes_of(&case.sqlstate).contains(&diagnostic.code),
            "{}: {diagnostic:?}",
            case.sql
        );
    }
}

// Tier: every merge.
#[test]
fn cast_text_in_a_frame_offset_is_refused_before_the_offset_coercion() {
    let fixture = fixture();
    let catalog = catalog(&fixture);
    assert!(!fixture.casts.is_empty());
    for case in &fixture.casts {
        let diagnostic = outcome(&case.sql, &catalog).expect_err(&case.sql);
        assert!(
            codes_of(&case.sqlstate).contains(&diagnostic.code),
            "{}: {diagnostic:?}",
            case.sql
        );
    }
}

// Tier: every merge.
#[test]
fn common_types_and_text_input_resolve_in_postgres_order() {
    let fixture = fixture();
    let catalog = catalog(&fixture);
    assert!(!fixture.precedence.is_empty());
    let wrong: Vec<_> = fixture
        .precedence
        .iter()
        .filter_map(|case| {
            let diagnostic = outcome(&case.sql, &catalog).expect_err(&case.sql);
            (!codes_of(&case.sqlstate).contains(&diagnostic.code))
                .then(|| format!("{} ({}): {diagnostic:?}", case.sql, case.sqlstate))
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// Tier: every merge.
#[test]
fn star_targets_beside_text_keep_the_set_operation_refusal() {
    // PostgreSQL accepts each; its `*` columns are not mapped back to their
    // targets, so the text beside them is not read as untyped.
    let catalog = catalog(&fixture());
    for sql in [
        "SELECT *, '1' FROM (SELECT 1 AS x, 2 AS y) s UNION SELECT 1, 2, 3",
        "SELECT s.*, '1' FROM (SELECT 1 AS x, 2 AS y) s UNION SELECT 1, 2, 3",
        "SELECT '1', * FROM (SELECT 1 AS x, 2 AS y) s UNION SELECT 1, 2, 3",
        "SELECT 1, 2, 3 INTERSECT SELECT *, '3' FROM (SELECT 1 AS x, 2 AS y) s",
        "SELECT (s).*, '1' FROM (SELECT 1 AS x, 2 AS y) s UNION SELECT 1, 2, 3",
        "SELECT *, 't' FROM (SELECT 1 AS a, 2 AS b) s UNION SELECT *, true FROM (SELECT 1 AS a, 2 AS b) s",
        "SELECT (s).*, 't' FROM (SELECT 1 AS a, 2 AS b) s UNION SELECT (s).*, true FROM (SELECT 1 AS a, 2 AS b) s",
    ] {
        let diagnostic = outcome(sql, &catalog).expect_err(sql);
        assert_eq!(
            diagnostic.code,
            SqlCode::Unsupported,
            "{sql}: {diagnostic:?}"
        );
    }
}

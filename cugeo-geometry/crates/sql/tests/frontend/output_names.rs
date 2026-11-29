// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GROUP BY, HAVING and ORDER BY items resolve against SELECT outputs as in
//! PostgreSQL. A name that matches several outputs resolves to the first only
//! when they are the same expression, and is ambiguous when they provably
//! differ; an input column wins over an output name in GROUP BY and HAVING,
//! the opposite of ORDER BY; an integer constant is a position, and any other
//! constant is a syntax error. Each query's verdict is the one the pinned
//! reference gave, from the checked-in `output-names` fixture
//! (`crates/sql/tests/fixtures/output-names`; CPU only). A query PostgreSQL accepts
//! compiles, and binds like the query that writes the item as the output it
//! resolves to; a query it rejects is refused with the code of its SQLSTATE.
//! A HAVING output alias that PostgreSQL rejects with 42703 compiles by design
//! (the `extension` cases), as the query that writes the aliased expression,
//! and is refused with that query's code where PostgreSQL rejects it too. A
//! bare HAVING name that PostgreSQL resolves to an outer column or a whole-row
//! reference is never an alias: those queries are refused as unsupported.
//! A qualified star of an outer relation read from a sublink is a correlation
//! likewise; a qualifier no level names is invalid.
//! HAVING names and ORDER BY positions, constants and output names are
//! checked before GROUP BY; source expressions are bound later.
//!
//! Owns: output-name, position and constant resolution in GROUP BY, HAVING
//! and ORDER BY, over single tables, joins, aggregates, DISTINCT and TopK.
//! Does not own: ORDER BY of expressions outside the SELECT list or
//! duplicate sort keys (`tests/frontend/frontend_gaps.rs`).

use cugeo_geometry_plan::{TimeUnit, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlColumnSchema, SqlDiagnostic,
    SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const FIXTURE: &str = include_str!("../fixtures/output-names/cases.json");

#[derive(serde::Deserialize)]
struct Fixture {
    tables: BTreeMap<String, Vec<Column>>,
    cases: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct Column {
    name: String,
    r#type: String,
}

#[derive(serde::Deserialize)]
struct Case {
    sql: String,
    sqlstate: Option<String>,
    resolves_like: Option<String>,
    resolves_like_sqlstate: Option<String>,
    gap: bool,
    extension: bool,
}

/// The canonical storage of each reference column type. The reference columns
/// are unmodified (SQL typmod -1, as the source contract requires); the fixture
/// values fit the narrower Decimal and millisecond storage.
fn value_type(postgres_type: &str) -> ValueType {
    match postgres_type {
        "bigint" => ValueType::int64(true),
        "numeric" => ValueType::decimal(15, 5, true),
        "timestamp" => ValueType::timestamp(TimeUnit::Millisecond, true),
        other => panic!("no ValueType is recorded for {other}"),
    }
}

fn catalog(fixture: &Fixture) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations(fixture.tables.iter().map(|(name, columns)| {
            let source_types = columns
                .iter()
                .map(|column| {
                    let base = match column.r#type.as_str() {
                        "bigint" => "int8",
                        "numeric" => "numeric",
                        "timestamp" => "timestamp",
                        other => panic!("no qualified base identity is recorded for {other}"),
                    };
                    (
                        column.name.clone(),
                        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", base),
                    )
                })
                .collect();
            let columns: Vec<_> = (columns
                .iter()
                .map(|column| SqlColumnSchema::new(&column.name, value_type(&column.r#type))))
            .collect();
            SqlRelationSchema::new(
                "public",
                name,
                name,
                format!("{name}:rows"),
                columns,
                source_types,
            )
        }))
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> Result<CompiledSql, SqlDiagnostic> {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => Ok(compiled),
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            Err(diagnostic)
        }
    }
}

fn code_of(sqlstate: &str) -> SqlCode {
    match sqlstate {
        "42601" => SqlCode::Syntax,
        "42702" => SqlCode::AmbiguousName,
        "42703" | "42P01" | "42P10" => SqlCode::InvalidName,
        "42803" | "42P20" => SqlCode::InvalidAggregate,
        other => panic!("no SqlCode is recorded for SQLSTATE {other}"),
    }
}

fn bound_like(case: &Case, catalog: &SqlCatalog) {
    let plan = compiled(&case.sql, catalog)
        .unwrap_or_else(|diagnostic| panic!("{}: {diagnostic:?}", case.sql))
        .plan;
    if let Some(like) = &case.resolves_like {
        let expected = compiled(like, catalog)
            .unwrap_or_else(|diagnostic| panic!("{like}: {diagnostic:?}"))
            .plan;
        assert!(
            plan.semantically_equivalent(&expected),
            "{}\n  is not bound like\n{like}",
            case.sql
        );
    }
}

#[test]
fn accepted_queries_resolve_to_the_output_postgresql_picks() {
    let fixture: Fixture = serde_json::from_str(FIXTURE).unwrap();
    let catalog = catalog(&fixture);
    let accepted: Vec<_> = fixture
        .cases
        .iter()
        .filter(|case| case.sqlstate.is_none() && !case.gap)
        .collect();
    assert!(!accepted.is_empty());
    for case in accepted {
        bound_like(case, &catalog);
    }
}

#[test]
fn rejected_queries_carry_the_code_of_postgresql_sqlstate() {
    let fixture: Fixture = serde_json::from_str(FIXTURE).unwrap();
    let catalog = catalog(&fixture);
    let rejected: Vec<_> = fixture
        .cases
        .iter()
        .filter(|case| !case.gap && !case.extension)
        .filter_map(|case| Some((case, case.sqlstate.as_deref()?)))
        .collect();
    assert!(!rejected.is_empty());
    for (case, sqlstate) in rejected {
        match compiled(&case.sql, &catalog) {
            Ok(_) => panic!(
                "{}: PostgreSQL raises {sqlstate}, cuGeo compiled it",
                case.sql
            ),
            Err(diagnostic) => assert_eq!(diagnostic.code, code_of(sqlstate), "{}", case.sql),
        }
    }
}

#[test]
fn having_output_aliases_compile_as_the_aliased_expression() {
    let fixture: Fixture = serde_json::from_str(FIXTURE).unwrap();
    let catalog = catalog(&fixture);
    let extensions: Vec<_> = fixture.cases.iter().filter(|case| case.extension).collect();
    assert!(extensions
        .iter()
        .any(|case| case.resolves_like_sqlstate.is_none()));
    assert!(extensions
        .iter()
        .any(|case| case.resolves_like_sqlstate.is_some()));
    for case in extensions {
        assert_eq!(case.sqlstate.as_deref(), Some("42703"), "{}", case.sql);
        assert!(case.resolves_like.is_some(), "{}", case.sql);
        match &case.resolves_like_sqlstate {
            None => bound_like(case, &catalog),
            Some(sqlstate) => match compiled(&case.sql, &catalog) {
                Ok(_) => panic!(
                    "{}: the rewritten query raises {sqlstate}, cuGeo compiled it",
                    case.sql
                ),
                Err(diagnostic) => assert_eq!(diagnostic.code, code_of(sqlstate), "{}", case.sql),
            },
        }
    }
}

#[test]
fn undecidable_matches_are_unsupported_never_compiled() {
    let fixture: Fixture = serde_json::from_str(FIXTURE).unwrap();
    let catalog = catalog(&fixture);
    let gaps: Vec<_> = fixture.cases.iter().filter(|case| case.gap).collect();
    assert!(gaps.iter().any(|case| case.sqlstate.is_some()));
    assert!(gaps.iter().any(|case| case.sqlstate.is_none()));
    let wrong: Vec<_> = gaps
        .into_iter()
        .filter(|case| {
            !matches!(compiled(&case.sql, &catalog), Err(d) if d.code == SqlCode::Unsupported)
        })
        .map(|case| case.sql.as_str())
        .collect();
    assert!(wrong.is_empty(), "not refused as Unsupported: {wrong:#?}");
}

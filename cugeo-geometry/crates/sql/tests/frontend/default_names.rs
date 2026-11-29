// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Output columns without an alias take PostgreSQL's default names
//! (`FigureColname`), and `*` expands to the names PostgreSQL gives, checked
//! against the header line `psql -X -A` printed for the same queries on the
//! pinned reference (CPU only). The queries and names are the checked-in
//! `default-names` fixture, `crates/sql/tests/fixtures/default-names`.
//!
//! Owns: the result field names of unaliased target-list expressions, of
//! scalar subqueries over `*` and of `*` expansion over joins, subqueries and
//! zero-column relations, and the statements PostgreSQL rejects (the
//! `default-names` fixture's `errors.json`) that the frontend must reject as
//! invalid, never as a missing capability, and the statements PostgreSQL
//! accepts (`gaps.json`) that it refuses as unsupported meaning.
//! Does not own: name resolution of aliased outputs
//! (`crates/sql/src/frontend/relations/targets.rs`).

use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlLimits, SqlRelationSchema, SqlSourceProfile,
    SqlTypeKey,
};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");
const CASES: &str = include_str!("../fixtures/default-names/cases.json");
const ERRORS: &str = include_str!("../fixtures/default-names/errors.json");
const GAPS: &str = include_str!("../fixtures/default-names/gaps.json");

/// The fixture's schema, which holds the relation `zero_columns`.
const FIXTURE_SCHEMA: &str = "default_names";

/// The SpatialBench relations and the fixture schema's relation `zero_columns`,
/// which has no columns.
fn catalog() -> SqlCatalog {
    let mut relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    relations.push(SqlRelationSchema::new(
        FIXTURE_SCHEMA,
        "zero_columns",
        "zero_columns",
        "zero_columns:rows",
        [],
        SqlSourceProfile {
            text: SqlTypeKey::new("pg_catalog", "text"),
            geometry: SqlTypeKey::new("public", "geometry"),
        }
        .columns(&[]),
    ));
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog.search_path.insert(0, FIXTURE_SCHEMA.into());
    catalog
}

fn names(sql: &str) -> Vec<String> {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| field.name.clone())
            .collect(),
        other => panic!("{sql}: {other:?}"),
    }
}

#[derive(serde::Deserialize)]
struct Case {
    sql: String,
    names: Vec<String>,
}

#[test]
fn output_names_match_postgresql() {
    let cases: Vec<Case> = serde_json::from_str(CASES).unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        assert_eq!(names(&case.sql), case.names, "{}", case.sql);
    }
}

#[derive(serde::Deserialize)]
struct Rejection {
    sql: String,
    sqlstate: String,
}

/// PostgreSQL rejects each statement, so the frontend refuses it as invalid
/// SQL: never as unsupported meaning, an unadmitted type or a missing
/// declaration, which say the statement is valid.
#[test]
fn rejected_statements_are_refused_as_invalid() {
    let rejections: Vec<Rejection> = serde_json::from_str(ERRORS).unwrap();
    assert!(!rejections.is_empty());
    for rejection in rejections {
        let CompileOutcome::Invalid(diagnostic) =
            compile(&rejection.sql, &catalog(), &SqlLimits::default())
        else {
            panic!(
                "{}: PostgreSQL raises {}",
                rejection.sql, rejection.sqlstate
            );
        };
        assert!(
            !matches!(
                diagnostic.code,
                SqlCode::Unsupported | SqlCode::UnadmittedType | SqlCode::MissingDeclaration
            ),
            "{}: PostgreSQL raises {}, got {:?}",
            rejection.sql,
            rejection.sqlstate,
            diagnostic.code
        );
    }
}

/// PostgreSQL accepts each statement; the frontend lacks the correlated form,
/// so it refuses valid SQL as unsupported meaning, not as an invalid name.
#[test]
fn accepted_correlated_stars_are_refused_as_unsupported() {
    let gaps: Vec<Case> = serde_json::from_str(GAPS).unwrap();
    assert!(!gaps.is_empty());
    for gap in gaps {
        match compile(&gap.sql, &catalog(), &SqlLimits::default()) {
            CompileOutcome::Invalid(diagnostic) => {
                assert_eq!(diagnostic.code, SqlCode::Unsupported, "{}", gap.sql)
            }
            other => panic!("{}: {other:?}", gap.sql),
        }
    }
}

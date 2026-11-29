// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "reference")]
use cugeo_geometry_sql::reference;
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlLimits, SqlRelationSchema, SqlSubject,
};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

#[test]
fn distinct_on_keeps_the_selected_row_and_output_schema() {
    let catalog = catalog();
    for sql in [
        "SELECT DISTINCT ON (t_driverkey) t_driverkey, t_tripkey, t_fare FROM trip \
         ORDER BY t_driverkey NULLS FIRST, t_fare DESC NULLS LAST, t_tripkey",
        "SELECT DISTINCT ON (t_driverkey) t_driverkey, t_tripkey FROM trip \
         ORDER BY t_driverkey, t_fare DESC NULLS LAST, t_tripkey",
        "SELECT DISTINCT ON (driver) t_driverkey AS driver, t_tripkey FROM trip \
         ORDER BY driver, t_fare DESC, t_tripkey",
        "SELECT DISTINCT ON (1) t_driverkey, t_tripkey FROM trip ORDER BY 1, t_fare DESC",
        "SELECT DISTINCT ON (t_driverkey) t_driverkey, t_tripkey FROM trip",
        "SELECT DISTINCT ON (t_driverkey, t_fare) t_driverkey, t_tripkey FROM trip \
         ORDER BY t_fare DESC, t_driverkey",
    ] {
        let CompileOutcome::Compiled(compiled) = compile(sql, &catalog, &SqlLimits::default())
        else {
            panic!("frontend did not compile {sql}");
        };
        #[cfg(feature = "reference")]
        {
            let emitted = reference::emit_compiled(&compiled, &catalog, 1 << 20).unwrap();
            pg_query::parse(&emitted).unwrap();
        }
        let fields = &compiled.plan.graph().result.fields;
        assert_eq!(
            fields[0].name,
            if sql.contains("AS driver") {
                "driver"
            } else {
                "t_driverkey"
            }
        );
        assert_eq!(
            fields.len(),
            if sql.contains("t_fare FROM") { 3 } else { 2 }
        );
    }
}

#[test]
fn distinct_on_requires_initial_ordering_keys() {
    let catalog = catalog();
    for sql in [
        "SELECT DISTINCT ON (t_driverkey) t_driverkey, t_tripkey FROM trip ORDER BY t_fare, t_driverkey",
        "SELECT DISTINCT ON (t_driverkey, t_fare) t_driverkey, t_tripkey FROM trip \
         ORDER BY t_driverkey, t_tripkey, t_fare",
        "SELECT DISTINCT ON (t_driverkey, t_fare) t_driverkey, t_tripkey FROM trip \
         ORDER BY t_driverkey, t_tripkey",
    ] {
        let CompileOutcome::Invalid(error) = compile(sql, &catalog, &SqlLimits::default()) else {
            panic!("expected invalid ORDER BY prefix: {sql}");
        };
        assert_eq!(error.code, SqlCode::InvalidName, "{sql}");
    }
}

#[test]
fn distinct_on_resolves_selected_identities_and_window_outputs() {
    let catalog = catalog();
    for sql in [
        "SELECT DISTINCT ON (a) t_driverkey AS a, t_driverkey AS b FROM trip ORDER BY a, t_tripkey, a DESC",
        "SELECT DISTINCT ON (1, t_fare) t_driverkey, t_tripkey FROM trip ORDER BY 1",
        "SELECT DISTINCT ON (rn) t_driverkey, row_number() OVER (ORDER BY t_tripkey) AS rn FROM trip ORDER BY rn",
        "SELECT DISTINCT ON (2) t_driverkey, row_number() OVER (ORDER BY t_tripkey) AS rn FROM trip ORDER BY 2",
    ] {
        let outcome = compile(sql, &catalog, &SqlLimits::default());
        assert!(matches!(outcome, CompileOutcome::Compiled(_)), "{sql}: {outcome:?}");
    }
    let sql =
        "SELECT DISTINCT ON (a) t_driverkey AS a, t_driverkey AS b FROM trip ORDER BY b, t_tripkey";
    let CompileOutcome::Invalid(error) = compile(sql, &catalog, &SqlLimits::default()) else {
        panic!("expected invalid prefix: {sql}");
    };
    assert_eq!(error.code, SqlCode::InvalidName);
}

#[test]
fn distinct_on_hidden_aggregate_is_a_capability_refusal() {
    for sql in [
        "SELECT DISTINCT ON (count(*)) t_driverkey FROM trip GROUP BY t_driverkey ORDER BY count(*)",
        "SELECT DISTINCT ON (count(*)) t_driverkey FROM trip GROUP BY t_driverkey",
        "SELECT DISTINCT ON (count(*)) 1 FROM trip",
        "SELECT DISTINCT ON ((SELECT 1)) t_driverkey FROM trip GROUP BY t_driverkey",
        "SELECT DISTINCT ON ((SELECT max(t_fare) FROM trip)) t_driverkey FROM trip GROUP BY t_driverkey",
    ] {
        let CompileOutcome::Invalid(error) = compile(sql, &catalog(), &SqlLimits::default()) else {
            panic!("expected a capability refusal: {sql}");
        };
        assert_eq!(error.code, SqlCode::Unsupported, "{sql}: {error:?}");
    }
}

#[test]
fn distinct_on_keys_receive_query_level_analysis() {
    let catalog = catalog();
    for sql in [
        "SELECT DISTINCT ON ((SELECT 1)) t_driverkey FROM trip",
        "SELECT DISTINCT ON ((SELECT max(t_fare) FROM trip)) t_driverkey FROM trip",
    ] {
        let outcome = compile(sql, &catalog, &SqlLimits::default());
        assert!(
            matches!(outcome, CompileOutcome::Compiled(_)),
            "{sql}: {outcome:?}"
        );
    }
    for sql in [
        "SELECT DISTINCT ON (row_number() OVER ()) t_driverkey FROM trip",
        "SELECT DISTINCT ON (t_tripkey, row_number() OVER ()) t_driverkey FROM trip",
    ] {
        let CompileOutcome::Invalid(error) = compile(sql, &catalog, &SqlLimits::default()) else {
            panic!("expected a capability refusal: {sql}");
        };
        assert_eq!(error.code, SqlCode::Unsupported, "{sql}: {error:?}");
    }
}

#[test]
fn distinct_on_grouped_hidden_keys_preserve_invalid_sql() {
    for (sql, code) in [
        (
            "SELECT DISTINCT ON (t_tripkey) t_driverkey FROM trip GROUP BY t_driverkey",
            SqlCode::InvalidAggregate,
        ),
        (
            "SELECT DISTINCT ON (nonexistent) t_driverkey FROM trip GROUP BY t_driverkey",
            SqlCode::InvalidName,
        ),
    ] {
        let CompileOutcome::Invalid(error) = compile(sql, &catalog(), &SqlLimits::default()) else {
            panic!("expected invalid SQL: {sql}");
        };
        assert_eq!(error.code, code, "{sql}: {error:?}");
    }
}

#[test]
fn distinct_on_diagnostics_name_clause_and_key() {
    let sql = "SELECT DISTINCT ON (5) t_driverkey FROM trip";
    let CompileOutcome::Invalid(error) = compile(sql, &catalog(), &SqlLimits::default()) else {
        panic!("expected invalid position: {sql}");
    };
    assert_eq!(error.code, SqlCode::InvalidName);
    assert_eq!(error.subject, SqlSubject::Text("DISTINCT ON".into()));
    assert_eq!(error.offset, sql.find('5'));
    let sql = "SELECT DISTINCT ON (t_driverkey, t_fare) t_driverkey FROM trip ORDER BY t_tripkey";
    let CompileOutcome::Invalid(error) = compile(sql, &catalog(), &SqlLimits::default()) else {
        panic!("expected invalid prefix: {sql}");
    };
    assert_eq!(error.code, SqlCode::InvalidName);
    assert_eq!(error.offset, sql.find("t_driverkey"));
}

#[test]
fn distinct_on_window_refusal_preserves_invalid_keys() {
    let catalog = catalog();
    let queries = [
        "SELECT DISTINCT ON (nonexistent, row_number() OVER ()) t_driverkey FROM trip",
        "SELECT DISTINCT ON (row_number() OVER (), nonexistent) t_driverkey FROM trip",
        "SELECT DISTINCT ON (row_number() OVER (ORDER BY nonexistent)) t_driverkey FROM trip",
        "SELECT DISTINCT ON (row_number() OVER (PARTITION BY nonexistent)) t_driverkey FROM trip",
    ];
    let outcomes: Vec<_> = queries
        .iter()
        .map(|sql| {
            let CompileOutcome::Invalid(error) = compile(sql, &catalog, &SqlLimits::default())
            else {
                panic!("expected invalid SQL: {sql}");
            };
            (*sql, error.code)
        })
        .collect();
    for (sql, code) in outcomes {
        assert_eq!(code, SqlCode::InvalidName, "{sql}");
    }
}

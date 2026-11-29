// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The PostgreSQL connector's session behaviour, against an in-process server
//! that speaks the wire protocol ([`fake`]): cancel of abandoned scans,
//! refusal of a session inside a transaction, the read-only repeatable-read
//! snapshot, schema drift between plan and scan, identifiers and query text
//! in the statements sent, and the SRID typmod a plan takes from the row
//! description. Merge tier, no server, no device.

#![cfg(feature = "postgis")]

mod fake;

use cugeo_geometry_execution::postgis::*;
use fake::*;
use serde_json::Value;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

fn connect(server: &Server) -> PostgisConnection {
    PostgisConnection::connect_raw("user=cugeo dbname=cugeo", server.opener())
        .unwrap_or_else(|error| panic!("connect: {error}"))
}

fn table() -> PostgisSource {
    PostgisSource::table(PostgisRelation::new("public", "t").unwrap())
}

fn int4_rows(values: &[i32]) -> CopyScript {
    let mut payloads = vec![copy_header()];
    for value in values {
        payloads.push(copy_tuple(&[Some(&value.to_be_bytes())]));
    }
    payloads.push(copy_trailer());
    CopyScript::Payloads(payloads)
}

fn int4_values(batch: &PgBatch) -> Vec<i32> {
    match batch.columns()[0].values() {
        PgColumnValues::Int32(values) => values.clone(),
        other => panic!("expected int4 values, found {other:?}"),
    }
}

fn scan_all(connection: &mut PostgisConnection, plan: &PostgisScanPlan) -> Vec<i32> {
    let mut values = Vec::new();
    for batch in connection.scan(plan, BatchBounds::default()).unwrap() {
        values.extend(int4_values(&batch.unwrap()));
    }
    values
}

/// The connection answers a query and plans and scans again, and the server's
/// session holds no transaction.
fn assert_usable(connection: &mut PostgisConnection, server: &Server, context: &str) {
    assert_eq!(
        connection.query_text("SELECT 1").unwrap(),
        vec![vec![Some("1".to_string())]],
        "{context}"
    );
    assert_eq!(server.state().txn, Txn::Idle, "{context}");
    {
        let mut state = server.state();
        state.source = vec![Col::new("i", INT4, -1)];
        state.copy = int4_rows(&[7]);
    }
    let plan = connection.plan(&table()).unwrap();
    assert_eq!(scan_all(connection, &plan), vec![7], "{context}");
    assert_eq!(server.state().txn, Txn::Idle, "{context}");
}

fn only_int4(server: &Server, values: &[i32]) {
    let mut state = server.state();
    state.source = vec![Col::new("i", INT4, -1)];
    state.copy = int4_rows(values);
}

fn pad_row(index: u64) -> Vec<u8> {
    let pad = vec![b'x'; if index < 5 { 8 } else { 2000 }];
    copy_tuple(&[Some(&pad)])
}

fn endless_int4_row(index: u64) -> Vec<u8> {
    copy_tuple(&[Some(&(index as i32).to_be_bytes())])
}

// ---- Cancel of abandoned scans ---------------------------------------------

#[test]
fn a_finished_scan_commits_without_a_cancel() {
    let server = Server::new();
    let mut connection = connect(&server);
    only_int4(&server, &[1, 2, 3]);
    let plan = connection.plan(&table()).unwrap();
    assert_eq!(scan_all(&mut connection, &plan), vec![1, 2, 3]);
    assert_eq!(server.state().cancels, 0);
    assert_usable(&mut connection, &server, "after a finished scan");
}

#[test]
fn a_dropped_scan_cancels_the_copy_and_the_session_is_reusable() {
    let server = Server::new();
    let mut connection = connect(&server);
    server.state().copy = CopyScript::Endless(endless_int4_row);
    let plan = connection.plan(&table()).unwrap();
    for round in 1..=3 {
        {
            let mut scan = connection
                .scan(&plan, BatchBounds::new(1000, 1 << 20).unwrap())
                .unwrap();
            assert_eq!(scan.next_batch().unwrap().unwrap().rows(), 1000);
        }
        let state = server.state();
        assert_eq!(
            (state.cancels, state.interrupted),
            (round, round),
            "round {round}: the abandoned COPY must be canceled by a request with the session's key"
        );
        assert_eq!(state.txn, Txn::Idle, "round {round}");
    }
    assert_usable(&mut connection, &server, "after dropped scans");
}

#[test]
fn a_scan_failed_by_the_decoder_cancels_the_copy() {
    let server = Server::new();
    let mut connection = connect(&server);
    {
        let mut state = server.state();
        state.source = vec![Col::new("pad", TEXT, -1)];
        state.copy = CopyScript::Endless(pad_row);
    }
    let plan = connection.plan(&table()).unwrap();
    let error = connection
        .scan(&plan, BatchBounds::new(1000, 1024).unwrap())
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .expect_err("a 2000-byte tuple exceeds a 1024-byte bound");
    assert!(
        matches!(
            error,
            PostgisError::Copy(CopyError::TupleExceedsBatchBytes { row: 5, .. })
        ),
        "{error}"
    );
    let state = server.state();
    assert_eq!((state.cancels, state.interrupted), (1, 1));
    drop(state);
    assert_usable(&mut connection, &server, "after a failed scan");
}

#[test]
fn a_cancel_that_lands_on_the_rollback_is_retried() {
    let server = Server::new();
    let mut connection = connect(&server);
    only_int4(&server, &[1, 2, 3, 4]);
    server.state().cancel_lands_late = true;
    let plan = connection.plan(&table()).unwrap();
    {
        let mut scan = connection
            .scan(&plan, BatchBounds::new(1, 1 << 20).unwrap())
            .unwrap();
        assert!(scan.next_batch().unwrap().is_some());
    }
    let state = server.state();
    assert_eq!((state.cancels, state.interrupted), (1, 0));
    drop(state);
    assert_usable(&mut connection, &server, "after a late cancel");
}

#[test]
fn an_unsent_cancel_breaks_the_connection() {
    let server = Server::new();
    let opener = server.opener();
    let opened = Arc::new(AtomicUsize::new(0));
    let counter = opened.clone();
    let mut connection = PostgisConnection::connect_raw("user=cugeo dbname=cugeo", move || {
        let first = counter.fetch_add(1, Ordering::SeqCst) == 0;
        let stream = opener();
        async move {
            if first {
                stream.await
            } else {
                Err(std::io::Error::other("no route to the server"))
            }
        }
    })
    .unwrap();
    server.state().copy = CopyScript::Endless(endless_int4_row);
    let plan = connection.plan(&table()).unwrap();
    {
        let mut scan = connection
            .scan(&plan, BatchBounds::new(10, 1 << 20).unwrap())
            .unwrap();
        assert!(scan.next_batch().unwrap().is_some());
    }
    assert!(matches!(
        connection.query_text("SELECT 1"),
        Err(PostgisError::Broken(_))
    ));
    assert!(matches!(
        connection.plan(&table()),
        Err(PostgisError::Broken(_))
    ));
}

// ---- Sessions inside a transaction -------------------------------------------

#[test]
fn a_session_inside_a_transaction_is_refused_and_left_as_it_was() {
    let server = Server::new();
    let mut connection = connect(&server);
    only_int4(&server, &[1]);
    let plan = connection.plan(&table()).unwrap();
    let callers = [
        ("BEGIN", false, false),
        ("START TRANSACTION", false, false),
        (
            "BEGIN ISOLATION LEVEL REPEATABLE READ, READ ONLY",
            true,
            true,
        ),
    ];
    for (begin, read_only, repeatable_read) in callers {
        let copies = server.state().copies;
        connection.execute_batch(begin).unwrap();
        let caller = Txn::Open {
            read_only,
            repeatable_read,
        };
        assert_eq!(server.state().txn, caller, "{begin}");
        assert!(
            matches!(connection.plan(&table()), Err(PostgisError::NotIdle)),
            "{begin}: plan"
        );
        assert!(
            matches!(
                connection.scan(&plan, BatchBounds::default()),
                Err(PostgisError::NotIdle)
            ),
            "{begin}: scan"
        );
        assert_eq!(
            server.state().txn,
            caller,
            "{begin}: the caller's transaction"
        );
        assert_eq!(server.state().copies, copies, "{begin}: no COPY started");
        connection.execute_batch("ROLLBACK").unwrap();
        assert_usable(&mut connection, &server, begin);
    }
}

#[test]
fn a_session_in_a_failed_transaction_is_refused() {
    let server = Server::new();
    let mut connection = connect(&server);
    only_int4(&server, &[1]);
    let plan = connection.plan(&table()).unwrap();
    connection.execute_batch("BEGIN").unwrap();
    let error = connection.execute_batch("SELECT 1/0").unwrap_err();
    assert_eq!(error.sqlstate(), Some("22012"));
    assert!(matches!(
        connection.plan(&table()),
        Err(PostgisError::NotIdle)
    ));
    assert!(matches!(
        connection.scan(&plan, BatchBounds::default()),
        Err(PostgisError::NotIdle)
    ));
    assert_eq!(server.state().txn, Txn::Failed);
    connection.execute_batch("ROLLBACK").unwrap();
    assert_usable(&mut connection, &server, "after the caller's rollback");
}

// ---- Read-only snapshot ----------------------------------------------------

#[test]
fn a_scan_runs_in_a_read_only_repeatable_read_transaction() {
    let server = Server::new();
    let mut connection = connect(&server);
    server.state().copy = CopyScript::Endless(endless_int4_row);
    let plan = connection.plan(&table()).unwrap();
    let mut scan = connection
        .scan(&plan, BatchBounds::new(10, 1 << 20).unwrap())
        .unwrap();
    assert!(scan.next_batch().unwrap().is_some());
    assert_eq!(
        server.state().txn,
        Txn::Open {
            read_only: true,
            repeatable_read: true
        }
    );
}

#[test]
fn a_server_that_ignores_a_snapshot_mode_is_refused() {
    for (ignores_read_only, ignores_isolation) in [(true, false), (false, true), (true, true)] {
        let server = Server::new();
        let mut connection = connect(&server);
        only_int4(&server, &[1]);
        let plan = connection.plan(&table()).unwrap();
        {
            let mut state = server.state();
            state.ignores_read_only = ignores_read_only;
            state.ignores_isolation = ignores_isolation;
        }
        let context =
            format!("ignores read only {ignores_read_only}, isolation {ignores_isolation}");
        assert!(
            matches!(connection.plan(&table()), Err(PostgisError::Session(_))),
            "{context}: plan"
        );
        assert!(
            matches!(
                connection.scan(&plan, BatchBounds::default()),
                Err(PostgisError::Session(_))
            ),
            "{context}: scan"
        );
        assert_eq!(server.state().copies, 0, "{context}");
        {
            let mut state = server.state();
            state.ignores_read_only = false;
            state.ignores_isolation = false;
        }
        assert_usable(&mut connection, &server, &context);
    }
}

#[test]
fn a_data_modifying_source_cannot_write() {
    let server = Server::new();
    let mut connection = connect(&server);
    let writer =
        PostgisSource::query("WITH gone AS (DELETE FROM t RETURNING i) SELECT i FROM gone")
            .unwrap();
    let plan = connection.plan(&writer).unwrap();
    let error = connection
        .scan(&plan, BatchBounds::default())
        .err()
        .expect("a data-modifying query must not run");
    assert_eq!(error.sqlstate(), Some("25006"), "{error}");
    assert_eq!(server.state().writes, 0);
    assert_usable(&mut connection, &server, "after the refused write");
}

// ---- Schema drift ----------------------------------------------------------

fn capture_facts(case: &str) -> Vec<Col> {
    let answers: Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/postgis-copy-capture/answers.json"),
        )
        .unwrap(),
    )
    .unwrap();
    answers["cases"][case]["facts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|fact| {
            Col::new(
                fact["name"].as_str().unwrap(),
                fact["type_oid"].as_u64().unwrap() as u32,
                fact["typmod"].as_i64().unwrap() as i32,
            )
        })
        .collect()
}

fn drift_cases() -> Vec<(&'static str, Vec<Col>, Vec<Col>)> {
    let geometry = capture_facts("multipoint");
    let mut other_srid = geometry.clone();
    // The same family (MultiPoint) in SRID 999000, whose typmod the capture
    // lists as 255744000 for a column of family 0.
    other_srid[1].typmod = 255_744_000 | (4 << 2);
    let mut renamed = geometry.clone();
    renamed[0].name = "key".into();
    let mut widened = geometry.clone();
    widened[0].oid = 20;
    let mut added = geometry.clone();
    added.push(Col::new("extra", INT4, -1));
    vec![
        ("geometry SRID typmod", geometry.clone(), other_srid),
        ("renamed column", geometry.clone(), renamed),
        ("column type", geometry.clone(), widened),
        ("added column", geometry.clone(), added),
    ]
}

#[test]
fn a_source_that_changed_between_plan_and_scan_is_refused() {
    for (name, planned, drifted) in drift_cases() {
        let server = Server::new();
        let mut connection = connect(&server);
        {
            let mut state = server.state();
            state
                .types
                .insert(planned[1].oid, ("geometry".into(), "public".into()));
            state.source = planned.clone();
        }
        let plan = connection.plan(&table()).unwrap();
        // Unchanged, the same plan scans: the refusal below is the drift.
        connection
            .scan(&plan, BatchBounds::default())
            .unwrap()
            .for_each(|batch| {
                batch.unwrap();
            });

        server.state().source = drifted;
        let copies = server.state().copies;
        match connection.scan(&plan, BatchBounds::default()) {
            Err(PostgisError::Plan(PlanError::SchemaChanged)) => {}
            Err(other) => panic!("{name}: expected a schema change, found {other}"),
            Ok(_) => panic!("{name}: expected a schema change"),
        }
        assert_eq!(server.state().copies, copies, "{name}: no COPY started");
        assert_usable(&mut connection, &server, name);
    }
}

// ---- SRID typmod and server errors -------------------------------------------

fn capture_answer(case: &str) -> Value {
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/postgis-copy-capture/answers.json"),
    )
    .unwrap();
    let answers: Value = serde_json::from_str(&text).unwrap();
    answers["cases"][case].clone()
}

#[test]
fn a_geometry_columns_srid_comes_from_the_row_descriptions_typmod() {
    // The capture's row description of `multipoint` is the SQL oracle's own for a
    // `geometry(MultiPoint, 4326)` column; its recorded oracle is the SRID.
    let columns = capture_facts("multipoint");
    let postgis_srid = capture_answer("multipoint")["oracle"]["typmod_srid"]
        .as_i64()
        .unwrap() as i32;
    let server = Server::new();
    {
        let mut state = server.state();
        state
            .types
            .insert(columns[1].oid, ("geometry".into(), "public".into()));
        state.source = columns.clone();
    }
    let mut connection = connect(&server);
    let plan = connection.plan(&table()).unwrap();
    let geometry = plan.columns()[1].geometry.expect("a geometry column");
    assert_eq!(
        (geometry.srid, geometry.srid_source),
        (postgis_srid, SridSource::Typmod)
    );

    // An unconstrained column is never given an SRID from the data.
    let mut unconstrained = columns.clone();
    unconstrained[1].typmod = -1;
    server.state().source = unconstrained;
    match connection.plan(&table()) {
        Err(PostgisError::Plan(PlanError::UndeclaredSrid { column })) => assert_eq!(column, "geom"),
        other => panic!("expected an undeclared SRID, found {:?}", other.err()),
    }

    // Only the spatial extension's own geometry type is spatial.
    for schema in [None, Some("gis".to_string())] {
        server.state().source = columns.clone();
        server.state().postgis_schema = schema.clone();
        assert!(
            matches!(
                connection.plan(&table()),
                Err(PostgisError::Plan(PlanError::UnsupportedType { .. }))
            ),
            "PostGIS schema {schema:?}"
        );
    }
}

#[test]
fn server_errors_are_classified_by_sqlstate() {
    let server = Server::new();
    let mut connection = connect(&server);
    server.state().reject.push(("INSERT", "22023"));
    let error = connection
        .execute_batch("INSERT INTO typed VALUES ('SRID=3857;POINT(1 1)')")
        .unwrap_err();
    assert!(
        matches!(&error, PostgisError::Postgres { code: Some(code), .. } if code == "22023"),
        "{error}"
    );
    assert_eq!(error.sqlstate(), Some("22023"));
    assert_usable(&mut connection, &server, "after a server error");
}

#[test]
fn a_copy_the_server_ends_with_an_error_ends_the_scan_and_the_transaction() {
    let server = Server::new();
    let mut connection = connect(&server);
    only_int4(&server, &[1, 2, 3]);
    server.state().copy_fails_after = Some((3, "XX001"));
    let plan = connection.plan(&table()).unwrap();
    let mut scan = connection
        .scan(&plan, BatchBounds::new(1, 1 << 20).unwrap())
        .unwrap();
    let error = scan
        .by_ref()
        .collect::<Result<Vec<_>, _>>()
        .expect_err("the server's error must reach the caller");
    assert_eq!(error.sqlstate(), Some("XX001"), "{error}");
    assert!(
        scan.next_batch().unwrap().is_none(),
        "an error ends the scan"
    );
    drop(scan);
    server.state().copy_fails_after = None;
    assert_usable(&mut connection, &server, "after a failed COPY");
}

// ---- Identifiers and query text ------------------------------------------------

const HOSTILE: [&str; 12] = [
    "a\"b",
    "a\"; DROP TABLE x; --",
    "\"",
    "\"\"",
    "a b",
    ";",
    "--",
    "/*",
    "'",
    "back\\slash",
    "ünï",
    "Mixed Case",
];

fn ident(name: &str) -> Tok {
    Tok::Ident(name.into())
}

fn word(text: &str) -> Tok {
    Tok::Word(text.into())
}

/// `FROM "<schema>"."<name>"`.
fn from(schema: &str, name: &str) -> Vec<Tok> {
    vec![word("FROM"), ident(schema), Tok::Punct('.'), ident(name)]
}

fn statement(server: &Server, first_word: &str) -> Vec<Tok> {
    let parsed = server.state().parsed.clone();
    parsed
        .iter()
        .rev()
        .map(|sql| lex(sql))
        .find(|tokens| matches!(tokens.first(), Some(Tok::Word(w)) if w == first_word))
        .unwrap_or_else(|| panic!("no {first_word} statement was sent: {parsed:?}"))
}

#[test]
fn hostile_names_stay_one_quoted_identifier_in_every_statement() {
    for pair in HOSTILE.windows(2) {
        let (first, second) = (pair[0], pair[1]);
        let server = Server::new();
        server.state().source = vec![Col::new(first, INT4, -1), Col::new(second, INT4, -1)];
        let mut connection = connect(&server);
        let relation = PostgisRelation::new(first, second).unwrap();

        let whole = PostgisSource::table(relation.clone());
        connection.plan(&whole).unwrap();
        let mut expected = vec![word("SELECT"), Tok::Punct('*')];
        expected.extend(from(first, second));
        assert_eq!(
            statement(&server, "SELECT"),
            expected,
            "{first:?} {second:?}"
        );

        let projected = PostgisSource::table_columns(relation, [second, first]).unwrap();
        server.state().source = vec![Col::new(second, INT4, -1), Col::new(first, INT4, -1)];
        let plan = connection.plan(&projected).unwrap();
        connection
            .scan(&plan, BatchBounds::default())
            .unwrap()
            .for_each(|batch| {
                batch.unwrap();
            });
        let mut expected = vec![
            word("COPY"),
            Tok::Punct('('),
            word("SELECT"),
            ident(second),
            Tok::Punct(','),
            ident(first),
        ];
        expected.extend(from(first, second));
        expected.extend([
            Tok::Punct(')'),
            word("TO"),
            word("STDOUT"),
            Tok::Punct('('),
            word("FORMAT"),
            word("binary"),
            Tok::Punct(')'),
        ]);
        assert_eq!(statement(&server, "COPY"), expected, "{first:?} {second:?}");
    }
}

#[test]
fn names_a_quoted_identifier_cannot_carry_are_refused_before_any_statement() {
    let refused = |result: Result<PostgisRelation, PlanError>| {
        matches!(result, Err(PlanError::InvalidIdentifier { .. }))
    };
    assert!(refused(PostgisRelation::new("", "t")));
    assert!(refused(PostgisRelation::new("public", "a\0b")));
    assert!(refused(PostgisRelation::new("public", "x".repeat(64))));
    PostgisRelation::new("public", "x".repeat(63)).unwrap();
    let relation = PostgisRelation::new("public", "t").unwrap();
    assert!(matches!(
        PostgisSource::table_columns(relation.clone(), ["a\0"]),
        Err(PlanError::InvalidIdentifier { .. })
    ));
    assert!(matches!(
        PostgisSource::table_columns(relation, ["a", "a"]),
        Err(PlanError::DuplicateColumn(_))
    ));
    assert!(matches!(
        PostgisSource::query("SELECT 1\0"),
        Err(PlanError::InvalidQuery(_))
    ));
    assert!(matches!(
        PostgisSource::query(" ;; "),
        Err(PlanError::InvalidQuery(_))
    ));
}

#[test]
fn query_text_cannot_add_statements() {
    let server = Server::new();
    let mut connection = connect(&server);
    for hostile in [
        "SELECT 1 AS i) TO STDOUT; DROP TABLE pg_class; --",
        "SELECT 1 AS i; DROP TABLE pg_class",
        "SELECT 1 AS i;\n/* ; */ DROP TABLE pg_class",
    ] {
        let error = connection
            .plan(&PostgisSource::query(hostile).unwrap())
            .err()
            .unwrap_or_else(|| panic!("{hostile}: planned"));
        assert!(error.sqlstate().is_some(), "{hostile}: {error}");
        let state = server.state();
        assert!(
            state.simple.iter().all(|sql| !sql.contains("DROP")),
            "{hostile}: executed {:?}",
            state.simple
        );
        assert_eq!(state.txn, Txn::Idle, "{hostile}");
    }
    assert_usable(&mut connection, &server, "after hostile queries");
}

#[test]
fn a_trailing_comment_in_query_text_cannot_swallow_the_copy_wrapper() {
    let server = Server::new();
    let mut connection = connect(&server);
    let source = PostgisSource::query("SELECT 1 AS i -- trailing comment;\n").unwrap();
    let plan = connection.plan(&source).unwrap();
    connection
        .scan(&plan, BatchBounds::default())
        .unwrap()
        .for_each(|batch| {
            batch.unwrap();
        });
    let expected = vec![
        word("COPY"),
        Tok::Punct('('),
        word("SELECT"),
        word("1"),
        word("AS"),
        word("i"),
        Tok::Punct(')'),
        word("TO"),
        word("STDOUT"),
        Tok::Punct('('),
        word("FORMAT"),
        word("binary"),
        Tok::Punct(')'),
    ];
    assert_eq!(statement(&server, "COPY"), expected);
}

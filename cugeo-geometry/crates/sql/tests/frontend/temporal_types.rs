// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL resolution of dates, timestamps and intervals: the implicit
//! date to timestamp cast in comparisons, BETWEEN, IN lists and joins; date
//! +/- integer, date - date and timestamp - timestamp; Date, Timestamp and
//! Interval literals; typed NULLs with type modifiers; NULL::geometry beside
//! real geometry; and the classification of each refusal (invalid SQL is
//! TypeMismatch, a constant PostgreSQL rejects as out of range is its
//! PostgreSQL condition, valid SQL cuGeo does not run is Unsupported, an operator
//! over a source type the frontend does not represent is UnadmittedType, a
//! value past a representation limit is LimitExceeded).
//!
//! Owns: the calls, operand types, result types and literals the frontend
//! binds for these spellings, and their refusal codes. Does not own: literal
//! text parsing (unit tested in `frontend/literals.rs`), evaluation (the
//! native calendar test and the `temporal-types` live fixture) or the
//! overload catalog (cugeo-geometry-plan).

use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, CanonicalPlan, DataType, Literal, TimeUnit, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlColumnSchema, SqlDiagnostic, SqlLimits,
    SqlRelationSchema,
};

const MICROS: DataType = DataType::Timestamp {
    unit: TimeUnit::Microsecond,
};
const INTERVAL: DataType = DataType::Duration {
    unit: TimeUnit::Microsecond,
};

pub(super) fn catalog() -> SqlCatalog {
    let column = SqlColumnSchema::new;
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            {
                let columns: Vec<_> = (vec![
                    column("id", ValueType::int64(false)),
                    column("dt", ValueType::date(true)),
                    column("ts", ValueType::timestamp(TimeUnit::Microsecond, true)),
                    column("tms", ValueType::timestamp(TimeUnit::Millisecond, true)),
                    column("i4", ValueType::int32(true)),
                    column("t", ValueType::text(true)),
                    column("g", ValueType::binary(true)),
                    column(
                        "tz",
                        ValueType {
                            data: DataType::Opaque {
                                namespace: "parquet".into(),
                                name: "source-type-15".into(),
                                version: 1,
                            },
                            nullable: true,
                        },
                    ),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new("public", "tt", "tt", "tt:rows", columns, source_types)
            },
            {
                let columns: Vec<_> = (vec![
                    column("uid", ValueType::int64(false)),
                    column("uts", ValueType::timestamp(TimeUnit::Microsecond, true)),
                ])
                .into_iter()
                .collect();
                let source_types = cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .columns(&columns);
                SqlRelationSchema::new("public", "tu", "tu", "tu:rows", columns, source_types)
            },
        ])
        .unwrap();
    catalog
}

fn plan(sql: &str) -> CanonicalPlan {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan,
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => panic!("{sql}: {d:?}"),
    }
}

fn bad(sql: &str) -> SqlDiagnostic {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d,
        CompileOutcome::Compiled(_) => panic!("expected rejection: {sql}"),
    }
}

/// (operand types, result type) of every call of `operation`.
fn calls(plan: &CanonicalPlan, operation: Operation) -> Vec<(Vec<DataType>, DataType)> {
    let graph = plan.graph();
    graph
        .expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: op,
                arguments,
                ..
            } if *op == operation => Some((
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

/// Every literal with its declared type.
fn literals(plan: &CanonicalPlan) -> Vec<(Literal, DataType)> {
    plan.graph()
        .expressions
        .iter()
        .filter_map(|expression| match &expression.kind {
            BoundExprKind::Literal { value } => {
                Some((value.clone(), expression.value_type.data.clone()))
            }
            _ => None,
        })
        .collect()
}

fn has_call(sql: &str, operation: Operation, operands: &[DataType], result: DataType) {
    let found = calls(&plan(sql), operation);
    assert!(
        found.contains(&(operands.to_vec(), result)),
        "{sql}: {operation:?} {found:?}"
    );
}

#[test]
fn a_date_beside_a_timestamp_is_cast_to_timestamp() {
    for sql in [
        "SELECT id FROM tt WHERE dt < ts",
        "SELECT id FROM tt WHERE ts >= dt",
        "SELECT id FROM tt WHERE dt = ts",
        "SELECT id FROM tt WHERE dt BETWEEN ts AND ts",
        "SELECT id FROM tt WHERE ts BETWEEN dt AND DATE '2024-01-01'",
        "SELECT id FROM tt WHERE dt IN (TIMESTAMP '2024-01-01 12:00:00', ts)",
        "SELECT id FROM tt WHERE ts IN (DATE '2024-01-01', dt)",
        "SELECT id FROM tt, tu WHERE dt = uts",
        "SELECT COALESCE(dt, ts) FROM tt",
        "SELECT CASE WHEN id > 1 THEN dt ELSE ts END FROM tt",
    ] {
        has_call(sql, Operation::ToTimestamp, &[DataType::Date], MICROS);
    }
    // A Date beside a Date, or a Timestamp beside a Timestamp, needs no cast.
    for sql in [
        "SELECT id FROM tt WHERE dt < DATE '2024-01-01'",
        "SELECT id FROM tt WHERE dt IN ('2024-01-01', '2024-02-01')",
        "SELECT id FROM tt WHERE ts < tms",
    ] {
        assert!(
            calls(&plan(sql), Operation::ToTimestamp).is_empty(),
            "{sql}"
        );
    }
}

#[test]
fn date_and_timestamp_arithmetic_follows_postgresql() {
    let int4 = DataType::Int32;
    let days = [DataType::Date, int4.clone()];
    has_call(
        "SELECT dt + 1 FROM tt",
        Operation::AddDays,
        &days,
        DataType::Date,
    );
    has_call(
        "SELECT 1 + dt FROM tt",
        Operation::AddDays,
        &days,
        DataType::Date,
    );
    has_call(
        "SELECT dt + i4 FROM tt",
        Operation::AddDays,
        &days,
        DataType::Date,
    );
    has_call(
        "SELECT dt - i4 FROM tt",
        Operation::SubtractDays,
        &days,
        DataType::Date,
    );
    has_call(
        "SELECT dt - DATE '2000-01-01' FROM tt",
        Operation::SubtractDate,
        &[DataType::Date, DataType::Date],
        int4,
    );
    has_call(
        "SELECT ts - tms FROM tt",
        Operation::SubtractTimestamp,
        &[
            MICROS,
            DataType::Timestamp {
                unit: TimeUnit::Millisecond,
            },
        ],
        INTERVAL,
    );
    // timestamp - date casts the date, as PostgreSQL's implicit cast does.
    let sql = "SELECT ts - dt FROM tt";
    has_call(sql, Operation::ToTimestamp, &[DataType::Date], MICROS);
    has_call(
        sql,
        Operation::SubtractTimestamp,
        &[MICROS, MICROS],
        INTERVAL,
    );
}

#[test]
fn temporal_literals_are_exact() {
    let found = literals(&plan(
        "SELECT id FROM tt WHERE dt IN (DATE '1970-01-02', '1969-12-31')\
         AND ts > TIMESTAMP '1970-01-01 00:00:01.5'\
         AND ts - tms < INTERVAL '1 day 02:00:00'",
    ));
    for expected in [
        (Literal::Date(1), DataType::Date),
        (Literal::Date(-1), DataType::Date),
        (Literal::Timestamp(1_500_000), MICROS),
        (Literal::Duration(26 * 3_600_000_000), INTERVAL),
    ] {
        assert!(found.contains(&expected), "{expected:?}: {found:?}");
    }
    // A date before year 1 and a wide year are PostgreSQL dates.
    let found = literals(&plan(
        "SELECT id FROM tt WHERE dt > DATE '4714-11-24 BC' AND dt < DATE '5874897-12-31'",
    ));
    assert!(found.contains(&(Literal::Date(-2_440_588), DataType::Date)));
    assert!(found.contains(&(Literal::Date(2_145_042_905), DataType::Date)));
    // Timestamp input as PostgreSQL reads it: BC and wide years, a fraction
    // rounded to microseconds, 24:00:00, `epoch`, and a zone it ignores; a
    // date with a time part is that date.
    let found = literals(&plan(
        "SELECT id FROM tt WHERE ts > TIMESTAMP '4714-11-24 00:00:00 BC'\
         AND ts < '12345-06-07 08:09:10'\
         AND ts <> TIMESTAMP '1970-01-01 00:00:00.0000025'\
         AND ts <> '1970-01-01 24:00:00' AND ts <> 'epoch'\
         AND ts <> '1970-01-01 00:00:00.000001+05:30' AND dt <> '1970-01-03 23:59:59.9999999'",
    ));
    let day = 86_400_000_000i64;
    for expected in [
        Literal::Timestamp(-2_440_588 * day),
        Literal::Timestamp(327_416_976_550_000_000),
        Literal::Timestamp(2),
        Literal::Timestamp(day),
        Literal::Timestamp(0),
        Literal::Timestamp(1),
    ] {
        assert!(
            found.contains(&(expected.clone(), MICROS)),
            "{expected:?}: {found:?}"
        );
    }
    assert!(
        found.contains(&(Literal::Date(2), DataType::Date)),
        "{found:?}"
    );
}

#[test]
fn typed_nulls_keep_their_modified_type() {
    for (sql, data) in [
        ("SELECT NULL::timestamp(3) FROM tt", MICROS),
        ("SELECT NULL::interval(0) FROM tt", INTERVAL),
        ("SELECT NULL::interval hour to minute FROM tt", INTERVAL),
        ("SELECT NULL::interval second(3) FROM tt", INTERVAL),
        // PostgreSQL reduces a precision above 6 to 6 with a warning.
        ("SELECT NULL::timestamp(7) FROM tt", MICROS),
        (
            "SELECT NULL::numeric(10,2) FROM tt",
            DataType::Decimal {
                precision: 10,
                scale: 2,
            },
        ),
        (
            "SELECT NULL::varchar(5) FROM tt",
            ValueType::text(true).data,
        ),
        ("SELECT NULL::date FROM tt", DataType::Date),
    ] {
        let found = literals(&plan(sql));
        assert!(
            found.contains(&(Literal::Null, data.clone())),
            "{sql}: {found:?}"
        );
    }
    // PostgreSQL 15 and later admit a negative scale and a scale above the
    // precision; such a NULL is an unconstrained numeric NULL (the NULL
    // numeric constant is core:to_numeric of a NULL integer).
    for sql in [
        "SELECT NULL::numeric(5,6) FROM tt",
        "SELECT NULL::numeric(3,-1) FROM tt",
        "SELECT NULL::numeric(50,2) FROM tt",
    ] {
        has_call(
            sql,
            Operation::ToNumeric,
            &[DataType::Decimal {
                precision: 1,
                scale: 0,
            }],
            DataType::Numeric,
        );
    }
    for sql in [
        "SELECT NULL::numeric(0) FROM tt",
        "SELECT NULL::numeric(5,1001) FROM tt",
        "SELECT NULL::numeric(5,-1001) FROM tt",
    ] {
        assert_eq!(bad(sql).code, SqlCode::TypeMismatch, "{sql}");
    }
    assert_eq!(
        bad("SELECT NULL::date(3) FROM tt").code,
        SqlCode::TypeMismatch
    );
    // A value that already satisfies the modifier is an exact identity; one
    // the modifier would round or truncate is valid SQL cuGeo does not run.
    for sql in [
        "SELECT TIMESTAMP '2024-01-01 00:00:01.5'::timestamp(1) FROM tt",
        "SELECT INTERVAL '1.5 seconds'::interval(3) FROM tt",
        "SELECT ts::timestamp(6) FROM tt",
    ] {
        plan(sql);
    }
    for sql in [
        "SELECT TIMESTAMP '2024-01-01 00:00:01.25'::timestamp(1) FROM tt",
        "SELECT ts::timestamp(3) FROM tt",
        "SELECT INTERVAL '90 minutes'::interval hour FROM tt",
        // A value cast to a numeric no Decimal carries needs a run-time
        // check (rounding to a negative scale, or the range below 1).
        "SELECT 20::numeric(3,-1) FROM tt",
        "SELECT 0.001::numeric(5,6) FROM tt",
        "SELECT (i4 + 0.5)::numeric(50,2) FROM tt",
    ] {
        let d = bad(sql);
        assert_eq!(d.code, SqlCode::Unsupported, "{sql}: {d:?}");
    }
}

#[test]
fn a_null_geometry_sits_beside_real_geometry() {
    for sql in [
        "SELECT COALESCE(ST_GeomFromWKB(g), NULL::geometry) FROM tt",
        "SELECT ST_X(ST_GeomFromWKB(g)), NULL::geometry FROM tt",
        "SELECT id FROM tt WHERE ST_DWithin(ST_GeomFromWKB(g), NULL::geometry, 1.0) IS NULL",
    ] {
        plan(sql);
    }
}

#[test]
fn an_operator_over_an_opaque_source_column_is_an_unadmitted_type() {
    // PostgreSQL resolves each of these for timestamptz (tz - tz and tz - ts
    // are intervals; tz + tz has no operator), but the frontend cannot
    // resolve operators over a type it does not represent.
    for sql in [
        "SELECT tz - tz FROM tt",
        "SELECT tz - ts FROM tt",
        "SELECT ts - tz FROM tt",
        "SELECT tz + tz FROM tt",
        "SELECT id FROM tt WHERE tz < tz",
        "SELECT id FROM tt WHERE tz = ts",
        "SELECT ts::timestamptz - ts::timestamptz FROM tt",
        // NULLIF selects a value of the opaque type (PostgreSQL resolves
        // timestamptz = timestamptz).
        "SELECT NULLIF(tz, tz) FROM tt",
    ] {
        let d = bad(sql);
        assert_eq!(d.code, SqlCode::UnadmittedType, "{sql}: {d:?}");
    }
}

/// PostgreSQL selects geography values in NULLIF (geography = geography),
/// COALESCE and CASE; the frontend selects none, a missing capability.
#[test]
fn a_conditional_over_a_geography_source_column_is_an_unadmitted_type() {
    let mut catalog = catalog();
    let DataType::Geometry(geometry) =
        ValueType::geometry([cugeo_geometry_plan::Family::Point], true).data
    else {
        unreachable!()
    };
    let field = &mut catalog.tables[0].declaration.fields[7];
    assert_eq!(field.name, "tz");
    field.value_type.data = DataType::Geography(geometry);
    catalog.tables[0].source_types.insert(
        cugeo_geometry_plan::FieldId(7),
        cugeo_geometry_sql::SqlTypeKey::new("public", "geography"),
    );
    for sql in [
        "SELECT NULLIF(tz, tz) FROM tt",
        "SELECT NULLIF(tz, NULL) FROM tt",
        "SELECT COALESCE(tz, tz) FROM tt",
        "SELECT CASE WHEN i4 > 0 THEN tz END FROM tt",
    ] {
        match compile(sql, &catalog, &SqlLimits::default()) {
            CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => {
                assert_eq!(d.code, SqlCode::UnadmittedType, "{sql}: {d:?}")
            }
            CompileOutcome::Compiled(_) => panic!("must not compile: {sql}"),
        }
    }
}

#[test]
fn refusals_are_classified() {
    // Invalid SQL: PostgreSQL has no such operator.
    for sql in [
        "SELECT id FROM tt WHERE t = i4",
        "SELECT id FROM tt WHERE t < 1",
        "SELECT id FROM tt WHERE t IS NOT DISTINCT FROM i4",
        "SELECT CASE t WHEN 1 THEN 'a' END FROM tt",
        "SELECT dt + dt FROM tt",
        "SELECT dt * 2 FROM tt",
        "SELECT ts + 1 FROM tt",
        // No prefix minus for dates, timestamps or text.
        "SELECT -dt FROM tt",
        "SELECT -ts FROM tt",
        "SELECT -t FROM tt",
        "SELECT -'1' FROM tt",
        "SELECT dt * '2' FROM tt",
    ] {
        let d = bad(sql);
        assert_eq!(d.code, SqlCode::TypeMismatch, "{sql}: {d:?}");
    }
    // Several candidates for an unknown operand: 42725, as the reference
    // probes `(NULL::date + NULL)` and `(NULL + NULL::date)` record.
    for sql in [
        "SELECT dt + '1' FROM tt",
        "SELECT '1' + dt FROM tt",
        "SELECT dt + NULL FROM tt",
    ] {
        let d = bad(sql);
        assert_eq!(d.code, SqlCode::AmbiguousFunction, "{sql}: {d:?}");
    }
    assert!(bad("SELECT dt + '1' FROM tt")
        .detail
        .contains("operator is not unique: date + unknown"));
    assert!(bad("SELECT -dt FROM tt")
        .detail
        .contains("operator does not exist: - date"));
    // The unknown operand takes the other's type where that operator exists.
    has_call(
        "SELECT dt - NULL FROM tt",
        Operation::SubtractDate,
        &[DataType::Date, DataType::Date],
        DataType::Int32,
    );
    has_call(
        "SELECT '2024-01-02' - ts FROM tt",
        Operation::SubtractTimestamp,
        &[MICROS, MICROS],
        INTERVAL,
    );
    // Input PostgreSQL 18.6 rejects as out of range (22008, and 22009 for
    // the zone displacement): invalid SQL.
    for sql in [
        "SELECT id FROM tt WHERE ts < TIMESTAMP '2100-02-29 00:00:00'",
        "SELECT id FROM tt WHERE ts < TIMESTAMP '2024-13-01'",
        "SELECT id FROM tt WHERE ts < '2024-01-01 24:00:01'",
        "SELECT id FROM tt WHERE ts < '294277-01-01'",
        "SELECT id FROM tt WHERE dt = '2023-02-29 00:00:00'",
        "SELECT id FROM tt WHERE dt = DATE '2024-02-30'",
        "SELECT id FROM tt WHERE dt < DATE '5874898-01-01'",
    ] {
        let d = bad(sql);
        assert_eq!(d.code, SqlCode::DatetimeValueOutOfRange, "{sql}: {d:?}");
        assert_eq!(d.code.sqlstate(), Some("22008"), "{sql}");
    }
    let sql = "SELECT id FROM tt WHERE ts < '2024-01-01 00:00:00+16'";
    let d = bad(sql);
    assert_eq!(
        d.code,
        SqlCode::InvalidTimeZoneDisplacementValue,
        "{sql}: {d:?}"
    );
    assert_eq!(d.code.sqlstate(), Some("22009"), "{sql}");
    for sql in [
        "SELECT id FROM tt WHERE ts < 'infinity'",
        "SELECT id FROM tt WHERE dt > '-infinity'",
        "SELECT id FROM tt WHERE ts < 'now'",
        "SELECT id FROM tt WHERE dt = 'today'",
        "SELECT id FROM tt WHERE ts < '2024-01-01 00:00:00 Europe/Paris'",
        "SELECT ts + '1 day' FROM tt",
    ] {
        let d = bad(sql);
        assert_eq!(d.code, SqlCode::Unsupported, "{sql}: {d:?}");
    }
    // Valid SQL cuGeo does not run.
    for sql in [
        "SELECT ts + INTERVAL '1 hour' FROM tt",
        "SELECT dt - INTERVAL '1 day' FROM tt",
        "SELECT INTERVAL '1 hour' + ts FROM tt",
    ] {
        let d = bad(sql);
        assert_eq!(d.code, SqlCode::UnadmittedFunction, "{sql}: {d:?}");
    }
    // Timestamps PostgreSQL accepts past the 64-bit microsecond count.
    for sql in [
        "SELECT id FROM tt WHERE ts < DATE '294247-01-11'",
        "SELECT id FROM tt WHERE ts < TIMESTAMP '294250-01-01 00:00:00'",
    ] {
        let d = bad(sql);
        assert_eq!(d.code, SqlCode::LimitExceeded, "{sql}: {d:?}");
    }
    // The last day a microsecond timestamp holds is admitted.
    plan("SELECT id FROM tt WHERE ts < DATE '294247-01-10'");
}

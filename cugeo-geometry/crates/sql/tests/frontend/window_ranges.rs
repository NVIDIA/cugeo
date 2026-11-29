// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RANGE frames with offsets: the offset's type as PostgreSQL 17's
//! `transformFrameOffset` chooses it from the ORDER BY key's `in_range`
//! support, the values it reads, PostgreSQL's errors for invalid frames, and
//! the forms that are gaps (kept apart from the invalid ones).

use cugeo_geometry_plan::*;
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlLimits, SqlRelationSchema,
};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

/// A table `r` with a column of every ORDER BY key type.
const KEYS: &str = r#"[{"schema": "public", "name": "r", "input": "r", "row_domain": "r-rows", "columns": [
  {"name": "i4", "value_type": {"data": {"kind": "Int32"}, "nullable": true}, "geometry_typmod": null},
  {"name": "i8", "value_type": {"data": {"kind": "Int64"}, "nullable": true}, "geometry_typmod": null},
  {"name": "f8", "value_type": {"data": {"kind": "Float64"}, "nullable": true}, "geometry_typmod": null},
  {"name": "nm", "value_type": {"data": {"kind": "Decimal", "detail": {"precision": 20, "scale": 4}}, "nullable": true}, "geometry_typmod": null},
  {"name": "d", "value_type": {"data": {"kind": "Date"}, "nullable": true}, "geometry_typmod": null},
  {"name": "ts", "value_type": {"data": {"kind": "Timestamp", "detail": {"unit": "microsecond"}}, "nullable": true}, "geometry_typmod": null},
  {"name": "tx", "value_type": {"data": {"kind": "Text", "detail": {"encoding": "utf8", "comparison": "binary"}}, "nullable": true}, "geometry_typmod": null},
  {"name": "b", "value_type": {"data": {"kind": "Boolean"}, "nullable": true}, "geometry_typmod": null}
], "source_types": {"i4":{"schema":"pg_catalog","name":"int4"},
  "i8":{"schema":"pg_catalog","name":"int8"}, "f8":{"schema":"pg_catalog","name":"float8"},
  "nm":{"schema":"pg_catalog","name":"numeric"}, "d":{"schema":"pg_catalog","name":"date"},
  "ts":{"schema":"pg_catalog","name":"timestamp"}, "tx":{"schema":"pg_catalog","name":"text"},
  "b":{"schema":"pg_catalog","name":"bool"}}}]"#;

fn catalog() -> SqlCatalog {
    let mut relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    relations.extend(serde_json::from_str::<Vec<SqlRelationSchema>>(KEYS).unwrap());
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

/// The frame of the query's only window function.
fn frame(sql: &str) -> WindowFrame {
    let compiled = match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:#?}"),
    };
    let frames: Vec<WindowFrame> = compiled
        .plan
        .graph()
        .relations
        .iter()
        .flat_map(|r| match &r.kind {
            BoundRelationKind::Window { functions, .. } => {
                functions.iter().map(|f| f.frame).collect()
            }
            _ => vec![],
        })
        .collect();
    assert_eq!(frames.len(), 1, "{sql}");
    frames[0]
}

fn refusal(sql: &str) -> (SqlCode, String) {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => (d.code, d.detail),
        CompileOutcome::Compiled(_) => panic!("expected a refusal: {sql}"),
    }
}

fn over(order: &str, frame: &str) -> String {
    format!("SELECT COUNT(*) OVER (ORDER BY {order} RANGE {frame}) FROM r")
}

fn interval(months: i32, days: i32, micros: i64) -> FrameOffset {
    FrameOffset::Interval(CalendarInterval {
        months,
        days,
        micros,
    })
}

#[test]
fn offsets_take_the_type_of_the_key_in_range() {
    use FrameBound::{CurrentRow, Following, Preceding};
    use FrameOffset::{Float64, Integer, Numeric};
    let cases = [
        // int8 key: int4, int8 and untyped offsets are bigints.
        (
            "i8",
            "BETWEEN 1 PRECEDING AND 3000000000 FOLLOWING",
            Preceding(Integer(1)),
            Following(Integer(3_000_000_000)),
        ),
        (
            "i8",
            "BETWEEN '0x10' PRECEDING AND 2::int4 FOLLOWING",
            Preceding(Integer(16)),
            Following(Integer(2)),
        ),
        // int4 key: an untyped offset reads as int4, an int8 stays int8.
        (
            "i4",
            "BETWEEN ' 7 ' PRECEDING AND 9223372036854775807 FOLLOWING",
            Preceding(Integer(7)),
            Following(Integer(i64::MAX)),
        ),
        // Negative offsets are carried: in_range raises 22013 when it runs.
        (
            "i8",
            "BETWEEN -2 PRECEDING AND CURRENT ROW",
            Preceding(Integer(-2)),
            CurrentRow,
        ),
        // numeric key: exact numerics, trailing zeros in the exponent.
        (
            "nm",
            "BETWEEN 1.50 PRECEDING AND 2 FOLLOWING",
            Preceding(Numeric {
                coefficient: 15,
                exponent: -1,
            }),
            Following(Numeric {
                coefficient: 2,
                exponent: 0,
            }),
        ),
        (
            "nm",
            "BETWEEN '1e40' PRECEDING AND '-0.000_1' FOLLOWING",
            Preceding(Numeric {
                coefficient: 1,
                exponent: 40,
            }),
            Following(Numeric {
                coefficient: -1,
                exponent: -4,
            }),
        ),
        (
            "nm",
            "BETWEEN 9223372036854775808 PRECEDING AND 0 FOLLOWING",
            Preceding(Numeric {
                coefficient: 9_223_372_036_854_775_808,
                exponent: 0,
            }),
            Following(Numeric {
                coefficient: 0,
                exponent: 0,
            }),
        ),
        // 38-digit coefficients (past 64 bits) stay exact.
        (
            "nm",
            "BETWEEN 99999999999999999999999999999999999999 PRECEDING AND '-12345678901234567890.123' FOLLOWING",
            Preceding(Numeric {
                coefficient: 10i128.pow(38) - 1,
                exponent: 0,
            }),
            Following(Numeric {
                coefficient: -12_345_678_901_234_567_890_123,
                exponent: -3,
            }),
        ),
        // float8 key: integers, numerics and text convert to float8.
        (
            "f8",
            "BETWEEN 0.1 PRECEDING AND 'Infinity' FOLLOWING",
            Preceding(Float64(0.1f64.to_bits())),
            Following(Float64(f64::INFINITY.to_bits())),
        ),
        (
            "f8",
            "BETWEEN 9007199254740993 PRECEDING AND 'NaN' FOLLOWING",
            Preceding(Float64(9_007_199_254_740_992f64.to_bits())),
            Following(Float64(f64::NAN.to_bits())),
        ),
        // date, timestamp and interval keys: PostgreSQL intervals, months,
        // days and microseconds kept apart.
        (
            "ts",
            "BETWEEN INTERVAL '6 days' PRECEDING AND '1 hour'::interval FOLLOWING",
            Preceding(interval(0, 6, 0)),
            Following(interval(0, 0, 3_600_000_000)),
        ),
        (
            "d",
            "BETWEEN '1 day' PRECEDING AND CURRENT ROW",
            Preceding(interval(0, 1, 0)),
            CurrentRow,
        ),
        (
            "ts - d",
            "BETWEEN '-1 day' PRECEDING AND '00:00:00.5' FOLLOWING",
            Preceding(interval(0, -1, 0)),
            Following(interval(0, 0, 500_000)),
        ),
        (
            "ts",
            "BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW",
            Preceding(interval(1, 0, 0)),
            CurrentRow,
        ),
        (
            "d DESC",
            "BETWEEN '1 year 2 mons 3 days 04:00' PRECEDING AND '1.5 months'::interval FOLLOWING",
            Preceding(interval(14, 3, 4 * 3_600 * 1_000_000)),
            Following(interval(1, 15, 0)),
        ),
        (
            "ts - d",
            "BETWEEN '1 month -40 days' PRECEDING AND '2 years ago' FOLLOWING",
            Preceding(interval(1, -40, 0)),
            Following(interval(-24, 0, 0)),
        ),
    ];
    for (key, clause, start, end) in cases {
        let sql = over(key, clause);
        let frame = frame(&sql);
        assert_eq!(frame.unit, FrameUnit::Range, "{sql}");
        let float_nan = matches!(end, Following(Float64(bits)) if f64::from_bits(bits).is_nan());
        assert_eq!(frame.start, start, "{sql}");
        if float_nan {
            assert!(
                matches!(frame.end, Following(Float64(bits)) if f64::from_bits(bits).is_nan()),
                "{sql}"
            );
        } else {
            assert_eq!(frame.end, end, "{sql}");
        }
    }
}

/// Invalid frames: PostgreSQL's parse-time errors with its messages.
#[test]
fn invalid_range_offsets_raise_postgres_errors() {
    use SqlCode::*;
    for (sql, expected, needle) in [
        (
            over("i8, nm", "1 PRECEDING"),
            InvalidAggregate,
            "RANGE with offset PRECEDING/FOLLOWING requires exactly one ORDER BY column",
        ),
        (
            "SELECT COUNT(*) OVER (RANGE 1 PRECEDING) FROM r".into(),
            InvalidAggregate,
            "requires exactly one ORDER BY column",
        ),
        (
            over("tx", "1 PRECEDING"),
            TypeMismatch,
            "RANGE with offset PRECEDING/FOLLOWING is not supported for column type text",
        ),
        (
            over("b", "1 PRECEDING"),
            TypeMismatch,
            "not supported for column type boolean",
        ),
        (
            over("i8", "1.5 PRECEDING"),
            TypeMismatch,
            "not supported for column type bigint and offset type numeric",
        ),
        (
            over("i4", "BETWEEN CURRENT ROW AND 2.5 FOLLOWING"),
            TypeMismatch,
            "not supported for column type integer and offset type numeric",
        ),
        (
            over("i8", "'1'::text PRECEDING"),
            TypeMismatch,
            "not supported for column type bigint and offset type text",
        ),
        (
            over("nm", "1::float8 PRECEDING"),
            TypeMismatch,
            "not supported for column type numeric and offset type double precision",
        ),
        (
            over("f8", "INTERVAL '1 day' PRECEDING"),
            TypeMismatch,
            "not supported for column type double precision and offset type interval",
        ),
        (
            over("ts", "1 PRECEDING"),
            TypeMismatch,
            "not supported for column type timestamp without time zone and offset type integer",
        ),
        (
            over("d", "true PRECEDING"),
            TypeMismatch,
            "not supported for column type date and offset type boolean",
        ),
        (
            over("i4", "'3000000000' PRECEDING"),
            LimitExceeded,
            "value \"3000000000\" is out of range for type integer",
        ),
        (
            over("i8", "'x' PRECEDING"),
            InvalidTextRepresentation,
            "invalid input syntax for type bigint: \"x\"",
        ),
        (
            over("nm", "'1.2.3' PRECEDING"),
            InvalidTextRepresentation,
            "invalid input syntax for type numeric: \"1.2.3\"",
        ),
        (
            over("i8", "i4 PRECEDING"),
            InvalidName,
            "argument of RANGE must not contain variables",
        ),
        (
            over("i8", "BETWEEN NULL PRECEDING AND CURRENT ROW"),
            InvalidAggregate,
            "frame starting offset must not be null",
        ),
        (
            over("ts", "BETWEEN CURRENT ROW AND NULL::interval FOLLOWING"),
            InvalidAggregate,
            "frame ending offset must not be null",
        ),
    ] {
        let (code, detail) = refusal(&sql);
        assert_eq!(code, expected, "{sql}: {detail}");
        assert!(detail.contains(needle), "{sql}: {detail}");
    }
}

/// Gaps: forms PostgreSQL accepts that are not admitted.
#[test]
fn range_offset_gaps_are_unsupported() {
    for (sql, needle) in [
        (
            over("i8", "1 + 1 PRECEDING"),
            "only a constant RANGE frame offset",
        ),
        (
            over("nm", "'NaN'::numeric PRECEDING"),
            "NaN and infinite numeric frame offsets",
        ),
        (
            over("nm", "1.1234567890123456789012345678901234567890 PRECEDING"),
            "38 significant digits",
        ),
        (over("nm", "2.5::numeric(3,1) PRECEDING"), "type modifier"),
        (over("ts", "'1.01 years' PRECEDING"), "whole months"),
        (
            over("i8", "BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE TIES"),
            "EXCLUDE",
        ),
    ] {
        let (code, detail) = refusal(&sql);
        assert_eq!(code, SqlCode::Unsupported, "{sql}: {detail}");
        assert!(detail.contains(needle), "{sql}: {detail}");
    }
}

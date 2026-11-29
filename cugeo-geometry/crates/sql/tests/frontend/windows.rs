// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Window calls: binding to canonical Window relations, PostgreSQL 17 result
//! types, frames, placement after GROUP BY/HAVING, and precise refusals.

use cugeo_geometry_plan::*;
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlLimits, SqlRelationSchema, SqlTypeKey,
};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

fn ok(sql: &str) -> CompiledSql {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:#?}"),
    }
}

fn bad(sql: &str) -> String {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d.detail,
        CompileOutcome::Compiled(_) => panic!("expected rejection: {sql}"),
    }
}

/// (partition count, order count, functions) of every Window relation.
fn windows(compiled: &CompiledSql) -> Vec<(usize, usize, Vec<BoundWindowFunction>)> {
    compiled
        .plan
        .graph()
        .relations
        .iter()
        .filter_map(|r| match &r.kind {
            BoundRelationKind::Window {
                partition,
                order,
                functions,
                ..
            } => Some((partition.len(), order.len(), functions.clone())),
            _ => None,
        })
        .collect()
}

fn result_types(compiled: &CompiledSql) -> Vec<ValueType> {
    compiled
        .plan
        .graph()
        .result
        .fields
        .iter()
        .map(|f| f.value_type.clone())
        .collect()
}

#[test]
fn ranking_functions_bind_with_postgres_types() {
    let compiled = ok("SELECT t_tripkey, row_number() OVER w0, rank() OVER (PARTITION BY t_driverkey ORDER BY t_fare DESC), \
         dense_rank() OVER (PARTITION BY t_driverkey ORDER BY t_fare DESC), percent_rank() OVER (ORDER BY t_fare), \
         cume_dist() OVER (ORDER BY t_fare), ntile(4) OVER (ORDER BY t_fare) FROM trip"
        .replace("OVER w0", "OVER (PARTITION BY t_driverkey ORDER BY t_fare DESC)")
        .as_str());
    let types = result_types(&compiled);
    assert_eq!(types[1], ValueType::int64(false));
    assert_eq!(types[2], ValueType::int64(false));
    assert_eq!(types[3], ValueType::int64(false));
    assert_eq!(types[4], ValueType::float64(false));
    assert_eq!(types[5], ValueType::float64(false));
    assert_eq!(types[6], ValueType::int32(true));
    // One Window per distinct specification; equal specifications share one.
    let windows = windows(&compiled);
    assert_eq!(windows.len(), 2, "{windows:?}");
    assert_eq!((windows[0].0, windows[0].1, windows[0].2.len()), (1, 1, 3));
    assert_eq!((windows[1].0, windows[1].1, windows[1].2.len()), (0, 1, 3));
}

#[test]
fn aggregates_over_windows_follow_postgres_frames_and_types() {
    let compiled = ok(
        "SELECT t_tripkey, SUM(t_tripkey) OVER (ORDER BY t_tripkey), \
         COUNT(*) OVER (), AVG(t_fare) OVER (PARTITION BY t_driverkey), \
         MAX(t_fare) OVER (ORDER BY t_tripkey ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING), \
         MIN(t_tripkey) OVER (ORDER BY t_tripkey ROWS UNBOUNDED PRECEDING) FROM trip",
    );
    let types = result_types(&compiled);
    assert_eq!(types[1], ValueType::decimal(38, 0, true)); // sum(int8) is numeric
    assert_eq!(types[2], ValueType::int64(false));
    assert_eq!(types[3], ValueType::numeric(true));
    assert_eq!(types[4], ValueType::decimal(15, 5, true));
    let frames: Vec<WindowFrame> = windows(&compiled)
        .into_iter()
        .flat_map(|(_, _, f)| f.into_iter().map(|f| f.frame))
        .collect();
    assert!(frames.contains(&WindowFrame::default()));
    assert!(frames.contains(&WindowFrame {
        unit: FrameUnit::Rows,
        start: FrameBound::Preceding(FrameOffset::Count(2)),
        end: FrameBound::Following(FrameOffset::Count(1)),
    }));
    assert!(frames.contains(&WindowFrame {
        unit: FrameUnit::Rows,
        start: FrameBound::UnboundedPreceding,
        end: FrameBound::CurrentRow,
    }));
}

#[test]
fn offsets_and_values() {
    let compiled = ok("SELECT lag(t_fare) OVER (ORDER BY t_tripkey), lead(t_fare, 2, t_tip) OVER (ORDER BY t_tripkey), \
         lag(t_tripkey, -1) OVER (ORDER BY t_tripkey), first_value(t_fare) OVER (ORDER BY t_tripkey), \
         last_value(t_tripkey) OVER (ORDER BY t_tripkey ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) FROM trip");
    let kinds: Vec<BoundWindowKind> = windows(&compiled)
        .into_iter()
        .flat_map(|(_, _, f)| f.into_iter().map(|f| f.kind))
        .collect();
    assert!(kinds.contains(&BoundWindowKind::Lag { offset: 1 }));
    assert!(kinds.contains(&BoundWindowKind::Lead { offset: 2 }));
    assert!(kinds.contains(&BoundWindowKind::Lead { offset: 1 }));
    assert_eq!(result_types(&compiled)[0], ValueType::decimal(15, 5, true));
}

#[test]
fn windows_see_grouped_rows_and_compose_with_subqueries() {
    // The window reads the aggregate's outputs: SUM(COUNT(*)) OVER (...).
    let compiled = ok(
        "SELECT t_driverkey, COUNT(*) AS n, SUM(COUNT(*)) OVER (ORDER BY t_driverkey) AS running, \
         rank() OVER (ORDER BY COUNT(*) DESC) FROM trip GROUP BY t_driverkey HAVING COUNT(*) > 1",
    );
    let graph = compiled.plan.graph();
    let window = graph
        .relations
        .iter()
        .find(|r| matches!(r.kind, BoundRelationKind::Window { .. }))
        .unwrap();
    let BoundRelationKind::Window { input, .. } = window.kind else {
        unreachable!()
    };
    let below = graph.relations.iter().find(|r| r.id == input).unwrap();
    assert!(
        matches!(below.kind, BoundRelationKind::Filter { .. }),
        "{:?}",
        below.kind
    );
    // The top-N per group idiom: a Filter over the Window's output.
    for sql in [
        "SELECT * FROM (SELECT t_driverkey, t_tripkey, row_number() OVER (PARTITION BY t_driverkey ORDER BY t_fare DESC, t_tripkey) AS rn FROM trip) r WHERE rn <= 3",
        "WITH ranked AS (SELECT t_tripkey, rank() OVER (ORDER BY t_fare DESC NULLS LAST) AS rk FROM trip) SELECT t_tripkey FROM ranked WHERE rk < 3 ORDER BY rk, t_tripkey LIMIT 5",
        "SELECT DISTINCT t_driverkey, COUNT(*) OVER (PARTITION BY t_driverkey) FROM trip",
    ] {
        ok(sql);
    }
}

/// Kinds of the relations from the result down its first inputs.
fn spine(compiled: &CompiledSql) -> Vec<&'static str> {
    let graph = compiled.plan.graph();
    let mut out = Vec::new();
    let BoundRoot::Relation { relation: mut id } = graph.root else {
        unreachable!()
    };
    loop {
        let r = graph.relations.iter().find(|r| r.id == id).unwrap();
        let (name, next) = match &r.kind {
            BoundRelationKind::Project { input, .. } => ("Project", Some(*input)),
            BoundRelationKind::Sort { input, .. } => ("Sort", Some(*input)),
            BoundRelationKind::Limit { input, .. } => ("Limit", Some(*input)),
            BoundRelationKind::Filter { input, .. } => ("Filter", Some(*input)),
            BoundRelationKind::Window { input, .. } => ("Window", Some(*input)),
            _ => ("other", None),
        };
        out.push(name);
        match next {
            Some(next) => id = next,
            None => return out,
        }
    }
}

#[test]
fn hidden_order_keys_sort_before_the_projection() {
    // ORDER BY reads rn, which the projection drops: the rows are sorted (and,
    // with LIMIT, cut) below the Project, with or without a LIMIT.
    let unbounded = ok(
        "WITH cand AS (SELECT t_tripkey, t_fare, row_number() OVER (PARTITION BY t_driverkey \
         ORDER BY t_fare DESC, t_tripkey) AS rn FROM trip) \
         SELECT t_tripkey, t_fare FROM cand WHERE rn < 4 ORDER BY t_tripkey, rn",
    );
    assert_eq!(&spine(&unbounded)[..3], ["Project", "Sort", "Filter"]);
    assert_eq!(
        unbounded.plan.graph().result.order,
        "relation-defined lexicographic order; ties unspecified"
    );
    let bounded = ok("SELECT t_tripkey FROM trip ORDER BY t_fare DESC, t_tripkey LIMIT 3");
    assert_eq!(&spine(&bounded)[..3], ["Project", "Limit", "Sort"]);
    assert_eq!(
        bounded.plan.graph().result.order,
        "relation-defined lexicographic TopK order; ties unspecified"
    );
    let plain = ok("SELECT t_tripkey FROM trip ORDER BY t_fare");
    assert_eq!(&spine(&plain)[..2], ["Project", "Sort"]);
    // Aggregates and DISTINCT keep their refusals.
    for (sql, needle) in [
        (
            "SELECT t_driverkey FROM trip GROUP BY t_driverkey ORDER BY COUNT(*)",
            "aggregate ORDER BY keys",
        ),
        (
            "SELECT DISTINCT t_driverkey FROM trip ORDER BY t_fare",
            "must appear in select list",
        ),
    ] {
        let detail = bad(sql);
        assert!(detail.contains(needle), "{sql}: {detail}");
    }
}

#[test]
fn refusals_are_precise() {
    for (sql, needle) in [
        ("SELECT t_tripkey FROM trip WHERE row_number() OVER () > 1", "not allowed"),
        ("SELECT t_driverkey FROM trip GROUP BY t_driverkey HAVING rank() OVER () > 1", "not allowed"),
        ("SELECT row_number() FROM trip", "requires an OVER clause"),
        ("SELECT sum(row_number() OVER ()) OVER () FROM trip", "nested"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE TIES) FROM trip", "EXCLUDE"),
        ("SELECT COUNT(DISTINCT t_tripkey) OVER () FROM trip", "DISTINCT"),
        ("SELECT date_trunc('month', t_pickuptime) OVER () FROM trip", "not a window function"),
    ] {
        let detail = bad(sql);
        assert!(detail.contains(needle), "{sql}: {detail}");
    }
}

fn code(sql: &str) -> cugeo_geometry_sql::SqlCode {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d.code,
        CompileOutcome::Compiled(_) => panic!("expected rejection: {sql}"),
    }
}

/// lag/lead(anycompatible, integer, anycompatible): the value and the
/// default take their common type, as COALESCE's arguments do.
#[test]
fn lag_lead_defaults_take_the_common_type() {
    let compiled = ok("SELECT lag(t_tripkey, 1, 0) OVER (ORDER BY t_tripkey), \
         lag(t_fare, 1, NULL) OVER (ORDER BY t_tripkey), \
         lead(t_tripkey, 1, 1.5) OVER (ORDER BY t_tripkey), \
         lag(t_fare::float8, 1, 0) OVER (ORDER BY t_tripkey), \
         lag(t_pickuptime, 1, t_dropofftime) OVER (ORDER BY t_tripkey) FROM trip");
    let types = result_types(&compiled);
    assert_eq!(types[0], ValueType::int64(true));
    assert_eq!(types[1], ValueType::decimal(15, 5, true));
    assert_eq!(types[2], ValueType::numeric(true));
    assert_eq!(types[3], ValueType::float64(true));
    assert!(matches!(types[4].data, DataType::Timestamp { .. }));
    // The offset is an int4 (lag(integer, bigint) does not exist).
    assert_eq!(
        code("SELECT lag(t_tripkey, 2147483648) OVER (ORDER BY t_tripkey) FROM trip"),
        cugeo_geometry_sql::SqlCode::UndefinedFunction
    );
}

/// PostgreSQL evaluates a window call in ORDER BY; this frontend refuses it
/// as unsupported, not as an invalid query (WHERE and HAVING are invalid).
#[test]
fn window_calls_in_order_by_are_unsupported() {
    let sql = "SELECT t_tripkey FROM trip ORDER BY row_number() OVER (ORDER BY t_fare)";
    assert_eq!(code(sql), cugeo_geometry_sql::SqlCode::Unsupported);
    assert!(bad(sql).contains("ORDER BY"), "{}", bad(sql));
    assert_eq!(
        code("SELECT t_tripkey FROM trip WHERE row_number() OVER () > 1"),
        cugeo_geometry_sql::SqlCode::InvalidAggregate
    );
}

/// PostgreSQL's min(bytea) and max(bytea) are window aggregates too; window
/// values here carry no bytea, so they are refused as unsupported. sum(bytea)
/// does not exist in PostgreSQL.
#[test]
fn window_min_max_over_bytea_are_unsupported() {
    for sql in [
        "SELECT min(t_pickuploc) OVER () FROM trip",
        "SELECT max(t_pickuploc) OVER (ORDER BY t_tripkey) FROM trip",
    ] {
        assert_eq!(code(sql), cugeo_geometry_sql::SqlCode::Unsupported, "{sql}");
    }
    assert_eq!(
        code("SELECT sum(t_pickuploc) OVER () FROM trip"),
        cugeo_geometry_sql::SqlCode::UndefinedFunction
    );
}

fn frames(compiled: &CompiledSql) -> Vec<WindowFrame> {
    windows(compiled)
        .into_iter()
        .flat_map(|(_, _, f)| f.into_iter().map(|f| f.frame))
        .collect()
}

/// GROUPS frames count peer groups; offsets are bigint constants (an
/// integer past int4, a numeric literal, a text literal, an int4/int8/numeric
/// cast), read as PostgreSQL 17 reads each (expected values from it).
#[test]
fn groups_frames_and_bigint_offsets() {
    let compiled = ok("SELECT SUM(t_fare) OVER (ORDER BY t_driverkey GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW), \
         COUNT(*) OVER (PARTITION BY t_custkey ORDER BY t_driverkey GROUPS BETWEEN 3000000000 PRECEDING AND 2 FOLLOWING), \
         COUNT(*) OVER (ORDER BY t_driverkey ROWS BETWEEN '5' PRECEDING AND 2::int8 FOLLOWING), \
         COUNT(*) OVER (ORDER BY t_driverkey ROWS BETWEEN CAST(9223372036854775807 AS bigint) PRECEDING AND 1.5::int4 FOLLOWING), \
         MIN(t_fare) OVER (ORDER BY t_driverkey GROUPS 2 PRECEDING), \
         COUNT(*) OVER (ORDER BY t_driverkey ROWS BETWEEN 2.5 PRECEDING AND 0.49 FOLLOWING), \
         COUNT(*) OVER (ORDER BY t_driverkey ROWS BETWEEN '0x1f' PRECEDING AND ' +1_0 ' FOLLOWING), \
         COUNT(*) OVER (ORDER BY t_driverkey ROWS BETWEEN '1.5'::numeric PRECEDING AND 25e-1 FOLLOWING), \
         COUNT(*) OVER (ORDER BY t_driverkey GROUPS BETWEEN 1_000.4 PRECEDING AND '0b11'::int4 FOLLOWING), \
         COUNT(*) OVER (ORDER BY t_driverkey ROWS BETWEEN 0x10 PRECEDING AND -0.4 FOLLOWING) FROM trip");
    let frames = frames(&compiled);
    for frame in [
        WindowFrame {
            unit: FrameUnit::Groups,
            start: FrameBound::Preceding(FrameOffset::Count(1)),
            end: FrameBound::CurrentRow,
        },
        WindowFrame {
            unit: FrameUnit::Groups,
            start: FrameBound::Preceding(FrameOffset::Count(3_000_000_000)),
            end: FrameBound::Following(FrameOffset::Count(2)),
        },
        WindowFrame {
            unit: FrameUnit::Rows,
            start: FrameBound::Preceding(FrameOffset::Count(5)),
            end: FrameBound::Following(FrameOffset::Count(2)),
        },
        WindowFrame {
            unit: FrameUnit::Rows,
            start: FrameBound::Preceding(FrameOffset::Count(i64::MAX as u64)),
            end: FrameBound::Following(FrameOffset::Count(2)),
        },
        WindowFrame {
            unit: FrameUnit::Groups,
            start: FrameBound::Preceding(FrameOffset::Count(2)),
            end: FrameBound::CurrentRow,
        },
        WindowFrame {
            unit: FrameUnit::Rows,
            start: FrameBound::Preceding(FrameOffset::Count(3)),
            end: FrameBound::Following(FrameOffset::Count(0)),
        },
        // int8in reads 0x, 0o and 0b digits, underscores and blanks.
        WindowFrame {
            unit: FrameUnit::Rows,
            start: FrameBound::Preceding(FrameOffset::Count(31)),
            end: FrameBound::Following(FrameOffset::Count(10)),
        },
        // '1.5'::numeric and 25e-1 are numerics: they round.
        WindowFrame {
            unit: FrameUnit::Rows,
            start: FrameBound::Preceding(FrameOffset::Count(2)),
            end: FrameBound::Following(FrameOffset::Count(3)),
        },
        WindowFrame {
            unit: FrameUnit::Groups,
            start: FrameBound::Preceding(FrameOffset::Count(1000)),
            end: FrameBound::Following(FrameOffset::Count(3)),
        },
        WindowFrame {
            unit: FrameUnit::Rows,
            start: FrameBound::Preceding(FrameOffset::Count(16)),
            end: FrameBound::Following(FrameOffset::Count(0)),
        },
    ] {
        assert!(frames.contains(&frame), "{frame:?} not in {frames:?}");
    }
}

/// Invalid frames are invalid queries with PostgreSQL's messages; EXCLUDE
/// is a gap (RANGE offsets: `window_ranges.rs`).
#[test]
fn frame_errors_follow_postgres() {
    use cugeo_geometry_sql::SqlCode::*;
    for (sql, expected, needle) in [
        ("SELECT COUNT(*) OVER (GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM trip", InvalidAggregate, "GROUPS mode requires an ORDER BY clause"),
        ("SELECT COUNT(*) OVER (PARTITION BY t_custkey GROUPS UNBOUNDED PRECEDING) FROM trip", InvalidAggregate, "GROUPS mode requires an ORDER BY clause"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS BETWEEN NULL PRECEDING AND CURRENT ROW) FROM trip", InvalidAggregate, "frame starting offset must not be null"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey GROUPS BETWEEN CURRENT ROW AND NULL::bigint FOLLOWING) FROM trip", InvalidAggregate, "frame ending offset must not be null"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS BETWEEN -1 PRECEDING AND CURRENT ROW) FROM trip", InvalidAggregate, "frame starting offset must not be negative"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey GROUPS BETWEEN CURRENT ROW AND -3000000000 FOLLOWING) FROM trip", InvalidAggregate, "frame ending offset must not be negative"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey GROUPS 99999999999999999999 PRECEDING) FROM trip", LimitExceeded, "bigint out of range"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS true PRECEDING) FROM trip", TypeMismatch, "argument of ROWS must be type bigint, not type boolean"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 'x' PRECEDING) FROM trip", InvalidTextRepresentation, "invalid input syntax for type bigint"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 3000000000::int4 PRECEDING) FROM trip", LimitExceeded, "integer out of range"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS t_driverkey PRECEDING) FROM trip", InvalidName, "argument of ROWS must not contain variables"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey, t_fare RANGE BETWEEN 1 PRECEDING AND CURRENT ROW) FROM trip", InvalidAggregate, "requires exactly one ORDER BY column"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW EXCLUDE GROUP) FROM trip", Unsupported, "EXCLUDE"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 1 + 1 PRECEDING) FROM trip", Unsupported, "constant integer frame offset"),
        // Text reads by int8in/int4in, with PostgreSQL's errors.
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS '9223372036854775808' PRECEDING) FROM trip", LimitExceeded, "value \"9223372036854775808\" is out of range for type bigint"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS '1__0' PRECEDING) FROM trip", InvalidTextRepresentation, "invalid input syntax for type bigint: \"1__0\""),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS '2147483648'::int4 PRECEDING) FROM trip", NumericValueOutOfRange, "value \"2147483648\" is out of range for type integer"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS '1.5'::int4 PRECEDING) FROM trip", InvalidTextRepresentation, "invalid input syntax for type integer: \"1.5\""),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 99999999999999999999::int4 PRECEDING) FROM trip", LimitExceeded, "integer out of range"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS '1e19'::numeric PRECEDING) FROM trip", LimitExceeded, "bigint out of range"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 1e100 PRECEDING) FROM trip", LimitExceeded, "bigint out of range"),
        // A numeric overflows the integer type it is next cast to.
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS '1e19'::numeric::int4 PRECEDING) FROM trip", LimitExceeded, "integer out of range"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS '0x8000000000000000'::numeric::int4 PRECEDING) FROM trip", LimitExceeded, "integer out of range"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS '1e19'::numeric::int8::int4 PRECEDING) FROM trip", LimitExceeded, "bigint out of range"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 3000000000.4::numeric::int4 PRECEDING) FROM trip", LimitExceeded, "integer out of range"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS -0.5 PRECEDING) FROM trip", InvalidAggregate, "frame starting offset must not be negative"),
        // A type modifier rounds the value (2.45::numeric(40,1) is 2.5, so
        // 3) or checks it: not admitted. NaN and Infinity are gaps too.
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 2.45::numeric(40,1) PRECEDING) FROM trip", Unsupported, "type modifier"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 15::numeric(5,-1) PRECEDING) FROM trip", Unsupported, "type modifier"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 2::numeric(3,0) PRECEDING) FROM trip", Unsupported, "type modifier"),
        ("SELECT COUNT(*) OVER (ORDER BY t_tripkey ROWS 'NaN'::numeric PRECEDING) FROM trip", Unsupported, "constant integer frame offset"),
    ] {
        assert_eq!(code(sql), expected, "{sql}: {}", bad(sql));
        let detail = bad(sql);
        assert!(detail.contains(needle), "{sql}: {detail}");
    }
}

/// lag/lead with a NULL offset are NULL on every row (of the value's, or
/// with a default the common, type).
#[test]
fn lag_lead_null_offsets_are_null() {
    let compiled = ok(
        "SELECT t_tripkey, lag(t_fare, NULL) OVER (ORDER BY t_tripkey), \
         lead(t_tripkey, NULL::int, 1.5) OVER (ORDER BY t_tripkey), \
         lag(t_driverkey, NULL, 0) OVER (PARTITION BY t_custkey ORDER BY t_tripkey) FROM trip",
    );
    let types = result_types(&compiled);
    assert_eq!(types[1], ValueType::decimal(15, 5, true));
    assert_eq!(types[2], ValueType::numeric(true));
    assert_eq!(types[3].data, DataType::Int64);
    assert!(windows(&compiled).is_empty(), "{:?}", windows(&compiled));
    // An int8 NULL matches no lag/lead signature, as in PostgreSQL.
    assert_eq!(
        code("SELECT lag(t_tripkey, NULL::bigint) OVER (ORDER BY t_tripkey) FROM trip"),
        cugeo_geometry_sql::SqlCode::UndefinedFunction
    );
}

/// Named windows resolve to the specifications PostgreSQL gives them.
#[test]
fn named_windows_resolve_like_postgres() {
    let named = ok("SELECT t_tripkey, rank() OVER w, SUM(t_fare) OVER (w ROWS BETWEEN 1 PRECEDING AND CURRENT ROW), \
         COUNT(*) OVER v, row_number() OVER (p ORDER BY t_tripkey), COUNT(*) OVER g FROM trip \
         WINDOW p AS (PARTITION BY t_driverkey), w AS (p ORDER BY t_fare DESC), v AS (w), \
         g AS (ORDER BY t_custkey GROUPS 1 PRECEDING), unused AS (ORDER BY t_tripkey ROWS NULL PRECEDING)");
    let inline = ok("SELECT t_tripkey, rank() OVER (PARTITION BY t_driverkey ORDER BY t_fare DESC), \
         SUM(t_fare) OVER (PARTITION BY t_driverkey ORDER BY t_fare DESC ROWS BETWEEN 1 PRECEDING AND CURRENT ROW), \
         COUNT(*) OVER (PARTITION BY t_driverkey ORDER BY t_fare DESC), \
         row_number() OVER (PARTITION BY t_driverkey ORDER BY t_tripkey), \
         COUNT(*) OVER (ORDER BY t_custkey GROUPS 1 PRECEDING) FROM trip");
    assert_eq!(windows(&named), windows(&inline));
    assert_eq!(result_types(&named), result_types(&inline));
    // An unused named window is analysed but never runs: its NULL offset
    // raises nothing.
    ok("SELECT t_tripkey FROM trip WINDOW w AS (ORDER BY t_fare ROWS NULL PRECEDING)");
    // A window clause in a subquery is that query's own.
    ok(
        "SELECT s.k, COUNT(*) OVER w FROM (SELECT t_driverkey AS k, rank() OVER w AS r FROM trip \
        WINDOW w AS (ORDER BY t_fare)) s WINDOW w AS (PARTITION BY s.k)",
    );
    use cugeo_geometry_sql::SqlCode::*;
    for (sql, expected, needle) in [
        ("SELECT COUNT(*) OVER w FROM trip", InvalidName, "window \"w\" does not exist"),
        ("SELECT COUNT(*) OVER (w ORDER BY t_fare) FROM trip", InvalidName, "window \"w\" does not exist"),
        ("SELECT COUNT(*) OVER v FROM trip WINDOW v AS (w), w AS (ORDER BY t_fare)", InvalidName, "window \"w\" does not exist"),
        ("SELECT COUNT(*) OVER w FROM trip WINDOW w AS (ORDER BY t_fare), w AS ()", InvalidAggregate, "window \"w\" is already defined"),
        ("SELECT COUNT(*) OVER (w PARTITION BY t_custkey) FROM trip WINDOW w AS (ORDER BY t_fare)", InvalidAggregate, "cannot override PARTITION BY clause of window \"w\""),
        ("SELECT COUNT(*) OVER (w ORDER BY t_tripkey) FROM trip WINDOW w AS (ORDER BY t_fare)", InvalidAggregate, "cannot override ORDER BY clause of window \"w\""),
        ("SELECT COUNT(*) OVER (w) FROM trip WINDOW w AS (ORDER BY t_fare ROWS 1 PRECEDING)", InvalidAggregate, "cannot copy window \"w\" because it has a frame clause (omit the parentheses in this OVER clause)"),
        ("SELECT COUNT(*) OVER v FROM trip WINDOW w AS (ORDER BY t_fare RANGE UNBOUNDED PRECEDING), v AS (w)", InvalidAggregate, "cannot copy window \"w\" because it has a frame clause"),
        ("SELECT t_tripkey FROM trip WINDOW w AS (ORDER BY no_such_column)", InvalidName, ""),
        ("SELECT t_tripkey FROM trip WINDOW w AS (PARTITION BY t_custkey GROUPS 1 PRECEDING)", InvalidAggregate, "GROUPS mode requires an ORDER BY clause"),
        ("SELECT COUNT(*) OVER w FROM trip WINDOW w AS (ORDER BY t_fare ROWS NULL PRECEDING)", InvalidAggregate, "frame starting offset must not be null"),
        ("SELECT COUNT(*) FROM trip WINDOW w AS (ORDER BY t_fare)", InvalidAggregate, ""),
    ] {
        let detail = bad(sql);
        assert!(detail.contains(needle), "{sql}: {detail}");
        assert_eq!(code(sql), expected, "{sql}: {detail}");
    }
}

/// PostgreSQL hints "omit the parentheses" only at a bare `OVER (w)`, not
/// when the OVER clause adds ORDER BY or a frame.
#[test]
fn copy_window_hint_is_for_a_bare_over_clause() {
    for (sql, hinted) in [
        ("SELECT COUNT(*) OVER (w) FROM trip WINDOW w AS (ORDER BY t_fare ROWS 1 PRECEDING)", true),
        ("SELECT COUNT(*) OVER (w ROWS 2 PRECEDING) FROM trip WINDOW w AS (ORDER BY t_fare ROWS 1 PRECEDING)", false),
        ("SELECT COUNT(*) OVER (w ORDER BY t_fare) FROM trip WINDOW w AS (PARTITION BY t_custkey ROWS 1 PRECEDING)", false),
    ] {
        let detail = bad(sql);
        assert!(detail.contains("cannot copy window \"w\" because it has a frame clause"), "{sql}: {detail}");
        assert_eq!(detail.contains("omit the parentheses"), hinted, "{sql}: {detail}");
    }
}

#[test]
fn anyelement_windows_reject_direct_unknown_values() {
    for sql in [
        "SELECT COALESCE(first_value('xy') OVER (), 'z') AS v",
        "SELECT first_value('xy') OVER () AS v",
        "SELECT last_value('xy') OVER () AS v",
        "SELECT lag('xy') OVER () AS v",
        "SELECT lag('xy', 1) OVER () AS v",
        "SELECT lead('xy') OVER () AS v",
        "SELECT lead('xy', 1) OVER () AS v",
        "SELECT first_value(NULL) OVER () AS v",
        "SELECT last_value(NULL) OVER () AS v",
        "SELECT lag(NULL) OVER () AS v",
        "SELECT lead(NULL, 1) OVER () AS v",
        "SELECT COALESCE(last_value('xy') OVER (), 'z') AS v",
        "SELECT COALESCE(lag('xy') OVER (), 'z') AS v",
        "SELECT COALESCE(lead('xy', 1) OVER (), 'z') AS v",
        "SELECT v FROM (SELECT first_value('xy') OVER () AS v) s",
        "SELECT t_tripkey, first_value('xy') OVER (ORDER BY t_tripkey) FROM trip",
        "SELECT t_tripkey, lag('xy', 1) OVER (ORDER BY t_tripkey) FROM trip",
    ] {
        match compile(sql, &catalog(), &SqlLimits::default()) {
            CompileOutcome::Invalid(d) => {
                assert_eq!(
                    d.code,
                    cugeo_geometry_sql::SqlCode::TypeMismatch,
                    "{sql}: {d:?}"
                );
            }
            other => panic!("{sql}: {other:?}"),
        }
    }
}

#[test]
fn resolved_window_values_keep_sql_type_and_nullability() {
    for (sql, base, ty) in [
        (
            "SELECT lag('xy', 1, 'z') OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT lead('xy', 1, 'z') OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT lag(NULL, 1, NULL) OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT lag(NULL, 1, 'z') OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT first_value(v) OVER () FROM (SELECT 'xy' AS v) s",
            "text",
            ValueType::text(true),
        ),
        (
            "WITH s AS (SELECT 'xy' AS v) SELECT first_value(v) OVER () FROM s",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT first_value(v) OVER () FROM (SELECT NULL AS v) s",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT first_value('xy'::text) OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT first_value(NULL::text) OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT first_value(1) OVER ()",
            "int4",
            ValueType::int32(true),
        ),
        (
            "SELECT first_value(1::int8) OVER ()",
            "int8",
            ValueType::int64(true),
        ),
        (
            "SELECT first_value(true) OVER ()",
            "bool",
            ValueType::boolean(true),
        ),
        (
            "SELECT last_value(NULL::boolean) OVER ()",
            "bool",
            ValueType::boolean(true),
        ),
    ] {
        let compiled = ok(sql);
        assert_eq!(result_types(&compiled), vec![ty], "{sql}");
        assert_eq!(
            compiled.result_columns()[0].sql_type,
            Some(SqlTypeKey::new("pg_catalog", base)),
            "{sql}"
        );
        assert_eq!(compiled.result_columns()[0].typmod, -1, "{sql}");
    }
    let derived = ok("SELECT COALESCE(first_value(v) OVER (), 'z') FROM (SELECT 'xy' AS v) s");
    assert_eq!(
        derived.result_columns()[0].sql_type,
        Some(SqlTypeKey::new("pg_catalog", "text"))
    );
    let typed = ok("SELECT COALESCE(first_value(NULL::text) OVER (), 'z')");
    assert_eq!(
        typed.result_columns()[0].sql_type,
        Some(SqlTypeKey::new("pg_catalog", "text"))
    );
}

#[test]
fn declared_window_parameters_keep_their_sql_identity() {
    for (base, ty, sql) in [
        (
            "text",
            ValueType::text(true),
            "SELECT first_value($1) OVER ()",
        ),
        (
            "text",
            ValueType::text(true),
            "SELECT COALESCE(first_value($1) OVER (), 'z')",
        ),
        (
            "int8",
            ValueType::int64(true),
            "SELECT first_value($1) OVER ()",
        ),
        (
            "text",
            ValueType::text(true),
            "SELECT lag($1, 1, 'z') OVER ()",
        ),
    ] {
        let mut c = catalog();
        c.parameters.insert(1, ty.clone());
        c.parameter_types
            .insert(1, SqlTypeKey::new("pg_catalog", base));
        let CompileOutcome::Compiled(compiled) = compile(sql, &c, &SqlLimits::default()) else {
            panic!("{sql} with {base} parameter did not compile");
        };
        assert_eq!(
            compiled.parameter_types()["1"],
            SqlTypeKey::new("pg_catalog", base)
        );
        assert_eq!(
            compiled.result_columns()[0].sql_type,
            Some(SqlTypeKey::new("pg_catalog", base))
        );
    }
    match compile(
        "SELECT first_value($1) OVER ()",
        &catalog(),
        &SqlLimits::default(),
    ) {
        CompileOutcome::NeedsBindings(d) => {
            assert_eq!(d.code, cugeo_geometry_sql::SqlCode::MissingDeclaration)
        }
        other => panic!("undeclared parameter: {other:?}"),
    }
}

#[test]
fn three_argument_lag_lead_keep_compatible_common_types() {
    for (sql, base, ty) in [
        (
            "SELECT lag('xy', 1, 'z') OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT lag(NULL, 1, 'z') OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT lag('xy'::text, 1, NULL) OVER ()",
            "text",
            ValueType::text(true),
        ),
        (
            "SELECT lag(t_tripkey, 1, 0) OVER (ORDER BY t_tripkey) FROM trip",
            "int8",
            ValueType::int64(true),
        ),
        (
            "SELECT lead(t_tripkey, 1, NULL) OVER (ORDER BY t_tripkey) FROM trip",
            "int8",
            ValueType::int64(true),
        ),
        (
            "SELECT lead(t_tripkey, 1, 0) OVER (ORDER BY t_tripkey) FROM trip",
            "int8",
            ValueType::int64(true),
        ),
        (
            "SELECT lag(t_tripkey, 1, 0.5) OVER (ORDER BY t_tripkey) FROM trip",
            "numeric",
            ValueType::numeric(true),
        ),
    ] {
        let compiled = ok(sql);
        assert_eq!(result_types(&compiled), vec![ty], "{sql}");
        assert_eq!(
            compiled.result_columns()[0].sql_type,
            Some(SqlTypeKey::new("pg_catalog", base)),
            "{sql}"
        );
    }
    // The reference has no common type for bigint and boolean and raises
    // 42883 (`lag(bigint, integer, boolean)` with OVER in
    // tests/fixtures/reference-catalog).
    assert_eq!(
        code("SELECT lag(t_tripkey, 1, true) OVER (ORDER BY t_tripkey) FROM trip"),
        cugeo_geometry_sql::SqlCode::UndefinedFunction
    );
    let mut c = catalog();
    c.parameters.insert(1, ValueType::int32(true));
    c.parameter_types
        .insert(1, SqlTypeKey::new("pg_catalog", "int4"));
    let sql = "SELECT lag(t_tripkey, 1, $1) OVER (ORDER BY t_tripkey) FROM trip";
    let CompileOutcome::Compiled(compiled) = compile(sql, &c, &SqlLimits::default()) else {
        panic!("declared int4 default did not compile");
    };
    assert_eq!(
        compiled.parameter_types()["1"],
        SqlTypeKey::new("pg_catalog", "int4")
    );
    assert_eq!(
        compiled.result_columns()[0].sql_type,
        Some(SqlTypeKey::new("pg_catalog", "int8"))
    );
}

#[test]
fn other_window_signatures_resolve_unknown_values_independently() {
    for (sql, base) in [
        ("SELECT count('xy') OVER ()", "int8"),
        ("SELECT min('xy') OVER ()", "text"),
        ("SELECT max('xy') OVER ()", "text"),
        ("SELECT count(NULL) OVER ()", "int8"),
        ("SELECT min(NULL) OVER ()", "text"),
    ] {
        let compiled = ok(sql);
        assert_eq!(
            compiled.result_columns()[0].sql_type,
            Some(SqlTypeKey::new("pg_catalog", base)),
            "{sql}"
        );
    }
}

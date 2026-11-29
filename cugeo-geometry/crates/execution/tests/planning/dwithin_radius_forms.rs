// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]
//! Tier-0 DWithin radius forms (CPU only: no GPU, no data files).
//!
//! How each constant radius spelling plans end to end (SQL, Normalize,
//! Select): every constant numeric cast is a Float64 literal by the time Select
//! reads it, so integer, negative and int8 radii plan as the same stage program
//! as the float8 literal they denote. A NULL radius reaches the planner as a
//! typed NULL float8.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{SelectOptions, Selection, StageImplementation},
};
use cugeo_geometry_plan::{BoundExprKind, DataType, Literal, ValueType};
use cugeo_geometry_sql::{CompileOutcome, SqlCatalog, SqlLimits, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn catalog() -> SqlCatalog {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

fn select(sql: &str) -> Result<Selection, String> {
    let catalog = catalog();
    let mut config = FileQueryConfig::new(catalog);
    config.select = SelectOptions::default();
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .map(|planned| planned.selection().clone())
    .map_err(|error| error.to_string())
}

/// The radius parameter of the one DWithin stage of `sql`'s stage program.
fn staged_radius(sql: &str) -> (StageImplementation, String) {
    let selection = select(sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
    let plan = selection
        .stage_plan()
        .unwrap_or_else(|| panic!("{sql}: not a stage program: {}", selection.explain_json()));
    let [stage] = plan
        .stages
        .iter()
        .filter(|stage| {
            stage.parameters.get("predicate").map(String::as_str) == Some("spatial:dwithin")
        })
        .collect::<Vec<_>>()[..]
    else {
        panic!("{sql}: expected one DWithin stage: {plan:?}")
    };
    (stage.implementation, stage.parameters["radius"].clone())
}

const GROUPED: &str = "SELECT b.b_buildingkey, COUNT(*) AS n FROM trip t JOIN building b \
     ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), RADIUS) \
     GROUP BY b.b_buildingkey";

/// Each cast spelling plans exactly like the float8 literal PostgreSQL
/// converts it to, in both operand orders.
#[test]
fn constant_cast_radii_plan_as_their_float8_literal() {
    for (radius, value) in [
        ("1::float8", 1.0_f64),
        ("0::float8", 0.0),
        ("(-1)::float8", -1.0),
        ("(-1)", -1.0),
        ("CAST(2 AS DOUBLE PRECISION)", 2.0),
        ("1::bigint::float8", 1.0),
        // 2^53 + 1 converts to 2^53 (round to nearest, ties to even).
        ("9007199254740993::bigint::float8", 9_007_199_254_740_992.0),
        ("9007199254740993", 9_007_199_254_740_992.0),
    ] {
        for operands in [
            "ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)",
            "ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(t.t_pickuploc)",
        ] {
            let sql = GROUPED
                .replace(
                    "ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)",
                    operands,
                )
                .replace("RADIUS", radius);
            let literal = GROUPED
                .replace(
                    "ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)",
                    operands,
                )
                .replace("RADIUS", &format!("'{value:?}'::float8"));
            let (implementation, planned) = staged_radius(&sql);
            assert_eq!(implementation, StageImplementation::SpatialJoin);
            assert_eq!(planned, value.to_string(), "{sql}");
            assert_eq!(
                select(&sql).unwrap().explain_json(),
                select(&literal).unwrap().explain_json(),
                "{sql} does not plan like {literal}"
            );
        }
    }
}

/// The fold is not specific to joins: a single-input DWithin filter admits
/// an integer-cast radius too.
#[test]
fn constant_cast_radii_plan_in_a_dwithin_filter() {
    let sql = |radius: &str| {
        format!(
            "SELECT COUNT(*) FROM trip t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), \
             ST_GeomFromText('POINT (-73.98 40.75)'), {radius})"
        )
    };
    for (radius, literal) in [("1::float8", "1.0"), ("(-2)::float8", "-2.0")] {
        let cast = select(&sql(radius)).unwrap_or_else(|error| panic!("{radius}: {error}"));
        assert!(
            cast.stage_plan().is_some(),
            "{radius}: {}",
            cast.explain_json()
        );
        assert_eq!(
            cast.explain_json(),
            select(&sql(literal)).unwrap().explain_json(),
            "{radius}"
        );
    }
}

/// `NULL` and `NULL::float8` (and a NULL cast through int4) reach the planner
/// as a typed NULL float8 literal, never as a conversion call.
#[test]
fn null_radii_reach_the_planner_as_a_typed_null() {
    for radius in ["NULL", "NULL::float8", "NULL::integer::float8"] {
        let sql = GROUPED.replace("RADIUS", radius);
        let CompileOutcome::Compiled(compiled) =
            cugeo_geometry_sql::compile(&sql, &catalog(), &SqlLimits::default())
        else {
            panic!("{sql} did not compile")
        };
        let graph = compiled.plan.graph();
        let argument = graph
            .expressions
            .iter()
            .find_map(|e| match &e.kind {
                BoundExprKind::Call {
                    operation: cugeo_geometry_plan::catalog::Operation::DWithin,
                    arguments,
                    ..
                } => Some(arguments[2]),
                _ => None,
            })
            .expect("DWithin call");
        let occurrence = &graph.expressions[argument.0 as usize];
        assert_eq!(
            occurrence.kind,
            BoundExprKind::Literal {
                value: Literal::Null
            },
            "{radius}"
        );
        assert_eq!(occurrence.value_type.data, DataType::Float64, "{radius}");
        assert_eq!(occurrence.value_type, ValueType::float64(true), "{radius}");
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Access to the stored PostgreSQL COPY-binary capture in
//! `tests/fixtures/postgis-copy-capture`: its cases, the row descriptions and
//! captured SQL answers recorded beside them, and the connector plan and decode of each.
use cugeo_geometry_execution::postgis::{
    BatchBounds, ColumnFacts, CopyBinaryDecoder, CopyError, PgBatch, PlanError, PostgisRelation,
    PostgisScanPlan, PostgisSource,
};
use serde_json::Value;
use std::{fs, path::PathBuf, sync::OnceLock};

const SCHEMA: &str = "capture";
const ATTRIBUTES: &str = "Attrs \"Quoted\"";
/// Odd, so that field headers and values straddle chunk boundaries.
const CHUNK: usize = 61;

pub fn directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/postgis-copy-capture")
}

fn read_json(name: &str) -> Value {
    let path = directory().join(name);
    serde_json::from_slice(&fs::read(&path).unwrap_or_else(|error| panic!("{path:?}: {error}")))
        .unwrap()
}

pub fn manifest() -> &'static Value {
    static MANIFEST: OnceLock<Value> = OnceLock::new();
    MANIFEST.get_or_init(|| read_json("manifest.json"))
}

pub fn answers() -> &'static Value {
    static ANSWERS: OnceLock<Value> = OnceLock::new();
    ANSWERS.get_or_init(|| read_json("answers.json"))
}

fn cases() -> &'static [Value] {
    manifest()["cases"].as_array().unwrap()
}

pub fn case(name: &str) -> &'static Value {
    cases()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("the capture has no case {name}"))
}

pub fn answer(name: &str) -> &'static Value {
    &answers()["cases"][name]
}

fn facts(name: &str) -> Vec<ColumnFacts> {
    answer(name)["facts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|fact| ColumnFacts {
            name: fact["name"].as_str().unwrap().into(),
            type_oid: fact["type_oid"].as_u64().unwrap() as u32,
            type_name: fact["type_name"].as_str().unwrap().into(),
            type_schema: fact["type_schema"].as_str().unwrap().into(),
            typmod: fact["typmod"].as_i64().unwrap() as i32,
        })
        .collect()
}

/// The source the capture's select reads, without SRID declarations.
pub fn source(name: &str) -> PostgisSource {
    let relation = |table: &str| PostgisRelation::new(SCHEMA, table).unwrap();
    let query = |sql: &str| PostgisSource::query(sql).unwrap();
    match name {
        "mixed-srid" => PostgisSource::table(relation("mixed")),
        "attributes" => PostgisSource::table(relation(ATTRIBUTES)),
        "attributes-projection" => {
            PostgisSource::table_columns(relation(ATTRIBUTES), ["t", "i"]).unwrap()
        }
        "points" => PostgisSource::table_columns(relation("points"), ["geom"]).unwrap(),
        "computed-srid" => query("SELECT ST_SetSRID(ST_MakePoint(1, 2), 4326) AS g"),
        "geography" => query("SELECT 'SRID=4326;POINT(1 2)'::geography AS g"),
        "unconstrained-numeric" => query("SELECT 1.5::numeric AS n"),
        "undeclared-computed" => query("SELECT ST_MakePoint(1, 2) AS g"),
        "jsonb" => query("SELECT '{}'::jsonb AS j"),
        table => PostgisSource::table(relation(table)),
    }
}

fn declared(name: &str, mut source: PostgisSource) -> PostgisSource {
    for (column, srid) in case(name)["srids"].as_object().unwrap() {
        source = source.with_srid(column, srid.as_i64().unwrap() as i32);
    }
    source
}

pub fn resolve(name: &str, source: &PostgisSource) -> Result<PostgisScanPlan, PlanError> {
    let schema = answers()["postgis_schema"].as_str().unwrap();
    PostgisScanPlan::resolve(source, &facts(name), Some(schema))
}

/// The plan of a captured source with its declared SRIDs, for the exact
/// select and COPY statement the capture ran.
pub fn planned(name: &str) -> PostgisScanPlan {
    let plan = resolve(name, &declared(name, source(name))).unwrap();
    assert_eq!(plan.select_sql(), case(name)["select"], "{name}");
    assert_eq!(plan.copy_sql(), case(name)["copy_sql"], "{name}");
    plan
}

/// The captured COPY stream of `name`, decoded in `CHUNK`-byte pieces.
pub fn scan(
    name: &str,
    plan: &PostgisScanPlan,
    bounds: BatchBounds,
) -> Result<Vec<PgBatch>, CopyError> {
    let bytes = fs::read(directory().join(case(name)["copy"].as_str().unwrap())).unwrap();
    let mut decoder = CopyBinaryDecoder::new(plan.wire_types(), bounds);
    let mut batches = Vec::new();
    for chunk in bytes.chunks(CHUNK) {
        decoder.push(chunk)?;
        batches.extend(std::iter::from_fn(|| decoder.pop_batch()));
    }
    batches.extend(decoder.finish()?);
    Ok(batches)
}

pub fn family_cases() -> Vec<&'static Value> {
    let found: Vec<_> = cases()
        .iter()
        .filter(|case| case.get("geometry_type").is_some())
        .collect();
    assert!(!found.is_empty(), "the capture lists no family case");
    found
}

pub fn family_code(geometry_type: &str) -> u8 {
    match geometry_type {
        "Point" => 1,
        "LineString" => 2,
        "Polygon" => 3,
        "MultiPoint" => 4,
        "MultiLineString" => 5,
        "MultiPolygon" => 6,
        other => panic!("unknown geometry type {other}"),
    }
}

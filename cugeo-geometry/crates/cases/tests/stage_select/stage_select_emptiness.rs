// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 selection of emptiness-only columns: a Binary column whose every
//! `ST_GeomFromWKB` only `ST_IsEmpty` consumes is loaded as its WKB, with
//! emptiness read from the record headers, in every relational position
//! (filter, projection beside the raw column, grouping key, sort key, join
//! side, aggregate argument). One other consumer of a decode (a spatial
//! predicate, ST_X, a projected geometry) keeps the column decoded, per Read.
//! `assert_native_admits` also checks that native StagePlan proves the same
//! columns emptiness-only. CPU only; fusion on and off must agree.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, Selection},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// Per Read (sorted): input and its emptiness-only columns, with fusion on
/// and off (both must agree); panics on a refusal.
fn emptiness(sql: &str) -> Vec<(String, Vec<String>)> {
    plan(sql)
        .into_iter()
        .map(|(input, columns, _)| (input, columns))
        .collect()
}

/// Per Read (sorted): input, its emptiness-only columns and whether it
/// streams.
fn plan(sql: &str) -> Vec<(String, Vec<String>, bool)> {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let routes = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = SelectOptions::stage_route(fusion);
        let planned = plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5c; 32] },
        )
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
        cugeo_geometry_cases::assert_native_admits(sql, &planned);
        let Selection::Stage(plan) = planned.selection() else {
            panic!("{sql}: not a stage selection");
        };
        let mut reads: Vec<(String, Vec<String>, bool)> = plan
            .inputs
            .iter()
            .map(|read| {
                (
                    read.input.clone(),
                    read.emptiness_only.iter().cloned().collect(),
                    read.streamed,
                )
            })
            .collect();
        reads.sort();
        reads
    });
    assert_eq!(routes[0], routes[1], "{sql}");
    routes[0].clone()
}

fn reads(entries: &[(&str, &[&str])]) -> Vec<(String, Vec<String>)> {
    entries
        .iter()
        .map(|(input, columns)| {
            (
                (*input).to_owned(),
                columns.iter().map(|column| (*column).to_owned()).collect(),
            )
        })
        .collect()
}

const EMPTY_ZONE: &str = "ST_IsEmpty(ST_GeomFromWKB(z.z_boundary))";

#[test]
fn emptiness_only_in_every_relational_position() {
    let only_zone = reads(&[("zone", &["z_boundary"])]);
    for sql in [
        format!("SELECT count(*) FROM zone z WHERE {EMPTY_ZONE}"),
        format!("SELECT z.z_zonekey FROM zone z WHERE NOT {EMPTY_ZONE} ORDER BY z.z_zonekey"),
        format!("SELECT z.z_zonekey, {EMPTY_ZONE} AS e FROM zone z"),
        // Published raw too: the WKB serves both.
        format!("SELECT z.z_zonekey, {EMPTY_ZONE} AS e, z.z_boundary FROM zone z"),
        format!("SELECT {EMPTY_ZONE} AS e, count(*) FROM zone z GROUP BY 1 ORDER BY 1"),
        format!("SELECT z.z_zonekey FROM zone z ORDER BY {EMPTY_ZONE}, z.z_zonekey LIMIT 3"),
        format!("SELECT bool_or({EMPTY_ZONE}) FROM zone z"),
        format!(
            "SELECT z.z_name, count(*) FROM zone z WHERE z.z_zonekey > 3 AND \
             (z.z_boundary IS NULL OR {EMPTY_ZONE}) GROUP BY z.z_name"
        ),
        format!("SELECT CASE WHEN {EMPTY_ZONE} THEN 1 ELSE 0 END AS e FROM zone z"),
        // Twice, two occurrences: both only ST_IsEmpty's.
        format!("SELECT {EMPTY_ZONE} AS a, NOT {EMPTY_ZONE} AS b FROM zone z"),
    ] {
        assert_eq!(emptiness(&sql), only_zone, "{sql}");
    }
}

#[test]
fn another_decode_consumer_keeps_the_column_decoded() {
    let none = reads(&[("zone", &[])]);
    for sql in [
        format!(
            "SELECT {EMPTY_ZONE} AS e, ST_Intersects(ST_GeomFromWKB(z.z_boundary), \
             ST_MakePoint(0, 0)) AS a FROM zone z"
        ),
        format!(
            "SELECT z.z_zonekey FROM zone z WHERE NOT {EMPTY_ZONE} AND \
             ST_Intersects(ST_GeomFromWKB(z.z_boundary), \
             ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))'))"
        ),
    ] {
        assert_eq!(emptiness(&sql), none, "{sql}");
    }
    // A Point column used by ST_X and ST_IsEmpty alike.
    assert_eq!(
        emptiness(
            "SELECT ST_IsEmpty(ST_GeomFromWKB(t.t_pickuploc)) AS e, \
             ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS x FROM trip t"
        ),
        reads(&[("trip", &[])])
    );
}

#[test]
fn joins_decide_per_column_and_per_read() {
    // The zone boundary only ST_IsEmpty reads; the pickup Point is an
    // operand of a predicate against a constant, decoded.
    assert_eq!(
        emptiness(
            "SELECT count(*) FROM trip t JOIN zone z ON t.t_tripkey = z.z_zonekey \
             WHERE ST_IsEmpty(ST_GeomFromWKB(z.z_boundary)) AND \
             ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_MakePoint(0, 0), 5.0)"
        ),
        reads(&[("trip", &[]), ("zone", &["z_boundary"])])
    );
    // Emptiness of a building beside the dropoff Point of a spatial join.
    assert_eq!(
        emptiness(
            "SELECT b.b_buildingkey, ST_IsEmpty(ST_GeomFromWKB(b.b_boundary)) AS e, count(*) \
             FROM building b JOIN trip t ON \
             ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary)) \
             GROUP BY b.b_buildingkey, e"
        ),
        reads(&[("building", &[]), ("trip", &[])])
    );
    // One Read of zone tests emptiness only, the other is a spatial
    // predicate operand: the first may load WKB, the second decodes.
    assert_eq!(
        emptiness(
            "SELECT count(*) FROM zone a JOIN zone b ON a.z_zonekey = b.z_zonekey \
             WHERE ST_IsEmpty(ST_GeomFromWKB(a.z_boundary)) AND \
             ST_Intersects(ST_GeomFromWKB(b.z_boundary), ST_MakePoint(0, 0))"
        ),
        reads(&[("zone", &[]), ("zone", &["z_boundary"])])
    );
}

/// An emptiness-only column does not keep its Read from streaming: loaded
/// as WKB it streams like any value, whatever families the data holds.
#[test]
fn emptiness_only_reads_stream() {
    for sql in [
        format!("SELECT z.z_zonekey, {EMPTY_ZONE} AS e FROM zone z"),
        format!("SELECT count(*) FROM zone z WHERE NOT {EMPTY_ZONE}"),
    ] {
        assert_eq!(
            plan(&sql),
            vec![("zone".to_owned(), vec!["z_boundary".to_owned()], true)],
            "{sql}"
        );
    }
}

/// A Read whose only Point column is emptiness-only is the Point side it
/// would be decoded, so it streams beside another Read when no Read is a
/// row side by its decoded columns; a decoded Point side keeps the stream
/// (an undecoded column's family is the speculated one, as a decoded one's).
#[test]
fn emptiness_only_point_sides_stream_beside_others() {
    let read = |input: &str, columns: &[&str], streamed: bool| {
        (
            input.to_owned(),
            columns.iter().map(|column| (*column).to_owned()).collect(),
            streamed,
        )
    };
    assert_eq!(
        plan(
            "SELECT t.t_tripkey, z.z_zonekey, ST_IsEmpty(ST_GeomFromWKB(t.t_pickuploc)) AS e \
             FROM trip t JOIN zone z ON t.t_tripkey = z.z_zonekey"
        ),
        vec![
            read("trip", &["t_pickuploc"], true),
            read("zone", &[], false)
        ]
    );
    // Beside a decoded Point operand of the same Read.
    assert_eq!(
        plan(
            "SELECT count(*) FROM trip t JOIN zone z ON t.t_tripkey = z.z_zonekey \
             WHERE ST_IsEmpty(ST_GeomFromWKB(t.t_dropoffloc)) AND \
             ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_MakePoint(0, 0), 5.0)"
        ),
        vec![
            read("trip", &["t_dropoffloc"], true),
            read("zone", &[], false)
        ]
    );
    // A decoded Point side streams beside an emptiness-only one.
    assert_eq!(
        plan(
            "SELECT t.t_tripkey, ST_IsEmpty(ST_GeomFromWKB(z.z_boundary)) AS e, \
             ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS x \
             FROM trip t JOIN zone z ON t.t_tripkey = z.z_zonekey"
        ),
        vec![
            read("trip", &[], true),
            read("zone", &["z_boundary"], false)
        ]
    );
    // Two eligible sides of unknown size use canonical Read order (requirements.rs).
    assert_eq!(
        plan(
            "SELECT t.t_tripkey, ST_IsEmpty(ST_GeomFromWKB(z.z_boundary)) AS e, \
             ST_IsEmpty(ST_GeomFromWKB(t.t_pickuploc)) AS p \
             FROM trip t JOIN zone z ON t.t_tripkey = z.z_zonekey"
        ),
        vec![
            read("trip", &["t_pickuploc"], true),
            read("zone", &["z_boundary"], false)
        ]
    );
    // Beside another Read of its input that the scan does not narrow, a
    // Read stays resident.
    assert_eq!(
        plan(
            "SELECT a.t_tripkey, ST_IsEmpty(ST_GeomFromWKB(a.t_pickuploc)) AS e \
             FROM trip a JOIN trip b ON a.t_tripkey = b.t_custkey"
        ),
        vec![
            read("trip", &[], false),
            read("trip", &["t_pickuploc"], false)
        ]
    );
}

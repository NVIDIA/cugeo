// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 explain tests for constant-side facts per column. A Read whose rows
//! reach a constant (a SCALARIZE input, or the zero-or-one side of a
//! CONSTANT_JOIN) is resident; only the columns the constant reads are
//! constants (`Any`, no per-row operand) unless row-side work also takes
//! them as operands: then the row side decides their family and the
//! constant reads that decode. A geometry column only a row-side consumer of
//! the same Read uses keeps its per-row family, so a CTE joined spatially
//! and also aggregated into a scalar subquery executes. CPU only.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{FamilyRequirement, Fusion, NotExecutable, SelectOptions},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};
use std::collections::BTreeMap;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

const POINTS: &str = "WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, \
     ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t)";

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// (input, column families, streamed) of one Read.
type Read = (String, BTreeMap<String, FamilyRequirement>, bool);

/// Every Read in plan order, or Select's refusal, with fusion on and off;
/// both routes must agree. Panics on any other planning failure.
fn select(sql: &str) -> Result<Vec<Read>, NotExecutable> {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let mut routes = [Fusion::Enabled, Fusion::Disabled].map(|fusion| {
        let mut config = FileQueryConfig::new(catalog.clone());
        config.select = SelectOptions::stage_route(fusion);
        let planned = plan_file_query(
            sql,
            &config,
            &AnySource,
            CugeoGeometryCudfDigest256 { bytes: [0x5c; 32] },
        )
        .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
        .map_err(|error| cugeo_geometry_cases::select_refusal(sql, &error).clone())?;
        let plan = planned
            .selection()
            .stage_plan()
            .expect("a planned query has a stage plan");
        Ok(plan
            .inputs
            .iter()
            .map(|read| (read.input.clone(), read.families.clone(), read.streamed))
            .collect())
    });
    assert_eq!(routes[0], routes[1], "{sql}");
    std::mem::replace(&mut routes[0], Ok(Vec::new()))
}

fn read(input: &str, columns: &[(&str, FamilyRequirement)], streamed: bool) -> Read {
    (
        input.to_owned(),
        columns
            .iter()
            .map(|(column, family)| ((*column).to_owned(), *family))
            .collect(),
        streamed,
    )
}

const NEAR: &str = "ST_GeomFromText('POINT (-111.7610 34.8697)')";

const ZONES: &str = "WITH zz AS (SELECT z.z_zonekey AS k, ST_GeomFromWKB(z.z_boundary) AS b \
     FROM zone z)";

fn zone(family: FamilyRequirement) -> Read {
    read("zone", &[("z_boundary", family)], false)
}

/// The trip geometry columns of [`POINTS`] a query reads: the pickup Points
/// per row, the dropoff (when read) as given. Normalize drops the CTE's
/// unread dropoff column, so it is no Read column at all.
fn trip_points(dropoff: Option<FamilyRequirement>) -> Read {
    let mut columns = vec![("t_pickuploc", FamilyRequirement::Point)];
    columns.extend(dropoff.map(|family| ("t_dropoffloc", family)));
    read("trip", &columns, false)
}

/// A Point CTE joined to zones and also aggregated into a constant: the
/// constant reads only the fare, so the pickup column stays the join's Point
/// side, while the shared Read is resident (it reaches a constant). The
/// constant may be a scalar subquery (a minimum or an average) or a
/// cross-joined keyless aggregate, in either predicate direction and under
/// other names. The dropoff column nothing reads is not read at all.
#[test]
fn point_cte_joined_spatially_and_read_by_a_constant_keeps_its_point_column() {
    let expected = Ok(vec![trip_points(None), zone(FamilyRequirement::Region)]);
    for sql in [
        format!(
            "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n FROM s JOIN zone z \
             ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) WHERE s.f > (SELECT MIN(u.f) FROM s u) \
             GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50"
        ),
        "WITH r AS (SELECT t.t_custkey AS who, t.t_tip AS tip, ST_GeomFromWKB(t.t_pickuploc) AS at, \
         ST_GeomFromWKB(t.t_dropoffloc) AS to_ FROM trip t) \
         SELECT y.z_name, SUM(r.tip) AS tips FROM zone y JOIN r \
         ON ST_Contains(ST_GeomFromWKB(y.z_boundary), r.at) \
         WHERE r.tip < (SELECT MAX(q.tip) FROM r q WHERE q.who < 1000) \
         GROUP BY y.z_name ORDER BY tips DESC, y.z_name LIMIT 20"
            .to_owned(),
        format!(
            "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n FROM s JOIN zone z \
             ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) \
             CROSS JOIN (SELECT MIN(u.f) AS m FROM s u) x WHERE s.f > x.m \
             GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50"
        ),
        // An average is an exact Numeric compared with the Decimal fare.
        format!(
            "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n, SUM(s.f) AS fares FROM s JOIN zone z \
             ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) \
             WHERE s.f > (SELECT AVG(u.f) FROM s u) AND s.c < 5000 \
             GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50"
        ),
    ] {
        let mut got = select(&sql);
        if let Ok(reads) = got.as_mut() {
            reads.sort_by(|a, b| a.0.cmp(&b.0));
        }
        let mut want = expected.clone();
        if let Ok(reads) = want.as_mut() {
            reads.sort_by(|a, b| a.0.cmp(&b.0));
        }
        assert_eq!(got, want, "{sql}");
    }
}

/// The constant reads one geometry column of the shared Read (in its
/// filter) and the row side another: each column keeps its own fact.
#[test]
fn constant_and_row_side_columns_of_one_read_differ() {
    let sql = format!(
        "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n FROM s JOIN zone z \
         ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) \
         WHERE s.f > (SELECT MIN(u.f) FROM s u WHERE ST_DWithin(u.h, {NEAR}, 0.45)) \
         GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50"
    );
    assert_eq!(
        select(&sql),
        Ok(vec![
            trip_points(Some(FamilyRequirement::Any)),
            zone(FamilyRequirement::Region),
        ])
    );
}

/// A region CTE joined to trips and also aggregated into a constant on a
/// plain column keeps its region column; the trip Points stream.
#[test]
fn region_cte_joined_spatially_and_read_by_a_constant_keeps_its_region_column() {
    let sql = format!(
        "{ZONES} SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) \
         WHERE a.k > (SELECT MIN(y.k) FROM zz y) GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
    );
    assert_eq!(
        select(&sql),
        Ok(vec![
            zone(FamilyRequirement::Region),
            read("trip", &[("t_pickuploc", FamilyRequirement::Point)], true),
        ])
    );
}

/// A Point CTE filtered per row and read by a constant: its Points are per
/// row; the Read is resident.
#[test]
fn point_cte_filtered_and_read_by_a_constant_is_resident() {
    let sql = format!(
        "{POINTS} SELECT COUNT(*) AS n FROM s WHERE ST_DWithin(s.g, {NEAR}, 0.45) \
         AND s.f > (SELECT MIN(u.f) FROM s u)"
    );
    assert_eq!(select(&sql), Ok(vec![trip_points(None)]));
}

/// Same-row Point operands of a Read that reaches a constant execute per
/// row: a distance, a line length and a coordinate.
#[test]
fn same_row_point_operands_of_a_read_read_by_a_constant_execute() {
    let scalar = "s.f > (SELECT MIN(u.f) FROM s u)";
    for (sql, dropoff) in [
        (
            format!(
                "{POINTS} SELECT s.k, ST_Distance(s.g, s.h) AS d FROM s WHERE {scalar} \
                 ORDER BY d DESC, s.k LIMIT 10"
            ),
            Some(FamilyRequirement::Point),
        ),
        (
            format!(
                "{POINTS} SELECT s.k, ST_Length(ST_MakeLine(s.g, s.h)) AS d FROM s \
                 WHERE {scalar} ORDER BY d DESC, s.k LIMIT 10"
            ),
            Some(FamilyRequirement::Point),
        ),
        (
            format!(
                "{POINTS} SELECT s.k, ST_X(s.g) AS x FROM s WHERE {scalar} \
                 ORDER BY x DESC, s.k LIMIT 10"
            ),
            None,
        ),
    ] {
        assert_eq!(select(&sql), Ok(vec![trip_points(dropoff)]), "{sql}");
    }
}

/// A join whose sides only the data tells apart (Intersects) over a Read
/// that reaches a constant: the stage observes them (`Any`, resident).
#[test]
fn observed_join_over_a_read_read_by_a_constant_executes() {
    let sql = format!(
        "{POINTS} SELECT s.c, COUNT(*) AS n FROM s JOIN zone z \
         ON ST_Intersects(s.g, ST_GeomFromWKB(z.z_boundary)) \
         WHERE s.f > (SELECT MIN(u.f) FROM s u) GROUP BY s.c ORDER BY n DESC, s.c LIMIT 10"
    );
    assert_eq!(
        select(&sql),
        Ok(vec![
            read("trip", &[("t_pickuploc", FamilyRequirement::Any)], false),
            zone(FamilyRequirement::Any),
        ])
    );
}

/// A constant source whose decoded geometry no call takes as an operand
/// (only `IS NOT NULL` reads it) keeps the family-discovering decode, so it
/// is no per-row Point Read and the streamed trip Points stay streamed.
#[test]
fn constant_source_without_operands_lets_another_read_stream() {
    let sql = "WITH bb AS (SELECT b.b_buildingkey AS k, ST_GeomFromWKB(b.b_boundary) AS g \
         FROM building b) SELECT z.z_zonekey, COUNT(*) AS n FROM trip t JOIN zone z \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
         WHERE z.z_zonekey > (SELECT MIN(bb.k) FROM bb WHERE bb.g IS NOT NULL) GROUP BY z.z_zonekey \
         ORDER BY n DESC, z.z_zonekey LIMIT 50";
    assert_eq!(
        select(sql),
        Ok(vec![
            read("building", &[("b_boundary", FamilyRequirement::Any)], false),
            read("trip", &[("t_pickuploc", FamilyRequirement::Point)], true),
            zone(FamilyRequirement::Region),
        ])
    );
}

/// The constant's value is a geometry column: it is `Any` (resident,
/// family-discovering), never a per-row operand.
#[test]
fn geometry_constant_column_stays_any() {
    let sql =
        "SELECT COUNT(*) AS n FROM trip t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), \
         (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County' \
         LIMIT 1))";
    assert_eq!(
        select(sql),
        Ok(vec![
            read("trip", &[("t_pickuploc", FamilyRequirement::Point)], true),
            zone(FamilyRequirement::Any),
        ])
    );
}

/// A column a constant reads and the row side takes as a spatial join
/// operand is decoded once, with the family the row side decides: the
/// constant may filter on it, take it as its value, or count the join's own
/// pairs (a spatial-join CTE also under a scalar `COUNT(*)`), under other
/// names and in either predicate direction.
#[test]
fn column_a_constant_and_the_row_side_read_takes_the_row_side_family() {
    let points = Ok(vec![trip_points(None), zone(FamilyRequirement::Region)]);
    for sql in [
        format!(
            "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n FROM s JOIN zone z \
             ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) \
             WHERE s.f > (SELECT MIN(u.f) FROM s u WHERE ST_DWithin(u.g, {NEAR}, 0.45)) \
             GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50"
        ),
        // The Decimal fare against an exact Numeric average, in the other
        // predicate direction.
        format!(
            "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n, MIN(s.f) AS lo FROM zone z JOIN s \
             ON ST_Contains(ST_GeomFromWKB(z.z_boundary), s.g) \
             WHERE s.f > (SELECT AVG(u.f) FROM s u WHERE ST_DWithin(u.g, {NEAR}, 0.3)) \
             GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 40"
        ),
        "WITH r AS (SELECT t.t_custkey AS who, t.t_tip AS tip, ST_GeomFromWKB(t.t_pickuploc) AS at, \
         ST_GeomFromWKB(t.t_dropoffloc) AS to_ FROM trip t) \
         SELECT y.z_name, SUM(r.tip) AS tips FROM zone y JOIN r \
         ON ST_Contains(ST_GeomFromWKB(y.z_boundary), r.at) CROSS JOIN \
         (SELECT MAX(q.tip) AS top FROM r q WHERE ST_Intersects(q.at, \
         ST_GeomFromText('POLYGON ((-112 34, -111 34, -111 35, -112 35, -112 34))'))) m \
         WHERE r.tip < m.top GROUP BY y.z_name ORDER BY tips DESC, y.z_name LIMIT 20"
            .to_owned(),
    ] {
        let mut got = select(&sql);
        if let Ok(reads) = got.as_mut() {
            reads.sort_by(|a, b| a.0.cmp(&b.0));
        }
        assert_eq!(got, points, "{sql}");
    }
    // The constant's value is the region column a row-side join reads, as a
    // scalar subquery or a renamed cross-joined one-row CTE; the dropoff it
    // intersects may be a region prefilter (`Any`).
    for sql in [
        format!(
            "{ZONES} SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
             ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) \
             WHERE ST_Intersects(ST_GeomFromWKB(t.t_dropoffloc), \
             (SELECT y.b FROM zz y WHERE y.k = 7 LIMIT 1)) GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
        ),
        format!(
            "{ZONES}, one AS (SELECT y.b AS shape FROM zz y WHERE y.k = 7 LIMIT 1) \
             SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
             ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) CROSS JOIN one \
             WHERE ST_Intersects(ST_GeomFromWKB(t.t_dropoffloc), one.shape) \
             GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
        ),
    ] {
        let mut got = select(&sql);
        if let Ok(reads) = got.as_mut() {
            reads.sort_by(|a, b| a.0.cmp(&b.0));
        }
        assert_eq!(
            got,
            Ok(vec![
                read(
                    "trip",
                    &[
                        ("t_dropoffloc", FamilyRequirement::Any),
                        ("t_pickuploc", FamilyRequirement::Point),
                    ],
                    false,
                ),
                zone(FamilyRequirement::Region),
            ]),
            "{sql}"
        );
    }
    // The constant's value is the Point column the row side joins: one Point
    // decode serves both.
    let sql = format!(
        "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n FROM s JOIN zone z \
         ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) \
         WHERE ST_DWithin(s.h, (SELECT u.g FROM s u WHERE u.k = 1 LIMIT 1), 0.2) \
         GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 40"
    );
    let mut got = select(&sql);
    if let Ok(reads) = got.as_mut() {
        reads.sort_by(|a, b| a.0.cmp(&b.0));
    }
    assert_eq!(
        got,
        Ok(vec![
            trip_points(Some(FamilyRequirement::Point)),
            zone(FamilyRequirement::Region),
        ]),
        "{sql}"
    );
    // A spatial-join CTE on the row side, under a scalar COUNT(*) and under
    // a grouped join back: the join's operands keep their sides.
    for (cte, total) in [
        (
            "WITH j AS (SELECT t.t_tripkey AS tk, z.z_zonekey AS zk FROM trip t JOIN zone z \
             ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)))",
            "CROSS JOIN (SELECT COUNT(*) AS total FROM j) s",
        ),
        (
            "WITH j AS (SELECT t.t_tripkey AS tk, z.z_zonekey AS zk FROM zone z JOIN trip t \
             ON ST_Contains(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc)))",
            "CROSS JOIN (SELECT COUNT(*) AS total FROM j) s",
        ),
    ] {
        let sql = format!(
            "{cte} SELECT COUNT(*) AS n, MAX(s.total) AS total FROM j {total} \
             JOIN (SELECT zk, COUNT(*) AS c FROM j GROUP BY zk) g ON j.zk = g.zk \
             WHERE g.c > 10000 AND g.c < s.total"
        );
        let mut got = select(&sql);
        if let Ok(reads) = got.as_mut() {
            reads.sort_by(|a, b| a.0.cmp(&b.0));
        }
        assert_eq!(
            got,
            Ok(vec![
                read("trip", &[("t_pickuploc", FamilyRequirement::Point)], false),
                zone(FamilyRequirement::Region),
            ]),
            "{sql}"
        );
    }
}

/// Constant work over a column the row side decides runs over that decode,
/// and is no evidence against it: an operation only a constant evaluates
/// that the row side's family cannot execute is refused (a Point-only call
/// over the zones' region side), never a reason to flip the row side; one
/// that measures any family (ST_DWithin) runs over the region side.
#[test]
fn constant_work_over_a_row_side_region_column_needs_a_region_implementation() {
    let sql = format!(
        "{ZONES} SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) \
         WHERE a.k > (SELECT MIN(y.k) FROM zz y WHERE ST_DWithin(y.b, {NEAR}, 0.1)) \
         GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
    );
    let mut got = select(&sql).unwrap_or_else(|error| panic!("{sql}: {error}"));
    got.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        got,
        vec![
            read("trip", &[("t_pickuploc", FamilyRequirement::Point)], true),
            zone(FamilyRequirement::Region),
        ],
        "{sql}"
    );
    for (sql, subject) in [
        (
            format!(
                "{ZONES} SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
                 ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) \
                 WHERE a.k > (SELECT MIN(ST_X(y.b)) FROM zz y) \
                 GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
            ),
            "spatial:x",
        ),
        // A coordinate of a scalar subquery's value evaluated on the row
        // side is still no evidence for the column the value came from:
        // it must not decide the zones Point (inverting the join, which
        // would fail at decode), whether or not the value is NULL.
        (
            format!(
                "{ZONES} SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
                 ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) \
                 WHERE ST_X(ST_GeomFromWKB(t.t_dropoffloc)) > ST_X((SELECT y.b FROM zz y LIMIT 1)) \
                 GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
            ),
            "spatial:x",
        ),
        (
            format!(
                "{ZONES} SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
                 ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) \
                 WHERE ST_Y(ST_GeomFromWKB(t.t_dropoffloc)) < \
                 ST_Y((SELECT y.b FROM zz y WHERE y.k < 0 LIMIT 1)) \
                 GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
            ),
            "spatial:y",
        ),
    ] {
        let refusal = select(&sql).expect_err(&sql);
        assert_eq!(refusal.subject, subject, "{sql}: {refusal}");
    }
    // The region prefilter executes over a region side.
    let sql = format!(
        "{ZONES} SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) \
         WHERE a.k > (SELECT MIN(y.k) FROM zz y WHERE ST_Intersects(y.b, \
         ST_GeomFromText('POLYGON ((-112 34, -111 34, -111 35, -112 35, -112 34))'))) \
         GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
    );
    let mut got = select(&sql);
    if let Ok(reads) = got.as_mut() {
        reads.sort_by(|a, b| a.0.cmp(&b.0));
    }
    assert_eq!(
        got,
        Ok(vec![
            read("trip", &[("t_pickuploc", FamilyRequirement::Point)], true),
            zone(FamilyRequirement::Region),
        ]),
        "{sql}"
    );
}

/// A spatial join only a constant evaluates has no per-row operands: still
/// refused (a missing capability), as are its sides' columns per row.
#[test]
fn spatial_join_only_a_constant_evaluates_stays_refused() {
    let sql = "SELECT COUNT(*) AS n FROM trip t WHERE t.t_tripkey > (SELECT COUNT(*) FROM trip u \
         JOIN zone z ON ST_Within(ST_GeomFromWKB(u.t_pickuploc), ST_GeomFromWKB(z.z_boundary)))";
    let refusal = select(sql).expect_err(sql);
    assert_eq!(refusal.subject, "SPATIAL_JOIN", "{sql}: {refusal}");
    assert!(
        refusal
            .reason
            .contains("sides of the spatial join are undetermined"),
        "{sql}: {refusal}"
    );
}

/// Constant work over the row side's Point column through nested constants
/// (a scalar subquery inside a scalar subquery, a constant join over a
/// constant join) and a scalar Point value through renames and CTE reuse
/// read that one Point decode; the zones stay the region side.
#[test]
fn nested_constants_and_renamed_scalar_values_read_the_row_side_decode() {
    let join = "FROM s JOIN zone z ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary))";
    let tail = "GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50";
    for (sql, dropoff) in [
        (
            format!(
                "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n {join} WHERE s.f > \
                 (SELECT MIN(u.f) FROM s u WHERE u.k > \
                 (SELECT MIN(w.k) FROM s w WHERE ST_DWithin(w.g, {NEAR}, 0.3))) {tail}"
            ),
            None,
        ),
        (
            format!(
                "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n {join} WHERE s.f > \
                 (SELECT MIN(u.f) FROM s u WHERE u.k > \
                 (SELECT MIN(w.k) FROM s w WHERE ST_X(w.g) > -112)) {tail}"
            ),
            None,
        ),
        (
            format!(
                "{POINTS} SELECT z.z_zonekey, COUNT(*) AS n {join} CROSS JOIN \
                 (SELECT MIN(u.f) AS m FROM s u CROSS JOIN \
                 (SELECT MAX(w.k) AS mk FROM s w WHERE ST_X(w.g) > -112) q WHERE u.k < q.mk) x \
                 WHERE s.f > x.m {tail}"
            ),
            None,
        ),
        (
            format!(
                "{POINTS}, v AS (SELECT u.g AS p FROM s u WHERE u.k = 1 LIMIT 1), \
                 w AS (SELECT v.p AS q FROM v) SELECT z.z_zonekey, COUNT(*) AS n {join} \
                 CROSS JOIN w WHERE ST_DWithin(s.h, w.q, 0.2) {tail}"
            ),
            Some(FamilyRequirement::Point),
        ),
        (
            format!(
                "{POINTS}, one AS (SELECT u.g AS p, u.f AS ff FROM s u WHERE u.k = 1 LIMIT 1) \
                 SELECT z.z_zonekey, COUNT(*) AS n {join} CROSS JOIN one \
                 WHERE ST_DWithin(s.h, one.p, 0.2) AND s.f > (SELECT o.ff FROM one o) {tail}"
            ),
            Some(FamilyRequirement::Point),
        ),
    ] {
        let mut got = select(&sql);
        if let Ok(reads) = got.as_mut() {
            reads.sort_by(|a, b| a.0.cmp(&b.0));
        }
        assert_eq!(
            got,
            Ok(vec![trip_points(dropoff), zone(FamilyRequirement::Region)]),
            "{sql}"
        );
    }
}

/// A region self-join only a constant evaluates over the column a row-side
/// Within join takes as its region side: both joins take the column as
/// region rows (resident), and the trip Points still stream.
#[test]
fn region_self_join_in_a_constant_over_the_row_side_region_column_executes() {
    let sql = format!(
        "{ZONES} SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) \
         WHERE a.k < (SELECT COUNT(*) FROM zz y JOIN zz w ON ST_Intersects(y.b, w.b) AND y.k < w.k) \
         GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50"
    );
    let mut got = select(&sql);
    if let Ok(reads) = got.as_mut() {
        reads.sort_by(|a, b| a.0.cmp(&b.0));
    }
    assert_eq!(
        got,
        Ok(vec![
            read("trip", &[("t_pickuploc", FamilyRequirement::Point)], true),
            zone(FamilyRequirement::Region),
        ]),
        "{sql}"
    );
}

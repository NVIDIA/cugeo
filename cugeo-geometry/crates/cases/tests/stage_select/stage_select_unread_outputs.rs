// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 explain tests for unread outputs. Normalize drops a subquery or
//! CTE output nothing reads (a Project item, an aggregate, a scalar subquery
//! joined only to be dropped), as PostgreSQL removes unused subquery outputs
//! and never runs an unread initplan. So an unread `ST_Y` over polygons is
//! neither evaluated nor per-row Point evidence, and its column is not even
//! read. An output something reads, or that reaches the result, stays. CPU
//! only; fusion on and off must agree.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{FamilyRequirement, Fusion, SelectOptions, Selection},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};
use std::collections::BTreeMap;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// (input, column families, streamed) of one Read.
type Read = (String, BTreeMap<String, FamilyRequirement>, bool);

/// Every Read sorted by input, or the planner's refusal, with fusion on and
/// off; both routes must agree.
fn select(sql: &str) -> Result<Vec<Read>, String> {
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
        .map_err(|error| error.to_string())?;
        match planned.selection() {
            Selection::Stage(plan) => {
                let mut reads: Vec<Read> = plan
                    .inputs
                    .iter()
                    .map(|read| (read.input.clone(), read.families.clone(), read.streamed))
                    .collect();
                reads.sort_by(|a, b| a.0.cmp(&b.0));
                Ok(reads)
            }
            Selection::NotExecutable(refusal) => Err(refusal.to_string()),
        }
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

const ZONES: &str = "WITH zz AS (SELECT z.z_zonekey AS k, ST_GeomFromWKB(z.z_boundary) AS g \
     FROM zone z)";

const PICKUP_WITHIN: &str = "ST_Within(ST_GeomFromWKB(t.t_pickuploc)";

/// An unread coordinate of a zone polygon in a scalar subquery is never
/// evaluated: the subquery reads only the key, so the zone boundary is not
/// read at all. Under other names, either coordinate, and with the derived
/// table written inline.
#[test]
fn unread_subquery_output_is_not_evaluated() {
    for sql in [
        format!(
            "{ZONES} SELECT COUNT(*) AS n FROM trip t WHERE t.t_tripkey > \
             (SELECT MIN(y.k) FROM (SELECT ST_Y(x.g) AS a, x.k FROM zz x) y)"
        ),
        format!(
            "{ZONES} SELECT COUNT(*) AS total FROM trip q WHERE q.t_tripkey > \
             (SELECT MAX(w.k) FROM (SELECT x.k, ST_X(x.g) AS east FROM zz x) w)"
        ),
        "SELECT COUNT(*) AS n FROM trip t WHERE t.t_tripkey > (SELECT MIN(y.k) FROM \
         (SELECT ST_Y(ST_GeomFromWKB(z.z_boundary)) AS a, z.z_zonekey AS k FROM zone z) y)"
            .to_owned(),
    ] {
        assert_eq!(
            select(&sql),
            Ok(vec![read("trip", &[], false), read("zone", &[], false)]),
            "{sql}"
        );
    }
}

/// The same unread coordinate beside a row-side spatial join over the zone
/// boundary is no Point evidence for it: the zones stay the join's region
/// side and the trip Points stream, exactly as without the unread column.
/// The unread output may sit in the constant or in the joined derived table
/// itself.
#[test]
fn unread_output_is_no_evidence_for_a_joined_column() {
    let expected = Ok(vec![
        read("trip", &[("t_pickuploc", FamilyRequirement::Point)], true),
        read("zone", &[("z_boundary", FamilyRequirement::Region)], false),
    ]);
    let without = format!(
        "{ZONES} SELECT COUNT(*) AS n FROM trip t JOIN zz ON {PICKUP_WITHIN}, zz.g) \
         WHERE zz.k > (SELECT MIN(y.k) FROM zz y)"
    );
    assert_eq!(select(&without), expected);
    for sql in [
        format!(
            "{ZONES} SELECT COUNT(*) AS n FROM trip t JOIN zz ON {PICKUP_WITHIN}, zz.g) \
             WHERE zz.k > (SELECT MIN(y.k) FROM (SELECT ST_Y(x.g) AS a, x.k FROM zz x) y)"
        ),
        format!(
            "SELECT COUNT(*) AS n FROM trip t JOIN (SELECT z.z_zonekey AS k, \
             ST_GeomFromWKB(z.z_boundary) AS b, ST_Y(ST_GeomFromWKB(z.z_boundary)) AS y \
             FROM zone z) q ON {PICKUP_WITHIN}, q.b) WHERE q.k > 0"
        ),
    ] {
        assert_eq!(select(&sql), expected, "{sql}");
    }
}

/// A scalar subquery in a select list nothing reads is never run (an
/// unread initplan), so its relation is not read.
#[test]
fn unread_scalar_subquery_is_not_run() {
    let sql = "SELECT COUNT(*) AS n FROM (SELECT t.t_tripkey AS k, \
         (SELECT ST_Y(ST_GeomFromWKB(z.z_boundary)) FROM zone z LIMIT 1) AS y FROM trip t) q";
    assert_eq!(select(sql), Ok(vec![read("trip", &[], true)]));
}

/// An unread aggregate is not computed: a grouped derived table keeps its
/// groups, and a cross-joined keyless one keeps its one row (its input is
/// still scanned) without evaluating the unread aggregate.
#[test]
fn unread_aggregate_is_not_computed() {
    let sql = "SELECT q.k FROM (SELECT z.z_zonekey AS k, \
         MAX(ST_Y(ST_GeomFromWKB(z.z_boundary))) AS m FROM zone z GROUP BY z.z_zonekey) q \
         WHERE q.k < 10 ORDER BY q.k";
    assert_eq!(select(sql), Ok(vec![read("zone", &[], true)]));
    let sql = "SELECT COUNT(*) AS n FROM trip t CROSS JOIN \
         (SELECT MAX(ST_Y(ST_GeomFromWKB(z.z_boundary))) AS m FROM zone z) x";
    assert_eq!(
        select(sql),
        Ok(vec![read("trip", &[], false), read("zone", &[], false)])
    );
}

/// An output something reads stays and is evaluated: in a filter, in a sort
/// key, in an aggregate argument, or in the result.
#[test]
fn read_outputs_are_evaluated() {
    for sql in [
        "SELECT q.k FROM (SELECT z.z_zonekey AS k, ST_Y(ST_GeomFromWKB(z.z_boundary)) AS y \
         FROM zone z) q WHERE q.y > 0 ORDER BY q.k"
            .to_owned(),
        "SELECT q.k FROM (SELECT z.z_zonekey AS k, ST_Y(ST_GeomFromWKB(z.z_boundary)) AS y \
         FROM zone z) q ORDER BY q.y, q.k LIMIT 3"
            .to_owned(),
        "SELECT MAX(q.y) AS m FROM (SELECT z.z_zonekey AS k, ST_Y(ST_GeomFromWKB(z.z_boundary)) \
         AS y FROM zone z) q"
            .to_owned(),
        "SELECT q.y FROM (SELECT z.z_zonekey AS k, ST_Y(ST_GeomFromWKB(z.z_boundary)) AS y \
         FROM zone z) q"
            .to_owned(),
    ] {
        let reads = select(&sql).expect(&sql);
        assert_eq!(
            reads,
            vec![read(
                "zone",
                &[("z_boundary", FamilyRequirement::Point)],
                reads[0].2
            )],
            "{sql}"
        );
    }
}

/// An unread scalar subquery is never run whatever its row count: over a
/// multi-row or an empty input it neither raises the cardinality error nor
/// changes the outer row count (a Scalarize is exactly one row), so only the
/// outer relation is read.
#[test]
fn unread_scalar_subquery_of_any_cardinality_is_not_run() {
    for sql in [
        "SELECT COUNT(*) AS n FROM (SELECT t.t_tripkey AS k, \
         (SELECT z.z_zonekey FROM zone z) AS s FROM trip t) q",
        "SELECT COUNT(*) AS n FROM (SELECT t.t_tripkey AS k, \
         (SELECT z.z_zonekey FROM zone z WHERE z.z_zonekey < 0) AS s FROM trip t) q",
    ] {
        assert_eq!(select(sql), Ok(vec![read("trip", &[], true)]), "{sql}");
    }
}

/// A CTE referenced more than once is one shared relation, and its unread
/// outputs are dropped like any other: the unread `ST_Y` over polygons is not
/// evaluated, so its boundary column is not read. This deliberately differs
/// from PostgreSQL, which materializes such a CTE with every output and so
/// raises the unread `ST_Y` error (documented in the stage contracts).
#[test]
fn unread_output_of_a_shared_cte_is_not_evaluated() {
    let sql = "WITH c AS (SELECT z.z_zonekey AS k, ST_Y(ST_GeomFromWKB(z.z_boundary)) AS y \
         FROM zone z) SELECT a.k FROM c a JOIN c b ON a.k = b.k ORDER BY 1";
    let reads = select(sql).expect(sql);
    assert!(
        !reads.is_empty()
            && reads
                .iter()
                .all(|(input, families, _)| input == "zone" && families.is_empty()),
        "{reads:?}"
    );
}

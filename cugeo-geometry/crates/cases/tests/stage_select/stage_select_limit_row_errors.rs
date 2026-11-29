// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 row-error scopes of Rust-planned programs
//! (`backends/cudf/contracts/limit.md`): native StagePlan puts the
//! relations under a LIMIT above 0 in that LIMIT's scope, through Filters,
//! Projects and an INNER join's two inputs, a LEFT join's preserved input
//! only, and a nested LIMIT into the enclosing one, stopping at a Sort or a
//! TopK; a LIMIT 0 and an ORDER BY … LIMIT have none. Under ORDER BY … LIMIT
//! above 0, the items of the Project below the TopK that no sort key reads
//! are deferred to the rows it keeps, or to the rows a LIMIT above keeps of
//! them. `assert_native_admits` checks admission under every input choice;
//! fusion on and off must agree. CPU only.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig, PlannedFileQuery},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions},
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

/// `fact` of `sql`'s plan, with fusion on and off (both must agree); panics
/// on a refusal.
fn agreed<T: Clone + PartialEq + std::fmt::Debug>(
    sql: &str,
    fact: impl Fn(&PlannedFileQuery<()>) -> T,
) -> T {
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
        fact(&planned)
    });
    assert_eq!(routes[0], routes[1], "{sql}");
    routes[0].clone()
}

/// The (kind, deciding LIMIT) of each relation in a row-error scope, in plan
/// order.
fn scopes(sql: &str) -> Vec<(String, usize)> {
    agreed(sql, |planned| {
        cugeo_geometry_cases::native_row_error_scopes(&planned.descriptor().descriptor())
            .unwrap_or_else(|refusal| panic!("{sql}: {refusal}"))
    })
}

/// The kinds of `scopes`, each with the number of its distinct deciding
/// LIMIT in order of first appearance.
fn kinds(sql: &str) -> Vec<(String, usize)> {
    let mut limits: Vec<usize> = Vec::new();
    scopes(sql)
        .into_iter()
        .map(|(kind, limit)| {
            let ordinal = limits
                .iter()
                .position(|seen| *seen == limit)
                .unwrap_or_else(|| {
                    limits.push(limit);
                    limits.len() - 1
                });
            (kind, ordinal)
        })
        .collect()
}

fn expect(entries: &[(&str, usize)]) -> Vec<(String, usize)> {
    entries
        .iter()
        .map(|(kind, limit)| ((*kind).to_owned(), *limit))
        .collect()
}

const RATIO: &str = "t.t_fare / t.t_tip";

#[test]
fn a_limit_scopes_its_unordered_input() {
    let sql = format!("SELECT t.t_tripkey, {RATIO} AS r FROM trip t WHERE {RATIO} > 1 LIMIT 3");
    let found = kinds(&sql);
    for kind in ["read", "filter", "project"] {
        assert!(found.contains(&(kind.to_owned(), 0)), "{sql}: {found:?}");
    }
    assert!(
        found.iter().all(|(_, limit)| *limit == 0),
        "{sql}: {found:?}"
    );
    for sql in [
        format!("SELECT t.t_tripkey, {RATIO} AS r FROM trip t WHERE {RATIO} > 1 LIMIT 0"),
        format!("SELECT count(*) AS n FROM trip t WHERE {RATIO} > 1"),
    ] {
        assert_eq!(kinds(&sql), expect(&[]), "{sql}");
    }
}

#[test]
fn an_order_by_limit_defers_its_non_key_items() {
    let sql = format!(
        "SELECT t.t_tripkey, {RATIO} AS r FROM trip t WHERE {RATIO} > 1 \
         ORDER BY t.t_tripkey LIMIT 3"
    );
    assert_eq!(kinds(&sql), expect(&[("deferred:1", 0)]), "{sql}");
    let sql = format!(
        "SELECT t.t_tripkey, {RATIO} AS r, t.t_fare FROM trip t \
         ORDER BY r DESC, t.t_tripkey LIMIT 3"
    );
    assert_eq!(kinds(&sql), expect(&[("deferred:2", 0)]), "{sql}");
    let pickup = "ST_GeomFromWKB(t.t_pickuploc)";
    let center = "ST_GeomFromText('POINT (-111.7610 34.8697)')";
    let sql = format!(
        "SELECT t.t_tripkey, ST_X({pickup}) AS lon, {RATIO} AS r, \
         ST_Distance({pickup}, {center}) AS d FROM trip t \
         WHERE ST_DWithin({pickup}, {center}, 0.45) ORDER BY d, t.t_tripkey LIMIT 100"
    );
    assert_eq!(kinds(&sql), expect(&[("deferred:1,2", 0)]), "{sql}");
    for sql in [
        format!(
            "SELECT t.t_tripkey, {RATIO} AS r FROM trip t WHERE {RATIO} > 1 \
             ORDER BY t.t_tripkey LIMIT 0"
        ),
        format!("SELECT t.t_tripkey, {RATIO} AS r FROM trip t ORDER BY t.t_tripkey"),
    ] {
        assert_eq!(kinds(&sql), expect(&[]), "{sql}");
    }
}

#[test]
fn a_nested_limit_hands_its_errors_on() {
    let sql = format!(
        "SELECT s.t_tripkey FROM (SELECT t.t_tripkey, t.t_fare FROM trip t \
         WHERE {RATIO} > 1 LIMIT 5) s WHERE s.t_fare / 2 > 1 LIMIT 2"
    );
    let found = kinds(&sql);
    let inner: Vec<&str> = found
        .iter()
        .filter(|(_, limit)| *limit == 0)
        .map(|(kind, _)| kind.as_str())
        .collect();
    let outer: Vec<&str> = found
        .iter()
        .filter(|(_, limit)| *limit == 1)
        .map(|(kind, _)| kind.as_str())
        .collect();
    assert!(
        inner.contains(&"read") && inner.contains(&"filter"),
        "{sql}: {found:?}"
    );
    assert!(
        outer.contains(&"limit") && outer.contains(&"filter"),
        "{sql}: {found:?}"
    );
    assert!(!inner.contains(&"limit"), "{sql}: {found:?}");
}

#[test]
fn a_limit_over_ordered_rows_scopes_the_relations_above_the_order() {
    let ordered = "SELECT t.t_tripkey, t.t_fare, t.t_tip FROM trip t \
                   ORDER BY t.t_tripkey LIMIT 49";
    for (sql, kind) in [
        (
            format!("SELECT s.t_tripkey FROM ({ordered}) s WHERE s.t_fare / s.t_tip > 1 LIMIT 3"),
            "filter",
        ),
        (
            format!("SELECT s.t_tripkey, s.t_fare / s.t_tip AS r FROM ({ordered}) s LIMIT 3"),
            "project",
        ),
    ] {
        let found = scopes(&sql);
        let scoped: Vec<&(String, usize)> = found
            .iter()
            .filter(|(kind, _)| kind != "passes" && !kind.starts_with("deferred:"))
            .collect();
        let limit = scoped
            .iter()
            .find(|(found, _)| found == kind)
            .unwrap_or_else(|| panic!("{sql}: {found:?}"))
            .1;
        assert!(
            scoped
                .iter()
                .all(|(kind, scope)| *scope == limit && kind != "read"),
            "{sql}: {found:?}"
        );
    }
}

#[test]
fn output_error_names_do_not_pass_membership_decisions_through_filters() {
    let sql = format!(
        "SELECT s.t_tripkey, s.r FROM (SELECT t.t_tripkey, {RATIO} AS r FROM trip t \
         ORDER BY t.t_tripkey LIMIT 5) s WHERE s.t_tripkey > 0 LIMIT 2"
    );
    let found = scopes(&sql);
    let winners: Vec<usize> = found
        .iter()
        .filter(|(kind, _)| kind == "deferred:1")
        .map(|(_, limit)| *limit)
        .collect();
    let deciders: Vec<usize> = found
        .iter()
        .filter(|(kind, _)| kind == "passes")
        .map(|(_, limit)| *limit)
        .collect();
    assert_eq!(winners.len(), 1, "{sql}: {found:?}");
    assert!(deciders.is_empty(), "{sql}: {found:?}");
    assert!(
        found
            .iter()
            .any(|(kind, scope)| kind == "filter" && *scope > winners[0]),
        "{sql}: {found:?}"
    );
    let unread = format!(
        "SELECT count(*) AS n FROM (SELECT t.t_tripkey, {RATIO} AS r FROM trip t \
         ORDER BY t.t_tripkey LIMIT 5) s"
    );
    let found = scopes(&unread);
    assert!(
        found.iter().all(|(kind, _)| kind != "passes"),
        "{unread}: {found:?}"
    );
}

#[test]
fn a_join_scopes_the_inputs_whose_rows_it_drops() {
    let on = "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
    let inner = format!(
        "SELECT t.t_tripkey, z.z_zonekey FROM trip t JOIN zone z ON {on} \
         WHERE {RATIO} > 1 LIMIT 3"
    );
    let found = kinds(&inner);
    assert_eq!(
        found.iter().filter(|(kind, _)| kind == "read").count(),
        2,
        "{inner}: {found:?}"
    );
    assert!(
        found.contains(&("join".to_owned(), 0)),
        "{inner}: {found:?}"
    );
    let left = format!(
        "SELECT t.t_tripkey, z.z_zonekey FROM trip t LEFT JOIN zone z ON {on} \
         WHERE {RATIO} > 1 LIMIT 3"
    );
    let found = kinds(&left);
    assert_eq!(
        found.iter().filter(|(kind, _)| kind == "read").count(),
        1,
        "{left}: {found:?}"
    );
    assert!(found.contains(&("join".to_owned(), 0)), "{left}: {found:?}");
}

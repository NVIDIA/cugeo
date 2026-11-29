// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig, FileQueryError},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, Selection, StageImplementation as I},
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

fn selection(sql: &str, fusion: Fusion) -> Result<Selection, FileQueryError> {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let mut config = FileQueryConfig::new(catalog);
    config.select = SelectOptions::stage_route(fusion);
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .map(|planned| planned.selection().clone())
}

/// The (join, keys, residuals) parameters of the one EQUI_JOIN stage.
fn equi(sql: &str, fusion: Fusion) -> (String, String, String) {
    let Ok(Selection::Stage(plan)) = selection(sql, fusion) else {
        panic!("{sql}: {:?}", selection(sql, fusion));
    };
    let stages: Vec<_> = plan
        .stages
        .iter()
        .filter(|stage| stage.implementation == I::EquiJoin)
        .collect();
    assert_eq!(stages.len(), 1, "{sql}: {plan:?}");
    let parameter = |name: &str| stages[0].parameters[name].clone();
    (parameter("join"), parameter("keys"), parameter("residuals"))
}

const T: &str = "ST_GeomFromWKB(t.t_pickuploc)";
const U: &str = "ST_GeomFromWKB(u.t_dropoffloc)";

#[test]
fn every_comparable_type_is_a_hash_key() {
    for (on, keys) in [
        // Int64 columns, as before.
        ("t.t_custkey = c.c_custkey", "int64"),
        // Decimal(15,5) against an Int64 promoted to NUMERIC.
        ("t.t_fare = c.c_custkey", "numeric"),
        // Decimal scales differ: Decimal(.., 5) against Decimal(.., 1).
        ("t.t_fare * 2 = c.c_custkey * 1.5", "decimal"),
        (
            "CASE WHEN c.c_custkey > 3 THEN 2.50 END = t.t_tip",
            "decimal",
        ),
        // Int64 against float8.
        (&format!("ST_X({T}) = c.c_custkey"), "float64"),
        // Boolean and text expressions.
        ("(t.t_fare > 1) = (c.c_custkey > 7)", "boolean"),
        (
            "COALESCE(c.c_name, 'none') = CASE WHEN t.t_tip > 0 THEN 'tip' END",
            "text",
        ),
        // Expression keys over one input each.
        ("t.t_custkey + 1 = c.c_custkey", "int64"),
    ] {
        let sql = format!("SELECT c.c_name, t.t_tripkey FROM customer c JOIN trip t ON {on}");
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            assert_eq!(
                equi(&sql, fusion),
                ("inner".to_owned(), keys.to_owned(), "0".to_owned()),
                "{sql}"
            );
        }
    }
}

#[test]
fn self_joins_hash_timestamps_floats_and_decimals() {
    for (on, keys) in [
        ("t.t_pickuptime = u.t_dropofftime", "timestamp"),
        (&format!("ST_X({T}) = ST_Y({U})"), "float64"),
        ("t.t_fare = u.t_tip", "decimal"),
        (
            "t.t_fare IS NOT DISTINCT FROM u.t_tip AND t.t_pickuptime = u.t_pickuptime",
            "decimal,timestamp",
        ),
    ] {
        for (join, kind) in [("JOIN", "inner"), ("LEFT JOIN", "left")] {
            let sql = format!("SELECT t.t_tripkey, u.t_tripkey FROM trip t {join} trip u ON {on}");
            let (observed_kind, observed_keys, residuals) = equi(&sql, Fusion::Enabled);
            assert_eq!(
                (
                    observed_kind.as_str(),
                    observed_keys.as_str(),
                    residuals.as_str()
                ),
                (kind, keys, "0"),
                "{sql}"
            );
        }
    }
}

#[test]
fn keys_and_residuals_split_by_the_inputs_each_operand_reads() {
    // An operand that reads both inputs is a residual; the join keeps its
    // other keys. (Conjuncts over one input are filters below the join.)
    let sql = "SELECT c.c_name, t.t_tripkey FROM customer c JOIN trip t \
               ON t.t_fare = c.c_custkey AND t.t_custkey + c.c_custkey = 9 \
               AND t.t_tip = 2.5 AND t.t_pickuptime = t.t_dropofftime";
    assert_eq!(
        equi(sql, Fusion::Enabled),
        ("inner".to_owned(), "numeric".to_owned(), "1".to_owned())
    );
    // Without a key every pair is kept where the residual holds.
    let keyless = "SELECT c.c_name, t.t_tripkey FROM customer c JOIN trip t \
                   ON t.t_custkey + c.c_custkey = 9";
    assert_eq!(
        equi(keyless, Fusion::Enabled),
        ("inner".to_owned(), "none".to_owned(), "1".to_owned())
    );
    // TRUE is the identity of AND: a CROSS JOIN's condition, ON TRUE and a
    // TRUE conjunct are no residual, as native equi_join_shape splits them.
    for (sql, join, residuals) in [
        (
            "SELECT c.c_name FROM customer c CROSS JOIN trip t",
            "inner",
            "0",
        ),
        (
            "SELECT c.c_name FROM customer c LEFT JOIN trip t ON TRUE",
            "left",
            "0",
        ),
        (
            "SELECT c.c_name FROM customer c JOIN trip t ON TRUE AND t.t_custkey < c.c_custkey",
            "inner",
            "1",
        ),
    ] {
        assert_eq!(
            equi(sql, Fusion::Enabled),
            (join.to_owned(), "none".to_owned(), residuals.to_owned()),
            "{sql}"
        );
    }
}

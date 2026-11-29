// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier-0 explain tests for ordinary scalar and grouping composition: an
//! uncorrelated scalar subquery read after aggregation (HAVING, a target or
//! ORDER BY key outside every aggregate argument), GROUP BY with keys only,
//! which groups as DISTINCT does, exact `/` and `%`, and comparisons that
//! promote int8 to numeric or numeric to float8. Each admitted shape must plan with
//! fusion on and off and pass native admission under every input choice;
//! invalid SQL keeps its frontend diagnostic. CPU only.

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig, FileQueryStage},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, NotExecutable, SelectOptions},
};
use cugeo_geometry_sql::{SqlCatalog, SqlCode, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

/// A planning failure by code: the stage, the frontend's SQL code and
/// Select's refusal.
type Failure = (FileQueryStage, Option<SqlCode>, Option<NotExecutable>);

/// The planner's outcome with fusion on and off (both must agree): the
/// sorted Read inputs, or the failure.
fn select(sql: &str) -> Result<Vec<String>, Failure> {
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
        .map_err(|error| {
            (
                error.stage(),
                error.sql_code(),
                error.select_refusal().cloned(),
            )
        })?;
        let plan = planned
            .selection()
            .stage_plan()
            .expect("a planned query has a stage plan");
        let mut reads: Vec<String> = plan.inputs.iter().map(|read| read.input.clone()).collect();
        reads.sort();
        Ok(reads)
    });
    assert_eq!(routes[0], routes[1], "{sql}");
    std::mem::replace(&mut routes[0], Ok(Vec::new()))
}

fn admitted(sql: &str) -> Vec<String> {
    select(sql).unwrap_or_else(|error| panic!("{sql}\n{error:?}"))
}

/// Asserts that the SQL frontend refuses `sql` with `expected`.
fn refused(sql: &str, expected: SqlCode) {
    match select(sql) {
        Ok(reads) => panic!("{sql}\nplanned over {reads:?}; expected {expected:?}"),
        Err((stage, code, _)) => assert_eq!(
            (stage, code),
            (FileQueryStage::SqlCompilation, Some(expected)),
            "{sql}"
        ),
    }
}

#[test]
fn scalar_subquery_read_after_aggregation() {
    for sql in [
        "SELECT t.t_custkey AS c, COUNT(*) AS n FROM trip t GROUP BY t.t_custkey \
         HAVING AVG(t.t_fare) > (SELECT AVG(u.t_fare) FROM trip u) ORDER BY n DESC, c LIMIT 20",
        "SELECT t.t_custkey, COUNT(*) AS n FROM trip t GROUP BY t.t_custkey \
         HAVING COUNT(*) > (SELECT COUNT(*) FROM zone z WHERE z.z_zonekey < 50)",
        // Renamed, keyless, and as a target and ORDER BY key.
        "SELECT COUNT(*) AS rides, (SELECT MAX(z.z_zonekey) FROM zone z) AS top FROM trip x",
        "SELECT x.t_driverkey AS d, COUNT(*) AS n, (SELECT MAX(z.z_zonekey) FROM zone z) AS k \
         FROM trip x GROUP BY x.t_driverkey ORDER BY n DESC, d LIMIT 3",
        // The same subquery text before and after aggregation is two scalars.
        "SELECT t.t_custkey, COUNT(*) AS n FROM trip t \
         WHERE t.t_custkey > (SELECT MIN(z.z_zonekey) FROM zone z) GROUP BY t.t_custkey \
         HAVING COUNT(*) > (SELECT MIN(z.z_zonekey) FROM zone z)",
    ] {
        assert!(admitted(sql).contains(&"trip".to_owned()), "{sql}");
    }
}

#[test]
fn scalar_subquery_after_aggregation_keeps_grouping_rules() {
    // An ungrouped column beside the subquery is still invalid SQL.
    refused(
        "SELECT t.t_custkey FROM trip t GROUP BY t.t_custkey \
         HAVING t.t_fare > (SELECT AVG(u.t_fare) FROM trip u)",
        SqlCode::InvalidAggregate,
    );
    // A correlated subquery stays outside the admitted form.
    refused(
        "SELECT t.t_custkey FROM trip t GROUP BY t.t_custkey \
         HAVING COUNT(*) > (SELECT COUNT(*) FROM zone z WHERE z.z_zonekey = t.t_custkey)",
        SqlCode::Unsupported,
    );
}

#[test]
fn group_by_keys_only_groups_as_distinct() {
    for sql in [
        "SELECT t.t_custkey FROM trip t GROUP BY t.t_custkey",
        "SELECT x.t_custkey AS a, x.t_driverkey AS b FROM trip x \
         GROUP BY x.t_custkey, x.t_driverkey ORDER BY 1, 2 LIMIT 10",
        "SELECT z.z_zonekey FROM zone z JOIN trip t \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
         GROUP BY z.z_zonekey ORDER BY 1 LIMIT 5",
        "SELECT z.z_zonekey FROM zone z LEFT JOIN trip t \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
         GROUP BY z.z_zonekey",
        "SELECT t.t_custkey FROM trip t GROUP BY t.t_custkey HAVING t.t_custkey > 3",
        "SELECT g.c FROM (SELECT t.t_custkey AS c FROM trip t GROUP BY t.t_custkey) g \
         WHERE g.c < 100",
    ] {
        admitted(sql);
    }
    // A selected ungrouped column is invalid with or without aggregates.
    refused(
        "SELECT t.t_custkey, t.t_driverkey FROM trip t GROUP BY t.t_custkey",
        SqlCode::InvalidAggregate,
    );
}

#[test]
fn exact_division_and_remainder_compose_with_filters_groups_and_joins() {
    for sql in [
        "SELECT t.t_tripkey FROM trip t WHERE t.t_tripkey % 7 = 3",
        "SELECT x.t_tripkey AS k, x.t_tripkey % 7 AS m, x.t_tripkey / 7 AS d FROM trip x",
        "SELECT t.t_tripkey, t.t_fare % 3 AS m FROM trip t WHERE t.t_fare % 2.5 > 1",
        "SELECT t.t_custkey % 10 AS b, COUNT(*) AS n FROM trip t GROUP BY t.t_custkey % 10",
        // A guard before the raising operand, and a column divisor.
        "SELECT t.t_tripkey FROM trip t WHERE t.t_custkey <> 0 AND t.t_tripkey % t.t_custkey = 0",
        "SELECT z.z_zonekey, COUNT(*) AS n FROM trip t JOIN zone z \
         ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
         WHERE t.t_tripkey % 1000 = 0 GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 25",
        "SELECT t.t_custkey / 100 AS bucket FROM trip t GROUP BY t.t_custkey / 100 \
         HAVING t.t_custkey / 100 < (SELECT MAX(u.t_custkey) % 50 FROM trip u)",
    ] {
        admitted(sql);
    }
}

#[test]
fn comparisons_promote_int8_to_numeric_and_numeric_to_float8() {
    for sql in [
        "SELECT t.t_tripkey FROM trip t WHERE t.t_tripkey > t.t_fare",
        "SELECT t.t_tripkey FROM trip t WHERE t.t_custkey < 2.5",
        "SELECT t.t_tripkey FROM trip t WHERE t.t_custkey > (SELECT AVG(u.t_fare) FROM trip u)",
        "SELECT t.t_tripkey FROM trip t \
         WHERE ST_X(ST_GeomFromWKB(t.t_pickuploc)) > (SELECT AVG(u.t_fare) FROM trip u)",
        "SELECT t.t_custkey, COUNT(*) AS n FROM trip t GROUP BY t.t_custkey \
         HAVING t.t_custkey >= (SELECT AVG(u.t_fare) FROM trip u)",
    ] {
        admitted(sql);
    }
}

#[test]
fn aggregates_over_exact_arithmetic_plan_only_what_native_admits() {
    for sql in [
        // COUNT reads validity only, so a NUMERIC argument counts.
        "SELECT COUNT(t.t_fare / t.t_tip) AS n FROM trip t WHERE t.t_tip <> 0",
        "SELECT AVG(t.t_custkey) AS a, SUM(t.t_fare + t.t_tip) AS s FROM trip t",
        "SELECT MAX(t.t_fare * t.t_tip) AS m, MIN(t.t_fare * t.t_tip) AS n FROM trip t",
    ] {
        admitted(sql);
    }
    // numeric(15,5) * numeric(15,5) is Decimal(30,10): SUM/AVG accumulate
    // its 30-digit coefficients exactly; a NUMERIC argument (per-row display
    // scales) sums, averages and orders; numeric keys group by value.
    for sql in [
        "SELECT SUM(t.t_fare * t.t_tip) AS s FROM trip t",
        "SELECT t.t_custkey, AVG(t.t_fare * t.t_tip) AS a FROM trip t GROUP BY t.t_custkey",
        "SELECT SUM(t.t_fare / t.t_tip) AS s, AVG(t.t_fare / t.t_tip) AS a, \
         MIN(t.t_fare / t.t_tip) AS lo, MAX(t.t_fare / t.t_tip) AS hi \
         FROM trip t WHERE t.t_tip <> 0",
        "SELECT t.t_fare / t.t_tip AS q, COUNT(*) AS n FROM trip t WHERE t.t_tip <> 0 \
         GROUP BY t.t_fare / t.t_tip ORDER BY q",
        "SELECT t.t_fare, SUM(t.t_tip / t.t_fare) AS s FROM trip t WHERE t.t_fare <> 0 \
         GROUP BY t.t_fare HAVING SUM(t.t_tip / t.t_fare) > 1",
        "SELECT t.t_fare * t.t_tip AS p, MIN(t.t_tip) AS m FROM trip t GROUP BY t.t_fare * t.t_tip",
    ] {
        admitted(sql);
    }
    // Past 38 digits of precision a Decimal result is NUMERIC (numeric(15,5)
    // cubed is precision 45): it computes, orders, groups, sums and averages
    // exactly up to 154 digits, and SUM over a Decimal wider than 18 digits
    // is NUMERIC, so its total is not capped at 38.
    for sql in [
        "SELECT t.t_tripkey, t.t_fare * t.t_fare * t.t_fare AS c FROM trip t \
         ORDER BY c DESC, t.t_tripkey",
        "SELECT SUM(t.t_fare * t.t_tip * t.t_fare) AS s, AVG(t.t_fare * t.t_tip * t.t_fare) AS a \
         FROM trip t",
        "SELECT t.t_fare * t.t_fare * t.t_fare AS c, COUNT(*) AS n FROM trip t \
         GROUP BY t.t_fare * t.t_fare * t.t_fare HAVING SUM(t.t_tip * t.t_tip * t.t_tip) > 1",
        "SELECT t.t_tripkey FROM trip t \
         WHERE t.t_fare * t.t_fare * t.t_fare > t.t_tip * t.t_tip * t.t_tip * t.t_tip",
        "SELECT CAST(t.t_fare * t.t_fare * t.t_fare * t.t_fare AS float8) AS f FROM trip t",
        // SUM(int8) is Decimal(38,0): against numeric(15,5) the common scale
        // needs 43 digits, so the comparison is exact per row.
        "SELECT t.t_custkey FROM trip t GROUP BY t.t_custkey, t.t_fare \
         HAVING SUM(t.t_custkey) > t.t_fare",
        "SELECT t.t_custkey, SUM(t.t_fare * t.t_tip) + t.t_fare AS s FROM trip t \
         GROUP BY t.t_custkey, t.t_fare ORDER BY s",
    ] {
        admitted(sql);
    }
}

#[test]
fn case_arms_and_float8_conversions_over_exact_arithmetic() {
    for sql in [
        // The arms are evaluated only on the rows that select them.
        "SELECT CASE WHEN t.t_tip <> 0 THEN CAST(t.t_fare / t.t_tip AS float8) ELSE 0 END AS r \
         FROM trip t",
        "SELECT SUM(CASE WHEN t.t_custkey < 100 THEN CAST(t.t_custkey * t.t_custkey AS float8) \
         ELSE -1 END) AS s FROM trip t",
        "SELECT t.t_tripkey FROM trip t \
         WHERE CASE WHEN t.t_tip > 0 AND t.t_fare / t.t_tip > 2 THEN 1 ELSE CAST(0 AS float8) END = 1",
        // float8 beside any Decimal: numeric(15,5) * numeric(15,5) is
        // Decimal(30,10).
        "SELECT CAST(t.t_fare AS float8) + t.t_fare * t.t_tip AS v FROM trip t",
        // An int8 constant wider than 18 digits beside a numeric.
        "SELECT t.t_fare + 9223372036854775807 AS v FROM trip t",
    ] {
        admitted(sql);
    }
    // A CASE over numeric(15,5) and integer arms resolves to unconstrained
    // numeric, each arm keeping its display scale.
    admitted("SELECT CASE WHEN t.t_tip > 0 THEN t.t_fare ELSE 0 END AS v FROM trip t");
    // Boolean arms select a Boolean; a Boolean beside a number has no
    // common type.
    admitted(
        "SELECT CASE WHEN t.t_tip > 0 THEN t.t_fare > 1 ELSE t.t_tip > 1 END AS v FROM trip t",
    );
    refused(
        "SELECT CASE WHEN t.t_tip > 0 THEN t.t_fare > 1 ELSE CAST(0 AS float8) END AS v \
         FROM trip t",
        SqlCode::TypeMismatch,
    );
}

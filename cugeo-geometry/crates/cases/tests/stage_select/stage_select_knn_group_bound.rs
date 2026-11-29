// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! KNN_JOIN's group bound (native admission's KNN_GROUP_BOUND row): Select
//! plans the generic KNN_JOIN chain and derives its demand terms; native
//! admission admits the strategy from them and the records. CPU only.

use cugeo_geometry_cases::native_stage_strategies;
use cugeo_geometry_execution::{
    data::{
        c_abi::{
            CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8,
            CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST,
            CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY, CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE,
            CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY,
        },
        InputId,
    },
    file_query::{plan_file_query, FileQueryConfig, PlannedFileQuery},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{
        FamilyRequirement, Fusion, SelectOptions, StageImplementation as I, UniqueKeys,
    },
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};
use std::path::PathBuf;

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

/// A non-SpatialBench pair of relations: sensors (Points) and parcels
/// (regions), with other key types and column names.
const OTHER_SCHEMA: &str = r#"[
  {"schema": "public", "name": "sensor", "input": "sensor", "row_domain": "sensor-rows",
   "source_types": {"serial":{"schema":"pg_catalog","name":"text"},
     "site":{"schema":"pg_catalog","name":"int4"},
     "position":{"schema":"pg_catalog","name":"bytea"}},
   "columns": [
     {"name": "serial", "value_type": {"data": {"kind": "Text", "detail": {"encoding": "utf8", "comparison": "binary"}}, "nullable": false}, "geometry_typmod": null},
     {"name": "site", "value_type": {"data": {"kind": "Int32"}, "nullable": true}, "geometry_typmod": null},
     {"name": "position", "value_type": {"data": {"kind": "Binary"}, "nullable": false}, "geometry_typmod": null}],
   "active_geometry": null},
  {"schema": "public", "name": "parcel", "input": "parcel", "row_domain": "parcel-rows",
   "source_types": {"parcel_id":{"schema":"pg_catalog","name":"int8"},
     "outline":{"schema":"pg_catalog","name":"bytea"}},
   "columns": [
     {"name": "parcel_id", "value_type": {"data": {"kind": "Int64"}, "nullable": false}, "geometry_typmod": null},
     {"name": "outline", "value_type": {"data": {"kind": "Binary"}, "nullable": false}, "geometry_typmod": null}],
   "active_geometry": null}
]"#;

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &InputId) -> Option<()> {
        Some(())
    }
}

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    for schema in [SCHEMA, OTHER_SCHEMA] {
        let relations: Vec<SqlRelationSchema> = serde_json::from_str(schema).unwrap();
        catalog.register_relations(relations).unwrap();
    }
    catalog
}

const EXTENDED: SelectOptions = SelectOptions::stage_route(Fusion::Enabled);
const EXTENDED_GENERIC: SelectOptions = SelectOptions::stage_route(Fusion::Disabled);

fn planned(
    sql: &str,
    select: SelectOptions,
    keys: &[(&str, &str)],
) -> Result<PlannedFileQuery<()>, String> {
    let catalog = catalog();
    let mut config = FileQueryConfig::new(catalog);
    config.select = select;
    config.unique_keys = keys
        .iter()
        .map(|(input, column)| ((*input).to_owned(), (*column).to_owned()))
        .collect::<UniqueKeys>();
    let planned = plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .map_err(|error| error.to_string())?;
    cugeo_geometry_cases::assert_native_admits(sql, &planned);
    Ok(planned)
}

fn case_sql(id: &str) -> String {
    let root = PathBuf::from(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../../tools/spatialbench_generalization/cases");
    for family in std::fs::read_dir(root).unwrap() {
        let dir = family.unwrap().path().join(id);
        if dir.is_dir() {
            return std::fs::read_to_string(dir.join("query.sql")).unwrap();
        }
    }
    panic!("no case {id}")
}

/// The one KNN_JOIN stage as native admission plans it: its demand kinds
/// (sorted, each once), its strategy, and the reason KNN_GROUP_BOUND declined it
/// (empty when it did not).
fn knn_join(planned: &PlannedFileQuery<()>) -> (Vec<String>, String, String) {
    let stages = native_stage_strategies(&planned.descriptor().descriptor())
        .unwrap_or_else(|refusal| panic!("native refuses the program: {refusal:?}"));
    let knn: Vec<_> = stages
        .into_iter()
        .filter(|stage| stage.implementation == "KNN_JOIN")
        .collect();
    assert_eq!(knn.len(), 1, "{knn:#?}");
    let mut demands = knn[0].demands.clone();
    demands.sort();
    demands.dedup();
    let reason = knn[0]
        .declined
        .iter()
        .find_map(|row| row.strip_prefix("KNN_GROUP_BOUND:"))
        .unwrap_or_default()
        .to_owned();
    (demands, knn[0].strategy.clone(), reason)
}

fn plan_of(sql: &str, select: SelectOptions) -> PlannedFileQuery<()> {
    planned(sql, select, &[]).unwrap_or_else(|error| panic!("{sql}: {error}"))
}

/// Forced generic plans the same stages and derives the same demand terms
/// (no fused stage reaches either route here), so native admission chooses
/// the same KNN_JOIN strategy on both.
fn assert_generic_twin(sql: &str) {
    let generic = plan_of(sql, EXTENDED_GENERIC);
    let default = plan_of(sql, EXTENDED);
    assert_eq!(
        generic.selection().summary(),
        default.selection().summary(),
        "{sql}"
    );
    assert_eq!(knn_join(&generic), knn_join(&default), "{sql}");
}

/// A query side that reads a constant join (each trip row once beside the
/// one zone count row) is no other join's PAIRS: the group bound admits it.
#[test]
fn a_constant_join_query_side_keeps_the_knn_group_bound() {
    let sql = case_sql("q12").replacen(
        "FROM trip\n",
        "FROM trip CROSS JOIN (SELECT COUNT(*) AS n FROM zone) z WHERE t_tripkey > z.n\n",
        1,
    );
    assert!(sql.contains("CROSS JOIN"), "{sql}");
    let planned = plan_of(&sql, EXTENDED);
    assert!(
        planned.selection().summary().contains("CONSTANT_JOIN"),
        "{}",
        planned.selection().explain_json()
    );
    assert_eq!(
        knn_join(&planned),
        (
            vec!["BOUND".to_owned(), "REDUCE".to_owned(), "VALUE".to_owned()],
            "KNN_GROUP_BOUND".to_owned(),
            String::new()
        )
    );
}

/// The explain test: canonical Q12 plans the generic KNN_JOIN chain, its
/// KNN_JOIN carries REDUCE, BOUND and VALUE terms and runs the group bound,
/// and the AGGREGATE carries the ordered AVERAGE.
#[test]
fn canonical_q12_runs_the_knn_group_bound() {
    let sql = case_sql("q12");
    let planned = planned(&sql, EXTENDED, &[("trip", "t_tripkey")]).unwrap();
    let selected = planned.selection();
    assert_eq!(
        selected.summary(),
        "stage:READ,READ,PROJECT,PROJECT,KNN_JOIN,PROJECT,AGGREGATE,PROJECT,TOP_K,RESULT",
        "{}",
        selected.explain_json()
    );
    assert!(selected
        .stage_plan()
        .unwrap()
        .stages
        .iter()
        .all(|stage| !stage.implementation.is_fused()));
    assert_eq!(
        knn_join(&planned),
        (
            vec!["BOUND".to_owned(), "REDUCE".to_owned(), "VALUE".to_owned()],
            "KNN_GROUP_BOUND".to_owned(),
            String::new()
        )
    );
    let stage = selected
        .stage_plan()
        .unwrap()
        .stages
        .iter()
        .find(|stage| stage.implementation == I::KnnJoin)
        .unwrap();
    for (key, value) in [
        ("k", "5"),
        ("distance", "planar"),
        ("query", "trip"),
        ("target", "building"),
    ] {
        assert_eq!(stage.parameters[key], value, "{key}");
    }
    let plan = selected.stage_plan().unwrap();
    assert_eq!(
        plan.input("trip").map(|d| (d.uniform(), d.streamed)),
        Some((Some(FamilyRequirement::Point), true))
    );
    assert_eq!(
        plan.input("building").map(|d| (d.uniform(), d.streamed)),
        Some((Some(FamilyRequirement::Region), false))
    );
    let averages: Vec<u64> = planned
        .descriptor()
        .semantics()
        .iter()
        .filter(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE)
        .map(|record| record.arguments[3])
        .collect();
    assert_eq!(averages, [CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8]);
    assert_generic_twin(&sql);
}

const KNN_AVG: &str = "SELECT t.t_tripkey, AVG(ST_Distance(ST_GeomFromWKB(t.t_pickuploc), \
    ST_GeomFromWKB(b.b_boundary))) AS d FROM trip t JOIN building b \
    ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 5, FALSE) \
    GROUP BY t.t_tripkey ORDER BY d DESC, t.t_tripkey ASC LIMIT 100";

/// Plans of the strategy's facts run it whatever their names, k, LIMIT,
/// direction, aggregate, key columns, key types and schema: the parameters
/// come from the records.
#[test]
fn the_group_bound_admits_by_facts() {
    let sensors = "SELECT s.serial, AVG(ST_Distance(ST_GeomFromWKB(s.position), \
                   ST_GeomFromWKB(p.outline))) AS spread FROM sensor s JOIN parcel p \
                   ON ST_KNN(ST_GeomFromWKB(s.position), ST_GeomFromWKB(p.outline), 7, FALSE) \
                   GROUP BY s.serial ORDER BY spread DESC, s.serial LIMIT 50";
    let variants = [
        KNN_AVG.to_owned(),
        KNN_AVG.replace(", 5, FALSE", ", 1, FALSE"),
        KNN_AVG.replace(", 5, FALSE", ", 40, FALSE"),
        KNN_AVG.replace("LIMIT 100", "LIMIT 1"),
        KNN_AVG.replace("LIMIT 100", "LIMIT 1000"),
        KNN_AVG.replace("d DESC", "d ASC"),
        KNN_AVG.replace("t.t_tripkey ASC", "t.t_tripkey DESC"),
        KNN_AVG.replace("AVG(", "MAX("),
        KNN_AVG.replace("AVG(", "MIN("),
        KNN_AVG.replace("t_pickuploc", "t_dropoffloc"),
        // Output columns reordered and renamed (a PROJECT after the
        // AGGREGATE), relations aliased differently.
        "SELECT AVG(ST_Distance(ST_GeomFromWKB(r.t_pickuploc), ST_GeomFromWKB(s.b_boundary))) AS isolation, \
         r.t_tripkey AS ride FROM trip r JOIN building s \
         ON ST_KNN(ST_GeomFromWKB(r.t_pickuploc), ST_GeomFromWKB(s.b_boundary), 3, FALSE) \
         GROUP BY r.t_tripkey ORDER BY isolation DESC, ride LIMIT 37"
            .to_owned(),
        // Two query-side keys; a key of another type.
        KNN_AVG
            .replace("SELECT t.t_tripkey,", "SELECT t.t_tripkey, t.t_custkey,")
            .replace("GROUP BY t.t_tripkey", "GROUP BY t.t_tripkey, t.t_custkey")
            .replace("t.t_tripkey ASC", "t.t_tripkey ASC, t.t_custkey"),
        KNN_AVG.replace("t.t_tripkey", "t.t_pickuptime"),
        // A query-side WHERE moves below the join.
        KNN_AVG.replace("GROUP BY", "WHERE t.t_fare > 10 GROUP BY"),
        sensors.to_owned(),
        // Nested derived tables on both sides of the AGGREGATE.
        "WITH t AS (SELECT t_tripkey, t_custkey, t_fare, ST_GeomFromWKB(t_pickuploc) AS g \
         FROM trip WHERE t_tripkey <= 300000), \
         b AS (SELECT b_buildingkey, ST_GeomFromWKB(b_boundary) AS bg FROM building), \
         knn AS (SELECT t.t_tripkey, t.t_custkey, t.t_fare, b.b_buildingkey, \
         ST_Distance(t.g, b.bg) AS d FROM t JOIN b ON ST_KNN(t.g, b.bg, 5, FALSE)) \
         SELECT t_tripkey AS id, a FROM (SELECT t_tripkey, AVG(d) AS a FROM \
         (SELECT t_tripkey, d FROM (SELECT t_tripkey, d, t_fare FROM knn) q1) q2 \
         GROUP BY t_tripkey) q3 ORDER BY a DESC, id LIMIT 50"
            .to_owned(),
        // A derived table names a column its reader drops.
        "WITH t AS (SELECT t_tripkey, pickup_geom FROM (SELECT t_tripkey, t_custkey, \
         ST_GeomFromWKB(t_pickuploc) AS pickup_geom FROM trip) x), \
         b AS (SELECT ST_GeomFromWKB(b_boundary) AS boundary_geom FROM building), \
         knn AS (SELECT t.t_tripkey, ST_Distance(t.pickup_geom, b.boundary_geom) AS dist \
         FROM t JOIN b ON ST_KNN(t.pickup_geom, b.boundary_geom, 5, FALSE)) \
         SELECT t_tripkey, AVG(dist) AS a FROM knn GROUP BY t_tripkey \
         ORDER BY a DESC, t_tripkey ASC LIMIT 100"
            .to_owned(),
    ];
    for sql in variants {
        let (demands, strategy, reason) = knn_join(&plan_of(&sql, EXTENDED));
        assert_eq!(demands, ["BOUND", "REDUCE", "VALUE"], "{sql}");
        assert_eq!(strategy, "KNN_GROUP_BOUND", "{sql}: {reason}");
        assert_generic_twin(&sql);
    }
}

/// Outside the strategy's facts the KNN_JOIN runs DEFAULT, and native
/// admission records why.
#[test]
fn the_group_bound_declines_outside_its_facts() {
    let declines = [
        (
            KNN_AVG.replace("AVG(", "SUM("),
            "the aggregate is not AVG, MAX or MIN of a Float64",
        ),
        (
            KNN_AVG.replace("t.t_tripkey", "b.b_buildingkey"),
            "a group key is not a field of the query input",
        ),
        // A two-input WHERE stays a FILTER over the pairs: REDUCE stops.
        (
            KNN_AVG.replace("GROUP BY", "WHERE t.t_custkey <> b.b_buildingkey GROUP BY"),
            "no REDUCE term",
        ),
        // HAVING: a FILTER between the AGGREGATE and the TOP_K.
        (
            KNN_AVG.replace("ORDER BY", "HAVING COUNT(*) > 1 ORDER BY"),
            "no BOUND term",
        ),
        // No LIMIT: a SORT, not a TOP_K.
        (KNN_AVG.replace(" LIMIT 100", ""), "no BOUND term"),
        // No AGGREGATE.
        (
            "SELECT t.t_tripkey, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) AS d \
             FROM trip t JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 5, FALSE) \
             ORDER BY d DESC, t.t_tripkey LIMIT 10"
                .to_owned(),
            "no REDUCE term",
        ),
        // The aggregate reads a field, not the join's distance.
        (
            KNN_AVG.replace(
                "AVG(ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)))",
                "AVG(t.t_fare::float8)",
            ),
            "the aggregate argument is not the join's VALUE-bound distance",
        ),
        // The query side is an equality join's PAIRS.
        (
            "SELECT c.c_custkey, AVG(ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary))) AS d \
             FROM customer c JOIN trip t ON c.c_custkey = t.t_custkey \
             JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 5, FALSE) \
             GROUP BY c.c_custkey ORDER BY d DESC, c.c_custkey LIMIT 10"
                .to_owned(),
            "a KNN join input is another join's PAIRS",
        ),
    ];
    for (sql, expected) in declines {
        let (_, strategy, reason) = knn_join(&plan_of(&sql, EXTENDED));
        assert_eq!(
            (strategy.as_str(), reason.as_str()),
            ("DEFAULT", expected),
            "{sql}"
        );
        assert_generic_twin(&sql);
    }
}

/// The KNN family of the case table: the cases whose facts admit the group
/// bound run it; the others run DEFAULT, with why.
#[test]
fn knn_family_cases_run_the_group_bound_where_its_facts_hold() {
    let bound = [
        "q12",
        "q12-p-k1",
        "q12-p-k10",
        "q12-p-limit10",
        "q12-p-limit1000",
        "q12-s-alias",
        "q12-s-inline",
        "q12-x-asc",
        "q12-x-dropoff",
        "q12-x-max",
        "q12-x-zone-target",
        "nv-idiom-dropoff-knn",
        "nv-empty-knn-no-probes",
        "nv-knn-dropoff-k3-avg",
        "nv-shape-knn-large-k",
        "nv-knn-building-to-pickups-k10",
    ];
    let default = [
        (
            "nv-knn-nearest-building-popularity",
            "the aggregate is not AVG, MAX or MIN of a Float64",
        ),
        ("nv-knn-k1-pickup-knn-count", "no BOUND term"),
        ("nv-knn-trip-1nn-building-filtered", "no REDUCE term"),
        ("nv-multi-pickup-zone-dropoff-knn", "no REDUCE term"),
        ("nv-knn-zone-to-building-k1", "no REDUCE term"),
    ];
    let mut failures = Vec::new();
    for id in bound {
        let sql = case_sql(id);
        let (_, strategy, reason) = knn_join(&plan_of(&sql, EXTENDED));
        if strategy != "KNN_GROUP_BOUND" {
            failures.push(format!("{id}: {strategy}: {reason}"));
        }
        assert_generic_twin(&sql);
    }
    for (id, expected) in default {
        let sql = case_sql(id);
        let (_, strategy, reason) = knn_join(&plan_of(&sql, EXTENDED));
        if (strategy.as_str(), reason.as_str()) != ("DEFAULT", expected) {
            failures.push(format!("{id}: {strategy}: {reason}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The PostgreSQL LATERAL spelling of KNN_AVG over WKB columns ranks NULL
/// and EMPTY operands last: the KNN_JOIN carries the ranking contract and
/// runs DEFAULT, and native admission agrees in every composition.
#[test]
fn lateral_knn_ranks_absent_operands_on_default() {
    let lateral = "SELECT t.t_tripkey, AVG(ST_Distance(ST_GeomFromWKB(t.t_pickuploc), n.g)) AS d \
         FROM trip t CROSS JOIN LATERAL (SELECT b.b_buildingkey, ST_GeomFromWKB(b.b_boundary) AS g \
         FROM building b ORDER BY ST_GeomFromWKB(t.t_pickuploc) <-> ST_GeomFromWKB(b.b_boundary) \
         LIMIT 5) n GROUP BY t.t_tripkey ORDER BY d DESC, t.t_tripkey ASC LIMIT 100";
    let variants = [
        lateral.to_owned(),
        lateral.replace(
            "FROM building b ORDER",
            "FROM building b WHERE b.b_buildingkey > 10 ORDER",
        ),
        lateral.replace("GROUP BY", "WHERE t.t_fare > 10 GROUP BY"),
        lateral.replace(
            "FROM trip t CROSS",
            "FROM customer c JOIN trip t ON c.c_custkey = t.t_custkey CROSS",
        ),
        "SELECT t.t_tripkey, n.b_buildingkey FROM trip t, LATERAL (SELECT b.b_buildingkey \
         FROM building b ORDER BY ST_GeomFromWKB(t.t_pickuploc) <-> ST_GeomFromWKB(b.b_boundary) \
         LIMIT 3) n"
            .to_owned(),
    ];
    for sql in &variants {
        for select in [EXTENDED, EXTENDED_GENERIC] {
            let planned = plan_of(sql, select);
            assert_eq!(knn_join(&planned).1, "DEFAULT", "{sql}");
            let nulls: Vec<u64> = planned
                .descriptor()
                .semantics()
                .iter()
                .filter(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY)
                .map(|record| record.arguments[4])
                .collect();
            assert!(
                nulls.contains(&CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST)
                    && !nulls.contains(&CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY),
                "{sql}: {nulls:?}"
            );
        }
    }
    assert_eq!(
        knn_join(&plan_of(lateral, EXTENDED)).2,
        "the KNN join ranks NULL and EMPTY operands last"
    );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{c_abi::CugeoGeometryCudfDigest256, InputId},
    file_query::{plan_file_query, FileQueryConfig},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, Selection, StageImplementation},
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

fn catalog_of(relations: Vec<SqlRelationSchema>) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    catalog
}

/// The Limit and TopK stages of `sql` as (implementation, count, boundary
/// field count), with fusion on and off (both must select the same stages);
/// panics on a refusal.
fn limits(sql: &str) -> Vec<(StageImplementation, String, usize)> {
    limits_in(sql, catalog_of(serde_json::from_str(SCHEMA).unwrap()))
}

fn limits_in(sql: &str, catalog: SqlCatalog) -> Vec<(StageImplementation, String, usize)> {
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
        let stages: Vec<_> = plan
            .stages
            .iter()
            .map(|stage| stage.implementation)
            .collect();
        let limits: Vec<_> = plan
            .stages
            .iter()
            .filter_map(|stage| {
                let count = match stage.implementation {
                    StageImplementation::Limit => &stage.parameters["count"],
                    StageImplementation::TopK => &stage.parameters["limit"],
                    _ => return None,
                };
                Some((
                    stage.implementation,
                    count.clone(),
                    stage.boundary_fields.len(),
                ))
            })
            .collect();
        (stages, limits)
    });
    assert_eq!(routes[0], routes[1], "{sql}");
    routes[0].1.clone()
}

const PICKUP: &str = "ST_GeomFromWKB(a.t_pickuploc)";
const DROPOFF: &str = "ST_GeomFromWKB(b.t_dropoffloc)";

/// Every way the limited rows are produced, as the subquery's select list
/// and FROM clause with a `{n}` where the LIMIT count goes.
fn producers() -> Vec<String> {
    vec![
        "SELECT 1 FROM zone z LIMIT {n}".to_owned(),
        "SELECT z.z_zonekey FROM zone z LIMIT {n}".to_owned(),
        "SELECT 1 FROM zone z WHERE z.z_zonekey > 2 LIMIT {n}".to_owned(),
        "SELECT 1 FROM zone z ORDER BY z.z_zonekey LIMIT {n}".to_owned(),
        "SELECT 1 FROM (SELECT 1 FROM zone z LIMIT 7) a LIMIT {n}".to_owned(),
        format!(
            "SELECT 1 FROM trip a JOIN zone z ON ST_Within({PICKUP}, \
             ST_GeomFromWKB(z.z_boundary)) LIMIT {{n}}"
        ),
        "SELECT 1 FROM trip a JOIN trip b ON a.t_custkey = b.t_custkey LIMIT {n}".to_owned(),
        format!(
            "SELECT 1 FROM trip a JOIN trip b ON ST_KNN({PICKUP}, {DROPOFF}, 2, FALSE) LIMIT {{n}}"
        ),
        format!(
            "SELECT 1 FROM trip a JOIN zone z ON ST_KNN({PICKUP}, \
             ST_GeomFromWKB(z.z_boundary), 3, FALSE) LIMIT {{n}}"
        ),
        format!(
            "SELECT 1 FROM trip a CROSS JOIN LATERAL (SELECT 1 FROM trip b \
             ORDER BY {PICKUP} <-> {DROPOFF} LIMIT 2) n LIMIT {{n}}"
        ),
        format!(
            "SELECT 1 FROM trip a CROSS JOIN LATERAL (SELECT b.t_tripkey FROM trip b \
             ORDER BY {PICKUP} <-> {DROPOFF} LIMIT 2) n LIMIT {{n}}"
        ),
    ]
}

#[test]
fn count_over_a_limit_is_claimed_for_every_producer_and_count() {
    for producer in producers() {
        for n in ["0", "1", "5", "1000000000000"] {
            let sql = format!("SELECT COUNT(*) FROM ({}) s", producer.replace("{n}", n));
            let found = limits(&sql);
            let (implementation, count, fields) = found
                .last()
                .unwrap_or_else(|| panic!("{sql}: no Limit stage"));
            assert_eq!(count, n, "{sql}");
            if producer.contains("ORDER BY z.z_zonekey") {
                assert_eq!(*implementation, StageImplementation::TopK, "{sql}");
            } else {
                assert_eq!(*implementation, StageImplementation::Limit, "{sql}");
                assert_eq!(*fields, 0, "{sql}");
            }
        }
    }
}

#[test]
fn limited_rows_a_consumer_reads_keep_their_field() {
    for sql in [
        "SELECT COUNT(*), SUM(s.n) FROM (SELECT 1 AS n FROM zone z LIMIT 5) s",
        "SELECT s.n FROM (SELECT 1 AS n FROM zone z LIMIT 5) s",
    ] {
        let found = limits(sql);
        assert!(
            matches!(found.last(), Some((StageImplementation::Limit, count, 1)) if count == "5"),
            "{sql}: {found:?}"
        );
    }
}

/// The fixture's tables as the local-file catalog describes them: every
/// column is nullable.
fn fixture_catalog() -> SqlCatalog {
    let column = |name: &str, kind: &str| {
        serde_json::json!({
            "name": name,
            "value_type": {"data": {"kind": kind}, "nullable": true},
            "geometry_typmod": null,
        })
    };
    let relation = |name: &str, columns: Vec<serde_json::Value>| {
        let declared: Vec<cugeo_geometry_sql::SqlColumnSchema> = columns
            .iter()
            .cloned()
            .map(|column| serde_json::from_value(column).unwrap())
            .collect();
        let source_types = cugeo_geometry_sql::SqlSourceProfile {
            text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
            geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
        }
        .columns(&declared);
        serde_json::json!({
            "schema": "public", "name": name, "input": name,
            "row_domain": format!("{name}-rows"), "columns": columns,
            "active_geometry": null,
            "source_types": source_types,
        })
    };
    let relations = serde_json::json!([
        relation(
            "points",
            vec![column("p_id", "Int64"), column("p_geom", "Binary")]
        ),
        relation(
            "zones",
            vec![column("z_id", "Int64"), column("z_geom", "Binary")]
        ),
        relation(
            "anchors",
            vec![column("a_id", "Int64"), column("a_geom", "Binary")]
        ),
        relation(
            "keys",
            vec![column("k_id", "Int64"), column("k_key", "Int64")]
        ),
        relation(
            "damaged",
            vec![column("d_id", "Int64"), column("d_geom", "Binary")]
        ),
        relation(
            "damaged_csv",
            vec![
                column("d_id", "Int64"),
                serde_json::json!({
                    "name": "d_wkt",
                    "value_type": {
                        "data": {"kind": "Text", "detail": {"encoding": "utf8", "comparison": "binary"}},
                        "nullable": true,
                    },
                    "geometry_typmod": null,
                }),
                column("geometry", "Binary"),
            ]
        ),
        relation(
            "damaged_shp",
            vec![column("d_id", "Int64"), column("geometry", "Binary")]
        ),
        relation(
            "damaged_fgb",
            vec![column("d_id", "Int64"), column("geometry", "Binary")]
        ),
    ]);
    catalog_of(serde_json::from_value(relations).unwrap())
}

#[test]
fn every_query_of_the_postgis_fixture_is_claimed() {
    let root = std::path::Path::new(cugeo_geometry_cases::MANIFEST_DIR)
        .join("../execution/tests/fixtures/limit-zero-output");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("manifest.json")).unwrap())
            .unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let sql = std::fs::read_to_string(root.join(case["sql"].as_str().unwrap())).unwrap();
        let found = limits_in(&sql, fixture_catalog());
        assert!(!found.is_empty(), "{sql}");
    }
}

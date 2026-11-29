// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::PathBuf};

const SQL: &str = "-- Q8: Count nearby pickups for each building within 500m radius\n\
SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_pickup_count\n\
FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.0045) -- ~500m\n\
GROUP BY b.b_buildingkey, b.b_name\n\
ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC\n\
LIMIT 100 -- Return only the top 100 busiest buildings (bounded result set)";

#[derive(Debug, Deserialize)]
struct Contract {
    schema: u32,
    kind: String,
    sql: String,
    tables: BTreeMap<String, TableSource>,
    expected: ExpectedSource,
}

#[derive(Debug, Deserialize)]
struct TableSource {
    path: PathBuf,
    format: String,
    projected_columns: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ExpectedSource {
    path: PathBuf,
    row_count: usize,
    order_by: Vec<String>,
    peer_order: String,
}

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q8-local-files")
}

fn contract() -> Contract {
    serde_json::from_slice(&fs::read(fixture_root().join("catalog.json")).unwrap()).unwrap()
}

#[test]
fn local_file_catalog_keeps_sql_unchanged_and_paths_out_of_sql() {
    let contract = contract();
    assert_eq!(contract.schema, 1);
    assert_eq!(contract.kind, "spatialbench-q8-local-files");
    assert_eq!(contract.sql, SQL);
    assert_eq!(
        fs::read_to_string(fixture_root().join("q8.sql")).unwrap(),
        format!("{SQL}\n")
    );
    assert!(!contract.sql.contains(".parquet"));

    assert_eq!(contract.tables.len(), 2);
    for (relation, source) in &contract.tables {
        assert_eq!(source.format, "geoparquet");
        assert!(fixture_root().join(&source.path).is_file());
        assert!(contract.sql.contains(&format!(" {relation} ")));
    }
    assert!(fixture_root().join(&contract.expected.path).is_file());
    assert_eq!(contract.expected.row_count, 100);
    assert_eq!(
        contract.expected.order_by,
        ["nearby_pickup_count DESC", "b_buildingkey ASC"]
    );
    assert_eq!(contract.expected.peer_order, "unspecified");
}

#[test]
fn local_file_catalog_projects_only_the_four_q8_source_columns() {
    let contract = contract();
    assert_eq!(contract.tables["trip"].projected_columns, ["t_pickuploc"]);
    assert_eq!(
        contract.tables["building"].projected_columns,
        ["b_buildingkey", "b_name", "b_boundary"]
    );
    assert_eq!(
        contract
            .tables
            .values()
            .map(|source| source.projected_columns.len())
            .sum::<usize>(),
        4
    );
}

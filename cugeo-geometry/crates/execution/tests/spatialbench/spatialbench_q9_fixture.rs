// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q9/q9.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q9/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q9/sf1-expected.tsv");
const SMALL_EXPECTED: &str = include_str!("../fixtures/spatialbench-q9/small-expected.json");
const SOURCE_SQL_STRIPPED_WITH_LF: &str = "\
-- Q9: Building Conflation (duplicate/overlap detection via IoU), deterministic order
WITH b1 AS (
   SELECT b_buildingkey AS id, ST_GeomFromWKB(b_boundary) AS geom
   FROM building
),
    b2 AS (
        SELECT b_buildingkey AS id, ST_GeomFromWKB(b_boundary) AS geom
        FROM building
    ),
    pairs AS (
        SELECT
            b1.id AS building_1,
            b2.id AS building_2,
            ST_Area(b1.geom) AS area1,
            ST_Area(b2.geom) AS area2,
            ST_Area(ST_Intersection(b1.geom, b2.geom)) AS overlap_area
        FROM b1
                 JOIN b2
                      ON b1.id < b2.id
                          AND ST_Intersects(b1.geom, b2.geom)
    )
SELECT
   building_1,
   building_2,
   area1,
   area2,
   overlap_area,
   CASE
       WHEN overlap_area = 0 THEN 0.0
       WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0
       ELSE overlap_area / (area1 + area2 - overlap_area)
       END AS iou
FROM pairs
ORDER BY iou DESC, building_1 ASC, building_2 ASC
LIMIT 100 -- Return only the top 100 most-overlapping building pairs (bounded result set)
";

#[test]
fn canonical_q9_sql_and_complete_sf1_oracle_are_pinned() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();

    assert_eq!(SQL.as_bytes(), SOURCE_SQL_STRIPPED_WITH_LF.as_bytes());
    let sql_sha256 = format!("{:x}", Sha256::digest(SQL.as_bytes()));
    assert_eq!(sql_sha256, expected["canonical_sql_sha256"]);
    assert_eq!(
        expected["canonical_sql_format"],
        "Exact UTF-8 bytes returned by SpatialBenchBenchmark.q9().strip(), followed by one LF"
    );
    assert_eq!(
        expected["source_query"],
        "sedona-spatialbench/spatialbench-queries/print_queries.py::SpatialBenchBenchmark.q9"
    );
    assert_eq!(
        expected["source_revision"],
        "02572d236839e91a02625ea7c0b0e607452c3556"
    );
    assert_eq!(
        expected["source_query_file_sha256"],
        "cef659dd50fef5bab479fe27e6e5af757fc991df6067727cd51b298a73d5e7ab"
    );
    assert_eq!(
        expected["source_sql_sha256"],
        "cf8da1c85945a1c6cef8e1b63e62110d30bbae2e2ec6ebba64a9e4248ad39b3b"
    );
    assert_eq!(
        expected["source_csv_sha256"],
        "3e76e40bd91d591263a8366cb3641a44a70b2679cdce5aab015147a800e6b6b5"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "0cff7a37a45c1f4e62b1de27b5b594cfd602dd6747628acff7192d50417128ab"
    );
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "e779e16e741079c944db6f5968e1346b7846dba482132b1504f6971b16b4033a"
    );
    assert_eq!(expected["rows_artifact"], "sf1-expected.tsv");
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    assert_eq!(expected["schema"], 1);
    assert_eq!(expected["row_count"], 37);
    assert_eq!(
        expected["columns"],
        serde_json::json!([
            { "name": "building_1", "type": "int64", "nullable": true, "null_count": 0 },
            { "name": "building_2", "type": "int64", "nullable": true, "null_count": 0 },
            { "name": "area1", "type": "float64", "nullable": true, "null_count": 0 },
            { "name": "area2", "type": "float64", "nullable": true, "null_count": 0 },
            { "name": "overlap_area", "type": "float64", "nullable": true, "null_count": 0 },
            { "name": "iou", "type": "float64", "nullable": true, "null_count": 0 }
        ])
    );
    assert_eq!(expected["first_row"].as_array().unwrap().len(), 6);
    assert_eq!(expected["first_row"][0], 7562);
    assert_eq!(expected["first_row"][1], 18534);
    assert!(EXPECTED.contains(
        "\"first_row\": [7562, 18534, 2.437378022996454e-05, 2.548706725980828e-05, 2.2785758541344757e-05, 0.8415764980401906]"
    ));
    assert_eq!(expected["last_row"].as_array().unwrap().len(), 6);
    assert_eq!(expected["last_row"][0], 11203);
    assert_eq!(expected["last_row"][1], 16747);
    assert!(EXPECTED.contains(
        "\"last_row\": [11203, 16747, 2.0772158108026702e-05, 8.622864622288611e-07, 1.4747429671394298e-07, 0.006863429084533998]"
    ));
    assert_eq!(
        expected["canonical_tsv_format"],
        "UTF-8, LF, header included; fields joined by ASCII TAB in source column order"
    );
    assert_eq!(
        expected["float_normalization"],
        "All floating fields are finite IEEE-754 binary64 values, each spelled as its shortest round-trip decimal lexeme with a lowercase exponent."
    );
    assert_eq!(
        expected["runtime_comparison"],
        "Compare integer keys and row order exactly. Parse each preserved float lexeme as binary64. area1, area2 and overlap_area each lie within 8 eps x S^2 of it (backends/cuda/contracts/geometry-overlay.md, Numerics), S the pair's largest coordinate magnitude in backends/cuda/tests/geometry/fixtures/spatialbench-q9-sf1.tsv; iou is the query's binary64 expression over the result's own areas, bit for bit. Do not compare against Rust Display output."
    );

    let rows = EXPECTED_TSV.lines().collect::<Vec<_>>();
    assert_eq!(rows.len(), 38);
    assert_eq!(
        rows[0],
        "building_1\tbuilding_2\tarea1\tarea2\toverlap_area\tiou"
    );
    for (index, row) in rows[1..].iter().enumerate() {
        let values = row.split('\t').collect::<Vec<_>>();
        assert_eq!(values.len(), 6, "oracle row {index}");
        values[0].parse::<i64>().expect("building_1 int64");
        values[1].parse::<i64>().expect("building_2 int64");
        assert!(values[2..]
            .iter()
            .all(|value| value.parse::<f64>().is_ok_and(f64::is_finite)));
    }
}

#[test]
fn q9_small_acceptance_fixture_is_pinned() {
    let expected: serde_json::Value = serde_json::from_str(SMALL_EXPECTED).unwrap();
    assert_eq!(expected["schema"], 1);
    assert_eq!(expected["limit"], 5);
    assert_eq!(expected["rows"].as_array().unwrap().len(), 5);
    assert_eq!(expected["rows"][0]["case"], "union_zero");
    assert_eq!(expected["rows"][4]["case"], "overlap_negative_zero");
    assert_eq!(
        expected["discarded_after_limit"]["case"],
        "overlap_zero_after_limit"
    );
}

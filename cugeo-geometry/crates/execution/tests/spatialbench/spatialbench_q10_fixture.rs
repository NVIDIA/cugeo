// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q10/q10.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q10/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q10/sf1-expected.tsv");
const CANONICAL_Q10_SQL: &[u8] = br#"-- Q10: Zone statistics for trips starting within each zone
SELECT
   z.z_zonekey, z.z_name AS pickup_zone, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration,
   AVG(t.t_distance) AS avg_distance, COUNT(t.t_tripkey) AS num_trips
FROM zone z LEFT JOIN trip t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY avg_duration DESC NULLS LAST, z.z_zonekey ASC
LIMIT 100 -- Return only the top 100 zones by average trip duration (bounded result set)
"#;

#[test]
fn canonical_q10_sql_and_complete_sf1_oracle_are_pinned() {
    assert_eq!(SQL.as_bytes(), CANONICAL_Q10_SQL);
    assert_eq!(
        format!("{:x}", Sha256::digest(SQL.as_bytes())),
        "7d5e3cd9fab767e2f1d9916caaad73f9f92b83a6719fd6a17e97f6e73ae600d1"
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["schema"], 1);
    assert_eq!(expected["row_count"], 100);
    assert_eq!(expected["columns"].as_array().unwrap().len(), 5);
    assert_eq!(
        expected["source_csv_sha256"],
        "7b73eb74afaf0afba2987b86296653450276fb8f71e2f45779252ff233d9c032"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "df460b5fcde0a4602a911bdb03323f1c64f8a13e23caf62aab4c3bda793c0481"
    );
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "f0f49552f0436edd2a6ed497c7e36a42228a36bf0b3e1b2bf0f4ce0ceb0a270d"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    let rows = EXPECTED_TSV.lines().collect::<Vec<_>>();
    assert_eq!(rows.len(), 101);
    assert_eq!(
        rows[0],
        "z_zonekey\tpickup_zone\tavg_duration_seconds\tavg_distance\tnum_trips"
    );
    assert_eq!(rows[1], "13183\tBenewah County\t392614.0\t0.00218\t2");
    assert_eq!(rows[100], "25707\tBellvitge\t37857.0\t0.00021\t1");
    assert_eq!(
        expected["product_result_comparison"]["avg_duration_seconds"],
        "Convert exact product Duration(microsecond) to float64 total seconds only at the comparison boundary; compare with rtol=1e-6 and atol=1e-9."
    );
    assert_eq!(
        expected["product_result_comparison"]["avg_distance"],
        "Convert exact product PostgreSQL Numeric display text to float64 only at the comparison boundary; compare with rtol=1e-6 and atol=1e-9."
    );
}

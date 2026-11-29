// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::spatialbench_q8_data as q8;

use q8::{
    cpu_oracle, fixture, validate_result, ResultRow, FIRST_SINGLETON_KEY, LIMIT, SHARED_KEY,
    SINGLETON_GROUPS,
};

#[test]
fn fixture_retains_the_exact_full_benchmark_query() {
    assert_eq!(
        q8::SQL,
        "-- Q8: Count nearby pickups for each building within 500m radius\n\
SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_pickup_count\n\
FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.0045) -- ~500m\n\
GROUP BY b.b_buildingkey, b.b_name\n\
ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC\n\
LIMIT 100 -- Return only the top 100 busiest buildings (bounded result set)"
    );
    assert_eq!(q8::RADIUS, 0.0045);
}

#[test]
fn fixture_exposes_raw_wkb_int64_and_nullable_utf8_inputs() {
    let input = fixture();
    assert_eq!(input.trips.len(), 113);
    assert_eq!(input.buildings.len(), SINGLETON_GROUPS + 3);
    assert!(input
        .trips
        .iter()
        .all(|row| row.pickup_wkb.starts_with(&[1, 1, 0, 0, 0])));
    assert!(input
        .buildings
        .iter()
        .all(|row| row.boundary_wkb.starts_with(&[1, 3, 0, 0, 0])));
    assert!(input
        .buildings
        .iter()
        .all(|row| row.building_key > i64::from(i32::MAX)));
    assert!(input
        .buildings
        .iter()
        .any(|row| row.name.as_deref() == Some("Café 東京")));
    assert!(input.buildings.iter().any(|row| row.name.is_none()));
    assert_eq!(
        input
            .buildings
            .iter()
            .filter(|row| row.name.as_deref() == Some("shared-name"))
            .count(),
        2,
        "the same name on distinct keys must remain distinct groups"
    );
}

#[test]
fn cpu_oracle_covers_group_order_and_limit_semantics() {
    let input = fixture();
    let all = cpu_oracle(&input, usize::MAX).expect("valid raw-WKB acceptance fixture");
    assert_eq!(all.len(), SINGLETON_GROUPS + 3);
    assert_eq!(
        all[0],
        ResultRow {
            building_key: SHARED_KEY,
            name: None,
            nearby_pickup_count: 4,
        }
    );
    let mut tied_names = all[1..3]
        .iter()
        .map(|row| {
            assert_eq!(row.building_key, SHARED_KEY);
            assert_eq!(row.nearby_pickup_count, 3);
            row.name.clone().unwrap()
        })
        .collect::<Vec<_>>();
    tied_names.sort();
    assert_eq!(tied_names, ["Annex", "Café 東京"]);

    for pair in all.windows(2) {
        assert!(
            pair[0].nearby_pickup_count > pair[1].nearby_pickup_count
                || (pair[0].nearby_pickup_count == pair[1].nearby_pickup_count
                    && pair[0].building_key <= pair[1].building_key),
            "ORDER BY must be count DESC, building key ASC"
        );
    }

    let bounded = cpu_oracle(&input, LIMIT).expect("valid raw-WKB acceptance fixture");
    assert_eq!(bounded.len(), LIMIT);
    assert_eq!(bounded, all[..LIMIT]);
    assert_eq!(
        bounded.last(),
        Some(&ResultRow {
            building_key: FIRST_SINGLETON_KEY + 96,
            name: Some(format!("building-{}", FIRST_SINGLETON_KEY + 96)),
            nearby_pickup_count: 1,
        })
    );
    assert_eq!(all[LIMIT].building_key, FIRST_SINGLETON_KEY + 97);
    assert_eq!(all.last().unwrap().building_key, FIRST_SINGLETON_KEY + 101);

    let mut legal_peer_permutation = bounded.clone();
    legal_peer_permutation.swap(1, 2);
    validate_result(&legal_peer_permutation, &bounded)
        .expect("name is not an undeclared third ordering key");
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bindings of point projections with sort, region pairs, hull top-k and KNN top-k (SpatialBench Q5, Q7, Q9, Q12 and renamed variants).

use super::*;

#[test]
fn collection_read_keeps_another_reads_source_decode() {
    for (predicate, decoded) in [
        ("b.b_boundary IS NOT NULL AND ST_XMin(e.bounds) >= 0", false),
        (
            "ST_Intersects(ST_GeomFromWKB(b.b_boundary), e.bounds)",
            true,
        ),
    ] {
        let sql = format!(
            "SELECT COUNT(*) FROM building b CROSS JOIN \
             (SELECT ST_Envelope(ST_Collect(ST_GeomFromWKB(b_boundary))) AS bounds \
              FROM building) e WHERE {predicate}"
        );
        let mut adapter =
            FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q9_catalog()));
        adapter
            .execute(&sql, &Sources::for_relations(&["building"]))
            .unwrap();
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.loaded[0].geometry_fields.contains(&2), decoded);
    }
}

#[test]
fn q7_binds_exact_sf1_ordinals_and_two_distinct_point_sidecars() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q7_sf1_catalog()));
    let result = adapter
        .execute(Q7, &Sources::for_relations(&["trip"]))
        .unwrap();
    assert_eq!(result.columns().len(), 4);

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["trip"]);
    assert_eq!(runtime.loaded.len(), 1);
    assert_eq!(runtime.loaded[0].source, "trip.parquet");
    assert_eq!(runtime.loaded[0].relation, "trip");
    assert_eq!(runtime.loaded[0].row_domain, "sf1-trip-rows");
    assert_eq!(
        runtime.loaded[0].roles,
        [GroupedInputRole::Points, GroupedInputRole::Points]
    );
    assert_eq!(runtime.loaded[0].field_ids, [0, 9, 10, 11]);
    assert_eq!(runtime.loaded[0].geometry_fields, [10, 11]);
    assert!(runtime.loaded[0].grouping_fields.is_empty());
    assert_eq!(
        runtime.loaded_field_types[0],
        [
            ValueType::int64(false),
            ValueType::decimal(15, 5, false),
            ValueType::binary(false),
            ValueType::binary(false),
        ]
    );
    assert_eq!(runtime.loaded_geometry_types[0].len(), 2);
    assert!(runtime.loaded_geometry_types[0]
        .iter()
        .all(|value_type| !value_type.nullable
            && matches!(&value_type.data, DataType::Geometry(geometry)
                if geometry.families.contains(&cugeo_geometry_plan::Family::Point))));
    assert_eq!(
        runtime.released,
        ["result", "table:trip", "program", "context"]
    );
}

#[test]
fn q7_checked_in_canonical_layout_compiles_lowers_and_binds() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q7_catalog()));
    adapter
        .execute(Q7, &Sources::for_relations(&["trip"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.loaded[0].field_ids, [0, 1, 2, 3]);
    assert_eq!(runtime.loaded[0].geometry_fields, [1, 2]);
    assert_eq!(
        runtime.loaded_field_types[0],
        [
            ValueType::int64(false),
            ValueType::binary(false),
            ValueType::binary(false),
            ValueType::decimal(15, 5, false),
        ]
    );
}

#[test]
fn q7_renamed_reordered_binding_uses_only_caller_schema_and_lineage() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(renamed_q7_catalog()));
    let result = adapter
        .execute(RENAMED_Q7, &Sources::for_relations(&["journey"]))
        .unwrap();
    assert_eq!(
        result
            .columns()
            .iter()
            .map(|column| column.field().value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::float64(true),
            ValueType::int64(true),
            ValueType::decimal(15, 5, true),
            ValueType::float64(true),
        ]
    );

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["journey"]);
    assert_eq!(runtime.loaded[0].source, "journey.parquet");
    assert_eq!(runtime.loaded[0].row_domain, "renamed-q7-rows");
    assert_eq!(
        runtime.loaded[0].roles,
        [GroupedInputRole::Points, GroupedInputRole::Points]
    );
    assert_eq!(runtime.loaded[0].field_ids, [0, 1, 2, 3]);
    assert_eq!(runtime.loaded[0].geometry_fields, [0, 3]);
    assert_eq!(
        runtime.loaded_field_types[0],
        [
            ValueType::binary(true),
            ValueType::decimal(15, 5, true),
            ValueType::int64(true),
            ValueType::binary(true),
        ]
    );
    assert!(runtime.loaded_geometry_types[0]
        .iter()
        .all(|value_type| value_type.nullable));
}

#[test]
fn former_q7_near_misses_are_decided_by_select() {
    let hostile = [
        (Q7_FLAT_TOPOLOGY, q7_catalog()),
        (Q7_UNGUARDED_DIVISOR, q7_catalog()),
        (Q7, q7_wrong_key_type_catalog()),
        (Q7_WRONG_LINEAGE, q7_catalog()),
        (Q7_WRONG_SCALE, q7_catalog()),
        (Q7_WRONG_ORDER, q7_catalog()),
        (Q7_NO_LIMIT, q7_catalog()),
        (RENAMED_Q7_WRONG_NULL_ORDER, renamed_q7_catalog()),
    ];
    for (sql, catalog) in hostile {
        let relation = if sql == RENAMED_Q7_WRONG_NULL_ORDER {
            "journey"
        } else {
            "trip"
        };
        // The default vocabulary plans each from its semantics instead.
        let mut stage =
            FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(catalog));
        let result = stage
            .execute(sql, &Sources::for_relations(&[relation]))
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert_eq!(result.columns().len(), 4);
    }

    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q7_catalog()));
    let error = adapter
        .execute(Q7_WRONG_OVERLOAD, &Sources::for_relations(&["trip"]))
        .unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::file_query::FileQueryStage::SqlCompilation
    );
    assert!(adapter.into_runtime().loaded.is_empty());
}

#[test]
fn q7_binding_does_not_bypass_runtime_dispatch_admission() {
    let runtime = FakeRuntime {
        reject_program: true,
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q7_catalog()));
    let error = adapter
        .execute(Q7, &Sources::for_relations(&["trip"]))
        .unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::file_query::FileQueryStage::ProgramCompilation
    );
    let runtime = adapter.into_runtime();
    assert!(runtime.loaded.is_empty());
    assert_eq!(runtime.released, ["context"]);
}

#[test]
fn q9_loads_one_shared_region_source_for_two_distinct_logical_reads() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q9_catalog()));
    let result = adapter
        .execute(Q9, &Sources::for_relations(&["building"]))
        .unwrap();
    assert_eq!(result.columns().len(), 6);

    let runtime = adapter.into_runtime();
    assert!(runtime.compiled_stages > 0);
    assert_eq!(runtime.execute_calls, 1);
    assert_eq!(runtime.executed_inputs, ["building"]);
    // Both canonical Reads of building bind the one loaded table.
    let cugeo_geometry_sql::CompileOutcome::Compiled(compiled) =
        cugeo_geometry_sql::compile(Q9, &q9_catalog(), &cugeo_geometry_sql::SqlLimits::default())
    else {
        panic!("Q9 compiles");
    };
    let reads: Vec<_> = compiled
        .plan
        .graph()
        .relations
        .iter()
        .filter(|relation| {
            matches!(
                relation.kind,
                cugeo_geometry_plan::BoundRelationKind::Read { .. }
            )
        })
        .map(|relation| relation.id)
        .collect();
    assert_eq!(reads.len(), 2);
    assert_eq!(runtime.loaded_reads, [reads]);
    assert_eq!(
        runtime.loaded,
        [LoadedProjection {
            source: "building.parquet".into(),
            relation: "building".into(),
            row_domain: "building-source-rows".into(),
            roles: vec![GroupedInputRole::Any],
            field_ids: vec![0, 2],
            geometry_fields: vec![2],
            grouping_fields: vec![],
        }]
    );
    assert_eq!(
        runtime.loaded_field_types[0],
        [ValueType::int64(false), ValueType::binary(false)]
    );
    assert_eq!(runtime.loaded_geometry_types[0].len(), 1);
    assert!(!runtime.loaded_geometry_types[0][0].nullable);
    let DataType::Geometry(geometry) = &runtime.loaded_geometry_types[0][0].data else {
        panic!("Q9 WKB projection must decode to a geometry sidecar")
    };
    assert!(geometry
        .families
        .contains(&cugeo_geometry_plan::Family::Polygon));
    assert!(geometry
        .families
        .contains(&cugeo_geometry_plan::Family::MultiPolygon));
    assert_eq!(
        runtime.released,
        ["result", "table:building", "program", "context"]
    );
}

#[test]
fn q9_renamed_reordered_binding_uses_only_verified_structure_and_lineage() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(renamed_q9_catalog()));
    let result = adapter
        .execute(RENAMED_Q9, &Sources::for_relations(&["structure"]))
        .unwrap();
    assert_eq!(
        result
            .columns()
            .iter()
            .map(|column| column.field().value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::float64(true),
            ValueType::int64(true),
            ValueType::float64(true),
            ValueType::int64(true),
            ValueType::float64(true),
            ValueType::float64(true),
        ]
    );

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["structure"]);
    assert_eq!(runtime.loaded.len(), 1);
    assert_eq!(runtime.loaded[0].source, "structure.parquet");
    assert_eq!(runtime.loaded[0].row_domain, "structure-source-rows");
    assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Any]);
    assert_eq!(runtime.loaded[0].field_ids, [0, 2]);
    assert_eq!(runtime.loaded[0].geometry_fields, [0]);
    assert_eq!(
        runtime.loaded_field_types[0],
        [ValueType::binary(true), ValueType::int64(true)]
    );
    assert_eq!(runtime.loaded_geometry_types[0].len(), 1);
    assert!(runtime.loaded_geometry_types[0][0].nullable);
}

/// A join of two different boundary columns is a region join
/// whose overlap is a per-row overlay.
#[test]
fn former_q9_near_misses_are_decided_by_select() {
    let swapped_case = Q9.replace(
        "WHEN overlap_area = 0 THEN 0.0\n       WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0",
        "WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0\n       WHEN overlap_area = 0 THEN 0.0",
    );
    let wrong_order = Q9.replace(
        "ORDER BY iou DESC, building_1 ASC, building_2 ASC",
        "ORDER BY building_1 ASC, iou DESC, building_2 ASC",
    );
    let wrong_pair_order = Q9.replace("ON b1.id < b2.id", "ON b2.id < b1.id");
    let wrong_limit = Q9.replace("LIMIT 100", "LIMIT 99");
    let split_sidecar = Q9.replace(
        "SELECT b_buildingkey AS id, ST_GeomFromWKB(b_boundary) AS geom\n        FROM building",
        "SELECT b_buildingkey AS id, ST_GeomFromWKB(alternate_boundary) AS geom\n        FROM building",
    );
    let hostile = [
        (swapped_case.as_str(), q9_catalog()),
        (wrong_order.as_str(), q9_catalog()),
        (wrong_pair_order.as_str(), q9_catalog()),
        (wrong_limit.as_str(), q9_catalog()),
        (Q9, q9_mixed_nullability_catalog()),
        (split_sidecar.as_str(), q9_two_wkb_catalog()),
    ];
    for (sql, catalog) in hostile {
        // The default vocabulary plans each from its semantics instead; a
        // join of two different boundary columns is a two-source region
        // join, its overlap area measured over its pairs.
        let mut stage =
            FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(catalog));
        let outcome = stage.execute(sql, &Sources::for_relations(&["building"]));
        let result = outcome.unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert_eq!(result.columns().len(), 6);
    }
}

#[test]
fn q9_binding_does_not_bypass_the_single_generic_native_call_seam() {
    let runtime = FakeRuntime {
        reject_program: true,
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q9_catalog()));
    let error = adapter
        .execute(Q9, &Sources::for_relations(&["building"]))
        .unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::file_query::FileQueryStage::ProgramCompilation
    );
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.execute_calls, 0);
    assert!(runtime.loaded.is_empty());
    assert_eq!(runtime.released, ["context"]);
}

#[test]
fn q5_canonical_and_renamed_bind_both_source_roles_through_descriptor_emission() {
    let commuted = Q5.replace("t.t_custkey = c.c_custkey", "c.c_custkey = t.t_custkey");
    for (sql, catalog, inputs, column) in [
        (Q5, q5_catalog(), ["trip", "customer"], "t_dropoffloc"),
        (
            RENAMED_Q5,
            renamed_q5_catalog(),
            ["journey", "rider_dim"],
            "destination_blob",
        ),
        (
            commuted.as_str(),
            q5_catalog(),
            ["trip", "customer"],
            "t_dropoffloc",
        ),
    ] {
        for checked in [false, true] {
            let runtime = FakeRuntime::default();
            let mut config = FileQueryConfig::new(catalog.clone());
            if checked {
                use cugeo_geometry_execution::planning::physical::select::{
                    ObservedCoverage, ObservedFamily,
                };
                config.observed_families.insert(
                    (inputs[0].into(), column.into()),
                    ObservedFamily {
                        mask:
                            cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
                        axes_mask: 1,
                        coverage: ObservedCoverage::Complete,
                        refuted: false,
                    },
                );
            }
            let mut adapter = FileQueryAdapter::new(runtime, config);
            let result = adapter
                .execute(sql, &Sources::for_relations(&inputs))
                .expect("Q5 CollectGeometry must pass exact descriptor emission");
            assert_eq!(result.columns().len(), 5);
            let runtime = adapter.into_runtime();
            assert!(runtime.compiled_stages > 0);
            assert_eq!(runtime.execute_calls, 1);
            assert_eq!(runtime.executed_inputs, inputs);
            assert_eq!(runtime.loaded.len(), 2);
            assert_eq!(runtime.loaded[0].relation, inputs[0]);
            assert_eq!(
                runtime.loaded[0].roles,
                vec![GroupedInputRole::Points; usize::from(checked)]
            );
            assert_eq!(
                runtime.loaded[0].geometry_fields.len(),
                usize::from(checked)
            );
            assert_eq!(runtime.loaded[1].relation, inputs[1]);
            assert!(runtime.loaded[1].geometry_fields.is_empty());
            assert_eq!(
                runtime.stage_implementations,
                [
                    CUGEO_GEOMETRY_CUDF_IMPL_READ,
                    CUGEO_GEOMETRY_CUDF_IMPL_READ,
                    CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN,
                    CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
                    CUGEO_GEOMETRY_CUDF_IMPL_FILTER,
                    CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
                    CUGEO_GEOMETRY_CUDF_IMPL_TOP_K,
                    CUGEO_GEOMETRY_CUDF_IMPL_RESULT
                ]
            );
        }
    }
}

#[test]
fn q5_direct_threshold_limit_and_renumbered_catalog_reach_the_public_runtime_seam() {
    let direct = Q5
        .replace("dropoff_count > 5", "dropoff_count > 17")
        .replace("LIMIT 100", "LIMIT 37");
    assert!(direct.contains("dropoff_count > 17"));
    assert!(direct.contains("LIMIT 37"));

    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(direct_q5_catalog()));
    let result = adapter
        .execute(&direct, &Sources::for_relations(&["trip", "customer"]))
        .expect(
            "direct threshold/limit Q5 must pass public source binding and descriptor emission",
        );
    assert_eq!(result.columns().len(), 5);

    let runtime = adapter.into_runtime();
    assert!(runtime.compiled_stages > 0);
    assert_eq!(runtime.top_k_limits, [37]);
    assert_eq!(runtime.int32_literals, [17]);
    assert_eq!(runtime.execute_calls, 1);
    assert_eq!(runtime.executed_inputs, ["trip", "customer"]);
    assert_eq!(runtime.loaded.len(), 2);
    assert!(runtime.loaded[0].roles.is_empty());
    assert!(runtime.loaded[0].geometry_fields.is_empty());
    assert_eq!(runtime.loaded[0].field_ids.len(), 3);
    assert!(runtime.loaded[1].geometry_fields.is_empty());
    assert_eq!(runtime.loaded[1].field_ids.len(), 2);
}

/// A join whose condition reads one side only has no equality key, so the
/// generic stages pair every row after a FILTER; a second hull and another
/// HAVING threshold run the same composition as Q5.
#[test]
fn former_q5_near_misses_are_decided_by_select() {
    let same_source_join = Q5.replace("t.t_custkey = c.c_custkey", "t.t_custkey = t.t_tripkey");
    let second_collect = Q5.replace(
        "COUNT(*) as dropoff_count",
        "ST_Area(ST_ConvexHull(ST_Collect(ST_GeomFromWKB(t.t_pickuploc)))) AS alternate_area, COUNT(*) as dropoff_count",
    );
    let negative_threshold = Q5.replace("dropoff_count > 5", "dropoff_count > -1");
    let joined = [
        CUGEO_GEOMETRY_CUDF_IMPL_READ,
        CUGEO_GEOMETRY_CUDF_IMPL_READ,
        CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN,
        CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
        CUGEO_GEOMETRY_CUDF_IMPL_FILTER,
        CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
        CUGEO_GEOMETRY_CUDF_IMPL_TOP_K,
        CUGEO_GEOMETRY_CUDF_IMPL_RESULT,
    ];
    let keyless = [
        CUGEO_GEOMETRY_CUDF_IMPL_READ,
        CUGEO_GEOMETRY_CUDF_IMPL_READ,
        CUGEO_GEOMETRY_CUDF_IMPL_FILTER,
        CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN,
        CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
        CUGEO_GEOMETRY_CUDF_IMPL_FILTER,
        CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
        CUGEO_GEOMETRY_CUDF_IMPL_TOP_K,
        CUGEO_GEOMETRY_CUDF_IMPL_RESULT,
    ];
    for (sql, catalog, implementations) in [
        (same_source_join.as_str(), q5_catalog(), &keyless[..]),
        (second_collect.as_str(), q5_two_wkb_catalog(), &joined[..]),
        (negative_threshold.as_str(), q5_catalog(), &joined[..]),
    ] {
        let runtime = FakeRuntime::default();
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(catalog));
        let result = adapter.execute(sql, &Sources::for_relations(&["trip", "customer"]));
        let runtime = adapter.into_runtime();
        result.unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert_eq!(runtime.stage_implementations, implementations, "{sql}");
    }
}

#[test]
fn q12_canonical_and_renamed_bind_point_region_roles_and_reordered_results() {
    for (sql, catalog, inputs, fields, geometries, expected_types, k, limit) in [
        (
            Q12,
            q12_catalog(),
            ["trip", "building"],
            [vec![0, 2], vec![0]],
            [vec![0], vec![0]],
            vec![ValueType::int64(false), ValueType::float64(true)],
            5,
            100,
        ),
        (
            RENAMED_Q12,
            renamed_q12_catalog(),
            ["ride_log", "structure_dim"],
            [vec![1, 2], vec![1]],
            [vec![1], vec![1]],
            vec![ValueType::float64(true), ValueType::int64(true)],
            3,
            37,
        ),
    ] {
        let runtime = FakeRuntime::default();
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(catalog));
        let result = adapter
            .execute(sql, &Sources::for_relations(&inputs))
            .expect("Q12 must bind through the public descriptor-driven runtime seam");
        assert_eq!(result.columns().len(), 2);
        assert_eq!(
            result
                .columns()
                .iter()
                .map(|column| column.field().value_type.clone())
                .collect::<Vec<_>>(),
            expected_types
        );

        let runtime = adapter.into_runtime();
        assert!(runtime.compiled_stages > 0);
        assert_eq!(runtime.knn_k, [k]);
        assert_eq!(runtime.top_k_limits, [limit]);
        assert_eq!(runtime.execute_calls, 1);
        assert_eq!(runtime.executed_inputs, inputs);
        assert_eq!(runtime.loaded.len(), 2);
        assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Points]);
        assert_eq!(runtime.loaded[0].field_ids, fields[0]);
        assert_eq!(runtime.loaded[0].geometry_fields, geometries[0]);
        assert_eq!(runtime.loaded[1].roles, [GroupedInputRole::Regions]);
        assert_eq!(runtime.loaded[1].field_ids, fields[1]);
        assert_eq!(runtime.loaded[1].geometry_fields, geometries[1]);
        assert!(runtime
            .loaded
            .iter()
            .all(|projection| projection.grouping_fields.is_empty()));
        assert_eq!(
            runtime.released,
            vec![
                "result".to_owned(),
                format!("table:{}", inputs[1]),
                format!("table:{}", inputs[0]),
                "program".to_owned(),
                "context".to_owned(),
            ]
        );
    }
}

#[test]
fn q12_dynamic_k_limit_and_sparse_ids_reach_the_same_public_runtime_seam() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(direct_q12_catalog()));
    let result = adapter
        .execute(
            DIRECT_Q12,
            &Sources::for_relations(&["ride_fact", "area_dimension"]),
        )
        .expect("k=3/limit=37 sparse-ID Q12 must use the structural path");
    assert_eq!(result.columns().len(), 2);
    assert_eq!(
        result
            .columns()
            .iter()
            .map(|column| column.field().value_type.clone())
            .collect::<Vec<_>>(),
        [ValueType::float64(true), ValueType::int64(true)]
    );

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.knn_k, [3]);
    assert_eq!(runtime.top_k_limits, [37]);
    assert_eq!(runtime.executed_inputs, ["ride_fact", "area_dimension"]);
    assert_eq!(runtime.loaded.len(), 2);
    assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Points]);
    assert_eq!(runtime.loaded[0].field_ids, [4, 11]);
    assert_eq!(runtime.loaded[0].geometry_fields, [4]);
    assert_eq!(runtime.loaded[1].roles, [GroupedInputRole::Regions]);
    assert_eq!(runtime.loaded[1].field_ids, [7]);
    assert_eq!(runtime.loaded[1].geometry_fields, [7]);
}

/// A Distance between two query-side operands, or from another
/// query-side geometry, is not the KNN join's distance: the plan keeps the
/// generic KNN_JOIN chain, whose PROJECT measures the pair over the KNN
/// pairs; crossed KNN operands fail to bind; another aggregate or NULL order
/// keeps the same stages.
#[test]
fn former_q12_near_misses_are_decided_by_select() {
    use cugeo_geometry_execution::file_query::FileQueryStage;
    let wrong_distance = Q12.replace(
        "ST_Distance(t.pickup_geom, b.boundary_geom)",
        "ST_Distance(t.pickup_geom, t.pickup_geom)",
    );
    let crossed_knn = Q12.replace(
        "ST_KNN(t.pickup_geom, b.boundary_geom, 5, FALSE)",
        "ST_KNN(b.boundary_geom, t.pickup_geom, 5, FALSE)",
    );
    let wrong_average = Q12.replace(
        "AVG(distance_to_building) AS avg_distance_to_5_nearest",
        "COUNT(distance_to_building) AS avg_distance_to_5_nearest",
    );
    let ambiguous_wkb = Q12
        .replace(
            "SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) as pickup_geom",
            "SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) as pickup_geom, ST_GeomFromWKB(t_dropoffloc) AS other_geom",
        )
        .replace(
            "ST_Distance(t.pickup_geom, b.boundary_geom)",
            "ST_Distance(t.other_geom, b.boundary_geom)",
        );
    let wrong_null_order = Q12.replace(
        "ORDER BY avg_distance_to_5_nearest DESC, t_tripkey ASC",
        "ORDER BY avg_distance_to_5_nearest DESC NULLS LAST, t_tripkey ASC",
    );
    let stages = [
        CUGEO_GEOMETRY_CUDF_IMPL_READ,
        CUGEO_GEOMETRY_CUDF_IMPL_READ,
        CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
        CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
        CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN,
        CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
        CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
        CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
        CUGEO_GEOMETRY_CUDF_IMPL_TOP_K,
        CUGEO_GEOMETRY_CUDF_IMPL_RESULT,
    ];
    for (label, sql, catalog, outcome) in [
        (
            "query-side Distance",
            wrong_distance.as_str(),
            q12_catalog(),
            Ok(stages),
        ),
        (
            "crossed KNN operands",
            crossed_knn.as_str(),
            q12_catalog(),
            Err(FileQueryStage::SqlCompilation),
        ),
        (
            "another aggregate",
            wrong_average.as_str(),
            q12_catalog(),
            Ok(stages),
        ),
        (
            "Distance from another query geometry",
            ambiguous_wkb.as_str(),
            q12_two_query_wkb_catalog(),
            Ok(stages),
        ),
        (
            "NULLS LAST order",
            wrong_null_order.as_str(),
            q12_catalog(),
            Ok(stages),
        ),
    ] {
        let runtime = FakeRuntime::default();
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(catalog));
        let result = adapter.execute(sql, &Sources::for_relations(&["trip", "building"]));
        let runtime = adapter.into_runtime();
        match outcome {
            Err(stage) => {
                let Err(error) = result else {
                    panic!("{label}: planned and executed instead of failing at {stage:?}");
                };
                assert_eq!(error.stage(), stage, "{label}: {error}");
                assert!(runtime.loaded.is_empty(), "{label} loaded native inputs");
                assert_eq!(runtime.execute_calls, 0, "{label} reached execution");
            }
            Ok(implementations) => {
                result.unwrap_or_else(|error| panic!("{label}: {error}"));
                assert_eq!(runtime.stage_implementations, implementations, "{label}");
            }
        }
    }
}

#[test]
fn joined_geometry_loads_keep_the_original_source_nullability() {
    for nullable in [false, true] {
        let mut catalog = SqlCatalog::default();
        catalog
            .register_relations([SqlRelationSchema::new(
                "public",
                "items",
                "items",
                "item-rows",
                [
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("geom", ValueType::binary(nullable)),
                ],
                [
                    (
                        "id".into(),
                        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int8"),
                    ),
                    (
                        "geom".into(),
                        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bytea"),
                    ),
                ]
                .into(),
            )])
            .unwrap();
        let mut adapter =
            FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(catalog));
        let result = adapter
            .execute(
                "SELECT ST_Area(ST_Buffer(ST_GeomFromWKB(b.geom), 0.001)) AS area \
             FROM items a LEFT JOIN items b ON a.id = b.id",
                &Sources::for_relations(&["items"]),
            )
            .unwrap();
        assert!(result.columns()[0].field().value_type.nullable);
        let runtime = adapter.into_runtime();
        assert_eq!(
            runtime.loaded_field_types[0],
            [ValueType::int64(false), ValueType::binary(nullable)]
        );
        assert_eq!(runtime.loaded_geometry_types[0][0].nullable, nullable);
    }
}

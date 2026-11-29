// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bindings of dual-Within counts, grouped region joins and aggregates, single-input spatial aggregates and the DWithin top-k chain (SpatialBench Q1, Q3, Q4, Q6, Q11 and renamed variants).

use super::*;

#[test]
fn q11_projects_both_trip_geometries() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q11_catalog()));
    let result = adapter
        .execute(Q11, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    assert_eq!(result.columns().len(), 1);
    let runtime = adapter.into_runtime();
    assert!(runtime.compiled_stages > 0);
    assert_eq!(runtime.loaded[0].relation, "trip");
    assert_eq!(runtime.loaded[0].geometry_fields, [1, 2]);
    assert_eq!(runtime.loaded[1].relation, "zone");
    assert_eq!(runtime.loaded[1].geometry_fields, [1]);
}

#[test]
fn dual_within_count_admission_is_structural_not_query_named() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(renamed_q11_catalog()));
    adapter
        .execute(
            RENAMED_Q11,
            &Sources::for_relations(&["journey", "district"]),
        )
        .unwrap();

    let runtime = adapter.into_runtime();
    assert!(runtime.compiled_stages > 0);
    assert_eq!(runtime.executed_inputs, ["journey", "district"]);
    assert_eq!(
        runtime.loaded[0].roles,
        [GroupedInputRole::Points, GroupedInputRole::Points]
    );
    assert_eq!(runtime.loaded[0].geometry_fields, [0, 1]);
    assert_eq!(runtime.loaded[1].roles, [GroupedInputRole::Regions]);
    assert_eq!(runtime.loaded[1].geometry_fields, [1]);
}

#[test]
fn q4_binds_full_file_domains_exact_source_fields_and_reverse_cleanup() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    let result = adapter
        .execute(Q4, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    assert_eq!(result.columns().len(), 3);

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["zone", "trip"]);
    assert_eq!(
        runtime.loaded,
        [
            LoadedProjection {
                source: "zone.parquet".into(),
                relation: "zone".into(),
                row_domain: "zone-full-domain".into(),
                roles: vec![GroupedInputRole::Regions],
                field_ids: vec![0, 1, 2],
                geometry_fields: vec![2],
                // A stage program groups by the AGGREGATE's keys;
                // the projection carries no grouping fields.
                grouping_fields: vec![],
            },
            LoadedProjection {
                source: "trip.parquet".into(),
                relation: "trip".into(),
                row_domain: "trip-full-domain".into(),
                roles: vec![GroupedInputRole::Points],
                field_ids: vec![0, 1, 2],
                geometry_fields: vec![2],
                grouping_fields: vec![],
            },
        ]
    );
    assert_eq!(
        runtime.released,
        ["result", "table:trip", "table:zone", "program", "context"]
    );
}

#[test]
fn bounded_grouped_within_admission_is_structural_not_query_named() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(renamed_q4_catalog()));
    adapter
        .execute(RENAMED_Q4, &Sources::for_relations(&["ride", "area"]))
        .unwrap();

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["area", "ride"]);
    assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Regions]);
    assert!(runtime.loaded[0].grouping_fields.is_empty());
    assert!(runtime
        .stage_implementations
        .contains(&CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN));
    assert!(runtime
        .stage_implementations
        .contains(&CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE));
    assert_eq!(runtime.loaded[1].roles, [GroupedInputRole::Points]);
    assert_eq!(runtime.loaded[1].geometry_fields, [1]);
}

/// `ST_Within(zone, point)` names the zone as the contained (Point) operand
/// while the zone grouping keys name it the region side. No declared family
/// decides, so neither side is guessed: the plan is a SPATIAL_JOIN whose
/// stage takes the Point side from the families it observes, both operand
/// inputs are resident and decode with the family-discovering decode.
#[test]
fn reversed_within_against_zone_keys_plans_an_observed_spatial_join() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(
            REVERSED_Q4_WITHIN,
            &Sources::for_relations(&["trip", "zone"]),
        )
        .unwrap();
    let runtime = adapter.into_runtime();
    assert!(runtime
        .stage_implementations
        .contains(&CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN));
    assert!(runtime.streamed_loads.is_empty());
    assert!(runtime
        .loaded
        .iter()
        .all(|loaded| loaded.roles == [GroupedInputRole::Any]));
}

/// A bounded region side (TOP_K over zone) is a resident region
/// frame like any other; with a bounded Point side the join and its
/// aggregate still plan.
#[test]
fn bounded_region_and_point_sides_plan_a_spatial_join_and_aggregate() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q4_catalog()));
    adapter
        .execute(
            TWO_BOUNDED_SIDES,
            &Sources::for_relations(&["trip", "zone"]),
        )
        .unwrap();
    let runtime = adapter.into_runtime();
    assert!(runtime
        .stage_implementations
        .contains(&CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN));
    assert!(runtime
        .stage_implementations
        .contains(&CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE));
}

#[test]
fn q6_binds_filtered_grouped_sources_and_nullable_region_keys() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q6_catalog()));
    let result = adapter
        .execute(Q6, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    assert_eq!(result.columns().len(), 5);

    let runtime = adapter.into_runtime();
    assert!(runtime.compiled_stages > 0);
    assert_eq!(runtime.executed_inputs, ["trip", "zone"]);
    assert_eq!(
        runtime.loaded,
        [
            LoadedProjection {
                source: "trip.parquet".into(),
                relation: "trip".into(),
                row_domain: "trip-source-rows".into(),
                roles: vec![GroupedInputRole::Points],
                field_ids: vec![0, 1, 2, 3, 4],
                geometry_fields: vec![1],
                grouping_fields: vec![],
            },
            LoadedProjection {
                source: "zone.parquet".into(),
                relation: "zone".into(),
                row_domain: "zone-source-rows".into(),
                roles: vec![GroupedInputRole::Regions],
                field_ids: vec![0, 1, 2],
                geometry_fields: vec![2],
                grouping_fields: vec![],
            },
        ]
    );
}

#[test]
fn filtered_grouped_within_admission_is_name_and_predicate_order_independent() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(renamed_q6_catalog()));
    adapter
        .execute(RENAMED_Q6, &Sources::for_relations(&["journey", "region"]))
        .unwrap();

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["journey", "region"]);
    assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Points]);
    assert_eq!(runtime.loaded[0].geometry_fields, [1]);
    assert_eq!(runtime.loaded[1].roles, [GroupedInputRole::Regions]);
    assert_eq!(runtime.loaded[1].geometry_fields, [2]);
    assert!(runtime.loaded[1].grouping_fields.is_empty());
}

/// A repeated Within conjunct is a residual of the spatial join
/// (the driver is the first).
#[test]
fn duplicate_within_conjuncts_plan_a_join_with_a_residual() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q6_catalog()));
    adapter
        .execute(
            DUPLICATE_WITHIN_Q6,
            &Sources::for_relations(&["trip", "zone"]),
        )
        .unwrap();
    let runtime = adapter.into_runtime();
    assert!(runtime
        .stage_implementations
        .contains(&CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN));
}

#[test]
fn q3_binds_one_verified_point_wkb_source() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q3_catalog()));
    let result = adapter
        .execute(Q3, &Sources::for_relations(&["trip"]))
        .unwrap();
    assert_eq!(result.columns().len(), 5);

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["trip"]);
    assert_eq!(
        runtime.loaded,
        [LoadedProjection {
            source: "trip.parquet".into(),
            relation: "trip".into(),
            row_domain: "trip-source-rows".into(),
            roles: vec![GroupedInputRole::Points],
            field_ids: vec![0, 1, 2, 3, 4, 5],
            geometry_fields: vec![1],
            grouping_fields: vec![],
        }]
    );
}

#[test]
fn single_input_spatial_aggregate_binding_is_fully_name_independent() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(renamed_q3_catalog()));
    adapter
        .execute(RENAMED_Q3, &Sources::for_relations(&["journey"]))
        .unwrap();

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["journey"]);
    assert_eq!(runtime.loaded[0].source, "journey.parquet");
    assert_eq!(runtime.loaded[0].row_domain, "journey-all-rows");
    assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Points]);
    assert_eq!(runtime.loaded[0].field_ids, [0, 1, 2, 3, 4, 5]);
    assert_eq!(runtime.loaded[0].geometry_fields, [1]);
}

/// A DWithin between two per-row operands of one input, or between a
/// per-row operand and a constant, is a per-row Filter feeding the generic
/// Aggregate, followed by a Sort or (bounded) a TopK.
#[test]
fn former_q3_near_misses_are_decided_by_select() {
    let generic = |order| {
        vec![
            CUGEO_GEOMETRY_CUDF_IMPL_READ,
            CUGEO_GEOMETRY_CUDF_IMPL_FILTER,
            CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
            CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
            order,
            CUGEO_GEOMETRY_CUDF_IMPL_RESULT,
        ]
    };
    // The pickup and dropoff columns both decode as Points.
    for (sql, implementations, roles) in [
        (
            Q3_TWO_WKB_OPERANDS,
            generic(CUGEO_GEOMETRY_CUDF_IMPL_SORT),
            &[GroupedInputRole::Points; 2][..],
        ),
        (
            Q3_POINT_LITERAL,
            generic(CUGEO_GEOMETRY_CUDF_IMPL_SORT),
            &[GroupedInputRole::Points][..],
        ),
        (
            Q3_BOUNDED_SORT,
            generic(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K),
            &[GroupedInputRole::Points][..],
        ),
    ] {
        let runtime = FakeRuntime::default();
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q3_catalog()));
        let result = adapter.execute(sql, &Sources::for_relations(&["trip"]));
        let runtime = adapter.into_runtime();
        result.unwrap_or_else(|error| panic!("{sql}: {error}"));
        assert_eq!(runtime.loaded[0].roles, roles, "{sql}");
        assert_eq!(runtime.stage_implementations, implementations, "{sql}");
    }
}

#[test]
fn q1_binds_one_verified_point_wkb_source_and_direct_scalar_fields() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q1_catalog()));
    let result = adapter
        .execute(Q1, &Sources::for_relations(&["trip"]))
        .unwrap();
    assert_eq!(result.columns().len(), 5);

    let runtime = adapter.into_runtime();
    assert!(runtime.compiled_stages > 0);
    assert_eq!(
        runtime.stage_implementations,
        [
            CUGEO_GEOMETRY_CUDF_IMPL_READ,
            CUGEO_GEOMETRY_CUDF_IMPL_FILTER,
            CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
            CUGEO_GEOMETRY_CUDF_IMPL_TOP_K,
            CUGEO_GEOMETRY_CUDF_IMPL_RESULT
        ]
    );
    assert_eq!(runtime.executed_inputs, ["trip"]);
    assert_eq!(
        runtime.loaded,
        [LoadedProjection {
            source: "trip.parquet".into(),
            relation: "trip".into(),
            row_domain: "trip-source-rows".into(),
            roles: vec![GroupedInputRole::Points],
            field_ids: vec![0, 1, 2],
            geometry_fields: vec![1],
            grouping_fields: vec![],
        }]
    );
    assert_eq!(
        runtime.released,
        ["result", "table:trip", "program", "context"]
    );
}

#[test]
fn q1_binding_is_fully_name_independent() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(renamed_q1_catalog()));
    adapter
        .execute(RENAMED_Q1, &Sources::for_relations(&["journey"]))
        .unwrap();

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["journey"]);
    assert_eq!(runtime.loaded[0].source, "journey.parquet");
    assert_eq!(runtime.loaded[0].row_domain, "journey-all-rows");
    assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Points]);
    assert_eq!(runtime.loaded[0].field_ids, [0, 1, 2]);
    assert_eq!(runtime.loaded[0].geometry_fields, [1]);
}

/// Q1 variants with a region constant, a per-row DWithin radius, another
/// sort, no limit or a metric over another geometry than the DWithin's plan
/// the generic FILTER, PROJECT and ordering chain over Point-role input.
#[test]
fn q1_variants_plan_the_generic_chain() {
    let generic = |order| {
        vec![
            CUGEO_GEOMETRY_CUDF_IMPL_READ,
            CUGEO_GEOMETRY_CUDF_IMPL_FILTER,
            CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
            order,
            CUGEO_GEOMETRY_CUDF_IMPL_RESULT,
        ]
    };
    for (sql, order) in [
        (Q1_WRONG_LITERAL_FAMILY, CUGEO_GEOMETRY_CUDF_IMPL_TOP_K),
        (Q1_DYNAMIC_RADIUS, CUGEO_GEOMETRY_CUDF_IMPL_TOP_K),
        (Q1_NONCANONICAL_SORT, CUGEO_GEOMETRY_CUDF_IMPL_TOP_K),
        (Q1_UNBOUNDED_SORT, CUGEO_GEOMETRY_CUDF_IMPL_SORT),
        (Q1_AMBIGUOUS_DECODE, CUGEO_GEOMETRY_CUDF_IMPL_TOP_K),
    ] {
        let runtime = FakeRuntime::default();
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q1_catalog()));
        adapter
            .execute(sql, &Sources::for_relations(&["trip"]))
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        let runtime = adapter.into_runtime();
        assert!(
            !runtime.loaded[0].roles.is_empty()
                && runtime.loaded[0]
                    .roles
                    .iter()
                    .all(|role| *role == GroupedInputRole::Points),
            "{sql}"
        );
        assert_eq!(runtime.stage_implementations, generic(order), "{sql}");
    }
}

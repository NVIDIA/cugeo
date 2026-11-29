// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verified input projections, pushed scan filters, loaded-identity checks and handle release order.

use super::*;
use cugeo_geometry_execution::failure::RefusalClass;

#[test]
fn q2_uses_verified_projection_and_pushes_the_scalar_region_filter() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let result = adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    assert_eq!(result.columns()[0].int64_values(), Some([541].as_slice()));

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
                field_ids: vec![1],
                geometry_fields: vec![1],
                grouping_fields: vec![],
            },
            LoadedProjection {
                source: "zone.parquet".into(),
                relation: "zone".into(),
                row_domain: "zone-source-rows".into(),
                // The stage route decodes the constant side as any family.
                roles: vec![GroupedInputRole::Any],
                field_ids: vec![1, 2],
                geometry_fields: vec![2],
                grouping_fields: vec![],
            },
        ]
    );
    // The zone read's only consumer is `z_name = 'Coconino County'`, so the
    // scan may return just the matching rows; the trip read stays complete.
    assert_eq!(
        runtime.loaded_row_filters,
        [
            None,
            Some((1, RowFilterLiteral::Text("Coconino County".to_owned())))
        ]
    );
    assert_eq!(
        runtime.released,
        ["result", "table:zone", "table:trip", "program", "context"]
    );
}

#[test]
fn scalar_region_scan_filter_is_operand_order_and_limit_independent() {
    for sql in [
        "SELECT COUNT(*) AS n FROM trip t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE 'Coconino County' = z.z_name LIMIT 1))",
        "SELECT COUNT(*) AS n FROM trip t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County'))",
    ] {
        let mut adapter =
            FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q2_catalog()));
        adapter
            .execute(sql, &Sources::for_relations(&["trip", "zone"]))
            .unwrap();
        assert_eq!(
            adapter.into_runtime().loaded_row_filters,
            [None, Some((1, RowFilterLiteral::Text("Coconino County".to_owned())))],
            "{sql}"
        );
    }
}

#[test]
fn non_text_equality_filters_keep_complete_scans() {
    let mut adapter =
        FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q6_catalog()));
    adapter
        .execute(Q6, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert!(!runtime.loaded_row_filters.is_empty());
    assert!(runtime.loaded_row_filters.iter().all(Option::is_none));
}

#[test]
fn loaded_identity_reads_domain_or_field_mismatches_release_every_handle() {
    use cugeo_geometry_execution::file_query::RejectionLayer;
    const MISMATCH: &str = "loaded source identity, Reads, row domain, or fields differ";
    for (load, corruption, released) in [
        (
            0,
            LoadCorruption::Relation,
            vec!["table:trip", "program", "context"],
        ),
        (
            1,
            LoadCorruption::Reads,
            vec!["table:zone", "table:trip", "program", "context"],
        ),
        (
            1,
            LoadCorruption::RowDomain,
            vec!["table:zone", "table:trip", "program", "context"],
        ),
        (
            1,
            LoadCorruption::Fields,
            vec!["table:zone", "table:trip", "program", "context"],
        ),
    ] {
        let runtime = FakeRuntime {
            corrupt_load: Some((load, corruption)),
            ..FakeRuntime::default()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
        let error = adapter
            .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert_eq!(
            (
                error.stage(),
                error.layer(),
                error.native_status(),
                error.refusal_class(),
                error.sqlstate()
            ),
            (
                FileQueryStage::InputAdmission,
                RejectionLayer::Planner,
                None,
                None,
                None
            ),
            "{corruption:?}: {error}"
        );
        assert!(!error.exhausts_resources(), "{corruption:?}: {error}");
        // No code tells the load contract's checks apart; the message names
        // what the load misreported.
        assert!(
            error.to_string().contains(MISMATCH),
            "{corruption:?}: {error}"
        );
        let runtime = adapter.into_runtime();
        assert_eq!(runtime.loaded.len(), load + 1, "{corruption:?}");
        assert_eq!(runtime.execute_calls, 0, "{corruption:?}");
        assert_eq!(runtime.released, released, "{corruption:?}");
    }
}

#[test]
fn loaded_row_counts_are_bounded_before_execution_and_then_cleaned_up() {
    use cugeo_geometry_execution::file_query::RejectionLayer;

    // The first load reports 16 rows; the second reports 17.
    let runtime = FakeRuntime {
        corrupt_load: Some((0, LoadCorruption::Rows(16))),
        ..FakeRuntime::default()
    };
    let mut config = FileQueryConfig::new(q2_catalog());
    config.request_limits.maximum_rows_per_input = 16;
    let mut adapter = FileQueryAdapter::new(runtime, config);
    let error = adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(
        (
            error.stage(),
            error.layer(),
            error.refusal_class(),
            error.sqlstate(),
            error.native_status()
        ),
        (
            FileQueryStage::InputAdmission,
            RejectionLayer::Planner,
            Some(RefusalClass::ResourceLimit),
            Some("54000"),
            None
        ),
        "{error}"
    );
    assert!(!error.exhausts_resources(), "{error}");
    assert!(!error.exhausts_host_memory(), "{error}");
    assert!(!error.exhausts_device_memory(), "{error}");
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.loaded.len(), 2);
    assert_eq!(runtime.execute_calls, 0);
    assert_eq!(
        runtime.released,
        ["table:zone", "table:trip", "program", "context"]
    );

    let runtime = FakeRuntime {
        corrupt_load: Some((0, LoadCorruption::Rows(16))),
        ..FakeRuntime::default()
    };
    let mut config = FileQueryConfig::new(q2_catalog());
    config.request_limits.maximum_rows_per_input = 17;
    let mut adapter = FileQueryAdapter::new(runtime, config);
    adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.execute_calls, 1);
    assert_eq!(
        runtime.released,
        ["result", "table:zone", "table:trip", "program", "context"]
    );

    let runtime = FakeRuntime {
        corrupt_load: Some((0, LoadCorruption::Rows(CUGEO_GEOMETRY_CUDF_MAX_ROWS + 1))),
        ..FakeRuntime::default()
    };
    let mut config = FileQueryConfig::new(q2_catalog());
    config.request_limits.maximum_rows_per_input = 16;
    let mut adapter = FileQueryAdapter::new(runtime, config);
    let error = adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(
        (
            error.stage(),
            error.refusal_class(),
            error.sqlstate(),
            error.native_status()
        ),
        (FileQueryStage::InputAdmission, None, None, None),
        "{error}"
    );
    assert!(!error.exhausts_resources(), "{error}");
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.execute_calls, 0);
    assert_eq!(runtime.released, ["table:trip", "program", "context"]);
}

#[test]
fn a_rejected_first_streamed_chunk_is_released_with_the_resident_inputs() {
    // The resident zone input is load 0; the first trip chunk is load 1.
    for (corruption, message) in [
        (
            LoadCorruption::RowDomain,
            "loaded source identity, Reads, row domain, or fields differ",
        ),
        (
            LoadCorruption::Rows(9),
            "loaded chunk rows differ from the planned row range",
        ),
        (
            LoadCorruption::Rows(18),
            "loaded chunk rows differ from the planned row range",
        ),
        (
            LoadCorruption::Rows(CUGEO_GEOMETRY_CUDF_MAX_ROWS + 1),
            "loaded source exceeds the libcudf signed-Int32 row limit",
        ),
    ] {
        let runtime = FakeRuntime {
            stream_plan: Some(chunks(&[(0, 10), (10, 7)])),
            corrupt_load: Some((1, corruption)),
            ..FakeRuntime::default()
        };
        let mut config = FileQueryConfig::new(q2_catalog());
        config.request_limits.maximum_rows_per_input = 17;
        let mut adapter = FileQueryAdapter::new(runtime, config);
        let error = adapter
            .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert_eq!(
            (
                error.stage(),
                error.native_status(),
                error.refusal_class(),
                error.sqlstate()
            ),
            (FileQueryStage::InputAdmission, None, None, None),
            "{corruption:?}: {error}"
        );
        assert!(!error.exhausts_resources(), "{corruption:?}: {error}");
        // No code tells the load contract's checks apart; the message names
        // what the load misreported.
        assert!(
            error.to_string().contains(message),
            "{corruption:?}: {error}"
        );
        let runtime = adapter.into_runtime();
        assert!(runtime.streamed_execution.is_none(), "{corruption:?}");
        assert_eq!(
            runtime.released,
            ["table:trip", "table:zone", "program", "context"],
            "{corruption:?}"
        );
    }
}

#[test]
fn q8_still_uses_point_then_region_geometry_roles() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q8_catalog()));
    let result = adapter
        .execute(Q8, &Sources::for_relations(&["building", "trip"]))
        .unwrap();
    assert_eq!(result.columns().len(), 3);
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.executed_inputs, ["trip", "building"]);
    assert_eq!(runtime.loaded[0].roles, [GroupedInputRole::Points]);
    assert_eq!(runtime.loaded[1].roles, [GroupedInputRole::Regions]);
    assert_eq!(runtime.loaded[1].field_ids, [0, 1, 2]);
}

#[test]
fn second_input_load_failure_releases_partial_acquisitions() {
    let runtime = FakeRuntime {
        fail_second_load: true,
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let error = adapter
        .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::file_query::FileQueryStage::InputLoad
    );

    let runtime = adapter.into_runtime();
    assert_eq!(runtime.loaded.len(), 1);
    assert_eq!(runtime.released, ["table:trip", "program", "context"]);
}

#[test]
fn every_native_failure_releases_the_prior_acquisitions_in_reverse_order() {
    for (stage, released) in [
        (FileQueryStage::ContextCreation, vec![]),
        (
            FileQueryStage::Execution,
            vec!["table:zone", "table:trip", "program", "context"],
        ),
        (
            FileQueryStage::HostExport,
            vec!["result", "table:zone", "table:trip", "program", "context"],
        ),
    ] {
        let runtime = FakeRuntime {
            fail_at: Some(stage),
            ..FakeRuntime::default()
        };
        let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
        let error = adapter
            .execute(Q2, &Sources::for_relations(&["trip", "zone"]))
            .unwrap_err();
        assert_eq!(error.stage(), stage, "{error}");
        assert_eq!(adapter.into_runtime().released, released, "{stage:?}");
    }
}

#[test]
// The fake runtime's context is `()`; the binding mirrors real callers.
#[allow(clippy::let_unit_value)]
fn shared_context_executes_and_releases_everything_but_the_context() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let mut context = adapter.create_context().unwrap();
    let result = adapter
        .execute_in_context(&mut context, Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    assert_eq!(result.columns()[0].int64_values(), Some([541].as_slice()));
    // The caller still owns the context; everything acquired inside the
    // request is released in reverse acquisition order.
    assert_eq!(
        adapter.runtime().released,
        ["result", "table:zone", "table:trip", "program"]
    );
    adapter.runtime_mut().release_context(context);
    assert_eq!(adapter.runtime().released.last().unwrap(), "context");
}

#[test]
// The fake runtime's context is `()`; the binding mirrors real callers.
#[allow(clippy::let_unit_value)]
fn shared_context_failure_releases_partial_acquisitions_but_not_the_context() {
    let runtime = FakeRuntime {
        fail_second_load: true,
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let mut context = adapter.create_context().unwrap();
    let error = adapter
        .execute_in_context(&mut context, Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::file_query::FileQueryStage::InputLoad
    );
    assert_eq!(adapter.runtime().released, ["table:trip", "program"]);
}

#[test]
// The fake runtime's context is `()`; the binding mirrors real callers.
#[allow(clippy::let_unit_value)]
fn shared_context_from_a_different_envelope_is_rejected_before_any_acquisition() {
    use cugeo_geometry_execution::file_query::RejectionLayer;
    let runtime = FakeRuntime {
        reject_shared_context: true,
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let mut context = adapter.create_context().unwrap();
    let error = adapter
        .execute_in_context(&mut context, Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::file_query::FileQueryStage::ContextCreation
    );
    assert_eq!(error.layer(), RejectionLayer::Planner);
    assert_eq!(error.native_status(), None);
    assert_eq!(error.refusal_class(), None);
    assert_eq!(error.sql_code(), None);
    assert_eq!(error.sqlstate(), None);
    assert!(!error.exhausts_resources());
    let runtime = adapter.into_runtime();
    assert_eq!(runtime.compiled_stages, 0);
    assert!(runtime.loaded.is_empty());
    assert!(runtime.released.is_empty());
}

#[test]
// The fake runtime's context is `()`; the binding mirrors real callers.
#[allow(clippy::let_unit_value)]
fn retained_delivery_returns_the_result_and_releases_the_rest() {
    let runtime = FakeRuntime::default();
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let mut context = adapter.create_context().unwrap();
    let retained = adapter
        .execute_retained_in_context(&mut context, Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap();
    // Only the result outlives the request; the host export never ran.
    assert_eq!(
        adapter.runtime().released,
        ["table:zone", "table:trip", "program"]
    );
    assert!(!retained.fields.is_empty());
    // The caller may release the context before the result.
    adapter.runtime_mut().release_context(context);
    let mut result = retained.result;
    let host = adapter
        .runtime_mut()
        .export_host(&mut result, &retained.fields)
        .unwrap();
    assert_eq!(host.columns()[0].int64_values(), Some([541].as_slice()));
    adapter.runtime_mut().release_result(result);
    assert_eq!(
        adapter.runtime().released,
        ["table:zone", "table:trip", "program", "context", "result"]
    );
}

#[test]
// The fake runtime's context is `()`; the binding mirrors real callers.
#[allow(clippy::let_unit_value)]
fn retained_delivery_failure_releases_partial_acquisitions() {
    let runtime = FakeRuntime {
        fail_second_load: true,
        ..FakeRuntime::default()
    };
    let mut adapter = FileQueryAdapter::new(runtime, FileQueryConfig::new(q2_catalog()));
    let mut context = adapter.create_context().unwrap();
    let error = adapter
        .execute_retained_in_context(&mut context, Q2, &Sources::for_relations(&["trip", "zone"]))
        .unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::file_query::FileQueryStage::InputLoad
    );
    assert_eq!(adapter.runtime().released, ["table:trip", "program"]);
}

/// A Read whose rows reach the result only through a LIMIT 0 is pulled by no
/// executed stage (stage contracts, LIMIT): its input loads as zero rows, so
/// no row of it is read or decoded, beside an input loaded whole. A source
/// that reads no row ranges loads whole. An Unknown-CRS spatial filter
/// cannot prune that read; an input another Read of which is pulled loads whole too.
#[test]
fn an_input_only_a_limit_zero_reads_loads_as_zero_rows() {
    let limited = "SELECT z.ignored FROM zone z \
                   WHERE ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_MakeEnvelope(0, 0, 1, 1)) \
                   LIMIT 0";
    let beside_trip = format!(
        "SELECT COUNT(*) AS n FROM trip t LEFT JOIN ({limited}) s ON t.ignored = s.ignored"
    );
    let beside_zone = format!(
        "SELECT COUNT(*) AS n FROM zone a LEFT JOIN ({limited}) s ON a.ignored = s.ignored"
    );
    let run = |sql: &str, sources: &Sources| {
        let mut adapter =
            FileQueryAdapter::new(FakeRuntime::default(), FileQueryConfig::new(q2_catalog()));
        adapter
            .execute(sql, sources)
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
        let runtime = adapter.into_runtime();
        let whole: Vec<String> = runtime
            .loaded
            .iter()
            .map(|loaded| loaded.relation.clone())
            .collect();
        (whole, runtime.streamed_loads, runtime.loaded_bbox_prunes)
    };
    let zero_rows = ScanChunk {
        first_row: 0,
        row_count: 0,
    };

    let (whole, ranges, _) = run(&beside_trip, &Sources::for_relations(&["trip", "zone"]));
    assert_eq!(whole, ["trip"]);
    assert_eq!(ranges, [("zone".to_owned(), zero_rows)]);

    for file in ["zone.shp", "zone.fgb"] {
        let mut no_ranges = Sources::for_relations(&["trip", "zone"]);
        no_ranges
            .0
            .insert(InputId::try_new("zone").unwrap(), file.to_owned());
        let (whole, ranges, prunes) = run(&beside_trip, &no_ranges);
        assert_eq!(whole, ["trip", "zone"], "{file}");
        assert!(ranges.is_empty(), "{file}: {ranges:?}");
        assert_eq!(prunes, [false, false], "{file}");
    }

    let (whole, ranges, _) = run(&beside_zone, &Sources::for_relations(&["zone"]));
    assert_eq!(whole, ["zone"]);
    assert!(ranges.is_empty(), "{ranges:?}");
}

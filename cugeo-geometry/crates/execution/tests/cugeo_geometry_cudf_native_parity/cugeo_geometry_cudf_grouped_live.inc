// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Live grouped spatial COUNT tests. The program is planned from SQL exactly
// as the file-query adapter plans it, so Select regroups it into a stage
// program and the native stage executor runs it.
//
// The schema declares the WKB Binary columns a Parquet source has and the SQL
// decodes them with ST_GeomFromWKB, which is what makes Select stage the join.
// The inputs are then imported the way the product engine imports a decoded
// Parquet input (`load_parquet_projected` in src/native_grouped_request.rs):
// a provider-spatial table whose geometry sidecar carries the decoded
// geometry under the canonical ID of the Binary read field. Uploading that
// geometry from host coordinates instead of decoding WKB keeps the per-row
// corpus variation these tests explore.

fn grouped_spatial_count_schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "native-grouped-spatial-count:1".into(),
        inputs: vec![
            InputSchema {
                name: "points".into(),
                fields: vec![Field {
                    id: FieldId(10),
                    name: "geom".into(),
                    value_type: ValueType::binary(true),
                }],
                shape: Shape::Relation,
                row_domain: "point-rows".into(),
                active_geometry: None,
                host: None,
            },
            InputSchema {
                name: "zones".into(),
                fields: vec![
                    Field {
                        id: FieldId(20),
                        name: "geom".into(),
                        value_type: ValueType::binary(true),
                    },
                    Field {
                        id: FieldId(21),
                        name: "key".into(),
                        value_type: ValueType::int64(true),
                    },
                ],
                shape: Shape::Relation,
                row_domain: "zone-rows".into(),
                active_geometry: None,
                host: None,
            },
        ],
        ..Default::default()
    }
}

/// `GROUPED_SPATIAL_COUNT_SQL` with `operation` as its join predicate and the
/// region operand first when `region_point`.
fn grouped_spatial_count_sql(operation: Operation, region_point: bool) -> String {
    let operation_name = match operation {
        Operation::Intersects => "Intersects",
        Operation::Contains => "Contains",
        Operation::Within => "Within",
        Operation::Covers => "Covers",
        Operation::CoveredBy => "CoveredBy",
        Operation::DWithin => "DWithin",
        _ => panic!("unsupported grouped spatial fixture operation"),
    };
    let mut sql = GROUPED_SPATIAL_COUNT_SQL
        .replace("p.geom,z.geom", "ST_GeomFromWKB(p.geom),ST_GeomFromWKB(z.geom)")
        .replace("Intersects", operation_name);
    if region_point {
        sql = sql.replace(
            "ST_GeomFromWKB(p.geom),ST_GeomFromWKB(z.geom)",
            "ST_GeomFromWKB(z.geom),ST_GeomFromWKB(p.geom)",
        );
    }
    if operation == Operation::DWithin {
        let (left, right) = if region_point {
            ("ST_GeomFromWKB(z.geom)", "ST_GeomFromWKB(p.geom)")
        } else {
            ("ST_GeomFromWKB(p.geom)", "ST_GeomFromWKB(z.geom)")
        };
        sql = sql.replace(
            &format!("{left},{right}) GROUP BY"),
            &format!("{left},{right},0.0045::double precision) GROUP BY"),
        );
    }
    sql
}

/// Plans the grouped spatial COUNT for the backend image `backend_digest`
/// and requires Select to choose a stage program.
fn grouped_spatial_count_stage_program(
    operation: Operation,
    region_point: bool,
    backend_digest: CugeoGeometryCudfDigest256,
) -> cugeo_geometry_execution::file_query::PlannedFileQuery<()> {
    use cugeo_geometry_execution::{
        data::InputId,
        file_query::{plan_file_query, FileQueryConfig},
        grouped_request::GroupedSourceCatalog,
    };
    struct AnySource;
    impl GroupedSourceCatalog for AnySource {
        type Source = ();
        fn resolve(&self, _input: &InputId) -> Option<()> {
            Some(())
        }
    }
    let schema = grouped_spatial_count_schema();
    let catalog = SqlCatalog {
        version: schema.version.clone(),
        tables: schema
            .inputs
            .iter()
            .cloned()
            .map(|declaration| SqlTable {
                schema: "public".into(),
                name: declaration.name.clone(),
                source_types: cugeo_geometry_sql::SqlSourceProfile { text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"), geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry") }.fields(&declaration.fields),
                declaration,
                plain_relation: true,
                geometry_typmods: BTreeMap::new(),
            })
            .collect(),
        ..SqlCatalog::default()
    };
    let sql = grouped_spatial_count_sql(operation, region_point);
    let planned = plan_file_query(
        &sql,
        &FileQueryConfig::new(catalog),
        &AnySource,
        backend_digest,
    )
    .unwrap_or_else(|error| panic!("plan grouped spatial count {sql}: {error}"));
    assert!(
        planned.selection().stage_plan().is_some(),
        "{sql}: {}",
        planned.selection().summary()
    );
    planned
}

#[test]
fn grouped_spatial_count_sql_plans_as_stage_program_with_count_result() {
    for (operation, region_point) in grouped_spatial_count_variants()
        .into_iter()
        .map(|(operation, region_point, _)| (operation, region_point))
        .chain([(Operation::DWithin, false), (Operation::DWithin, true)])
    {
        let planned = grouped_spatial_count_stage_program(
            operation,
            region_point,
            CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
        );
        let owned = planned.descriptor();
        let boundary = owned.boundaries().last().unwrap();
        let offset = boundary.field_offset as usize;
        let result = &owned.fields()[offset..offset + boundary.field_count as usize];
        let names = owned.field_name_bytes();
        assert_eq!(
            names[offset..offset + result.len()],
            [b"key".as_slice(), b"count".as_slice()]
        );
        assert!(result
            .iter()
            .all(|field| field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64));
        assert_eq!((result[0].nullable, result[1].nullable), (1, 0));
        let count_records = owned
            .semantics()
            .iter()
            .filter(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COUNT)
            .collect::<Vec<_>>();
        assert_eq!(count_records.len(), 1, "{operation:?} count contract");
        assert_eq!(count_records[0].arguments[1], CUGEO_GEOMETRY_CUDF_COUNT_ROWS);
        assert_eq!(
            count_records[0].arguments[2],
            CUGEO_GEOMETRY_CUDF_COUNT_SIGNED_I64_ONES
        );
        let read_sources = owned
            .semantics()
            .iter()
            .filter(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD)
            .map(|record| record.arguments[1])
            .collect::<BTreeSet<_>>();
        assert_eq!(
            read_sources,
            BTreeSet::from([10, 20, 21]),
            "{operation:?} reads both WKB columns and the group key"
        );
    }
}

fn diagnostic_text(diag: &CugeoGeometryCudfDiagnostic) -> String {
    let bytes = diag
        .message
        .iter()
        .take_while(|byte| **byte != 0)
        .map(|byte| byte.to_ne_bytes()[0])
        .collect::<Vec<_>>();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GroupedArrowOwnershipOrder {
    None,
    ResultFirst,
    ArrowRootsFirst,
    CallerContextAndResultFirst,
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_executes_and_exports_host() {
    run_native_live_grouped_spatial_count_case(
        "baseline nullable-key overlap",
        "baseline nullable-key overlap",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_reports_memory_envelope() {
    run_native_live_grouped_spatial_count_case(
        "memory envelope telemetry",
        "baseline nullable-key overlap",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

// An application resource installed before the first context stays current:
// the backend installs no router, libcudf's temporaries reach that resource,
// and the context reports them unrouted.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_leaves_prior_current_resource() {
    run_native_live_grouped_spatial_count_case(
        "prior current resource",
        "baseline nullable-key overlap",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_empty_match_stream_exports_host() {
    run_native_live_grouped_spatial_count_case(
        "empty match stream",
        "empty match stream",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_explores_geometry_and_group_keys() {
    run_native_live_grouped_spatial_count_case(
        "one shared-boundary point and distinct extreme keys",
        "one shared-boundary point and distinct extreme keys",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
    run_native_live_grouped_spatial_count_case(
        "duplicate keys merge spatial matches",
        "duplicate keys merge spatial matches",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
    run_native_live_grouped_spatial_count_case(
        "two NULL keys merge spatial matches",
        "two NULL keys merge spatial matches",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_executes_every_topology_orientation() {
    let corpus = phase4_exploration_common::phase4_exploration_corpus();
    let matrix = phase4_exploration_common::phase4_topology_matrix();
    for ((operation, region_point, variant), topology) in grouped_spatial_count_topologies() {
        for (corpus_case, expectation) in corpus.cases.iter().zip(&matrix.case_expectations) {
            assert_eq!(corpus_case.name, expectation.name);
            let key_values = corpus_case
                .zone_keys
                .iter()
                .map(|key| key.unwrap_or_default())
                .collect::<Vec<_>>();
            let key_validity = corpus_case
                .zone_keys
                .iter()
                .map(|key| u8::from(key.is_some()))
                .collect::<Vec<_>>();
            let expected = phase4_exploration_common::topology_expected_groups(
                expectation,
                topology.expected_class,
            );
            let label = format!("{} / {}", topology.name, corpus_case.name);
            run_native_live_grouped_spatial_count_for(
                &label,
                &corpus_case.point_states,
                &key_values,
                &key_validity,
                &expected,
                None,
                None,
                false,
                false,
                GroupedArrowOwnershipOrder::None,
                operation,
                region_point,
                variant,
            );
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_result_state_failure_is_atomic() {
    let failure_stage = env::var("CUGEO_GEOMETRY_CUDF_TEST_GROUPED_RESULT_FAILURE_STAGE")
        .ok()
        .map(|value| {
            value
                .parse::<u32>()
                .expect("grouped result-state failure stage must be a u32")
        })
        .unwrap_or(CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE);
    assert!(
        (CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE
            ..=CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_POP)
            .contains(&failure_stage),
        "grouped result-state failure stage is out of range"
    );
    run_native_live_grouped_spatial_count_case(
        "owned result-state failure matrix",
        "baseline nullable-key overlap",
        Some(failure_stage),
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_relational_exhaustion_rolls_back_and_retries() {
    run_native_live_grouped_spatial_count_case(
        "relational resource exhaustion and retry",
        "baseline nullable-key overlap",
        None,
        Some(2),
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_spatial_exhaustion_rolls_back_and_retries() {
    run_native_live_grouped_spatial_count_case(
        "spatial resource exhaustion and retry",
        "baseline nullable-key overlap",
        None,
        Some(1),
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_export_exhaustion_preserves_result_and_retries() {
    run_native_live_grouped_spatial_count_case(
        "export resource exhaustion, result preservation, and retry",
        "baseline nullable-key overlap",
        None,
        Some(3),
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_retained_alias_survives_original_release() {
    run_native_live_grouped_spatial_count_case(
        "retained result alias survives original release",
        "baseline nullable-key overlap",
        None,
        None,
        true,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_cuda_lease_survives_result_release() {
    run_native_live_grouped_spatial_count_case(
        "CUDA consumer lease survives final result release",
        "baseline nullable-key overlap",
        None,
        None,
        false,
        true,
        GroupedArrowOwnershipOrder::None,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_terminal_failure_cancels_and_retries() {
    run_native_live_grouped_spatial_count_case(
        TERMINAL_FAILURE_CASE,
        "baseline nullable-key overlap",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::None,
    );
}

/// A cuda-provider failure after the stage program made progress (a middle
/// call and the last call) cancels the execution with no published result and
/// no live query; the next execution on the same context retries it exactly.
const TERMINAL_FAILURE_CASE: &str = "post-progress terminal failure cancels and retries";

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_arrow_device_survives_result_release() {
    run_native_live_grouped_spatial_count_case(
        "Arrow Device and libcudf consumers survive final result release",
        "baseline nullable-key overlap",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::ResultFirst,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_arrow_roots_retire_before_result() {
    run_native_live_grouped_spatial_count_case(
        "Arrow Device roots retire before the final result handle",
        "baseline nullable-key overlap",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::ArrowRootsFirst,
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_grouped_spatial_count_arrow_device_survives_caller_context_release() {
    run_native_live_grouped_spatial_count_case(
        "Arrow Device and libcudf consumers survive original caller context release",
        "baseline nullable-key overlap",
        None,
        None,
        false,
        false,
        GroupedArrowOwnershipOrder::CallerContextAndResultFirst,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_native_live_grouped_spatial_count_case(
    label: &str,
    corpus_case: &str,
    result_failure_stage: Option<u32>,
    exhaust_domain_once: Option<usize>,
    retain_result_alias: bool,
    cuda_lease_outlives_result: bool,
    arrow_ownership_order: GroupedArrowOwnershipOrder,
) {
    let corpus = phase4_exploration_common::phase4_exploration_corpus();
    assert_eq!(corpus.sql, GROUPED_SPATIAL_COUNT_SQL);
    let corpus_case = corpus
        .cases
        .iter()
        .find(|case| case.name == corpus_case)
        .unwrap_or_else(|| panic!("missing Phase 4 exploration case: {corpus_case}"));
    let key_values = corpus_case
        .zone_keys
        .iter()
        .map(|key| key.unwrap_or_default())
        .collect::<Vec<_>>();
    let key_validity = corpus_case
        .zone_keys
        .iter()
        .map(|key| u8::from(key.is_some()))
        .collect::<Vec<_>>();
    let expected = phase4_exploration_common::expected_groups(corpus_case);
    run_native_live_grouped_spatial_count(
        label,
        &corpus_case.point_states,
        &key_values,
        &key_validity,
        &expected,
        result_failure_stage,
        exhaust_domain_once,
        retain_result_alias,
        cuda_lease_outlives_result,
        arrow_ownership_order,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_native_live_grouped_spatial_count(
    case: &str,
    point_states: &[u8],
    key_values: &[i64],
    key_validity: &[u8],
    expected: &[(Option<i64>, i64)],
    result_failure_stage: Option<u32>,
    exhaust_domain_once: Option<usize>,
    retain_result_alias: bool,
    cuda_lease_outlives_result: bool,
    arrow_ownership_order: GroupedArrowOwnershipOrder,
) {
    run_native_live_grouped_spatial_count_for(
        case,
        point_states,
        key_values,
        key_validity,
        expected,
        result_failure_stage,
        exhaust_domain_once,
        retain_result_alias,
        cuda_lease_outlives_result,
        arrow_ownership_order,
        Operation::Intersects,
        false,
        "",
    );
}

#[allow(clippy::too_many_arguments)]
fn run_grouped_arrow_ownership_order(
    native: &NativeApi,
    context_info: &CugeoGeometryCudfContextInfo,
    context: *mut CugeoGeometryCudfContext,
    result: *mut CugeoGeometryCudfResult,
    fields: &[CugeoGeometryCudfProgramField],
    expected: &[(Option<i64>, i64)],
    owner_calls: &AtomicUsize,
    order: GroupedArrowOwnershipOrder,
) {
    assert_ne!(order, GroupedArrowOwnershipOrder::None);
    assert_eq!(fields.len(), 2);
    let expected_rows = expected.len() as u64;
    let expected_bag = expected.iter().copied().collect::<BTreeMap<_, _>>();
    let before_export = native.context_memory_telemetry(context);
    assert_eq!(before_export.live_input_reservations, 0);
    assert_eq!(before_export.live_result_reservations, 1);
    assert_eq!(before_export.published_result_reservations, 1);
    assert_eq!(before_export.retired_result_reservations, 0);
    assert_eq!(before_export.live_export_reservations, 0);
    assert_eq!(before_export.live_export_resource_adaptors, 0);
    assert!(owner_calls.load(Ordering::Acquire) <= 1);

    let cuda = CudaDriver::load();
    // The early-context lane cannot perform caller cleanup through the released
    // public context. Use its owned execution stream there; the retained Arrow
    // closure keeps that stream alive through both consumers and final callback.
    let arrow_stream = if order == GroupedArrowOwnershipOrder::CallerContextAndResultFirst {
        context_info.execution_stream
    } else {
        cuda.create_stream(context_info.cuda_context)
    };
    let consumer = CugeoGeometryCudfCudaConsumer {
        device_ordinal: context_info.device_ordinal,
        cuda_context: context_info.cuda_context,
        consumer_stream: arrow_stream,
        context_identity: context_info.context_identity,
        ..CugeoGeometryCudfCudaConsumer::new()
    };
    let mut schema = ArrowSchema::default();
    let mut device = ArrowDeviceArray::default();
    let mut diag = diagnostic();
    assert_eq!(
        native.export_result_arrow_device(
            result,
            &consumer,
            &mut schema,
            &mut device,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "grouped Arrow export diagnostic status {}",
        diag.status
    );
    assert_eq!(device.device_id, i64::from(context_info.device_ordinal));
    assert_eq!(device.device_type, ARROW_DEVICE_CUDA);
    assert!(!device.sync_event.is_null());
    assert_eq!(device.reserved, [0; 3]);
    assert_eq!(device.array.length, expected_rows as i64);
    assert_eq!(device.array.null_count, 0);
    assert_eq!(device.array.offset, 0);
    assert_eq!(device.array.n_buffers, 1);
    assert_eq!(device.array.n_children, 2);
    assert!(schema.release.is_some());
    assert!(device.array.release.is_some());
    assert_eq!(schema.n_children, 2);
    // SAFETY: the schema and device roots remain live through both consumer
    // paths and retain their child-pointer arrays until explicit release.
    let schema_children = unsafe { std::slice::from_raw_parts(schema.children, 2) };
    // SAFETY: the live device root reports exactly two child slots.
    let array_children = unsafe { std::slice::from_raw_parts(device.array.children, 2) };
    let mut arrow_buffers = Vec::with_capacity(2);
    for index in 0..2 {
        assert!(!schema_children[index].is_null());
        assert!(!array_children[index].is_null());
        // SAFETY: each child belongs to its still-live parent root.
        let schema_child = unsafe { &*schema_children[index] };
        // SAFETY: each child belongs to its still-live parent root.
        let array_child = unsafe { &*array_children[index] };
        assert_eq!(
            unsafe { CStr::from_ptr(schema_child.format) }.to_bytes(),
            b"l"
        );
        let field_name = unsafe {
            std::slice::from_raw_parts(fields[index].name.data, fields[index].name.size as usize)
        };
        assert_eq!(
            unsafe { CStr::from_ptr(schema_child.name) }.to_bytes(),
            field_name
        );
        assert_eq!(
            schema_child.flags,
            if fields[index].nullable == 1 {
                ARROW_FLAG_NULLABLE
            } else {
                0
            }
        );
        assert!(!schema_child.metadata.is_null());
        assert_eq!(array_child.length, expected_rows as i64);
        assert_eq!(
            array_child.null_count,
            if index == 0 {
                expected.iter().filter(|(key, _)| key.is_none()).count() as i64
            } else {
                0
            }
        );
        assert_eq!(array_child.offset, 0);
        assert_eq!(array_child.n_buffers, 2);
        assert_eq!(array_child.n_children, 0);
        // SAFETY: every grouped primitive child exposes validity and values.
        arrow_buffers.push(unsafe { std::slice::from_raw_parts(array_child.buffers, 2).to_vec() });
    }
    assert!(!arrow_buffers[0][0].is_null());
    assert!(arrow_buffers[1][0].is_null());
    assert!(!arrow_buffers[0][1].is_null());
    assert!(!arrow_buffers[1][1].is_null());

    let exported = native.context_memory_telemetry(context);
    assert_eq!(exported.live_input_reservations, 0);
    assert_eq!(exported.live_result_reservations, 1);
    assert_eq!(exported.published_result_reservations, 1);
    assert_eq!(exported.retired_result_reservations, 0);
    assert_eq!(exported.live_export_reservations, 1);
    assert_eq!(exported.peak_live_export_reservations, 1);
    assert_eq!(exported.admitted_export_reservations, 1);
    assert_eq!(exported.rejected_export_reservations, 0);
    assert_eq!(exported.live_export_resource_adaptors, 1);
    assert_eq!(exported.constructed_export_resource_adaptors, 1);
    assert_eq!(exported.destroyed_export_resource_adaptors, 0);
    assert_eq!(
        exported.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
        CugeoGeometryCudfTestMemoryCounter::default()
    );
    assert_eq!(exported.admitted_device_bytes, before_export.admitted_device_bytes);

    if matches!(
        order,
        GroupedArrowOwnershipOrder::ResultFirst
            | GroupedArrowOwnershipOrder::CallerContextAndResultFirst
    ) {
        if order == GroupedArrowOwnershipOrder::CallerContextAndResultFirst {
            // Once the Arrow roots exist the caller's context reference is not
            // needed: the retained Arrow closure keeps the result binding and
            // its context alive through both consumers.
            native.release_context(context);
        }
        native.release_result(result);
        if order == GroupedArrowOwnershipOrder::ResultFirst {
            // Both roots share the retained result binding, so retiring the
            // public handle cannot retire the result reservation.
            assert_eq!(native.context_memory_telemetry(context), exported);
        }
    }

    let mut direct_keys = vec![i64::MIN; expected.len()];
    let mut direct_counts = vec![i64::MIN; expected.len()];
    let mut direct_validity = vec![0xff_u8; expected.len().div_ceil(8)];
    for (destination, source, bytes) in [
        (
            direct_keys.as_mut_ptr().cast(),
            arrow_buffers[0][1],
            direct_keys.len() * size_of::<i64>(),
        ),
        (
            direct_counts.as_mut_ptr().cast(),
            arrow_buffers[1][1],
            direct_counts.len() * size_of::<i64>(),
        ),
        (
            direct_validity.as_mut_ptr().cast(),
            arrow_buffers[0][0],
            direct_validity.len(),
        ),
    ] {
        cuda.copy_to_host_async(
            context_info.cuda_context,
            arrow_stream,
            destination,
            source,
            bytes,
        );
    }

    let mut cudf_keys = vec![i64::MIN; expected.len()];
    let mut cudf_counts = vec![i64::MIN; expected.len()];
    let mut cudf_key_validity = vec![0xff_u8; expected.len()];
    let mut cudf_count_validity = vec![0xff_u8; expected.len()];
    let mut output_columns = [
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: fields[0].field_id,
            logical_type: fields[0].logical_type,
            decimal_precision: fields[0].decimal_precision,
            decimal_scale: fields[0].decimal_scale,
            time_unit: fields[0].time_unit,
            timestamp_adjusted_to_utc: fields[0].timestamp_adjusted_to_utc,
            type_digest: fields[0].type_digest,
            nullable: fields[0].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: fields[0].name,
            row_count: expected_rows,
            values: cudf_keys.as_mut_ptr().cast(),
            values_bytes: (cudf_keys.len() * size_of::<i64>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: cudf_key_validity.as_mut_ptr(),
            validity_bytes: cudf_key_validity.len() as u64,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: fields[1].field_id,
            logical_type: fields[1].logical_type,
            decimal_precision: fields[1].decimal_precision,
            decimal_scale: fields[1].decimal_scale,
            time_unit: fields[1].time_unit,
            timestamp_adjusted_to_utc: fields[1].timestamp_adjusted_to_utc,
            type_digest: fields[1].type_digest,
            nullable: fields[1].nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: fields[1].name,
            row_count: expected_rows,
            values: cudf_counts.as_mut_ptr().cast(),
            values_bytes: (cudf_counts.len() * size_of::<i64>()) as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: cudf_count_validity.as_mut_ptr(),
            validity_bytes: cudf_count_validity.len() as u64,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        },
    ];
    let mut output = CugeoGeometryCudfMutableHostTableDesc {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        row_count: expected_rows,
        column_count: 2,
        columns: output_columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    diag = diagnostic();
    assert_eq!(
        native.consume_arrow_device_with_cudf(
            &schema,
            &device,
            arrow_stream,
            &mut output,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "grouped libcudf Arrow consumer diagnostic status {}",
        diag.status
    );
    let direct_bag = (0..expected.len())
        .map(|row| {
            let valid = direct_validity[row / 8] & (1 << (row % 8)) != 0;
            (valid.then_some(direct_keys[row]), direct_counts[row])
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(direct_bag, expected_bag);
    let cudf_bag = (0..expected.len())
        .map(|row| {
            assert_eq!(cudf_count_validity[row], 1);
            (
                (cudf_key_validity[row] != 0).then_some(cudf_keys[row]),
                cudf_counts[row],
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(cudf_bag, expected_bag);

    let schema_release = schema.release.expect("live grouped Arrow schema release");
    let array_release = device
        .array
        .release
        .expect("live grouped Arrow device release");
    match order {
        GroupedArrowOwnershipOrder::ResultFirst => {
            // SAFETY: these are the first and only releases of the two roots.
            unsafe { schema_release(&mut schema) };
            assert_eq!(
                native
                    .context_memory_telemetry(context)
                    .live_result_reservations,
                1
            );
            // SAFETY: the device root is the final owner of the grouped result.
            unsafe { array_release(&mut device.array) };
        }
        GroupedArrowOwnershipOrder::ArrowRootsFirst => {
            // SAFETY: exercise the independent roots in the opposite order.
            unsafe { array_release(&mut device.array) };
            // SAFETY: this is the schema root's first release.
            unsafe { schema_release(&mut schema) };
        }
        GroupedArrowOwnershipOrder::CallerContextAndResultFirst => {
            // SAFETY: these are the first and only releases of the two roots.
            unsafe { schema_release(&mut schema) };
            // SAFETY: the device root is the final owner of the grouped result.
            unsafe { array_release(&mut device.array) };
        }
        GroupedArrowOwnershipOrder::None => unreachable!(),
    }
    assert!(schema.release.is_none());
    assert!(device.array.release.is_none());
    if order == GroupedArrowOwnershipOrder::CallerContextAndResultFirst {
        assert_eq!(owner_calls.load(Ordering::Acquire), 1);
    } else {
        let roots_retired = native.context_memory_telemetry(context);
        assert_eq!(roots_retired.live_export_reservations, 0);
        assert_eq!(roots_retired.peak_live_export_reservations, 1);
        assert_eq!(roots_retired.admitted_export_reservations, 1);
        assert_eq!(roots_retired.rejected_export_reservations, 0);
        assert_eq!(roots_retired.live_export_resource_adaptors, 0);
        assert_eq!(roots_retired.constructed_export_resource_adaptors, 1);
        assert_eq!(roots_retired.destroyed_export_resource_adaptors, 1);
        assert_eq!(
            roots_retired.categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_EXPORT_DEVICE],
            CugeoGeometryCudfTestMemoryCounter::default()
        );
        if order == GroupedArrowOwnershipOrder::ArrowRootsFirst {
            assert_eq!(roots_retired.live_input_reservations, 0);
            assert_eq!(roots_retired.live_result_reservations, 1);
            assert_eq!(roots_retired.retired_result_reservations, 0);
            native.release_result(result);
        }
        assert_eq!(owner_calls.load(Ordering::Acquire), 1);
        let fully_retired = native.context_memory_telemetry(context);
        assert_eq!(fully_retired.live_input_reservations, 0);
        assert_eq!(fully_retired.live_result_reservations, 0);
        assert_eq!(fully_retired.published_result_reservations, 1);
        assert_eq!(fully_retired.retired_result_reservations, 1);
        assert_eq!(fully_retired.live_export_reservations, 0);
        assert_eq!(fully_retired.live_export_resource_adaptors, 0);
        assert_eq!(fully_retired.admitted_device_bytes, 16);
        assert_eq!(
            fully_retired.available_device_bytes,
            before_export.available_device_bytes + before_export.admitted_device_bytes - 16
        );
        cuda.destroy_stream(context_info.cuda_context, arrow_stream);
        native.release_context(context);
    }
}

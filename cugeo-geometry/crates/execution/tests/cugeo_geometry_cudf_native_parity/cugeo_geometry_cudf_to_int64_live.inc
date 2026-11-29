// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ToInt64LiveValue {
    Int64(Option<i64>),
    Boolean(Option<bool>),
}

#[derive(Clone, Debug)]
struct ToInt64LiveExpectedColumn {
    name: &'static str,
    values: [ToInt64LiveValue; 3],
}

struct ToInt64LiveFixture {
    owned: CugeoGeometryCudfOwnedProgramDesc,
    expected: Vec<ToInt64LiveExpectedColumn>,
}

fn to_int64_live_schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "native-to-int64-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: [
                ("int32", ValueType::int32(false)),
                ("nullable-int32", ValueType::int32(true)),
                ("int64", ValueType::int64(false)),
                ("nullable-int64", ValueType::int64(true)),
            ]
            .into_iter()
            .enumerate()
            .map(|(index, (name, value_type))| Field {
                id: FieldId((index + 1) as u32),
                name: name.into(),
                value_type,
            })
            .collect(),
            shape: Shape::Relation,
            row_domain: "to-int64-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    }
}

fn to_int64_live_expected() -> Vec<ToInt64LiveExpectedColumn> {
    use ToInt64LiveValue::{Boolean as B, Int64 as I};
    let min = i64::from(i32::MIN);
    let max = i64::from(i32::MAX);
    vec![
        ToInt64LiveExpectedColumn { name: "int32-field", values: [I(Some(min)), I(Some(0)), I(Some(max))] },
        ToInt64LiveExpectedColumn { name: "nullable-int32-field", values: [I(Some(min)), I(None), I(Some(max))] },
        ToInt64LiveExpectedColumn { name: "int64-identity", values: [I(Some(i64::MIN)), I(Some(0)), I(Some(i64::MAX))] },
        ToInt64LiveExpectedColumn { name: "nullable-int64-identity", values: [I(Some(i64::MIN + 1)), I(None), I(Some(i64::MAX))] },
        ToInt64LiveExpectedColumn { name: "int32-min", values: [I(Some(min)); 3] },
        ToInt64LiveExpectedColumn { name: "int32-max", values: [I(Some(max)); 3] },
        ToInt64LiveExpectedColumn { name: "null-int32", values: [I(None); 3] },
        ToInt64LiveExpectedColumn { name: "nullable-cast-is-null", values: [B(Some(false)), B(Some(true)), B(Some(false))] },
        ToInt64LiveExpectedColumn { name: "nullable-cast-equals-nullable-int64", values: [B(Some(false)), B(None), B(Some(false))] },
        ToInt64LiveExpectedColumn { name: "min-cast-equals-int64-min", values: [B(Some(false)); 3] },
        ToInt64LiveExpectedColumn { name: "nullable-int32-field-again", values: [I(Some(min)), I(None), I(Some(max))] },
        ToInt64LiveExpectedColumn { name: "nullable-cast-is-null-again", values: [B(Some(false)), B(Some(true)), B(Some(false))] },
    ]
}

fn to_int64_live_fixture() -> ToInt64LiveFixture {
    let schema = to_int64_live_schema();
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").expect("ToInt64 projection read");
    let field = |builder: &mut EngineBuilder<'_>, id| {
        let source = builder
            .source_field(&input, FieldId(id))
            .expect("ToInt64 source field");
        builder.field(&source).expect("ToInt64 field")
    };
    let int32 = field(&mut builder, 1);
    let nullable_int32 = field(&mut builder, 2);
    let int64 = field(&mut builder, 3);
    let nullable_int64 = field(&mut builder, 4);
    let int32_min = builder.literal(&Literal::Int32(i32::MIN), &ValueType::int32(false)).unwrap();
    let int32_max = builder.literal(&Literal::Int32(i32::MAX), &ValueType::int32(false)).unwrap();
    let null_int32 = builder.literal(&Literal::Null, &ValueType::int32(true)).unwrap();
    let int64_min = builder.literal(&Literal::Int64(i64::MIN), &ValueType::int64(false)).unwrap();
    let widened = builder.call(Operation::ToInt64, &[&int32]).unwrap();
    let widened_nullable = builder.call(Operation::ToInt64, &[&nullable_int32]).unwrap();
    let widened_min = builder.call(Operation::ToInt64, &[&int32_min]).unwrap();
    let widened_max = builder.call(Operation::ToInt64, &[&int32_max]).unwrap();
    let widened_null = builder.call(Operation::ToInt64, &[&null_int32]).unwrap();
    let widened_is_null = builder.call(Operation::IsNull, &[&widened_nullable]).unwrap();
    let widened_equal_field = builder.call(Operation::Equal, &[&widened_nullable, &nullable_int64]).unwrap();
    let widened_equal_literal = builder.call(Operation::Equal, &[&widened_min, &int64_min]).unwrap();
    let outputs = [
        ("int32-field", &widened),
        ("nullable-int32-field", &widened_nullable),
        ("int64-identity", &int64),
        ("nullable-int64-identity", &nullable_int64),
        ("int32-min", &widened_min),
        ("int32-max", &widened_max),
        ("null-int32", &widened_null),
        ("nullable-cast-is-null", &widened_is_null),
        ("nullable-cast-equals-nullable-int64", &widened_equal_field),
        ("min-cast-equals-int64-min", &widened_equal_literal),
        ("nullable-int32-field-again", &widened_nullable),
        ("nullable-cast-is-null-again", &widened_is_null),
    ];
    let projected = builder.project(&input, &outputs).expect("ToInt64 projection");
    let plan = match builder.bind(&projected).expect("bind ToInt64 projection") {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("ToInt64 projection did not bind: {other:#?}"),
    };
    let capability_limits = CapabilityLimits::default();
    let contract_target = ContractTarget::default();
    let implementation = projection_implementation(capability_limits).unwrap();
    let program = lower_with_options(&plan, &implementation, contract_target, PhysicalLimits::default(), capability_limits).unwrap();
    let owned = cugeo_geometry_execution::planning::physical::select::select_stage_program(&plan, &program, cugeo_geometry_execution::planning::physical::select::SelectOptions::default(), CugeoGeometryCudfDigest256 { bytes: [10; 32] }).unwrap();
    ToInt64LiveFixture { owned, expected: to_int64_live_expected() }
}

fn to_int64_live_input(rows: usize, hidden_null_payload: bool) -> CugeoGeometryCudfOwnedInputDesc {
    assert!(rows <= 3);
    let schema = to_int64_live_schema();
    let domain = Arc::new(RowDomain::try_new("to-int64-projection-rows", rows as u64).unwrap());
    let nullable = || HostValidity::bytes(Arc::<[u8]>::from([1_u8, 0, 1][..rows].to_vec()));
    let columns = vec![
        BoundColumn::try_new_host(domain.clone(), ValueType::int32(false), HostColumnValues::Int32(Arc::from([i32::MIN, 0, i32::MAX][..rows].to_vec())), HostValidity::AllValid).unwrap(),
        BoundColumn::try_new_host(domain.clone(), ValueType::int32(true), HostColumnValues::Int32(Arc::from([i32::MIN, if hidden_null_payload { i32::MAX } else { 0 }, i32::MAX][..rows].to_vec())), nullable()).unwrap(),
        BoundColumn::try_new_host(domain.clone(), ValueType::int64(false), HostColumnValues::Int64(Arc::from([i64::MIN, 0, i64::MAX][..rows].to_vec())), HostValidity::AllValid).unwrap(),
        BoundColumn::try_new_host(domain.clone(), ValueType::int64(true), HostColumnValues::Int64(Arc::from([i64::MIN + 1, if hidden_null_payload { i64::MIN } else { 0 }, i64::MAX][..rows].to_vec())), nullable()).unwrap(),
    ];
    let entries = schema.inputs[0].fields.iter().cloned().zip(columns).collect();
    let table = BoundTable::try_new(InputId::try_new("input").unwrap(), domain, entries).unwrap();
    CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&BoundInput::try_new(table, vec![]).unwrap()).unwrap()
}

const TO_INT64_ALIASES: [&str; 12] = [
    "int32-field", "nullable-int32-field", "int64-identity",
    "nullable-int64-identity", "int32-min", "int32-max", "null-int32",
    "nullable-cast-is-null", "nullable-cast-equals-nullable-int64",
    "min-cast-equals-int64-min", "nullable-int32-field-again",
    "nullable-cast-is-null-again",
];
const TO_INT64_TYPES: [u32; 12] = [
    CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_INT64,
    CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
    CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
];
const TO_INT64_NULLABLE: [u32; 12] = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0];

fn assert_to_int64_fixture_records(fixture: &ToInt64LiveFixture) {
    assert_eq!(
        fixture.owned.stages().iter().map(|stage| stage.implementation).collect::<Vec<_>>(),
        [cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_READ, cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_RESULT]
    );
    assert_eq!(fixture.owned.operations().len(), 31);
    let boundary = fixture.owned.boundaries().last().unwrap();
    assert_eq!(boundary.field_count, 12);
    let fields = &fixture.owned.fields()[boundary.field_offset as usize..][..12];
    for (ordinal, field) in fields.iter().enumerate() {
        let name = unsafe { std::slice::from_raw_parts(field.name.data, field.name.size as usize) };
        assert_eq!(name, TO_INT64_ALIASES[ordinal].as_bytes());
        assert_eq!(field.logical_type, TO_INT64_TYPES[ordinal]);
        assert_eq!(field.nullable, TO_INT64_NULLABLE[ordinal]);
        assert_eq!(field.layout, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
    }
    let names = fixture.owned.operation_name_bytes();
    let details = fixture.owned.operation_detail_bytes();
    let casts = fixture.owned.operations().iter().enumerate().filter(|(index, op)| {
        op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL && names[*index] == b"core:to_int64"
    }).collect::<Vec<_>>();
    assert_eq!(casts.len(), 10, "the exact graph has ten canonical cast occurrences");
    assert!(casts.iter().all(|(index, op)| details[*index] == b"integer_to_int64"
        && op.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && op.reference_count == 1));
}

#[test]
fn to_int64_live_fixture_has_the_exact_record_shape() {
    let fixture = to_int64_live_fixture();
    assert_to_int64_fixture_records(&fixture);
}

fn to_int64_live_harness_observed(
    rows: usize,
    hidden_null_payload: bool,
    observe_current_resource: bool,
) -> (EqualityLiveHarness, Vec<ToInt64LiveExpectedColumn>) {
    let fixture = to_int64_live_fixture();
    assert_to_int64_fixture_records(&fixture);
    let ToInt64LiveFixture { owned, expected } = fixture;
    let harness = EqualityLiveHarness::new_with_program_and_current_resource_observer_and_input(
        rows,
        observe_current_resource,
        to_int64_live_input(rows, hidden_null_payload),
        owned,
    );
    (harness, expected)
}

fn to_int64_live_harness(
    rows: usize,
    hidden_null_payload: bool,
    observe_current_resource: bool,
) -> (EqualityLiveHarness, Vec<ToInt64LiveExpectedColumn>) {
    to_int64_live_harness_observed(
        rows,
        hidden_null_payload,
        observe_current_resource,
    )
}

type ToInt64HostOutput = (
    Vec<Vec<u8>>,
    Vec<Vec<u8>>,
    Vec<CugeoGeometryCudfMutableHostColumnDesc>,
    CugeoGeometryCudfMutableHostTableDesc,
);

fn to_int64_host_output(fields: &[CugeoGeometryCudfProgramField], rows: usize) -> ToInt64HostOutput {
    let mut values = fields.iter().map(|field| {
        let width = if field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 { 8 } else { 1 };
        vec![0xa5_u8; rows * width]
    }).collect::<Vec<_>>();
    let mut validity = vec![vec![0xa5_u8; rows]; fields.len()];
    let mut columns = fields.iter().enumerate().map(|(index, field)| {
        let values_bytes = values[index].len() as u64;
        CugeoGeometryCudfMutableHostColumnDesc {
            field_id: field.field_id,
            logical_type: field.logical_type,
            decimal_precision: field.decimal_precision,
            decimal_scale: field.decimal_scale,
            time_unit: field.time_unit,
            timestamp_adjusted_to_utc: field.timestamp_adjusted_to_utc,
            type_digest: field.type_digest,
            nullable: field.nullable,
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            field_name: field.name,
            row_count: rows as u64,
            values: if rows == 0 { ptr::null_mut() } else { values[index].as_mut_ptr().cast() },
            values_bytes,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: if field.nullable == 0 || rows == 0 { ptr::null_mut() } else { validity[index].as_mut_ptr() },
            validity_bytes: if field.nullable == 0 { 0 } else { rows as u64 },
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        }
    }).collect::<Vec<_>>();
    let output = CugeoGeometryCudfMutableHostTableDesc {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        row_count: rows as u64,
        column_count: columns.len() as u64,
        columns: columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    (values, validity, columns, output)
}

fn assert_to_int64_host_buffers(
    fields: &[CugeoGeometryCudfProgramField],
    rows: usize,
    values: &[Vec<u8>],
    validity: &[Vec<u8>],
    expected: &[ToInt64LiveExpectedColumn],
) -> Vec<Vec<ToInt64LiveValue>> {
    assert_eq!((fields.len(), expected.len()), (12, 12));
    let mut observed = Vec::with_capacity(12);
    for (ordinal, expected_column) in expected.iter().enumerate() {
        let name = unsafe { std::slice::from_raw_parts(fields[ordinal].name.data, fields[ordinal].name.size as usize) };
        assert_eq!(name, expected_column.name.as_bytes());
        let expected_type = match expected_column.values[0] {
            ToInt64LiveValue::Int64(_) => CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            ToInt64LiveValue::Boolean(_) => CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
        };
        assert_eq!(fields[ordinal].logical_type, expected_type);
        let mut column = Vec::with_capacity(rows);
        for row in 0..rows {
            let expected_value = expected_column.values[row];
            let expected_valid = match expected_value { ToInt64LiveValue::Int64(value) => value.is_some(), ToInt64LiveValue::Boolean(value) => value.is_some() };
            let actual_valid = fields[ordinal].nullable == 0 || validity[ordinal][row] != 0;
            assert_eq!(actual_valid, expected_valid, "{} row {row}", expected_column.name);
            let actual = match expected_value {
                ToInt64LiveValue::Int64(expected) => {
                    let offset = row * 8;
                    let value = i64::from_ne_bytes(values[ordinal][offset..offset + 8].try_into().unwrap());
                    if let Some(expected) = expected { assert_eq!(value, expected, "{} row {row}", expected_column.name); }
                    ToInt64LiveValue::Int64(actual_valid.then_some(value))
                }
                ToInt64LiveValue::Boolean(expected) => {
                    let value = values[ordinal][row] != 0;
                    if let Some(expected) = expected { assert_eq!(value, expected, "{} row {row}", expected_column.name); }
                    ToInt64LiveValue::Boolean(actual_valid.then_some(value))
                }
            };
            column.push(actual);
        }
        observed.push(column);
    }
    observed
}

fn assert_to_int64_host(
    harness: &EqualityLiveHarness,
    result: *mut CugeoGeometryCudfResult,
    expected: &[ToInt64LiveExpectedColumn],
) -> Vec<Vec<ToInt64LiveValue>> {
    let fields = harness.result_fields();
    let (values, validity, columns, mut output) = to_int64_host_output(fields, harness.rows);
    let mut diag = diagnostic();
    assert_eq!(harness.native.result_to_host(result, &mut output, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
    let observed = assert_to_int64_host_buffers(fields, harness.rows, &values, &validity, expected);
    drop(columns);
    observed
}

fn finish_to_int64_harness_after_early_context_release(mut harness: EqualityLiveHarness) {
    for (allocation, _) in harness.allocations.drain(..) {
        harness.cuda.free(harness.context_info.cuda_context, allocation);
    }
    harness.cuda.destroy_stream(harness.context_info.cuda_context, harness.producer_stream);
    if !harness.current_resource_observer.is_null() {
        assert_current_resource_sentinel_retired(harness.native.release_current_resource_observer(harness.current_resource_observer));
        harness.current_resource_observer = ptr::null_mut();
    }
    harness.native.release_context(harness.compatible_context);
    harness.compatible_context = ptr::null_mut();
    assert_eq!(harness.owner_calls.load(Ordering::Acquire), 1);
}

fn assert_to_int64_cuda_topology(harness: &EqualityLiveHarness, result: *mut CugeoGeometryCudfResult) {
    let stream = harness.cuda.create_stream(harness.context_info.cuda_context);
    let consumer = CugeoGeometryCudfCudaConsumer {
        device_ordinal: harness.context_info.device_ordinal,
        cuda_context: harness.context_info.cuda_context,
        consumer_stream: stream,
        context_identity: harness.context_info.context_identity,
        ..CugeoGeometryCudfCudaConsumer::new()
    };
    let mut view = CugeoGeometryCudfTableView {
        shape: 0,
        row_count: 0,
        column_count: 0,
        columns: ptr::null(),
        contract: CugeoGeometryCudfResultContractIdentity {
             algorithm: 0,
            result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        },
        ..CugeoGeometryCudfTableView::new()
    };
    let mut lease = ptr::null_mut();
    let mut diag = diagnostic();
    assert_eq!(harness.native.borrow_result_cuda(result, &consumer, &mut view, &mut lease, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert_eq!((view.row_count, view.column_count), (harness.rows as u64, 12));
    let columns = unsafe { std::slice::from_raw_parts(view.columns, 12) };
    for (ordinal, column) in columns.iter().enumerate() {
        assert_eq!(column.logical_type, TO_INT64_TYPES[ordinal]);
        assert_eq!(column.nullable, TO_INT64_NULLABLE[ordinal]);
        let width = if column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 { 8 } else { 1 };
        assert_eq!(column.values_bytes, (harness.rows * width) as u64);
        if harness.rows == 0 {
            assert!(column.values.is_null());
            assert!(column.validity.data.is_null());
            assert_eq!(column.validity.byte_length, 0);
        } else {
            assert!(!column.values.is_null());
        }
    }
    if harness.rows != 0 {
        assert_ne!(columns[2].values, harness.device_columns[2].values, "Int64 identity owns a copy of its input");
        assert_ne!(columns[3].values, harness.device_columns[3].values, "nullable Int64 identity owns a copy of its input");
        assert_eq!(harness.device_columns[3].validity.encoding, CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW);
        assert_eq!(harness.device_columns[3].validity.byte_length, harness.rows as u64);
        assert_ne!(
            columns[3].validity.data,
            harness.device_columns[3].validity.data,
            "nullable Int64 identity owns the packed libcudf validity bitmask",
        );
        assert_eq!(columns[3].validity.encoding, CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0);
        assert_eq!(columns[3].validity.byte_length, harness.rows.div_ceil(8) as u64);
        assert_eq!(columns[3].validity.bit_offset, 0);
        assert_ne!(columns[0].values, harness.device_columns[0].values, "Int32 cast owns a new value buffer");
        assert_ne!(columns[1].values, harness.device_columns[1].values, "nullable Int32 cast owns a new value buffer");
    }
    assert_eq!(harness.native.release_result_lease(lease, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
    harness.cuda.destroy_stream(harness.context_info.cuda_context, stream);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_to_int64_cast_identity_extrema_reuse_and_zero_rows() {
    let mut payload_results = Vec::new();
    for hidden in [false, true] {
        let (mut harness, expected) = to_int64_live_harness(3, hidden, true);
        let result = harness.execute();
        assert_to_int64_cuda_topology(&harness, result);
        let observed = assert_to_int64_host(&harness, result, &expected);
        assert_eq!(observed[1], observed[10], "shared cast output");
        assert_eq!(observed[7], observed[11], "shared nested IsNull output");
        harness.release_callers();
        harness.native.release_result(result);
        harness.finish();
        payload_results.push(observed);
    }
    assert_eq!(payload_results[0], payload_results[1], "hidden NULL payload is nonsemantic");
    let (mut zero, expected) = to_int64_live_harness(0, false, true);
    let result = zero.execute();
    assert_to_int64_cuda_topology(&zero, result);
    assert!(assert_to_int64_host(&zero, result, &expected).iter().all(Vec::is_empty));
    zero.native.release_result(result);
    zero.finish();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_to_int64_cuda_arrow_and_libcudf_survive_all_callers() {
    let (mut harness, expected) = to_int64_live_harness(3, true, true);
    let result = harness.execute();
    let stream = harness.cuda.create_stream(harness.context_info.cuda_context);
    let consumer = CugeoGeometryCudfCudaConsumer {
        device_ordinal: harness.context_info.device_ordinal,
        cuda_context: harness.context_info.cuda_context,
        consumer_stream: stream,
        context_identity: harness.context_info.context_identity,
        ..CugeoGeometryCudfCudaConsumer::new()
    };
    let mut view = CugeoGeometryCudfTableView {
        shape: 0,
        row_count: 0,
        column_count: 0,
        columns: ptr::null(),
        contract: CugeoGeometryCudfResultContractIdentity {
             algorithm: 0,
            result_contract: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            physical_program_seal: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        },
        ..CugeoGeometryCudfTableView::new()
    };
    let mut lease = ptr::null_mut();
    let mut diag = diagnostic();
    assert_eq!(harness.native.borrow_result_cuda(result, &consumer, &mut view, &mut lease, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
    let cuda_columns = unsafe { std::slice::from_raw_parts(view.columns, 12) };
    assert_ne!(cuda_columns[2].values, harness.device_columns[2].values);
    let retained_cast_values = cuda_columns[1].values;
    let retained_identity_values = cuda_columns[2].values;
    let retained_identity_validity = cuda_columns[3].validity.data;
    let mut schema = ArrowSchema::default();
    let mut device = ArrowDeviceArray::default();
    diag = diagnostic();
    assert_eq!(harness.native.export_result_arrow_device(result, &consumer, &mut schema, &mut device, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert_eq!((schema.n_children, device.array.n_children), (12, 12));
    let fields = harness.result_fields().to_vec();

    harness.release_callers();
    harness.native.release_result(result);
    harness.native.release_context(harness.context);
    harness.context = ptr::null_mut();
    let mut retained_cast = [0_i64; 3];
    let mut retained_identity = [0_i64; 3];
    let mut retained_identity_mask = [0xff_u8; 1];
    harness.cuda.copy_to_host_async(harness.context_info.cuda_context, stream, retained_cast.as_mut_ptr().cast(), retained_cast_values, 24);
    harness.cuda.copy_to_host_async(harness.context_info.cuda_context, stream, retained_identity.as_mut_ptr().cast(), retained_identity_values, 24);
    harness.cuda.copy_to_host_async(
        harness.context_info.cuda_context,
        stream,
        retained_identity_mask.as_mut_ptr().cast(),
        retained_identity_validity,
        retained_identity_mask.len(),
    );
    assert_eq!(harness.native.release_result_lease(lease, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
    // Row 1 is NULL; its hidden input payload is not part of the result.
    assert_eq!([retained_cast[0], retained_cast[2]], [i64::from(i32::MIN), i64::from(i32::MAX)]);
    assert_eq!(retained_identity, [i64::MIN, 0, i64::MAX]);
    assert_eq!(retained_identity_mask[0] & 0b111, 0b101);

    let (values, mut validity, mut columns, mut host) = to_int64_host_output(&fields, 3);
    for (index, column) in columns.iter_mut().enumerate() {
        column.validity = validity[index].as_mut_ptr();
        column.validity_bytes = validity[index].len() as u64;
    }
    diag = diagnostic();
    assert_eq!(harness.native.consume_arrow_device_with_cudf(&schema, &device, stream, &mut host, &mut diag), CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert_to_int64_host_buffers(&fields, 3, &values, &validity, &expected);
    drop(columns);
    if let Some(release) = device.array.release { unsafe { release(&mut device.array) }; }
    if let Some(release) = schema.release { unsafe { release(&mut schema) }; }
    harness.cuda.destroy_stream(harness.context_info.cuda_context, stream);
    finish_to_int64_harness_after_early_context_release(harness);
}

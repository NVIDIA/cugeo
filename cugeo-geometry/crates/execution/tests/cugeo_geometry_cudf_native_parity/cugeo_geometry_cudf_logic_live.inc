// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Debug)]
struct LogicLiveExpectedColumn {
    name: String,
    values: [Option<bool>; 3],
}

struct LogicLiveFixture {
    owned: CugeoGeometryCudfOwnedProgramDesc,
    expected: Vec<LogicLiveExpectedColumn>,
}

fn logic_not(value: Option<bool>) -> Option<bool> {
    value.map(|value| !value)
}

fn logic_and(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

fn logic_or(left: Option<bool>, right: Option<bool>) -> Option<bool> {
    match (left, right) {
        (Some(true), _) | (_, Some(true)) => Some(true),
        (Some(false), Some(false)) => Some(false),
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum LogicLiveOperand {
    NonNullableField,
    NullableField,
    NonNullableDerived,
    NullableDerived,
}

fn logic_live_schema() -> SchemaSnapshot {
    let fields = [
        ("certain", ValueType::boolean(false)),
        ("maybe", ValueType::boolean(true)),
        ("small", ValueType::int32(true)),
        ("large", ValueType::int64(false)),
        ("small-certain", ValueType::int32(false)),
        ("large-maybe", ValueType::int64(true)),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (name, value_type))| Field {
        id: FieldId((index + 1) as u32),
        name: name.into(),
        value_type,
    })
    .collect();
    SchemaSnapshot {
        version: "native-logic-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields,
            shape: Shape::Relation,
            row_domain: "logic-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    }
}

fn logic_live_operand(
    builder: &mut EngineBuilder<'_>,
    input: &cugeo_geometry_execution::engine::RelationHandle,
    kind: LogicLiveOperand,
) -> (
    cugeo_geometry_execution::engine::ExprHandle,
    [Option<bool>; 3],
) {
    match kind {
        LogicLiveOperand::NonNullableField | LogicLiveOperand::NullableField => {
            let id = if matches!(kind, LogicLiveOperand::NonNullableField) {
                1
            } else {
                2
            };
            let source = builder
                .source_field(input, FieldId(id))
                .expect("logic source field");
            (
                builder.field(&source).expect("logic field operand"),
                if matches!(kind, LogicLiveOperand::NonNullableField) {
                    [Some(false), Some(true), Some(true)]
                } else {
                    [Some(false), None, Some(true)]
                },
            )
        }
        LogicLiveOperand::NonNullableDerived => (
            builder
                .literal(&Literal::Boolean(true), &ValueType::boolean(false))
                .expect("logic non-null Boolean literal"),
            [Some(true); 3],
        ),
        LogicLiveOperand::NullableDerived => (
            builder
                .literal(&Literal::Null, &ValueType::boolean(true))
                .expect("logic nullable Boolean NULL literal"),
            [None; 3],
        ),
    }
}

fn logic_live_fixture() -> LogicLiveFixture {
    let schema = logic_live_schema();
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").expect("logic projection read");
    let mut outputs = Vec::<(String, cugeo_geometry_execution::engine::ExprHandle)>::new();
    let mut expected = Vec::<LogicLiveExpectedColumn>::new();
    let mut push = |name: String,
                    expression: cugeo_geometry_execution::engine::ExprHandle,
                    values: [Option<bool>; 3]| {
        outputs.push((name.clone(), expression));
        expected.push(LogicLiveExpectedColumn { name, values });
    };

    let classes = [
        LogicLiveOperand::NonNullableField,
        LogicLiveOperand::NullableField,
        LogicLiveOperand::NonNullableDerived,
        LogicLiveOperand::NullableDerived,
    ];

    // This is the exact canonical 36-cell record-origin/nullability matrix
    // of Boolean logic operands. Ordered operands remain distinct.
    for (index, kind) in classes.iter().copied().enumerate() {
        let (operand, operand_values) = logic_live_operand(&mut builder, &input, kind);
        let expression = builder
            .call(Operation::Not, &[&operand])
            .expect("bounded NOT");
        push(format!("not-{index}"), expression, operand_values.map(logic_not));
    }
    for (operation_name, operation) in [("and", Operation::And), ("or", Operation::Or)] {
        for (left_index, left_kind) in classes.iter().copied().enumerate() {
            for (right_index, right_kind) in classes.iter().copied().enumerate() {
                let (left, left_values) = logic_live_operand(&mut builder, &input, left_kind);
                let (right, right_values) =
                    logic_live_operand(&mut builder, &input, right_kind);
                let expression = builder
                    .call(operation, &[&left, &right])
                    .expect("bounded binary logic");
                push(
                    format!("{operation_name}-{left_index}-{right_index}"),
                    expression,
                    std::array::from_fn(|row| {
                        if operation == Operation::And {
                            logic_and(left_values[row], right_values[row])
                        } else {
                            logic_or(left_values[row], right_values[row])
                        }
                    }),
                );
            }
        }
    }

    // The final ten outputs are the same connected representative DAG as the
    // canonical logic fixture: primitive leaves, nesting, sharing, repeat projection,
    // and reversed ordered edges all execute in one graph.
    let (nullable_boolean, nullable_boolean_values) =
        logic_live_operand(&mut builder, &input, LogicLiveOperand::NullableField);
    let (certain_boolean, certain_boolean_values) =
        logic_live_operand(&mut builder, &input, LogicLiveOperand::NonNullableField);
    let source = |builder: &mut EngineBuilder<'_>, id, label| {
        let source = builder
            .source_field(&input, FieldId(id))
            .unwrap_or_else(|_| panic!("logic {label} source"));
        builder
            .field(&source)
            .unwrap_or_else(|_| panic!("logic {label} field"))
    };
    let nullable_small = source(&mut builder, 3, "nullable Int32");
    let large = source(&mut builder, 4, "Int64");
    let certain_small = source(&mut builder, 5, "non-null Int32");
    let nullable_large = source(&mut builder, 6, "nullable Int64");
    let boolean_true = builder
        .literal(&Literal::Boolean(true), &ValueType::boolean(false))
        .expect("logic Boolean true");
    let boolean_false = builder
        .literal(&Literal::Boolean(false), &ValueType::boolean(false))
        .expect("logic Boolean false");
    let small_literal = builder
        .literal(&Literal::Int32(i32::MIN), &ValueType::int32(false))
        .expect("logic Int32 literal");
    let large_literal = builder
        .literal(&Literal::Int64(i64::MAX), &ValueType::int64(false))
        .expect("logic Int64 literal");
    let other_small_literal = builder
        .literal(&Literal::Int32(i32::MAX), &ValueType::int32(false))
        .expect("logic second Int32 literal");
    let other_large_literal = builder
        .literal(&Literal::Int64(i64::MIN), &ValueType::int64(false))
        .expect("logic second Int64 literal");

    let is_null = builder
        .call(Operation::IsNull, &[&nullable_small])
        .expect("logic direct IsNull");
    let is_null_values = [Some(false), Some(true), Some(false)];
    let nullable_equal = builder
        .call(Operation::Equal, &[&nullable_small, &small_literal])
        .expect("logic direct nullable Equal");
    let nullable_equal_values = [Some(true), None, Some(false)];
    let certain_equal = builder
        .call(Operation::Equal, &[&large, &large_literal])
        .expect("logic direct non-null Equal");
    let certain_equal_values = [Some(false), Some(true), Some(false)];
    let boolean_equal = builder
        .call(Operation::Equal, &[&certain_boolean, &boolean_false])
        .expect("logic direct non-null Boolean Equal");
    let boolean_equal_values = certain_boolean_values.map(|value| value.map(|value| !value));
    let nullable_boolean_equal = builder
        .call(Operation::Equal, &[&nullable_boolean, &boolean_true])
        .expect("logic direct nullable Boolean Equal");
    let nullable_boolean_equal_values = nullable_boolean_values;
    let certain_small_equal = builder
        .call(Operation::Equal, &[&certain_small, &other_small_literal])
        .expect("logic direct non-null Int32 Equal");
    let certain_small_equal_values = [Some(true), Some(false), Some(true)];
    let nullable_large_equal = builder
        .call(Operation::Equal, &[&nullable_large, &other_large_literal])
        .expect("logic direct nullable Int64 Equal");
    let nullable_large_equal_values = [Some(true), None, Some(false)];
    let boolean_is_null = builder
        .call(Operation::IsNull, &[&nullable_boolean])
        .expect("logic direct Boolean IsNull");
    let boolean_is_null_values = [Some(false), Some(true), Some(false)];
    let large_is_null = builder
        .call(Operation::IsNull, &[&nullable_large])
        .expect("logic direct Int64 IsNull");
    let large_is_null_values = [Some(false), Some(true), Some(false)];
    let literal_is_null = builder
        .call(Operation::IsNull, &[&small_literal])
        .expect("logic direct literal IsNull");
    let literal_is_null_values = [Some(false); 3];
    let nested_not = builder
        .call(Operation::Not, &[&nullable_equal])
        .expect("logic nested NOT");
    let nested_not_values = nullable_equal_values.map(logic_not);
    let shared = builder
        .call(Operation::Or, &[&certain_equal, &is_null])
        .expect("logic shared OR");
    let shared_values = std::array::from_fn(|row| {
        logic_or(certain_equal_values[row], is_null_values[row])
    });
    let nested = builder
        .call(Operation::And, &[&shared, &nested_not])
        .expect("logic nested AND");
    let nested_values =
        std::array::from_fn(|row| logic_and(shared_values[row], nested_not_values[row]));
    let reversed = builder
        .call(Operation::Or, &[&nested_not, &shared])
        .expect("logic reversed OR");
    let reversed_values =
        std::array::from_fn(|row| logic_or(nested_not_values[row], shared_values[row]));
    let null_boolean = builder
        .literal(&Literal::Null, &ValueType::boolean(true))
        .expect("logic Boolean NULL");
    let null_and_field = builder
        .call(Operation::And, &[&null_boolean, &nullable_boolean])
        .expect("logic NULL AND field");
    let null_and_field_values = nullable_boolean_values.map(|value| logic_and(None, value));
    let equal_not = builder
        .call(Operation::Not, &[&boolean_equal])
        .expect("logic NOT Boolean Equal");
    let equal_not_values = boolean_equal_values.map(logic_not);
    let equal_and = builder
        .call(
            Operation::And,
            &[&certain_small_equal, &nullable_boolean_equal],
        )
        .expect("logic Int32/Boolean Equal AND");
    let equal_and_values = std::array::from_fn(|row| {
        logic_and(
            certain_small_equal_values[row],
            nullable_boolean_equal_values[row],
        )
    });
    let equal_or = builder
        .call(Operation::Or, &[&nullable_large_equal, &certain_equal])
        .expect("logic Int64 Equal OR");
    let equal_or_values = std::array::from_fn(|row| {
        logic_or(nullable_large_equal_values[row], certain_equal_values[row])
    });
    let is_null_chain = builder
        .call(Operation::And, &[&boolean_is_null, &large_is_null])
        .expect("logic IsNull AND");
    let is_null_chain_values = std::array::from_fn(|row| {
        logic_and(boolean_is_null_values[row], large_is_null_values[row])
    });
    let is_null_reversed = builder
        .call(Operation::Or, &[&literal_is_null, &boolean_is_null])
        .expect("logic reversed IsNull OR");
    let is_null_reversed_values = std::array::from_fn(|row| {
        logic_or(literal_is_null_values[row], boolean_is_null_values[row])
    });
    for (name, expression, values) in [
        ("shared-first", shared.clone(), shared_values),
        ("nested", nested, nested_values),
        ("reversed", reversed, reversed_values),
        ("null-and-field", null_and_field, null_and_field_values),
        ("equal-not", equal_not, equal_not_values),
        ("equal-and", equal_and, equal_and_values),
        ("equal-or", equal_or, equal_or_values),
        ("is-null-chain", is_null_chain, is_null_chain_values),
        (
            "is-null-reversed",
            is_null_reversed,
            is_null_reversed_values,
        ),
        ("shared-again", shared, shared_values),
    ] {
        push(name.into(), expression, values);
    }
    assert_eq!(outputs.len(), 46);

    let projected = builder
        .project(
            &input,
            &outputs
                .iter()
                .map(|(name, expression)| (name.as_str(), expression))
                .collect::<Vec<_>>(),
        )
        .expect("logic projection");
    let plan = match builder.bind(&projected).expect("bind logic projection") {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("logic projection did not bind: {other:#?}"),
    };
    let capability_limits = CapabilityLimits::default();
    let contract_target = ContractTarget::default();
    let implementation = projection_implementation(capability_limits).unwrap();
    let program = lower_with_options(
        &plan,
        &implementation,
        contract_target,
        PhysicalLimits::default(),
        capability_limits,
    )
    .unwrap();
    let owned = cugeo_geometry_execution::planning::physical::select::select_stage_program(&plan, &program, cugeo_geometry_execution::planning::physical::select::SelectOptions::default(), CugeoGeometryCudfDigest256 { bytes: [9; 32] })
    .unwrap();
    LogicLiveFixture { owned, expected }
}

fn logic_live_input(rows: usize, hidden_null_payload: bool) -> CugeoGeometryCudfOwnedInputDesc {
    assert!(rows <= 3);
    let schema = logic_live_schema();
    let domain = Arc::new(RowDomain::try_new("logic-projection-rows", rows as u64).unwrap());
    let nullable = || HostValidity::bytes(Arc::<[u8]>::from([1_u8, 0, 1][..rows].to_vec()));
    let columns = vec![
        BoundColumn::try_new_host(
            domain.clone(),
            ValueType::boolean(false),
            HostColumnValues::Boolean(Arc::from([0_u8, 1, 1][..rows].to_vec())),
            HostValidity::AllValid,
        )
        .unwrap(),
        BoundColumn::try_new_host(
            domain.clone(),
            ValueType::boolean(true),
            HostColumnValues::Boolean(Arc::from(
                [0_u8, u8::from(hidden_null_payload), 1][..rows].to_vec(),
            )),
            nullable(),
        )
        .unwrap(),
        BoundColumn::try_new_host(
            domain.clone(),
            ValueType::int32(true),
            HostColumnValues::Int32(Arc::from(
                [
                    i32::MIN,
                    if hidden_null_payload { i32::MAX } else { 0 },
                    i32::MAX,
                ][..rows]
                    .to_vec(),
            )),
            nullable(),
        )
        .unwrap(),
        BoundColumn::try_new_host(
            domain.clone(),
            ValueType::int64(false),
            HostColumnValues::Int64(Arc::from(
                [i64::MIN, i64::MAX, i64::MIN + 17][..rows].to_vec(),
            )),
            HostValidity::AllValid,
        )
        .unwrap(),
        BoundColumn::try_new_host(
            domain.clone(),
            ValueType::int32(false),
            HostColumnValues::Int32(Arc::from([i32::MAX, i32::MIN, i32::MAX][..rows].to_vec())),
            HostValidity::AllValid,
        )
        .unwrap(),
        BoundColumn::try_new_host(
            domain.clone(),
            ValueType::int64(true),
            HostColumnValues::Int64(Arc::from(
                [
                    i64::MIN,
                    if hidden_null_payload { i64::MAX } else { 0 },
                    i64::MAX,
                ][..rows]
                    .to_vec(),
            )),
            nullable(),
        )
        .unwrap(),
    ];
    let entries = schema.inputs[0]
        .fields
        .iter()
        .cloned()
        .zip(columns)
        .collect();
    let table = BoundTable::try_new(InputId::try_new("input").unwrap(), domain, entries).unwrap();
    let input = BoundInput::try_new(table, vec![]).unwrap();
    CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap()
}

fn logic_truth_cells(value: impl Fn(usize, usize) -> Option<bool>) -> Vec<Option<bool>> {
    let truth_classes = [2, 0, 3];
    let mut cells = truth_classes
        .iter()
        .map(|&operand| value(operand, 0))
        .collect::<Vec<_>>();
    for base in [4, 20] {
        for &left in &truth_classes {
            for &right in &truth_classes {
                cells.push(value(base + left * 4 + right, 0));
            }
        }
    }
    cells
}

fn expected_logic_truth_cells() -> Vec<Option<bool>> {
    vec![
        Some(false),
        Some(true),
        None,
        Some(true),
        Some(false),
        None,
        Some(false),
        Some(false),
        Some(false),
        None,
        Some(false),
        None,
        Some(true),
        Some(true),
        Some(true),
        Some(true),
        Some(false),
        None,
        Some(true),
        None,
        None,
    ]
}

#[test]
fn boolean_logic_live_fixture_has_the_exact_record_shape() {
    let fixture = logic_live_fixture();
    assert_eq!(
        fixture.owned.stages().iter().map(|stage| stage.implementation).collect::<Vec<_>>(),
        [cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_READ, cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_RESULT]
    );
    assert_eq!(fixture.owned.operations().len(), 172);
    let result = fixture.owned.boundaries().last().unwrap();
    assert_eq!(result.field_count, 46);
    assert_eq!(fixture.expected.len(), 46);
    assert_eq!(
        logic_truth_cells(|column, row| fixture.expected[column].values[row]),
        expected_logic_truth_cells(),
    );
    assert!(fixture
        .owned
        .operations()
        .iter()
        .any(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL));
}

fn logic_live_harness_observed(
    rows: usize,
    hidden_null_payload: bool,
    observe_current_resource: bool,
) -> (EqualityLiveHarness, Vec<LogicLiveExpectedColumn>) {
    let fixture = logic_live_fixture();
    let LogicLiveFixture { owned, expected } = fixture;
    let harness = EqualityLiveHarness::new_with_program_and_current_resource_observer_and_input(
        rows,
        observe_current_resource,
        logic_live_input(rows, hidden_null_payload),
        owned,
    );
    (harness, expected)
}

fn logic_live_harness(
    rows: usize,
    hidden_null_payload: bool,
) -> (EqualityLiveHarness, Vec<LogicLiveExpectedColumn>) {
    logic_live_harness_observed(
        rows,
        hidden_null_payload,
        true,
    )
}

fn assert_logic_host(
    harness: &EqualityLiveHarness,
    result: *mut CugeoGeometryCudfResult,
    expected: &[LogicLiveExpectedColumn],
) -> Vec<Vec<Option<bool>>> {
    let fields = harness.result_fields();
    assert_eq!(fields.len(), expected.len());
    let mut values = vec![vec![0xa5_u8; harness.rows]; fields.len()];
    let mut validity = vec![vec![0xa5_u8; harness.rows]; fields.len()];
    let mut columns = fields
        .iter()
        .enumerate()
        .map(|(index, field)| CugeoGeometryCudfMutableHostColumnDesc {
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
            row_count: harness.rows as u64,
            values: if harness.rows == 0 {
                ptr::null_mut()
            } else {
                values[index].as_mut_ptr().cast()
            },
            values_bytes: harness.rows as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: if field.nullable == 0 || harness.rows == 0 {
                ptr::null_mut()
            } else {
                validity[index].as_mut_ptr()
            },
            validity_bytes: if field.nullable == 0 {
                0
            } else {
                harness.rows as u64
            },
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        })
        .collect::<Vec<_>>();
    let mut output = CugeoGeometryCudfMutableHostTableDesc {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        row_count: harness.rows as u64,
        column_count: columns.len() as u64,
        columns: columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    let mut diag = diagnostic();
    assert_eq!(
        harness
            .native
            .result_to_host(result, &mut output, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    let mut observed = Vec::with_capacity(expected.len());
    for (ordinal, expected_column) in expected.iter().enumerate() {
        let actual_name = unsafe {
            std::slice::from_raw_parts(
                fields[ordinal].name.data,
                fields[ordinal].name.size as usize,
            )
        };
        assert_eq!(actual_name, expected_column.name.as_bytes());
        assert_eq!(fields[ordinal].logical_type, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
        assert_eq!(fields[ordinal].layout, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
        let mut actual = Vec::with_capacity(harness.rows);
        for row in 0..harness.rows {
            let expected_value = expected_column.values[row];
            let valid = fields[ordinal].nullable == 0 || validity[ordinal][row] != 0;
            assert_eq!(
                valid,
                expected_value.is_some(),
                "{} row {row}",
                expected_column.name
            );
            if let Some(expected_value) = expected_value {
                assert_eq!(
                    values[ordinal][row],
                    u8::from(expected_value),
                    "{} row {row}",
                    expected_column.name
                );
            }
            actual.push(valid.then(|| values[ordinal][row] != 0));
        }
        observed.push(actual);
    }
    observed
}

type LogicHostOutput = (
    Vec<Vec<u8>>,
    Vec<Vec<u8>>,
    Vec<CugeoGeometryCudfMutableHostColumnDesc>,
    CugeoGeometryCudfMutableHostTableDesc,
);

fn logic_host_output(fields: &[CugeoGeometryCudfProgramField], rows: usize) -> LogicHostOutput {
    let mut values = vec![vec![0xa5_u8; rows]; fields.len()];
    let mut validity = vec![vec![0xa5_u8; rows]; fields.len()];
    let mut columns = fields
        .iter()
        .enumerate()
        .map(|(index, field)| CugeoGeometryCudfMutableHostColumnDesc {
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
            values: if rows == 0 {
                ptr::null_mut()
            } else {
                values[index].as_mut_ptr().cast()
            },
            values_bytes: rows as u64,
            text_offsets: ptr::null_mut(),
            text_offsets_bytes: 0,
            text_chars: ptr::null_mut(),
            text_chars_bytes: 0,
            validity: if rows == 0 {
                ptr::null_mut()
            } else {
                validity[index].as_mut_ptr()
            },
            validity_bytes: rows as u64,
            ..CugeoGeometryCudfMutableHostColumnDesc::new()
        })
        .collect::<Vec<_>>();
    let output = CugeoGeometryCudfMutableHostTableDesc {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        row_count: rows as u64,
        column_count: columns.len() as u64,
        columns: columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    (values, validity, columns, output)
}

fn finish_logic_harness_after_early_context_release(mut harness: EqualityLiveHarness) {
    for (allocation, _) in harness.allocations.drain(..) {
        harness
            .cuda
            .free(harness.context_info.cuda_context, allocation);
    }
    harness
        .cuda
        .destroy_stream(harness.context_info.cuda_context, harness.producer_stream);
    if !harness.current_resource_observer.is_null() {
        assert_current_resource_sentinel_retired(
            harness
                .native
                .release_current_resource_observer(harness.current_resource_observer),
        );
        harness.current_resource_observer = ptr::null_mut();
    }
    harness.native.release_context(harness.compatible_context);
    harness.compatible_context = ptr::null_mut();
    assert_eq!(harness.owner_calls.load(Ordering::Acquire), 1);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_boolean_logic_truth_tables_nested_reuse_and_zero_rows() {
    let mut payload_results = Vec::new();
    for hidden_null_payload in [false, true] {
        let (mut harness, expected) = logic_live_harness(3, hidden_null_payload);
        let result = harness.execute();
        harness.release_callers();
        let observed = assert_logic_host(&harness, result, &expected);
        assert_eq!(
            logic_truth_cells(|column, row| observed[column][row]),
            expected_logic_truth_cells(),
        );
        assert_eq!(observed[36], observed[45], "repeated shared root");
        harness.native.release_result(result);
        harness.finish();
        payload_results.push(observed);
    }
    assert_eq!(
        payload_results[0], payload_results[1],
        "hidden NULL payload is nonsemantic"
    );

    let (mut zero, expected) = logic_live_harness(0, false);
    let result = zero.execute();
    assert!(assert_logic_host(&zero, result, &expected)
        .iter()
        .all(Vec::is_empty));
    zero.native.release_result(result);
    zero.finish();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run by the cugeo-geometry-cudf ctests (run_rust_public_dso_test.py)"]
fn native_live_boolean_logic_cuda_arrow_and_libcudf_survive_all_callers() {
    let (mut harness, expected) = logic_live_harness(3, true);
    let result = harness.execute();
    let stream = harness
        .cuda
        .create_stream(harness.context_info.cuda_context);
    let consumer = CugeoGeometryCudfCudaConsumer {
        device_ordinal: harness.context_info.device_ordinal,
        cuda_context: harness.context_info.cuda_context,
        consumer_stream: stream,
        context_identity: harness.context_info.context_identity,
        ..CugeoGeometryCudfCudaConsumer::new()
    };
    let mut cuda_view = CugeoGeometryCudfTableView {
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
    assert_eq!(
        harness
            .native
            .borrow_result_cuda(result, &consumer, &mut cuda_view, &mut lease, &mut diag,),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!((cuda_view.row_count, cuda_view.column_count), (3, 46));
    let cuda_columns = unsafe { std::slice::from_raw_parts(cuda_view.columns, 46) };
    assert_ne!(cuda_columns[6].values, cuda_columns[12].values);
    assert_ne!(cuda_columns[22].values, cuda_columns[28].values);
    let retained_shared_values = cuda_columns[36].values;
    let mut schema = ArrowSchema::default();
    let mut device = ArrowDeviceArray::default();
    diag = diagnostic();
    assert_eq!(
        harness.native.export_result_arrow_device(
            result,
            &consumer,
            &mut schema,
            &mut device,
            &mut diag,
        ),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!((schema.n_children, device.array.n_children), (46, 46));
    let fields = harness.result_fields().to_vec();
    let array_children = unsafe { std::slice::from_raw_parts(device.array.children, 46) };
    let shared_first = unsafe { std::slice::from_raw_parts((*array_children[36]).buffers, 2) };
    let shared_again = unsafe { std::slice::from_raw_parts((*array_children[45]).buffers, 2) };
    assert!(!shared_first[1].is_null());
    assert!(!shared_again[1].is_null());
    for (left, right) in [(6, 12), (22, 28)] {
        let left = unsafe { std::slice::from_raw_parts((*array_children[left]).buffers, 2) };
        let right = unsafe { std::slice::from_raw_parts((*array_children[right]).buffers, 2) };
        assert_ne!(left[1], right[1], "ordered provenance must not commute");
    }

    harness.release_callers();
    harness.native.release_result(result);
    harness.native.release_context(harness.context);
    harness.context = ptr::null_mut();
    let mut retained_shared = [0xff_u8; 3];
    harness.cuda.copy_to_host_async(
        harness.context_info.cuda_context,
        stream,
        retained_shared.as_mut_ptr().cast(),
        retained_shared_values,
        retained_shared.len(),
    );
    diag = diagnostic();
    assert_eq!(
        harness.native.release_result_lease(lease, &mut diag),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    assert_eq!(retained_shared, [0, 1, 0]);
    let (values, validity, columns, mut host) = logic_host_output(&fields, 3);
    diag = diagnostic();
    assert_eq!(
        harness
            .native
            .consume_arrow_device_with_cudf(&schema, &device, stream, &mut host, &mut diag,),
        CUGEO_GEOMETRY_CUDF_SUCCESS
    );
    for (ordinal, expected_column) in expected.iter().enumerate() {
        for row in 0..3 {
            let expected_value = expected_column.values[row];
            let valid = fields[ordinal].nullable == 0 || validity[ordinal][row] != 0;
            assert_eq!(valid, expected_value.is_some());
            if let Some(expected_value) = expected_value {
                assert_eq!(values[ordinal][row], u8::from(expected_value));
            }
        }
    }
    drop(columns);
    if let Some(release) = device.array.release {
        unsafe { release(&mut device.array) };
    }
    if let Some(release) = schema.release {
        unsafe { release(&mut schema) };
    }
    harness
        .cuda
        .destroy_stream(harness.context_info.cuda_context, stream);
    finish_logic_harness_after_early_context_release(harness);
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EqualityLiveType {
    Boolean,
    Int32,
    Int64,
}

impl EqualityLiveType {
    fn value_type(self, nullable: bool) -> ValueType {
        match self {
            Self::Boolean => ValueType::boolean(nullable),
            Self::Int32 => ValueType::int32(nullable),
            Self::Int64 => ValueType::int64(nullable),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EqualityLiveOperandKind {
    NonNullableField,
    NullableField,
    NonNullableLiteral,
    NullableNullLiteral,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EqualityLiveOperand {
    Field { ordinal: usize, nullable: bool },
    Literal { value: i64 },
    NullLiteral,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct EqualityLiveExpected {
    kind: EqualityLiveType,
    left: EqualityLiveOperand,
    right: EqualityLiveOperand,
}

struct EqualityLiveFixture {
    owned: CugeoGeometryCudfOwnedProgramDesc,
    expected: Vec<EqualityLiveExpected>,
}

type EqualityProfilerCall = unsafe extern "C" fn() -> i32;

struct EqualityProfiler {
    _library: Library,
    start: EqualityProfilerCall,
    stop: EqualityProfilerCall,
}

impl EqualityProfiler {
    fn load() -> Self {
        let path = env::var_os("CUGEO_GEOMETRY_CUDF_CUDART_LIBRARY")
            .unwrap_or_else(|| "libcudart.so.13".into());
        // SAFETY: the profile lane supplies the CUDA runtime used by the exact
        // native image, and the retained library outlives both copied symbols.
        let library = unsafe { Library::new(&path) }
            .unwrap_or_else(|error| panic!("failed to load CUDA profiler API: {error}"));
        // SAFETY: these CUDA Runtime profiler functions have a stable no-arg C
        // signature and the retained library keeps both symbols live.
        let start = *unsafe { library.get::<EqualityProfilerCall>(b"cudaProfilerStart\0") }
            .expect("CUDA runtime is missing cudaProfilerStart");
        // SAFETY: same lifetime and signature argument as `start`.
        let stop = *unsafe { library.get::<EqualityProfilerCall>(b"cudaProfilerStop\0") }
            .expect("CUDA runtime is missing cudaProfilerStop");
        Self {
            _library: library,
            start,
            stop,
        }
    }

    fn start(&self) {
        // SAFETY: this is the process-global CUDA profiler range API.
        let status = unsafe { (self.start)() };
        assert_eq!(status, 0, "cudaProfilerStart failed with {status}");
    }

    fn stop(&self) {
        // SAFETY: paired with a successful `start` in the same test thread.
        let status = unsafe { (self.stop)() };
        assert_eq!(status, 0, "cudaProfilerStop failed with {status}");
    }
}

fn equality_live_alias(ordinal: usize) -> String {
    let (name, local) = if ordinal < 16 {
        ("boolean", ordinal)
    } else if ordinal < 32 {
        ("int32", ordinal - 16)
    } else {
        ("int64", ordinal - 32)
    };
    format!("{name}-{}-{}", local / 4, local % 4)
}

fn equality_live_schema() -> SchemaSnapshot {
    let fields = [
        ("boolean", ValueType::boolean(false)),
        ("nullable-boolean", ValueType::boolean(true)),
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
    .collect();
    SchemaSnapshot {
        version: "native-equal-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields,
            shape: Shape::Relation,
            row_domain: "equal-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    }
}

fn equality_live_fixture(repeated_exact_expression: bool) -> EqualityLiveFixture {
    let schema = equality_live_schema();
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").expect("Equal projection read");
    let mut boolean_literal = 0usize;
    let mut int32_literal = 0usize;
    let mut int64_literal = 0usize;
    let mut outputs: Vec<(String, cugeo_geometry_execution::engine::ExprHandle)> = Vec::new();
    let mut expected = Vec::new();

    for (kind, operands) in [
        (
            EqualityLiveType::Boolean,
            &[
                EqualityLiveOperandKind::NonNullableField,
                EqualityLiveOperandKind::NullableField,
                EqualityLiveOperandKind::NonNullableLiteral,
                EqualityLiveOperandKind::NullableNullLiteral,
            ][..],
        ),
        (
            EqualityLiveType::Int32,
            &[
                EqualityLiveOperandKind::NonNullableField,
                EqualityLiveOperandKind::NullableField,
                EqualityLiveOperandKind::NonNullableLiteral,
                EqualityLiveOperandKind::NullableNullLiteral,
            ][..],
        ),
        (
            EqualityLiveType::Int64,
            &[
                EqualityLiveOperandKind::NonNullableField,
                EqualityLiveOperandKind::NullableField,
                EqualityLiveOperandKind::NonNullableLiteral,
                EqualityLiveOperandKind::NullableNullLiteral,
            ][..],
        ),
    ] {
        let type_name = match kind {
            EqualityLiveType::Boolean => "boolean",
            EqualityLiveType::Int32 => "int32",
            EqualityLiveType::Int64 => "int64",
        };
        for (left_index, left_kind) in operands.iter().copied().enumerate() {
            for (right_index, right_kind) in operands.iter().copied().enumerate() {
                // Zero-based output slot 9 (`boolean-2-1`) deliberately
                // projects the exact Equal handle already used by slot 1
                // (`boolean-0-1`). Lowering keeps both projected provenance
                // occurrences while runtime exact-key reuse shares data+mask.
                if repeated_exact_expression
                    && kind == EqualityLiveType::Boolean
                    && left_index == 2
                    && right_index == 1
                {
                    // The omitted recipe would have consumed its left Boolean
                    // literal. Preserve that cursor advance so every later
                    // recipe remains byte-for-byte identical to the full
                    // fixture; only this projected occurrence is different.
                    boolean_literal += 1;
                    outputs.push((
                        format!("{type_name}-{left_index}-{right_index}"),
                        outputs[1].1.clone(),
                    ));
                    expected.push(expected[1]);
                    continue;
                }
                let mut operand = |operand_kind: EqualityLiveOperandKind| match operand_kind {
                    EqualityLiveOperandKind::NonNullableField
                    | EqualityLiveOperandKind::NullableField => {
                        let base = match kind {
                            EqualityLiveType::Boolean => 1,
                            EqualityLiveType::Int32 => 3,
                            EqualityLiveType::Int64 => 5,
                        };
                        let nullable =
                            matches!(operand_kind, EqualityLiveOperandKind::NullableField);
                        let ordinal = base - 1 + usize::from(nullable);
                        let source = builder
                            .source_field(&input, FieldId((ordinal + 1) as u32))
                            .expect("Equal source field");
                        (
                            builder.field(&source).expect("Equal field operand"),
                            EqualityLiveOperand::Field { ordinal, nullable },
                        )
                    }
                    EqualityLiveOperandKind::NonNullableLiteral => {
                        let (literal, value) = match kind {
                            EqualityLiveType::Boolean => {
                                let values = [false, true];
                                let value = values[boolean_literal % values.len()];
                                boolean_literal += 1;
                                (Literal::Boolean(value), i64::from(value))
                            }
                            EqualityLiveType::Int32 => {
                                let values = [i32::MIN, i32::MAX];
                                let value = values[int32_literal % values.len()];
                                int32_literal += 1;
                                (Literal::Int32(value), i64::from(value))
                            }
                            EqualityLiveType::Int64 => {
                                let values = [i64::MIN, i64::MAX, i64::MIN + 17];
                                let value = values[int64_literal % values.len()];
                                int64_literal += 1;
                                (Literal::Int64(value), value)
                            }
                        };
                        (
                            builder
                                .literal(&literal, &kind.value_type(false))
                                .expect("Equal literal operand"),
                            EqualityLiveOperand::Literal { value },
                        )
                    }
                    EqualityLiveOperandKind::NullableNullLiteral => {
                        (
                            builder
                                .literal(&Literal::Null, &kind.value_type(true))
                                .expect("Equal nullable NULL literal"),
                            EqualityLiveOperand::NullLiteral,
                        )
                    }
                };
                let (left_expression, left) = operand(left_kind);
                let (right_expression, right) = operand(right_kind);
                let equal = builder
                    .call(Operation::Equal, &[&left_expression, &right_expression])
                    .expect("Equal scalar call");
                outputs.push((format!("{type_name}-{left_index}-{right_index}"), equal));
                expected.push(EqualityLiveExpected { kind, left, right });
            }
        }
    }
    assert_eq!(outputs.len(), 48, "complete fixed-width Equal contract inventory");
    let projected = builder
        .project(
            &input,
            &outputs
                .iter()
                .map(|(name, expression)| (name.as_str(), expression))
                .collect::<Vec<_>>(),
        )
        .expect("Equal projection");
    let plan = match builder.bind(&projected).expect("bind Equal projection") {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("Equal projection did not bind: {other:#?}"),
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
    EqualityLiveFixture { owned, expected }
}

fn equality_live_input(rows: usize, hidden_null_payload: bool) -> CugeoGeometryCudfOwnedInputDesc {
    assert!(rows <= 3);
    let schema = equality_live_schema();
    let domain = Arc::new(RowDomain::try_new("equal-projection-rows", rows as u64).unwrap());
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
            ValueType::int32(false),
            HostColumnValues::Int32(Arc::from([i32::MIN, i32::MAX, 7][..rows].to_vec())),
            HostValidity::AllValid,
        )
        .unwrap(),
        BoundColumn::try_new_host(
            domain.clone(),
            ValueType::int32(true),
            HostColumnValues::Int32(Arc::from([i32::MIN, 0, i32::MAX][..rows].to_vec())),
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
            ValueType::int64(true),
            HostColumnValues::Int64(Arc::from(
                [i64::MIN + 17, i64::MIN, i64::MAX][..rows].to_vec(),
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

fn assert_equality_live_fixture_records(fixture: &EqualityLiveFixture) {
    assert_eq!(
        fixture.owned.stages().iter().map(|stage| stage.implementation).collect::<Vec<_>>(),
        [cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_READ, cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_IMPL_RESULT]
    );
    assert_eq!(fixture.owned.operations().len(), 147);
    assert_eq!(fixture.expected.len(), 48);
    assert_eq!(
        fixture
            .owned
            .operations()
            .iter()
            .filter(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL)
            .count(),
        48
    );
    let boundary = fixture.owned.boundaries().last().unwrap();
    assert_eq!(boundary.field_count, 48);
    let fields = &fixture.owned.fields()
        [boundary.field_offset as usize..][..boundary.field_count as usize];
    for (ordinal, field) in fields.iter().enumerate() {
        let name = unsafe { std::slice::from_raw_parts(field.name.data, field.name.size as usize) };
        assert_eq!(name, equality_live_alias(ordinal).as_bytes());
        assert_eq!(field.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
        let expected = fixture.expected[ordinal];
        let nullable = [expected.left, expected.right]
            .into_iter()
            .any(|operand| {
                matches!(
                    operand,
                    EqualityLiveOperand::Field { nullable: true, .. }
                        | EqualityLiveOperand::NullLiteral
                )
            });
        assert_eq!(field.nullable, u32::from(nullable));
        assert_eq!(field.layout, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
    }
}

#[test]
fn equality_live_fixture_has_the_exact_record_shape() {
    let fixture = equality_live_fixture(false);
    assert_equality_live_fixture_records(&fixture);
}

fn assert_equality_no_live_memory_residue(
    actual: &CugeoGeometryCudfTestContextMemoryTelemetry,
    baseline: &CugeoGeometryCudfTestContextMemoryTelemetry,
) {
    assert_eq!(actual.admitted_device_bytes, baseline.admitted_device_bytes);
    assert_eq!(actual.available_device_bytes, baseline.available_device_bytes);
    assert_eq!(actual.live_queries, baseline.live_queries);
    assert_eq!(actual.live_input_reservations, baseline.live_input_reservations);
    assert_eq!(
        actual.unique_external_input_allocations,
        baseline.unique_external_input_allocations
    );
    assert_eq!(actual.live_result_reservations, baseline.live_result_reservations);
    assert_eq!(actual.live_export_reservations, baseline.live_export_reservations);
    assert_eq!(
        actual.live_export_resource_adaptors,
        baseline.live_export_resource_adaptors
    );
    for (actual, baseline) in actual.categories.iter().zip(baseline.categories.iter()) {
        assert_eq!(actual.live, baseline.live);
    }
}

fn equality_live_operand_value(
    operand: EqualityLiveOperand,
    kind: EqualityLiveType,
    row: usize,
) -> Option<i64> {
    match operand {
        EqualityLiveOperand::Literal { value } => Some(value),
        EqualityLiveOperand::NullLiteral => None,
        EqualityLiveOperand::Field { ordinal, nullable } => {
            if nullable && row == 1 {
                return None;
            }
            Some(match (kind, ordinal) {
                (EqualityLiveType::Boolean, 0) => [0, 1, 1][row],
                (EqualityLiveType::Boolean, 1) => [0, 0, 1][row],
                (EqualityLiveType::Int32, 2) => [i64::from(i32::MIN), i64::from(i32::MAX), 7][row],
                (EqualityLiveType::Int32, 3) => [i64::from(i32::MIN), 0, i64::from(i32::MAX)][row],
                (EqualityLiveType::Int64, 4) => [i64::MIN, i64::MAX, i64::MIN + 17][row],
                (EqualityLiveType::Int64, 5) => [i64::MIN + 17, i64::MIN, i64::MAX][row],
                _ => panic!("invalid equality field/type pairing"),
            })
        }
    }
}

/// Every projected Equal column owns its buffers: no two result columns alias
/// values or validity, whether or not their normalized recipes are equal.
fn assert_equality_live_columns_do_not_alias(columns: &[CugeoGeometryCudfColumnView]) {
    let values = columns
        .iter()
        .map(|column| column.values as usize)
        .collect::<BTreeSet<_>>();
    assert_eq!(values.len(), columns.len(), "projected Equal values alias");
    let masks = columns
        .iter()
        .filter_map(|column| (!column.validity.data.is_null()).then_some(column.validity.data))
        .collect::<Vec<_>>();
    let unique_masks = masks.iter().map(|mask| *mask as usize).collect::<BTreeSet<_>>();
    assert_eq!(unique_masks.len(), masks.len(), "projected Equal validity aliases");
}

struct EqualityLiveHarness {
    native: NativeApi,
    cuda: CudaDriver,
    context: *mut CugeoGeometryCudfContext,
    compatible_context: *mut CugeoGeometryCudfContext,
    context_info: CugeoGeometryCudfContextInfo,
    current_resource_observer: *mut c_void,
    program_owner: CugeoGeometryCudfOwnedProgramDesc,
    equality_expected: Option<Vec<EqualityLiveExpected>>,
    program: *mut CugeoGeometryCudfProgram,
    program_info: CugeoGeometryCudfProgramInfo,
    input_owner: CugeoGeometryCudfOwnedInputDesc,
    cuda_accesses: Vec<CugeoGeometryCudfCudaAccess>,
    device_columns: Vec<CugeoGeometryCudfColumnDesc>,
    allocations: Vec<(u64, usize)>,
    owner_calls: Box<AtomicUsize>,
    table: *mut CugeoGeometryCudfTable,
    producer_stream: usize,
    rows: usize,
    repeated_exact_expression: bool,
    nonce: u64,
}

impl EqualityLiveHarness {
    fn new(rows: usize) -> Self {
        Self::new_variant(rows, false)
    }

    fn new_variant(rows: usize, repeated_exact_expression: bool) -> Self {
        Self::new_variant_with_current_resource_observer(rows, repeated_exact_expression, true)
    }

    fn new_profiled_without_current_resource_observer(rows: usize) -> Self {
        // The observer's retirement performs a test-only 4096-byte D2H sentinel
        // read after the frozen result export. Ordinary equality live tests use
        // the identical execute path with the observer enabled; this one
        // profiler fixture omits it so every captured post-range D2H byte is
        // attributable to the 48-column result graph. This trace makes no
        // current-resource-isolation claim.
        Self::new_variant_with_current_resource_observer(rows, false, false)
    }

    fn new_variant_with_current_resource_observer(
        rows: usize,
        repeated_exact_expression: bool,
        observe_current_resource: bool,
    ) -> Self {
        Self::new_variant_with_current_resource_observer_and_hidden_null_payload(
            rows,
            repeated_exact_expression,
            observe_current_resource,
            false,
        )
    }

    fn new_variant_with_current_resource_observer_and_hidden_null_payload(
        rows: usize,
        repeated_exact_expression: bool,
        observe_current_resource: bool,
        hidden_null_payload: bool,
    ) -> Self {
        Self::new_variant_with_current_resource_observer_and_input(
            rows,
            repeated_exact_expression,
            observe_current_resource,
            equality_live_input(rows, hidden_null_payload),
        )
    }

    fn new_variant_with_current_resource_observer_and_input(
        rows: usize,
        repeated_exact_expression: bool,
        observe_current_resource: bool,
        input_owner: CugeoGeometryCudfOwnedInputDesc,
    ) -> Self {
        let fixture = equality_live_fixture(repeated_exact_expression);
        assert_equality_live_fixture_records(&fixture);
        let EqualityLiveFixture { owned, expected } = fixture;
        // Projection lowering preserves a distinct output occurrence for the
        // repeated handle, so both variants carry the same 147 stages and 48
        // scalar-call provenance records. The result has 48 output mappings
        // and distinct field IDs; runtime pointers distinguish the repeat
        // variant's 47 physical materializations from the full graph's 48.
        let mut harness = Self::new_with_program_and_current_resource_observer_and_input(
            rows,
            observe_current_resource,
            input_owner,
            owned,
        );
        harness.repeated_exact_expression = repeated_exact_expression;
        harness.equality_expected = Some(expected);
        harness
    }

    fn new_with_program_and_current_resource_observer_and_input(
        rows: usize,
        observe_current_resource: bool,
        input_owner: CugeoGeometryCudfOwnedInputDesc,
        program_owner: CugeoGeometryCudfOwnedProgramDesc,
    ) -> Self {
        const MIB: u64 = 1024 * 1024;
        let native = NativeApi::load();
        let sdk = sdk_identity(&native);
        let mut build = CugeoGeometryCudfBuildIdentityInfo {
            component_count: 0,
            components: ptr::null(),
            complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            ..CugeoGeometryCudfBuildIdentityInfo::new()
        };
        let mut diag = diagnostic();
        assert_eq!(
            native.get_build_identity(&mut build, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        let (provider, profile) = (sdk.provider.as_slice(), sdk.profile.as_slice());
        let context_desc = CugeoGeometryCudfContextDesc {
            device_ordinal: 0,
            pinned_host_policy: CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE,
            process_id: u64::from(std::process::id()),
            maximum_rows: 3,
            input_device_bytes: MIB,
            spatial_device_bytes: MIB,
            relational_device_bytes: 8 * MIB,
            export_device_bytes: MIB,
            composite_device_bytes: 11 * MIB + 16,
            pinned_host_bytes: 0,
            device_memory_limit_bytes: 0,
            spatial_provider: CugeoGeometryCudfBytes {
                data: provider.as_ptr(),
                size: provider.len() as u64,
            },
            spatial_profile: CugeoGeometryCudfBytes {
                data: profile.as_ptr(),
                size: profile.len() as u64,
            },
            spatial_qualification_digest: sdk.qualification,
            complete_backend_digest: build.complete_backend_digest,
            device_allocator: ptr::null(),
            host_allocator: ptr::null(),
            ..CugeoGeometryCudfContextDesc::new()
        };
        let mut context = ptr::null_mut();
        diag = diagnostic();
        assert_eq!(
            native.create_context(&context_desc, &mut context, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "live context creation diagnostic status {}",
            diag.status
        );
        // Context creation wraps libcudf's process pinned resource in the
        // backend's pageable fallback; later native work must not replace it.
        native.capture_pinned_resource();
        let mut context_info = CugeoGeometryCudfContextInfo {
            device_ordinal: -1,
            pinned_host_policy: 0,
            process_id: 0,
            maximum_rows: 0,
            input_device_bytes: 0,
            spatial_device_bytes: 0,
            relational_device_bytes: 0,
            export_device_bytes: 0,
            composite_device_bytes: 0,
            pinned_host_bytes: 0,
            device_memory_limit_bytes: 0,
            cuda_context: 0,
            execution_stream: 0,
            context_identity: CugeoGeometryCudfIdentity::ZERO,
            spatial_qualification_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
            ..CugeoGeometryCudfContextInfo::new()
        };
        diag = diagnostic();
        assert_eq!(
            native.context_info(context, &mut context_info, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        let mut compatible_context = ptr::null_mut();
        diag = diagnostic();
        assert_eq!(
            native.create_context(&context_desc, &mut compatible_context, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert!(!compatible_context.is_null());
        let mut compatible_info = context_info;
        diag = diagnostic();
        assert_eq!(
            native.context_info(compatible_context, &mut compatible_info, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        assert_eq!(compatible_info.cuda_context, context_info.cuda_context);
        assert_ne!(compatible_info.execution_stream, 0);
        let current_resource_observer = if observe_current_resource {
            let observer =
                native.create_current_resource_observer(compatible_info.execution_stream);
            assert_current_resource_sentinel(native.current_resource_telemetry(observer));
            observer
        } else {
            ptr::null_mut()
        };

        let mut descriptor = program_owner.descriptor();
        descriptor.required_backend_digest = build.complete_backend_digest;
        let mut program = ptr::null_mut();
        diag = diagnostic();
        let compile_status = native.compile_public(
                b"cugeo_geometry_cudf_program_compile_records\0",
                context,
                &descriptor,
                &mut program,
                &mut diag,
            );
        let compile_message = unsafe { CStr::from_ptr(diag.message.as_ptr()) }.to_string_lossy();
        assert_eq!(
            compile_status,
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "live program compile diagnostic status {}: {compile_message}",
            diag.status,
        );
        let mut program_info = program_info(0);
        diag = diagnostic();
        assert_eq!(
            native.program_info(program, &mut program_info, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );

        let cuda = CudaDriver::load();
        let producer_stream = cuda.create_stream(context_info.cuda_context);
        let mut table_desc = input_owner.descriptor();
        let host_columns = unsafe {
            std::slice::from_raw_parts(table_desc.columns, table_desc.column_count as usize)
        };
        let cuda_accesses = (0..host_columns.len())
            .map(|index| CugeoGeometryCudfCudaAccess {
                device_ordinal: context_info.device_ordinal,
                producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM,
                cuda_context: context_info.cuda_context,
                producer_handle: producer_stream,
                context_identity: context_info.context_identity,
                producer_identity: CugeoGeometryCudfIdentity::new(800, 801 + index as u64),
                ..CugeoGeometryCudfCudaAccess::new()
            })
            .collect::<Vec<_>>();
        let owner_calls = Box::new(AtomicUsize::new(0));
        let owner_desc = CugeoGeometryCudfExternalOwnerDesc {
            state: ptr::from_ref(owner_calls.as_ref()).cast_mut().cast(),
            release: Some(counting_owner_callback),
            ..CugeoGeometryCudfExternalOwnerDesc::new()
        };
        let mut device_owner = ptr::null_mut();
        diag = diagnostic();
        assert_eq!(
            native.create_external_owner(&owner_desc, &mut device_owner, &mut diag),
            CUGEO_GEOMETRY_CUDF_SUCCESS
        );
        let mut allocations = Vec::new();
        let mut device_columns = Vec::with_capacity(host_columns.len());
        for (index, host) in host_columns.iter().copied().enumerate() {
            let mut device = host;
            device.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
            device.storage_owner = device_owner;
            device.cuda = &cuda_accesses[index];
            if host.values_bytes != 0 {
                let allocation =
                    cuda.allocate(context_info.cuda_context, host.values_bytes as usize);
                cuda.copy_to_device_async(
                    context_info.cuda_context,
                    producer_stream,
                    allocation,
                    host.values,
                    host.values_bytes as usize,
                );
                device.values = allocation as *const c_void;
                allocations.push((allocation, host.values_bytes as usize));
            }
            if host.text_offsets_bytes != 0 {
                let allocation = cuda.allocate(
                    context_info.cuda_context,
                    host.text_offsets_bytes as usize,
                );
                cuda.copy_to_device_async(
                    context_info.cuda_context,
                    producer_stream,
                    allocation,
                    host.text_offsets.cast(),
                    host.text_offsets_bytes as usize,
                );
                device.text_offsets = allocation as usize as *const c_void;
                allocations.push((allocation, host.text_offsets_bytes as usize));
            }
            if host.text_chars_bytes != 0 {
                let allocation = cuda.allocate(
                    context_info.cuda_context,
                    host.text_chars_bytes as usize,
                );
                cuda.copy_to_device_async(
                    context_info.cuda_context,
                    producer_stream,
                    allocation,
                    host.text_chars.cast(),
                    host.text_chars_bytes as usize,
                );
                device.text_chars = allocation as usize as *const u8;
                allocations.push((allocation, host.text_chars_bytes as usize));
            }
            if host.validity.byte_length != 0 {
                let allocation = cuda.allocate(
                    context_info.cuda_context,
                    host.validity.byte_length as usize,
                );
                cuda.copy_to_device_async(
                    context_info.cuda_context,
                    producer_stream,
                    allocation,
                    host.validity.data,
                    host.validity.byte_length as usize,
                );
                device.validity.data = allocation as *const c_void;
                allocations.push((allocation, host.validity.byte_length as usize));
            }
            device_columns.push(device);
        }
        table_desc.columns = device_columns.as_ptr();
        let mut table = ptr::null_mut();
        diag = diagnostic();
        let import_status =
            native.import_table(context, &table_desc, &mut table, &mut diag);
        let import_message = unsafe { CStr::from_ptr(diag.message.as_ptr()) }.to_string_lossy();
        assert_eq!(
            import_status,
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "live input import diagnostic status {}: {import_message}",
            diag.status,
        );
        native.release_external_owner(device_owner);
        assert_eq!(owner_calls.load(Ordering::Acquire), 0);
        if !current_resource_observer.is_null() {
            assert_current_resource_sentinel(
                native.current_resource_telemetry(current_resource_observer),
            );
        }

        Self {
            native,
            cuda,
            context,
            compatible_context,
            context_info,
            current_resource_observer,
            program_owner,
            equality_expected: None,
            program,
            program_info,
            input_owner,
            cuda_accesses,
            device_columns,
            allocations,
            owner_calls,
            table,
            producer_stream,
            rows,
            repeated_exact_expression: false,
            nonce: 900,
        }
    }

    fn result_fields(&self) -> &[CugeoGeometryCudfProgramField] {
        let boundary = self.program_owner.boundaries().last().unwrap();
        let offset = boundary.field_offset as usize;
        &self.program_owner.fields()[offset..offset + boundary.field_count as usize]
    }

    fn equality_expected(&self) -> &[EqualityLiveExpected] {
        self.equality_expected
            .as_deref()
            .expect("equality assertions require an equality fixture")
    }

    fn assert_current_resource_observer_clean(&self) {
        if !self.current_resource_observer.is_null() {
            assert_current_resource_sentinel(
                self.native
                    .current_resource_telemetry(self.current_resource_observer),
            );
        }
    }

    fn assert_result_field_order(&self) {
        let fields = self.result_fields();
        assert_eq!(fields.len(), 48);
        for (ordinal, field) in fields.iter().enumerate() {
            let actual =
                unsafe { std::slice::from_raw_parts(field.name.data, field.name.size as usize) };
            assert_eq!(actual, equality_live_alias(ordinal).as_bytes());
            assert_eq!(field.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
            let expected = self.equality_expected()[ordinal];
            let expected_nullable = [expected.left, expected.right]
                .into_iter()
                .any(|operand| {
                    matches!(
                        operand,
                        EqualityLiveOperand::Field { nullable: true, .. }
                            | EqualityLiveOperand::NullLiteral
                    )
                });
            assert_eq!(field.nullable, u32::from(expected_nullable));
            assert_eq!(field.layout, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH);
        }
    }

    fn execute_host_release_assert_retired(&mut self) {
        let before = self.native.context_memory_telemetry(self.context);
        let result = self.execute();
        self.assert_host(result);
        self.native.release_result(result);
        self.assert_current_resource_observer_clean();
        let retired = self.native.context_memory_telemetry(self.context);
        assert_eq!(retired.live_queries, before.live_queries);
        assert_eq!(
            retired.live_input_reservations,
            before.live_input_reservations
        );
        assert_eq!(
            retired.live_result_reservations,
            before.live_result_reservations
        );
        assert_eq!(
            retired.live_export_reservations,
            before.live_export_reservations
        );
        assert_eq!(
            retired.live_export_resource_adaptors,
            before.live_export_resource_adaptors
        );
        assert_eq!(retired.admitted_queries, before.admitted_queries + 1);
        assert_eq!(
            retired.published_result_reservations,
            before.published_result_reservations + 1
        );
        assert_eq!(
            retired.retired_result_reservations,
            before.retired_result_reservations + 1
        );
    }
}

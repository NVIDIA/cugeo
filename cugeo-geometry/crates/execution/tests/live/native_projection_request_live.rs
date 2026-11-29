// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    data::{
        arrow::{ArrowDeviceArray, ArrowSchema},
        c_abi::{
            CugeoGeometryCudfBuildIdentityInfo, CugeoGeometryCudfBytes, CugeoGeometryCudfContext,
            CugeoGeometryCudfCudaConsumer, CugeoGeometryCudfDiagnostic, CugeoGeometryCudfDigest256,
            CugeoGeometryCudfMutableHostColumnDesc, CugeoGeometryCudfMutableHostTableDesc,
            CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
            CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            CUGEO_GEOMETRY_CUDF_SHAPE_RELATION, CUGEO_GEOMETRY_CUDF_SUCCESS,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        },
        BoundColumn, BoundInput, BoundTable, HostColumnValues, HostValidity, InputId, RowDomain,
    },
    native_projection_request::{
        projection_implementation_identity, NativeProjectionContext, NativeProjectionProgram,
        NativeProjectionRequestError, NativeProjectionRequestRuntime, NativeProjectionResources,
        NativeProjectionResult, NativeProjectionRuntimeConfig, NativeProjectionTable,
    },
    planning::physical::capability::{CapabilityLimits, ImplementationIdentity},
    projection_request::{
        ProjectionExpressionArena, ProjectionHostValues, ProjectionRequestAdapter,
        ProjectionRequestConfig, ProjectionRequestLimits, ProjectionRequestRuntime,
    },
};
use cugeo_geometry_plan::{Field, FieldId, InputSchema, Literal, SchemaSnapshot, Shape, ValueType};
use libloading::Library;
use std::{
    error::Error as StdError,
    ffi::{c_void, CStr, OsStr},
    fmt,
    mem::size_of,
    path::PathBuf,
    ptr,
    sync::Arc,
};

const TEST_MEMORY_CATEGORY_COUNT: usize = 10;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct TestMemoryCounter {
    live: u64,
    peak: u64,
    total: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct TestContextMemoryTelemetry {
    struct_size: u32,
    admitted_device_bytes: u64,
    available_device_bytes: u64,
    live_queries: u64,
    admitted_queries: u64,
    live_input_reservations: u64,
    unique_external_input_allocations: u64,
    live_result_reservations: u64,
    published_result_reservations: u64,
    retired_result_reservations: u64,
    live_export_reservations: u64,
    peak_live_export_reservations: u64,
    admitted_export_reservations: u64,
    rejected_export_reservations: u64,
    live_export_resource_adaptors: u64,
    constructed_export_resource_adaptors: u64,
    destroyed_export_resource_adaptors: u64,
    categories: [TestMemoryCounter; TEST_MEMORY_CATEGORY_COUNT],
    reserved: [u64; 4],
}

impl TestContextMemoryTelemetry {
    fn output() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,

            ..Self::default()
        }
    }
}

type ContextMemoryTelemetry = unsafe extern "C" fn(
    *const CugeoGeometryCudfContext,
    *mut TestContextMemoryTelemetry,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;
type ConsumeArrowDevice = unsafe extern "C" fn(
    *const ArrowSchema,
    *const ArrowDeviceArray,
    u64,
    *mut CugeoGeometryCudfMutableHostTableDesc,
    *mut CugeoGeometryCudfDiagnostic,
) -> i32;

struct TestSupport {
    library: Library,
}

impl TestSupport {
    unsafe fn load() -> Self {
        let path = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO").unwrap());
        Self {
            // SAFETY: the required live gate supplies the build-tree support
            // sibling for the exact selected public image.
            library: unsafe { Library::new(path) }.unwrap(),
        }
    }

    fn telemetry(&self, context: *mut CugeoGeometryCudfContext) -> TestContextMemoryTelemetry {
        let mut output = TestContextMemoryTelemetry::output();
        let mut diagnostic = diagnostic();
        // SAFETY: the retained result keeps its exact native context live.
        let status = unsafe {
            self.library
                .get::<ContextMemoryTelemetry>(
                    b"cugeo_geometry_cudf_test_context_memory_telemetry\0",
                )
                .unwrap()(context, &mut output, &mut diagnostic)
        };
        assert_eq!(
            status,
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "{}",
            diagnostic_text(&diagnostic)
        );
        output
    }

    fn consume(
        &self,
        schema: &ArrowSchema,
        array: &ArrowDeviceArray,
        stream: usize,
        output: &mut CugeoGeometryCudfMutableHostTableDesc,
    ) {
        let mut diagnostic = diagnostic();
        // SAFETY: both Arrow roots, consumer stream, and destination spans are
        // live through this synchronous libcudf import and copy.
        let status = unsafe {
            self.library
                .get::<ConsumeArrowDevice>(b"cugeo_geometry_cudf_test_cudf_consume_arrow_device\0")
                .unwrap()(schema, array, stream as u64, output, &mut diagnostic)
        };
        assert_eq!(
            status,
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            "{}",
            diagnostic_text(&diagnostic)
        );
    }
}

fn diagnostic() -> CugeoGeometryCudfDiagnostic {
    CugeoGeometryCudfDiagnostic {
        status: 0,
        message: [0; CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES as usize],
        ..CugeoGeometryCudfDiagnostic::new()
    }
}

fn diagnostic_text(value: &CugeoGeometryCudfDiagnostic) -> String {
    String::from_utf8_lossy(
        &value
            .message
            .iter()
            .map(|byte| byte.to_ne_bytes()[0])
            .take_while(|byte| *byte != 0)
            .collect::<Vec<_>>(),
    )
    .into_owned()
}

/// The public image's own build-identity digest. Retained-artifact replays can
/// pin an independent value through `CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST`;
/// mismatch rejection is covered by the wrong-digest test.
fn expected_backend_digest() -> CugeoGeometryCudfDigest256 {
    if let Ok(text) = std::env::var("CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST") {
        assert_eq!(text.len(), 64, "backend digest must contain 64 hex digits");
        let mut bytes = [0; 32];
        for (index, output) in bytes.iter_mut().enumerate() {
            *output = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16)
                .expect("backend digest must be hexadecimal");
        }
        return CugeoGeometryCudfDigest256 { bytes };
    }
    type GetBuildIdentity =
        cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfGetBuildIdentity;
    let path = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let mut info = CugeoGeometryCudfBuildIdentityInfo {
        component_count: 0,
        components: std::ptr::null(),
        complete_backend_digest: CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ..CugeoGeometryCudfBuildIdentityInfo::new()
    };
    let mut diagnostic = diagnostic();
    // SAFETY: the live gate selects one current C ABI public image. The output records
    // stay live for the synchronous call and only the digest is retained.
    let status = unsafe {
        let library = Library::new(path).unwrap();
        let get = library
            .get::<GetBuildIdentity>(b"cugeo_geometry_cudf_get_build_identity\0")
            .unwrap();
        get(
            CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
            64,
            &mut info,
            &mut diagnostic,
        )
    };
    assert_eq!(
        status,
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        "{}",
        diagnostic_text(&diagnostic)
    );
    info.complete_backend_digest
}

fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}

fn schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "phase5-native-direct-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![
                field(1, "flag", ValueType::boolean(false)),
                field(2, "small", ValueType::int32(true)),
                field(3, "large", ValueType::int64(false)),
                field(4, "measure", ValueType::float64(true)),
            ],
            shape: Shape::Relation,
            row_domain: "direct-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..SchemaSnapshot::default()
    }
}

fn projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    for (source, alias) in [
        (FieldId(4), "measure"),
        (FieldId(1), "flag"),
        (FieldId(2), "small"),
        (FieldId(3), "large"),
    ] {
        let expression = projection.field(source);
        projection.project(alias, &expression).unwrap();
    }
    projection
}

fn implementation() -> ImplementationIdentity {
    projection_implementation_identity(expected_backend_digest(), CapabilityLimits::default())
        .unwrap()
}

fn literal_schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "phase5-native-literal-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![field(1, "source", ValueType::int32(true))],
            shape: Shape::Relation,
            row_domain: "literal-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..SchemaSnapshot::default()
    }
}

fn mixed_projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    let float = projection.literal(
        Literal::Float64(0x7ff8_0000_0000_0042),
        ValueType::float64(false),
    );
    let field = projection.field(FieldId(1));
    let missing = projection.literal(Literal::Null, ValueType::int64(true));
    let truth = projection.literal(Literal::Boolean(true), ValueType::boolean(false));
    let small = projection.literal(Literal::Int32(i32::MIN), ValueType::int32(false));
    let large = projection.literal(Literal::Int64(i64::MIN + 17), ValueType::int64(false));
    for (alias, expression) in [
        ("float", &float),
        ("field-alias", &field),
        ("missing", &missing),
        ("truth", &truth),
        ("small", &small),
        ("large", &large),
        ("truth-again", &truth),
    ] {
        projection.project(alias, expression).unwrap();
    }
    projection
}

fn is_null_projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    let mut first = None;
    for index in 0..8 {
        let field = projection.field(FieldId(index + 1));
        let is_null = projection.is_null(&field).unwrap();
        if index == 0 {
            first = Some(is_null.clone());
        }
        projection
            .project(format!("field-{index}-is-null"), &is_null)
            .unwrap();
    }
    for (index, (value, value_type)) in [
        (Literal::Boolean(true), ValueType::boolean(false)),
        (Literal::Int32(i32::MIN), ValueType::int32(false)),
        (Literal::Int64(i64::MIN + 17), ValueType::int64(false)),
        (
            Literal::Float64(0x7ff8_0000_0000_0042),
            ValueType::float64(false),
        ),
        (Literal::Null, ValueType::int64(true)),
    ]
    .into_iter()
    .enumerate()
    {
        let literal = projection.literal(value, value_type);
        let is_null = projection.is_null(&literal).unwrap();
        projection
            .project(format!("literal-{index}-is-null"), &is_null)
            .unwrap();
    }
    projection
        .project("field-0-is-null-again", &first.unwrap())
        .unwrap();
    projection
}

fn is_null_schema() -> SchemaSnapshot {
    let primitive_types = [
        ValueType::boolean(false),
        ValueType::boolean(true),
        ValueType::int32(false),
        ValueType::int32(true),
        ValueType::int64(false),
        ValueType::int64(true),
        ValueType::float64(false),
        ValueType::float64(true),
    ];
    SchemaSnapshot {
        version: "native-is-null-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: primitive_types
                .iter()
                .enumerate()
                .map(|(index, value_type)| Field {
                    id: FieldId((index + 1) as u32),
                    name: format!("field-{index}"),
                    value_type: value_type.clone(),
                })
                .collect(),
            shape: Shape::Relation,
            row_domain: "is-null-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..SchemaSnapshot::default()
    }
}

fn is_null_input(rows: usize) -> BoundInput {
    let schema = is_null_schema();
    let domain = Arc::new(RowDomain::try_new("is-null-projection-rows", rows as u64).unwrap());
    let validity = || HostValidity::bytes(Arc::<[u8]>::from(vec![1_u8, 0, 1][..rows].to_vec()));
    let entries = vec![
        (
            ValueType::boolean(false),
            HostColumnValues::Boolean(Arc::from(vec![1_u8, 0, 1][..rows].to_vec())),
            HostValidity::AllValid,
        ),
        (
            ValueType::boolean(true),
            HostColumnValues::Boolean(Arc::from(vec![1_u8, 0, 1][..rows].to_vec())),
            validity(),
        ),
        (
            ValueType::int32(false),
            HostColumnValues::Int32(Arc::from(vec![10_i32, 20, 30][..rows].to_vec())),
            HostValidity::AllValid,
        ),
        (
            ValueType::int32(true),
            HostColumnValues::Int32(Arc::from(vec![10_i32, 20, 30][..rows].to_vec())),
            validity(),
        ),
        (
            ValueType::int64(false),
            HostColumnValues::Int64(Arc::from(vec![10_i64, 20, 30][..rows].to_vec())),
            HostValidity::AllValid,
        ),
        (
            ValueType::int64(true),
            HostColumnValues::Int64(Arc::from(vec![10_i64, 20, 30][..rows].to_vec())),
            validity(),
        ),
        (
            ValueType::float64(false),
            HostColumnValues::Float64(Arc::from(vec![1.0_f64, 2.0, 3.0][..rows].to_vec())),
            HostValidity::AllValid,
        ),
        (
            ValueType::float64(true),
            HostColumnValues::Float64(Arc::from(vec![1.0_f64, 2.0, 3.0][..rows].to_vec())),
            validity(),
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (value_type, values, validity))| {
        let column =
            BoundColumn::try_new_host(domain.clone(), value_type, values, validity).unwrap();
        (schema.inputs[0].fields[index].clone(), column)
    })
    .collect();
    let table = BoundTable::try_new(InputId::try_new("input").unwrap(), domain, entries).unwrap();
    BoundInput::try_new(table, vec![]).unwrap()
}

fn logic_profile_schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "native-logic-profile:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![
                field(1, "certain", ValueType::boolean(false)),
                field(2, "maybe", ValueType::boolean(true)),
                field(3, "small", ValueType::int32(true)),
                field(4, "large", ValueType::int64(false)),
                field(5, "small-certain", ValueType::int32(false)),
                field(6, "large-maybe", ValueType::int64(true)),
            ],
            shape: Shape::Relation,
            row_domain: "logic-profile-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..SchemaSnapshot::default()
    }
}

fn logic_profile_operand(
    projection: &mut ProjectionExpressionArena,
    index: usize,
) -> cugeo_geometry_execution::projection_request::ProjectionExpressionHandle {
    match index {
        0 => projection.field(FieldId(1)),
        1 => projection.field(FieldId(2)),
        2 => projection.literal(Literal::Boolean(true), ValueType::boolean(false)),
        _ => projection.literal(Literal::Null, ValueType::boolean(true)),
    }
}

fn logic_profile_projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    let mut outputs = Vec::new();
    for index in 0..4 {
        let operand = logic_profile_operand(&mut projection, index);
        outputs.push((format!("not-{index}"), projection.not(&operand).unwrap()));
    }
    for operation in ["and", "or"] {
        for left_index in 0..4 {
            for right_index in 0..4 {
                let left = logic_profile_operand(&mut projection, left_index);
                let right = logic_profile_operand(&mut projection, right_index);
                let value = if operation == "and" {
                    projection.and(&left, &right).unwrap()
                } else {
                    projection.or(&left, &right).unwrap()
                };
                outputs.push((format!("{operation}-{left_index}-{right_index}"), value));
            }
        }
    }

    let maybe = projection.field(FieldId(2));
    let certain = projection.field(FieldId(1));
    let small = projection.field(FieldId(3));
    let large = projection.field(FieldId(4));
    let small_certain = projection.field(FieldId(5));
    let large_maybe = projection.field(FieldId(6));
    let boolean_true = projection.literal(Literal::Boolean(true), ValueType::boolean(false));
    let boolean_false = projection.literal(Literal::Boolean(false), ValueType::boolean(false));
    let small_literal = projection.literal(Literal::Int32(i32::MIN), ValueType::int32(false));
    let large_literal = projection.literal(Literal::Int64(i64::MAX), ValueType::int64(false));
    let other_small_literal = projection.literal(Literal::Int32(i32::MAX), ValueType::int32(false));
    let other_large_literal = projection.literal(Literal::Int64(i64::MIN), ValueType::int64(false));
    let is_null = projection.is_null(&small).unwrap();
    let nullable_equal = projection.equal(&small, &small_literal).unwrap();
    let certain_equal = projection.equal(&large, &large_literal).unwrap();
    let boolean_equal = projection.equal(&certain, &boolean_false).unwrap();
    let nullable_boolean_equal = projection.equal(&maybe, &boolean_true).unwrap();
    let certain_small_equal = projection
        .equal(&small_certain, &other_small_literal)
        .unwrap();
    let nullable_large_equal = projection
        .equal(&large_maybe, &other_large_literal)
        .unwrap();
    let boolean_is_null = projection.is_null(&maybe).unwrap();
    let large_is_null = projection.is_null(&large_maybe).unwrap();
    let literal_is_null = projection.is_null(&small_literal).unwrap();
    let nested_not = projection.not(&nullable_equal).unwrap();
    let shared = projection.or(&certain_equal, &is_null).unwrap();
    let nested = projection.and(&shared, &nested_not).unwrap();
    let reversed = projection.or(&nested_not, &shared).unwrap();
    let null_boolean = projection.literal(Literal::Null, ValueType::boolean(true));
    let null_and_field = projection.and(&null_boolean, &maybe).unwrap();
    let equal_not = projection.not(&boolean_equal).unwrap();
    let equal_and = projection
        .and(&certain_small_equal, &nullable_boolean_equal)
        .unwrap();
    let equal_or = projection
        .or(&nullable_large_equal, &certain_equal)
        .unwrap();
    let is_null_chain = projection.and(&boolean_is_null, &large_is_null).unwrap();
    let is_null_reversed = projection.or(&literal_is_null, &boolean_is_null).unwrap();
    outputs.extend([
        ("shared-first".into(), shared.clone()),
        ("nested".into(), nested),
        ("reversed".into(), reversed),
        ("null-and-field".into(), null_and_field),
        ("equal-not".into(), equal_not),
        ("equal-and".into(), equal_and),
        ("equal-or".into(), equal_or),
        ("is-null-chain".into(), is_null_chain),
        ("is-null-reversed".into(), is_null_reversed),
        ("shared-again".into(), shared),
    ]);
    assert_eq!(outputs.len(), 46);
    for (name, expression) in outputs {
        projection.project(name, &expression).unwrap();
    }
    projection
}

fn logic_profile_input() -> BoundInput {
    let schema = logic_profile_schema();
    let domain = Arc::new(RowDomain::try_new("logic-profile-rows", 3).unwrap());
    let entries = vec![
        (
            ValueType::boolean(false),
            HostColumnValues::Boolean(Arc::from([0_u8, 1, 1])),
            HostValidity::AllValid,
        ),
        (
            ValueType::boolean(true),
            HostColumnValues::Boolean(Arc::from([0_u8, 1, 1])),
            HostValidity::bytes(Arc::<[u8]>::from([1_u8, 0, 1])),
        ),
        (
            ValueType::int32(true),
            HostColumnValues::Int32(Arc::from([i32::MIN, 0, i32::MAX])),
            HostValidity::bytes(Arc::<[u8]>::from([1_u8, 0, 1])),
        ),
        (
            ValueType::int64(false),
            HostColumnValues::Int64(Arc::from([i64::MIN, i64::MAX, i64::MIN + 17])),
            HostValidity::AllValid,
        ),
        (
            ValueType::int32(false),
            HostColumnValues::Int32(Arc::from([i32::MAX, 0, i32::MIN])),
            HostValidity::AllValid,
        ),
        (
            ValueType::int64(true),
            HostColumnValues::Int64(Arc::from([i64::MIN, 0, 0])),
            HostValidity::bytes(Arc::<[u8]>::from([1_u8, 1, 0])),
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (value_type, values, validity))| {
        let column =
            BoundColumn::try_new_host(domain.clone(), value_type, values, validity).unwrap();
        (schema.inputs[0].fields[index].clone(), column)
    })
    .collect();
    let table = BoundTable::try_new(InputId::try_new("input").unwrap(), domain, entries).unwrap();
    BoundInput::try_new(table, vec![]).unwrap()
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

fn logic_profile_expected() -> Vec<[Option<bool>; 3]> {
    let certain = [Some(false), Some(true), Some(true)];
    let maybe = [Some(false), None, Some(true)];
    let classes = [certain, maybe, [Some(true); 3], [None; 3]];
    let mut expected = classes
        .iter()
        .map(|values| values.map(logic_not))
        .collect::<Vec<_>>();
    for operation in [logic_and, logic_or] {
        for left in classes {
            for right in classes {
                expected.push(std::array::from_fn(|row| operation(left[row], right[row])));
            }
        }
    }
    let is_null = [Some(false), Some(true), Some(false)];
    let nullable_equal = [Some(true), None, Some(false)];
    let certain_equal = [Some(false), Some(true), Some(false)];
    let boolean_equal = [Some(true), Some(false), Some(false)];
    let nullable_boolean_equal = [Some(false), None, Some(true)];
    let certain_small_equal = [Some(true), Some(false), Some(false)];
    let nullable_large_equal = [Some(true), Some(false), None];
    let boolean_is_null = [Some(false), Some(true), Some(false)];
    let large_is_null = [Some(false), Some(false), Some(true)];
    let literal_is_null = [Some(false); 3];
    let nested_not = nullable_equal.map(logic_not);
    let shared = std::array::from_fn(|row| logic_or(certain_equal[row], is_null[row]));
    expected.extend([
        shared,
        std::array::from_fn(|row| logic_and(shared[row], nested_not[row])),
        std::array::from_fn(|row| logic_or(nested_not[row], shared[row])),
        std::array::from_fn(|row| logic_and(None, maybe[row])),
        boolean_equal.map(logic_not),
        std::array::from_fn(|row| logic_and(certain_small_equal[row], nullable_boolean_equal[row])),
        std::array::from_fn(|row| logic_or(nullable_large_equal[row], certain_equal[row])),
        std::array::from_fn(|row| logic_and(boolean_is_null[row], large_is_null[row])),
        std::array::from_fn(|row| logic_or(literal_is_null[row], boolean_is_null[row])),
        shared,
    ]);
    assert_eq!(expected.len(), 46);
    expected
}

fn assert_logic_profile_result(
    result: &cugeo_geometry_execution::projection_request::ProjectionHostResult,
) {
    let expected = logic_profile_expected();
    assert_eq!(result.row_count(), 3);
    assert_eq!(result.columns().len(), 46);
    assert_eq!(
        result
            .columns()
            .iter()
            .filter(|column| column.field().value_type.nullable)
            .count(),
        31
    );
    for (column, expected) in result.columns().iter().zip(expected) {
        let ProjectionHostValues::Boolean(values) = column.values() else {
            panic!("logic profile result contains a non-Boolean column");
        };
        assert_eq!(
            values,
            &expected.map(|value| u8::from(value.unwrap_or(false)))
        );
        if column.field().value_type.nullable {
            assert_eq!(
                column.validity().as_bytes(),
                Some(&expected.map(|value| u8::from(value.is_some()))[..])
            );
        } else {
            assert_eq!(column.validity().as_bytes(), None);
            assert!(expected.iter().all(Option::is_some));
        }
    }
}

fn to_int64_profile_schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "native-to-int64-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![
                field(1, "int32", ValueType::int32(false)),
                field(2, "nullable-int32", ValueType::int32(true)),
                field(3, "int64", ValueType::int64(false)),
                field(4, "nullable-int64", ValueType::int64(true)),
            ],
            shape: Shape::Relation,
            row_domain: "to-int64-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..SchemaSnapshot::default()
    }
}

fn to_int64_profile_projection() -> ProjectionExpressionArena {
    let mut projection = ProjectionExpressionArena::new();
    let int32 = projection.field(FieldId(1));
    let nullable_int32 = projection.field(FieldId(2));
    let int64 = projection.field(FieldId(3));
    let nullable_int64 = projection.field(FieldId(4));
    let int32_min = projection.literal(Literal::Int32(i32::MIN), ValueType::int32(false));
    let int32_max = projection.literal(Literal::Int32(i32::MAX), ValueType::int32(false));
    let null_int32 = projection.literal(Literal::Null, ValueType::int32(true));
    let int64_min = projection.literal(Literal::Int64(i64::MIN), ValueType::int64(false));
    let widened = projection.to_int64(&int32).unwrap();
    let widened_nullable = projection.to_int64(&nullable_int32).unwrap();
    let widened_min = projection.to_int64(&int32_min).unwrap();
    let widened_max = projection.to_int64(&int32_max).unwrap();
    let widened_null = projection.to_int64(&null_int32).unwrap();
    let widened_is_null = projection.is_null(&widened_nullable).unwrap();
    let widened_equal_field = projection
        .equal(&widened_nullable, &nullable_int64)
        .unwrap();
    let widened_equal_literal = projection.equal(&widened_min, &int64_min).unwrap();
    for (alias, expression) in [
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
    ] {
        projection.project(alias, expression).unwrap();
    }
    projection
}

const TO_INT64_PROFILE_NULLABLE_INT32: [i32; 3] = [i32::MIN, 17, i32::MAX];
const TO_INT64_PROFILE_NULLABLE_INT64: [i64; 3] = [i64::MIN + 1, 29, i64::MAX];
const TO_INT64_PROFILE_NULLABLE_VALIDITY: [u8; 3] = [1, 0, 1];

fn to_int64_profile_input() -> BoundInput {
    let schema = to_int64_profile_schema();
    let domain = Arc::new(RowDomain::try_new("to-int64-projection-rows", 3).unwrap());
    let entries = [
        (
            ValueType::int32(false),
            HostColumnValues::Int32(Arc::from([i32::MIN, 0, i32::MAX])),
            HostValidity::AllValid,
        ),
        (
            ValueType::int32(true),
            HostColumnValues::Int32(Arc::from(TO_INT64_PROFILE_NULLABLE_INT32)),
            HostValidity::bytes(Arc::<[u8]>::from(TO_INT64_PROFILE_NULLABLE_VALIDITY)),
        ),
        (
            ValueType::int64(false),
            HostColumnValues::Int64(Arc::from([i64::MIN, 0, i64::MAX])),
            HostValidity::AllValid,
        ),
        (
            ValueType::int64(true),
            HostColumnValues::Int64(Arc::from(TO_INT64_PROFILE_NULLABLE_INT64)),
            HostValidity::bytes(Arc::<[u8]>::from(TO_INT64_PROFILE_NULLABLE_VALIDITY)),
        ),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, (value_type, values, validity))| {
        (
            schema.inputs[0].fields[index].clone(),
            BoundColumn::try_new_host(domain.clone(), value_type, values, validity).unwrap(),
        )
    })
    .collect();
    let table = BoundTable::try_new(InputId::try_new("input").unwrap(), domain, entries).unwrap();
    BoundInput::try_new(table, vec![]).unwrap()
}

fn to_int64_profile_expected_boolean() -> [Option<Vec<u8>>; 12] {
    let nullable_cast_is_null = TO_INT64_PROFILE_NULLABLE_VALIDITY
        .map(|valid| u8::from(valid == 0))
        .to_vec();
    let nullable_cast_equals_nullable_int64 = (0..3)
        .map(|row| {
            u8::from(
                TO_INT64_PROFILE_NULLABLE_VALIDITY[row] != 0
                    && i64::from(TO_INT64_PROFILE_NULLABLE_INT32[row])
                        == TO_INT64_PROFILE_NULLABLE_INT64[row],
            )
        })
        .collect();
    let min_cast_equals_int64_min = vec![u8::from(i64::from(i32::MIN) == i64::MIN); 3];
    [
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(nullable_cast_is_null.clone()),
        Some(nullable_cast_equals_nullable_int64),
        Some(min_cast_equals_int64_min),
        None,
        Some(nullable_cast_is_null),
    ]
}

#[test]
fn to_int64_profile_cpu_expectations_match_input_extrema() {
    let expected = to_int64_profile_expected_boolean();
    assert_eq!(expected[8], Some(vec![0, 0, 0]));
    assert_eq!(expected[9], Some(vec![0, 0, 0]));
}

fn assert_to_int64_profile_result(
    result: &cugeo_geometry_execution::projection_request::ProjectionHostResult,
) {
    assert_eq!((result.row_count(), result.columns().len()), (3, 12));
    assert_eq!(
        result
            .columns()
            .iter()
            .filter(|column| column.field().value_type.nullable)
            .count(),
        5
    );
    let expected_int64 = [
        Some(vec![i64::from(i32::MIN), 0, i64::from(i32::MAX)]),
        Some(vec![i64::from(i32::MIN), 0, i64::from(i32::MAX)]),
        Some(vec![i64::MIN, 0, i64::MAX]),
        Some(vec![i64::MIN + 1, 0, i64::MAX]),
        Some(vec![i64::from(i32::MIN); 3]),
        Some(vec![i64::from(i32::MAX); 3]),
        Some(vec![0; 3]),
        None,
        None,
        None,
        Some(vec![i64::from(i32::MIN), 0, i64::from(i32::MAX)]),
        None,
    ];
    let expected_boolean = to_int64_profile_expected_boolean();
    let nullable = [
        false, true, false, true, false, false, true, false, true, false, true, false,
    ];
    for ordinal in 0..12 {
        match result.columns()[ordinal].values() {
            ProjectionHostValues::Int64(values) => match expected_int64[ordinal].as_ref() {
                Some(expected) if nullable[ordinal] => {
                    for row in [0, 2] {
                        assert_eq!(values[row], expected[row]);
                    }
                }
                Some(expected) => assert_eq!(values, expected),
                None => panic!("unexpected Int64 ToInt64 result at {ordinal}"),
            },
            ProjectionHostValues::Boolean(values) => match expected_boolean[ordinal].as_ref() {
                Some(expected) if nullable[ordinal] => {
                    for row in [0, 2] {
                        assert_eq!(values[row], expected[row]);
                    }
                }
                Some(expected) => assert_eq!(values, expected),
                None => panic!("unexpected Boolean ToInt64 result at {ordinal}"),
            },
            other => panic!("unexpected ToInt64 result type: {other:?}"),
        }
        assert_eq!(
            result.columns()[ordinal].field().value_type.nullable,
            nullable[ordinal]
        );
        if nullable[ordinal] {
            let expected = if ordinal == 6 { [0, 0, 0] } else { [1, 0, 1] };
            assert_eq!(
                result.columns()[ordinal].validity().as_bytes(),
                Some(&expected[..])
            );
        } else {
            assert_eq!(result.columns()[ordinal].validity().as_bytes(), None);
        }
    }
    assert_eq!(result.columns()[1].values(), result.columns()[10].values());
    assert_eq!(result.columns()[7].values(), result.columns()[11].values());
}

fn literal_input(rows: usize) -> BoundInput {
    let schema = literal_schema();
    let domain = Arc::new(RowDomain::try_new("literal-projection-rows", rows as u64).unwrap());
    let values = (0..rows).map(|row| row as i32 + 7).collect::<Vec<_>>();
    let validity = (0..rows)
        .map(|row| u8::from(row % 2 == 0))
        .collect::<Vec<_>>();
    let column = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::int32(true),
        HostColumnValues::Int32(Arc::from(values)),
        HostValidity::bytes(Arc::<[u8]>::from(validity)),
    )
    .unwrap();
    let table = BoundTable::try_new(
        InputId::try_new("input").unwrap(),
        domain,
        vec![(schema.inputs[0].fields[0].clone(), column)],
    )
    .unwrap();
    BoundInput::try_new(table, vec![]).unwrap()
}

fn input() -> BoundInput {
    let schema = schema();
    let domain = Arc::new(RowDomain::try_new("direct-projection-rows", 3).unwrap());
    let entries = vec![
        (
            schema.inputs[0].fields[0].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::boolean(false),
                HostColumnValues::Boolean(Arc::from([1_u8, 0, 1])),
                HostValidity::AllValid,
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[1].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::int32(true),
                HostColumnValues::Int32(Arc::from([10_i32, 20, 30])),
                HostValidity::bytes(Arc::<[u8]>::from([1_u8, 0, 1])),
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[2].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::int64(false),
                HostColumnValues::Int64(Arc::from([100_i64, 200, 300])),
                HostValidity::AllValid,
            )
            .unwrap(),
        ),
        (
            schema.inputs[0].fields[3].clone(),
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::float64(true),
                HostColumnValues::Float64(Arc::from([
                    f64::from_bits(0x7ff8_0000_0000_0042),
                    2.5,
                    -0.0,
                ])),
                HostValidity::bytes(Arc::<[u8]>::from([1_u8, 0, 1])),
            )
            .unwrap(),
        ),
    ];
    let table = BoundTable::try_new(InputId::try_new("input").unwrap(), domain, entries).unwrap();
    BoundInput::try_new(table, vec![]).unwrap()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_projects_all_four_fixed_width_types_to_host() {
    let schema = schema();
    let projection = projection();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the gate supplies one exact current C ABI public image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let result = adapter.execute(&input(), &projection).unwrap();
    assert_eq!(result.row_count(), 3);
    assert_eq!(
        result.columns()[0].values(),
        &ProjectionHostValues::Float64Bits(vec![0x7ff8_0000_0000_0042, 0, (-0.0_f64).to_bits(),])
    );
    assert_eq!(
        result.columns()[0].validity().as_bytes(),
        Some(&[1, 0, 1][..])
    );
    assert_eq!(
        result.columns()[1].values(),
        &ProjectionHostValues::Boolean(vec![1, 0, 1])
    );
    assert_eq!(result.columns()[1].validity().as_bytes(), None);
    assert_eq!(
        result.columns()[2].values(),
        // NULL payload bytes are intentionally not semantic and the native
        // snapshot canonicalizes this row to zero.
        &ProjectionHostValues::Int32(vec![10, 0, 30])
    );
    assert_eq!(
        result.columns()[2].validity().as_bytes(),
        Some(&[1, 0, 1][..])
    );
    assert_eq!(
        result.columns()[3].values(),
        &ProjectionHostValues::Int64(vec![100, 200, 300])
    );
}

fn run_exact_public_dso_mixed_projection(rows: usize) {
    let schema = literal_schema();
    let projection = mixed_projection();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the gate supplies one exact current C ABI public image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let result = adapter.execute(&literal_input(rows), &projection).unwrap();
    assert_mixed_projection_result(&result, rows);
}

fn run_exact_public_dso_is_null_projection(rows: usize) {
    let schema = is_null_schema();
    let projection = is_null_projection();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the gate supplies the exact current C ABI image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let result = adapter.execute(&is_null_input(rows), &projection).unwrap();
    assert_eq!(result.row_count(), rows as u64);
    assert_eq!(
        result
            .columns()
            .iter()
            .map(|column| column.field().name.as_str())
            .collect::<Vec<_>>(),
        [
            "field-0-is-null",
            "field-1-is-null",
            "field-2-is-null",
            "field-3-is-null",
            "field-4-is-null",
            "field-5-is-null",
            "field-6-is-null",
            "field-7-is-null",
            "literal-0-is-null",
            "literal-1-is-null",
            "literal-2-is-null",
            "literal-3-is-null",
            "literal-4-is-null",
            "field-0-is-null-again",
        ]
    );
    let expected_source_nulls = (0..rows)
        .map(|row| u8::from(row % 2 != 0))
        .collect::<Vec<_>>();
    for ordinal in [0_usize, 2, 4, 6, 8, 9, 10, 11, 13] {
        assert_eq!(
            result.columns()[ordinal].values(),
            &ProjectionHostValues::Boolean(vec![0; rows])
        );
    }
    for ordinal in [1_usize, 3, 5, 7] {
        assert_eq!(
            result.columns()[ordinal].values(),
            &ProjectionHostValues::Boolean(expected_source_nulls.clone())
        );
    }
    assert!(result
        .columns()
        .iter()
        .all(|column| column.validity().as_bytes().is_none()));
    assert_eq!(
        result.columns()[12].values(),
        &ProjectionHostValues::Boolean(vec![1; rows])
    );
    assert_eq!(result.columns()[0].values(), result.columns()[13].values());
    assert_ne!(
        result.columns()[0].field().id,
        result.columns()[13].field().id
    );
}

fn run_exact_public_dso_field_only_is_null_projection() {
    let schema = is_null_schema();
    let mut projection = ProjectionExpressionArena::new();
    let nullable_bool = projection.field(FieldId(2));
    let is_null = projection.is_null(&nullable_bool).unwrap();
    projection
        .project("nullable-bool-is-null", &is_null)
        .unwrap();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the gate supplies the exact current C ABI image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let result = adapter.execute(&is_null_input(3), &projection).unwrap();
    assert_eq!(result.row_count(), 3);
    assert_eq!(result.columns().len(), 1);
    assert_eq!(
        result.columns()[0].values(),
        &ProjectionHostValues::Boolean(vec![0, 1, 0])
    );
    assert!(result.columns()[0].validity().as_bytes().is_none());
}

fn assert_mixed_projection_result(
    result: &cugeo_geometry_execution::projection_request::ProjectionHostResult,
    rows: usize,
) {
    assert_eq!(result.row_count(), rows as u64);
    assert_eq!(
        result
            .columns()
            .iter()
            .map(|column| column.field().name.as_str())
            .collect::<Vec<_>>(),
        [
            "float",
            "field-alias",
            "missing",
            "truth",
            "small",
            "large",
            "truth-again",
        ]
    );
    assert_eq!(
        result.columns()[0].values(),
        &ProjectionHostValues::Float64Bits(vec![0x7ff8_0000_0000_0042; rows])
    );
    assert_eq!(result.columns()[0].validity().as_bytes(), None);
    assert_eq!(
        result.columns()[1].values(),
        &ProjectionHostValues::Int32(
            (0..rows)
                .map(|row| if row % 2 == 0 { row as i32 + 7 } else { 0 })
                .collect()
        )
    );
    assert_eq!(
        result.columns()[1].validity().as_bytes(),
        Some(
            &(0..rows)
                .map(|row| u8::from(row % 2 == 0))
                .collect::<Vec<_>>()[..]
        )
    );
    assert_eq!(
        result.columns()[2].values(),
        &ProjectionHostValues::Int64(vec![0; rows])
    );
    assert_eq!(
        result.columns()[2].validity().as_bytes(),
        Some(&vec![0; rows][..])
    );
    assert_eq!(
        result.columns()[3].values(),
        &ProjectionHostValues::Boolean(vec![1; rows])
    );
    assert_eq!(
        result.columns()[4].values(),
        &ProjectionHostValues::Int32(vec![i32::MIN; rows])
    );
    assert_eq!(
        result.columns()[5].values(),
        &ProjectionHostValues::Int64(vec![i64::MIN + 17; rows])
    );
    assert_eq!(result.columns()[3].values(), result.columns()[6].values());
    assert_ne!(
        result.columns()[3].field().id,
        result.columns()[6].field().id
    );
}

type ProfilerCall = unsafe extern "C" fn() -> i32;

struct ProfiledProjectionRuntime {
    inner: NativeProjectionRequestRuntime,
    _cudart: libloading::Library,
    start: ProfilerCall,
    stop: ProfilerCall,
}

impl ProfiledProjectionRuntime {
    unsafe fn load(
        inner: NativeProjectionRequestRuntime,
        cudart: impl AsRef<OsStr>,
    ) -> Result<Self, ProfiledProjectionError> {
        // SAFETY: the live gate supplies the CUDA 13 runtime used by the exact
        // native image. The retained Library outlives both copied symbols.
        let library = unsafe { libloading::Library::new(cudart) }
            .map_err(|error| ProfiledProjectionError::Load(error.to_string()))?;
        // SAFETY: CUDA Runtime's profiler APIs have this stable C signature.
        let start = *unsafe { library.get::<ProfilerCall>(b"cudaProfilerStart\0") }
            .map_err(|error| ProfiledProjectionError::Load(error.to_string()))?;
        // SAFETY: CUDA Runtime's profiler APIs have this stable C signature.
        let stop = *unsafe { library.get::<ProfilerCall>(b"cudaProfilerStop\0") }
            .map_err(|error| ProfiledProjectionError::Load(error.to_string()))?;
        Ok(Self {
            inner,
            _cudart: library,
            start,
            stop,
        })
    }
}

#[derive(Debug)]
enum ProfiledProjectionError {
    Native(NativeProjectionRequestError),
    Load(String),
    Profiler {
        operation: &'static str,
        status: i32,
    },
}

impl From<NativeProjectionRequestError> for ProfiledProjectionError {
    fn from(value: NativeProjectionRequestError) -> Self {
        Self::Native(value)
    }
}

impl fmt::Display for ProfiledProjectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(error) => error.fmt(formatter),
            Self::Load(detail) => write!(formatter, "load CUDA profiler API: {detail}"),
            Self::Profiler { operation, status } => {
                write!(formatter, "{operation} failed with CUDA status {status}")
            }
        }
    }
}

impl StdError for ProfiledProjectionError {}

impl ProjectionRequestRuntime for ProfiledProjectionRuntime {
    type Error = ProfiledProjectionError;
    type Context = NativeProjectionContext;
    type Program = NativeProjectionProgram;
    type Table = NativeProjectionTable;
    type Result = NativeProjectionResult;

    fn complete_backend_digest(
        &self,
    ) -> cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfDigest256 {
        self.inner.complete_backend_digest()
    }

    fn create_context(
        &mut self,
        limits: ProjectionRequestLimits,
    ) -> Result<Self::Context, Self::Error> {
        Ok(self.inner.create_context(limits)?)
    }

    fn compile_program(
        &mut self,
        context: &mut Self::Context,
        program: &cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfOwnedProgramDesc,
    ) -> Result<Self::Program, Self::Error> {
        Ok(self.inner.compile_program(context, program)?)
    }

    fn import_table(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        input: &BoundInput,
    ) -> Result<Self::Table, Self::Error> {
        Ok(self.inner.import_table(context, program, input)?)
    }

    fn execute(
        &mut self,
        context: &mut Self::Context,
        program: &mut Self::Program,
        input: &mut Self::Table,
    ) -> Result<Self::Result, Self::Error> {
        // SAFETY: the retained CUDA runtime exports this process-global API.
        let start = unsafe { (self.start)() };
        if start != 0 {
            return Err(ProfiledProjectionError::Profiler {
                operation: "cudaProfilerStart",
                status: start,
            });
        }
        let result = self.inner.execute(context, program, input);
        // Stop immediately after cugeo_geometry_cudf_execute returns its published result.
        // Host export and every release remain in the adapter's later stages.
        // SAFETY: paired with the successful start above.
        let stop = unsafe { (self.stop)() };
        if stop != 0 {
            return Err(ProfiledProjectionError::Profiler {
                operation: "cudaProfilerStop",
                status: stop,
            });
        }
        Ok(result?)
    }

    fn validate_result(
        &mut self,
        result: &mut Self::Result,
        expected_fields: &[Field],
        expected_row_count: u64,
        maximum_rows: u64,
    ) -> Result<(), Self::Error> {
        Ok(self
            .inner
            .validate_result(result, expected_fields, expected_row_count, maximum_rows)?)
    }

    fn export_host(
        &mut self,
        result: &mut Self::Result,
        expected_fields: &[Field],
        expected_row_count: u64,
        maximum_rows: u64,
    ) -> Result<cugeo_geometry_execution::projection_request::ProjectionHostResult, Self::Error>
    {
        Ok(self
            .inner
            .export_host(result, expected_fields, expected_row_count, maximum_rows)?)
    }

    fn release_result(&mut self, result: Self::Result) {
        self.inner.release_result(result);
    }

    fn release_table(&mut self, table: Self::Table) {
        self.inner.release_table(table);
    }

    fn release_program(&mut self, program: Self::Program) {
        self.inner.release_program(program);
    }

    fn release_context(&mut self, context: Self::Context) {
        self.inner.release_context(context);
    }
}

fn live_mixed_adapter() -> ProjectionRequestAdapter<NativeProjectionRequestRuntime> {
    let schema = literal_schema();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the required live gate supplies one exact current C ABI public image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    )
}

fn host_column(
    logical_type: u32,
    nullable: bool,
    rows: u64,
    values: *mut c_void,
    values_bytes: u64,
    validity: &mut [u8],
) -> CugeoGeometryCudfMutableHostColumnDesc {
    CugeoGeometryCudfMutableHostColumnDesc {
        field_id: 0,
        logical_type,
        decimal_precision: 0,
        decimal_scale: 0,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: CugeoGeometryCudfDigest256 { bytes: [1; 32] },
        nullable: u32::from(nullable),
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        row_count: rows,
        values,
        values_bytes,
        text_offsets: ptr::null_mut(),
        text_offsets_bytes: 0,
        text_chars: ptr::null_mut(),
        text_chars_bytes: 0,
        validity: validity.as_mut_ptr(),
        validity_bytes: validity.len() as u64,
        ..CugeoGeometryCudfMutableHostColumnDesc::new()
    }
}

fn consume_mixed_arrow(
    support: &TestSupport,
    export: &cugeo_geometry_execution::native_projection_request::NativeProjectionArrowExport,
    stream: usize,
    rows: usize,
) {
    let row_count = rows as u64;
    let schema = export.schema();
    assert_eq!(schema.n_children, 7);
    // SAFETY: the live Arrow schema root retains exactly seven child pointers
    // and their NUL-terminated names through this inspection.
    let children = unsafe { std::slice::from_raw_parts(schema.children, 7) };
    assert_eq!(
        children
            .iter()
            .map(|child| {
                assert!(!child.is_null());
                // SAFETY: established by the live Arrow schema contract above.
                unsafe { CStr::from_ptr((**child).name) }.to_bytes()
            })
            .collect::<Vec<_>>(),
        [
            b"float".as_slice(),
            b"field-alias",
            b"missing",
            b"truth",
            b"small",
            b"large",
            b"truth-again",
        ]
    );
    let mut float = vec![0_u64; rows];
    let mut field = vec![0_i32; rows];
    let mut missing = vec![i64::MAX; rows];
    let mut truth = vec![0_u8; rows];
    let mut small = vec![0_i32; rows];
    let mut large = vec![0_i64; rows];
    let mut truth_again = vec![0_u8; rows];
    let mut validity = std::array::from_fn::<_, 7, _>(|_| vec![0xff_u8; rows]);
    let mut columns = [
        host_column(
            CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            false,
            row_count,
            float.as_mut_ptr().cast(),
            (float.len() * size_of::<u64>()) as u64,
            &mut validity[0],
        ),
        host_column(
            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            true,
            row_count,
            field.as_mut_ptr().cast(),
            (field.len() * size_of::<i32>()) as u64,
            &mut validity[1],
        ),
        host_column(
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            true,
            row_count,
            missing.as_mut_ptr().cast(),
            (missing.len() * size_of::<i64>()) as u64,
            &mut validity[2],
        ),
        host_column(
            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
            false,
            row_count,
            truth.as_mut_ptr().cast(),
            truth.len() as u64,
            &mut validity[3],
        ),
        host_column(
            CUGEO_GEOMETRY_CUDF_TYPE_INT32,
            false,
            row_count,
            small.as_mut_ptr().cast(),
            (small.len() * size_of::<i32>()) as u64,
            &mut validity[4],
        ),
        host_column(
            CUGEO_GEOMETRY_CUDF_TYPE_INT64,
            false,
            row_count,
            large.as_mut_ptr().cast(),
            (large.len() * size_of::<i64>()) as u64,
            &mut validity[5],
        ),
        host_column(
            CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
            false,
            row_count,
            truth_again.as_mut_ptr().cast(),
            truth_again.len() as u64,
            &mut validity[6],
        ),
    ];
    let mut table = CugeoGeometryCudfMutableHostTableDesc {
        shape: CUGEO_GEOMETRY_CUDF_SHAPE_RELATION,
        row_count,
        column_count: columns.len() as u64,
        columns: columns.as_mut_ptr(),
        ..CugeoGeometryCudfMutableHostTableDesc::new()
    };
    support.consume(export.schema(), export.device_array(), stream, &mut table);
    assert_eq!(float, vec![0x7ff8_0000_0000_0042; rows]);
    // Arrow/libcudf may preserve physical payloads under NULL bits. Only valid
    // rows have value semantics; validity below is the authority for NULLs.
    for row in (0..rows).step_by(2) {
        assert_eq!(field[row], row as i32 + 7);
    }
    assert_eq!(truth, vec![1; rows]);
    assert_eq!(small, vec![i32::MIN; rows]);
    assert_eq!(large, vec![i64::MIN + 17; rows]);
    assert_eq!(truth_again, truth);
    assert_eq!(validity[0], vec![1; rows]);
    assert_eq!(
        validity[1],
        (0..rows)
            .map(|row| u8::from(row % 2 == 0))
            .collect::<Vec<_>>()
    );
    assert_eq!(validity[2], vec![0; rows]);
    for valid in &validity[3..] {
        assert_eq!(*valid, vec![1; rows]);
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO; run tools/live_tests.py"]
fn exact_public_mixed_result_survives_callers_and_arrow_libcudf_lifetimes() {
    assert!(std::env::var_os("CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO").is_some());
    // SAFETY: the required exact-image gate supplies the matching build-tree
    // test-support sibling and retains it through every call.
    let support = unsafe { TestSupport::load() };
    let projection = mixed_projection();

    // Zero-row Arrow projection publishes empty roots whose release retires
    // the export closure exactly; ordinary zero-row host execution follows.
    {
        let mut adapter = live_mixed_adapter();
        let mut retained = adapter
            .execute_retained(&literal_input(0), &projection)
            .unwrap();
        let consumer_context = retained.consumer_context();
        // SAFETY: exact matching test-support image and retained-result lifetime.
        let context = unsafe { retained.test_support_context_handle() };
        let before = support.telemetry(context);
        let consumer = CugeoGeometryCudfCudaConsumer {
            device_ordinal: consumer_context.device_ordinal,
            cuda_context: consumer_context.cuda_context,
            consumer_stream: consumer_context.execution_stream,
            context_identity: consumer_context.context_identity,
            ..CugeoGeometryCudfCudaConsumer::new()
        };
        // SAFETY: the consumer is exact and the retained result outlives both
        // root releases.
        let mut export = unsafe { retained.export_arrow_device(&consumer) }.unwrap();
        export.release_device_array();
        export.release_schema();
        let retired = support.telemetry(context);
        assert_eq!(retired.live_export_reservations, 0);
        assert_eq!(retired.live_export_resource_adaptors, 0);
        assert_eq!(
            retired.available_device_bytes,
            before.available_device_bytes
        );
        drop(retained);
        assert_eq!(
            adapter
                .execute(&literal_input(0), &projection)
                .unwrap()
                .row_count(),
            0
        );
    }

    let rows = 3;
    {
        for schema_first in [true, false] {
            let mut adapter = live_mixed_adapter();
            let mut retained = adapter
                .execute_retained(&literal_input(rows), &projection)
                .unwrap();
            let consumer_context = retained.consumer_context();
            // SAFETY: `support` is the exact build-tree sibling and all calls stay
            // within the retained result's lifetime.
            let context = unsafe { retained.test_support_context_handle() };
            let before = support.telemetry(context);
            assert_eq!(before.live_queries, 0);
            assert_eq!(before.live_input_reservations, 0);
            assert_eq!(before.live_result_reservations, 1);
            assert_eq!(before.live_export_reservations, 0);
            assert_eq!(before.published_result_reservations, 1);
            assert_eq!(before.retired_result_reservations, 0);

            let consumer = CugeoGeometryCudfCudaConsumer {
                device_ordinal: consumer_context.device_ordinal,
                cuda_context: consumer_context.cuda_context,
                consumer_stream: consumer_context.execution_stream,
                context_identity: consumer_context.context_identity,
                ..CugeoGeometryCudfCudaConsumer::new()
            };
            let rejected = CugeoGeometryCudfCudaConsumer {
                device_ordinal: consumer.device_ordinal + 1,
                ..consumer
            };
            // SAFETY: the deliberately inconsistent descriptor is fully
            // initialized; the wrapper must reject it before native export.
            let error = unsafe { retained.export_arrow_device(&rejected) }
                .err()
                .expect("wrong-device consumer must fail closed");
            assert_eq!(
                error.operation(),
                "cugeo_geometry_cudf_result_export_arrow_device"
            );
            assert_eq!(support.telemetry(context), before);
            // SAFETY: the retained native execution stream stays live through both
            // independent roots and the synchronous libcudf consumer.
            let mut export = unsafe { retained.export_arrow_device(&consumer) }.unwrap();
            consume_mixed_arrow(&support, &export, consumer_context.execution_stream, rows);
            let exported = support.telemetry(context);
            assert_eq!(exported.live_export_reservations, 1);
            assert_eq!(exported.live_export_resource_adaptors, 1);
            assert_eq!(exported.admitted_export_reservations, 1);
            assert_eq!(exported.constructed_export_resource_adaptors, 1);
            assert_eq!(exported.destroyed_export_resource_adaptors, 0);
            let export_charge = exported.admitted_device_bytes - before.admitted_device_bytes;
            assert_eq!(
                before.available_device_bytes - exported.available_device_bytes,
                export_charge
            );
            if rows != 0 {
                assert!(export_charge > 0);
            }

            if schema_first {
                export.release_schema();
            } else {
                export.release_device_array();
            }
            let after_first_root = support.telemetry(context);
            if schema_first {
                // Metadata retirement does not retire the device/export closure.
                assert_eq!(after_first_root, exported);
            } else {
                // The device root owns the reservation/adaptor; its retirement is
                // exact even while the independently releasable schema remains.
                assert_eq!(after_first_root.live_export_reservations, 0);
                assert_eq!(after_first_root.live_export_resource_adaptors, 0);
                assert_eq!(after_first_root.destroyed_export_resource_adaptors, 1);
                assert_eq!(
                    after_first_root.available_device_bytes,
                    before.available_device_bytes
                );
            }
            if schema_first {
                export.release_device_array();
            } else {
                export.release_schema();
            }
            let retired = support.telemetry(context);
            assert_eq!(retired.live_export_reservations, 0);
            assert_eq!(retired.live_export_resource_adaptors, 0);
            assert_eq!(retired.destroyed_export_resource_adaptors, 1);
            assert_eq!(
                retired.available_device_bytes,
                before.available_device_bytes
            );
            export.release_schema();
            export.release_device_array();
            assert_eq!(support.telemetry(context), retired);
            drop(export);
            drop(retained);

            let retry = adapter.execute(&literal_input(rows), &projection).unwrap();
            assert_eq!(retry.row_count(), rows as u64);
        }
    }

    // The Arrow roots themselves retain the mixed result binding after its
    // public result and every original caller handle have retired.
    let mut adapter = live_mixed_adapter();
    let mut retained = adapter
        .execute_retained(&literal_input(3), &projection)
        .unwrap();
    let consumer_context = retained.consumer_context();
    let consumer = CugeoGeometryCudfCudaConsumer {
        device_ordinal: consumer_context.device_ordinal,
        cuda_context: consumer_context.cuda_context,
        consumer_stream: consumer_context.execution_stream,
        context_identity: consumer_context.context_identity,
        ..CugeoGeometryCudfCudaConsumer::new()
    };
    // SAFETY: same exact retained execution stream contract as above.
    let mut export = unsafe { retained.export_arrow_device(&consumer) }.unwrap();
    drop(retained);
    drop(adapter);
    consume_mixed_arrow(&support, &export, consumer_context.execution_stream, 3);
    export.release_device_array();
    export.release_schema();
    drop(export);
    let mut retry_adapter = live_mixed_adapter();
    assert_eq!(
        retry_adapter
            .execute(&literal_input(3), &projection)
            .unwrap()
            .row_count(),
        3
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_profiles_mixed_projection_execution_range() {
    let schema = literal_schema();
    let projection = mixed_projection();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the profile gate supplies one exact current C ABI public image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let cudart = std::env::var_os("CUGEO_GEOMETRY_CUDF_CUDART_LIBRARY")
        .unwrap_or_else(|| "libcudart.so.13".into());
    // SAFETY: this profile-only test retains the loaded CUDA Runtime through
    // adapter teardown and invokes only its stable profiler entry points.
    let runtime = unsafe { ProfiledProjectionRuntime::load(runtime, cudart) }.unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let result = adapter.execute(&literal_input(3), &projection).unwrap();
    assert_mixed_projection_result(&result, 3);
    println!("phase5-projection-profile-v1 rows=3 columns=7 source_validity=101 result=correct");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_profiles_is_null_projection_execution_range() {
    let schema = is_null_schema();
    let projection = is_null_projection();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the profile gate supplies one exact current C ABI public image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let cudart = std::env::var_os("CUGEO_GEOMETRY_CUDF_CUDART_LIBRARY")
        .unwrap_or_else(|| "libcudart.so.13".into());
    // SAFETY: this profile-only test retains the loaded CUDA Runtime through
    // adapter teardown and invokes only its stable profiler entry points.
    let runtime = unsafe { ProfiledProjectionRuntime::load(runtime, cudart) }.unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let result = adapter.execute(&is_null_input(3), &projection).unwrap();
    assert_eq!(result.row_count(), 3);
    for ordinal in [1_usize, 3, 5, 7] {
        assert_eq!(
            result.columns()[ordinal].values(),
            &ProjectionHostValues::Boolean(vec![0, 1, 0])
        );
    }
    assert_eq!(
        result.columns()[12].values(),
        &ProjectionHostValues::Boolean(vec![1, 1, 1])
    );
    println!("phase5-is-null-profile-v1 rows=3 columns=14 source_validity=101 result=correct");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_profiles_boolean_logic_arena_execution_range() {
    let schema = logic_profile_schema();
    let projection = logic_profile_projection();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the profile gate supplies one exact current C ABI public image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let cudart = std::env::var_os("CUGEO_GEOMETRY_CUDF_CUDART_LIBRARY")
        .unwrap_or_else(|| "libcudart.so.13".into());
    // SAFETY: the exact CUDA Runtime stays loaded through adapter teardown; the
    // wrapper brackets only the canonical scalar-DAG public execution call.
    let runtime = unsafe { ProfiledProjectionRuntime::load(runtime, cudart) }.unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let result = adapter
        .execute(&logic_profile_input(), &projection)
        .unwrap();
    assert_logic_profile_result(&result);
    println!(
        "phase5-logic-profile-v1 rows=3 columns=46 boolean_data_bytes=138 validity_columns=31 validity_bytes=93 result=correct"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_profiles_to_int64_arena_execution_range() {
    let schema = to_int64_profile_schema();
    let projection = to_int64_profile_projection();
    let implementation = implementation();
    let config = NativeProjectionRuntimeConfig::new(
        NativeProjectionResources::development(),
        expected_backend_digest(),
    );
    // SAFETY: the profile gate supplies one exact current C ABI public image.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let cudart = std::env::var_os("CUGEO_GEOMETRY_CUDF_CUDART_LIBRARY")
        .unwrap_or_else(|| "libcudart.so.13".into());
    // SAFETY: the exact CUDA Runtime stays loaded through adapter teardown;
    // the wrapper brackets only this canonical one-query public execution.
    let runtime = unsafe { ProfiledProjectionRuntime::load(runtime, cudart) }.unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let result = adapter
        .execute(&to_int64_profile_input(), &projection)
        .unwrap();
    assert_to_int64_profile_result(&result);
    println!("phase5-to-int64-profile-v1 rows=3 columns=12 int64-columns=8 boolean-columns=4 unique-int32-casts=5 int32-cast-output-occurrences=6 direct-int64-identity-output-occurrences=2 validity-columns=5 result=correct");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_projects_ordered_mixed_fields_and_literals_to_host() {
    run_exact_public_dso_mixed_projection(3);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_projects_ordered_mixed_fields_and_literals_for_zero_rows() {
    run_exact_public_dso_mixed_projection(0);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_projects_bounded_is_null_to_host() {
    run_exact_public_dso_is_null_projection(3);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_projects_bounded_is_null_for_zero_rows() {
    run_exact_public_dso_is_null_projection(0);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_projects_field_only_is_null_with_relational_memory() {
    run_exact_public_dso_field_only_is_null_projection();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_mixed_projection_respects_relational_cap_and_normal_retry() {
    let schema = literal_schema();
    let projection = mixed_projection();
    let implementation = implementation();
    let mut resources = NativeProjectionResources::development();
    resources.relational_device_bytes = 256;
    let config = NativeProjectionRuntimeConfig::new(resources, expected_backend_digest());
    // SAFETY: the exact-image gate supplies one current C ABI DSO. The intentionally small relational cap is still valid.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let error = adapter.execute(&literal_input(3), &projection).unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::projection_request::ProjectionRequestStage::Execution
    );
    assert_eq!(
        error.native_status(),
        Some(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED),
        "{error}"
    );

    run_exact_public_dso_mixed_projection(3);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_public_dso_is_null_projection_rejects_cap_then_fresh_context_succeeds() {
    let schema = is_null_schema();
    let projection = is_null_projection();
    let implementation = implementation();
    let mut resources = NativeProjectionResources::development();
    resources.relational_device_bytes = 256;
    let config = NativeProjectionRuntimeConfig::new(resources, expected_backend_digest());
    // SAFETY: the exact-image gate supplies one current C ABI image. The deliberately small cap tests deterministic rejection.
    let runtime = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .unwrap();
    let mut adapter = ProjectionRequestAdapter::new(
        runtime,
        ProjectionRequestConfig::new(schema, implementation),
    );
    let error = adapter.execute(&is_null_input(3), &projection).unwrap_err();
    assert_eq!(
        error.stage(),
        cugeo_geometry_execution::projection_request::ProjectionRequestStage::Execution
    );
    assert_eq!(
        error.native_status(),
        Some(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED),
        "{error}"
    );

    // This helper creates a fresh normal-cap context. Same-context coordinator
    // recovery remains a separate native test obligation.
    run_exact_public_dso_is_null_projection(3);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn exact_image_loader_rejects_a_wrong_backend_pin() {
    let mut wrong = expected_backend_digest();
    wrong.bytes[0] ^= 0xff;
    let config =
        NativeProjectionRuntimeConfig::new(NativeProjectionResources::development(), wrong);
    // SAFETY: this deliberately loads the same exact current C ABI image with a
    // mismatched expected identity and must reject before context creation.
    let error = unsafe {
        NativeProjectionRequestRuntime::load(
            PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap()),
            config,
        )
    }
    .err()
    .expect("wrong backend pin must reject the image");
    assert_eq!(error.operation(), "cugeo_geometry_cudf_get_build_identity");
    assert!(error.to_string().contains("bootstrapped backend digest"));
}

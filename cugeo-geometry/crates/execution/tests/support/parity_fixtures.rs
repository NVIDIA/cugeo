// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The stage programs and inputs the parity and live tests submit, and the
//! SDK identity they run against.

use super::*;

#[cfg(feature = "cudf-request")]
pub const GROUPED_SPATIAL_COUNT_SQL: &str = "SELECT z.key AS key, count(*) AS count FROM points p JOIN zones z ON ST_Intersects(p.geom,z.geom) GROUP BY z.key";

pub fn owned_for_plan(
    plan: &cugeo_geometry_plan::CanonicalPlan,
    unit_golden: bool,
) -> CugeoGeometryCudfOwnedProgramDesc {
    owned_for_plan_with_target(plan, unit_golden, ContractTarget::default())
}

pub fn owned_for_plan_with_target(
    plan: &cugeo_geometry_plan::CanonicalPlan,
    unit_golden: bool,
    contract_target: ContractTarget,
) -> CugeoGeometryCudfOwnedProgramDesc {
    owned_for_plan_with_target_and_contracts(plan, unit_golden, contract_target).0
}

pub fn owned_for_plan_with_target_and_contracts(
    plan: &cugeo_geometry_plan::CanonicalPlan,
    unit_golden: bool,
    contract_target: ContractTarget,
) -> (CugeoGeometryCudfOwnedProgramDesc, Vec<serde_json::Value>) {
    let limits = CapabilityLimits::default();
    let namespace = if unit_golden {
        "abi-test"
    } else {
        "abi-hostile"
    };
    let implementation = ImplementationIdentity::try_new(
        namespace,
        if unit_golden {
            "fixed-records"
        } else {
            "records"
        },
        1,
        if unit_golden {
            "11".repeat(32)
        } else {
            "33".repeat(32)
        },
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([(
            if unit_golden {
                "fixture.rs".into()
            } else {
                "hostile.rs".into()
            },
            if unit_golden {
                "22".repeat(32)
            } else {
                "44".repeat(32)
            },
        )]),
        limits,
    )
    .unwrap();
    let program = lower_with_options(
        plan,
        &implementation,
        contract_target,
        PhysicalLimits::default(),
        limits,
    )
    .unwrap();
    let contracts = program
        .selected_capabilities()
        .iter()
        .map(|selection| serde_json::to_value(selection.contract()).unwrap())
        .collect();
    let digest = CugeoGeometryCudfDigest256 { bytes: [9; 32] };
    let owned = match cugeo_geometry_execution::planning::physical::select::select_stage_program(
        plan,
        &program,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        digest,
    ) {
        Ok(owned) => owned,
        Err(
            cugeo_geometry_execution::planning::physical::select::StageProgramError::NotExecutable(
                _,
            ),
        ) => one_operation_stages(&program, plan, digest).unwrap(),
        Err(error) => panic!("{error}"),
    };
    (owned, contracts)
}

pub fn unit_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot::default();
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let unit = builder.unit().unwrap();
    let plan = match builder.bind(&unit).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("unit fixture must bind: {other:#?}"),
    };
    owned_for_plan(&plan, true)
}

pub fn pair_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let input = |name: &str, id| InputSchema {
        name: name.into(),
        fields: vec![Field {
            id: FieldId(id),
            name: "value".into(),
            value_type: ValueType::int64(id == 2),
        }],
        shape: Shape::Vector,
        row_domain: format!("{name}-rows"),
        active_geometry: None,
        host: None,
    };
    let schema = SchemaSnapshot {
        version: "abi-pairs:1".into(),
        inputs: vec![input("left", 1), input("right", 2)],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let left = builder.read("left").unwrap();
    let right = builder.read("right").unwrap();
    let left_source = builder.source_field(&left, FieldId(1)).unwrap();
    let right_source = builder.source_field(&right, FieldId(2)).unwrap();
    let left_value = builder.field(&left_source).unwrap();
    let right_value = builder.field(&right_source).unwrap();
    let reversed = builder
        .call(Operation::Equal, &[&right_value, &left_value])
        .unwrap();
    let plan = match builder
        .bind_pairs(
            &left,
            &right,
            &reversed,
            PairPolicy::Positional,
            NullConversion::Preserve,
        )
        .unwrap()
    {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("pair fixture must bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

pub fn catalog_x_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot::default();
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let unit = builder.unit().unwrap();
    let point_type = cugeo_geometry_plan::geometry_wkt_literal_type("POINT (1 2)").unwrap();
    let point = builder
        .literal(
            &Literal::GeometryWkt {
                text: "POINT (1 2)".into(),
            },
            &point_type,
        )
        .unwrap();
    let x = builder.call(Operation::X, &[&point]).unwrap();
    let projected = builder.project(&unit, &[("x", &x)]).unwrap();
    let plan = match builder.bind(&projected).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("catalog X fixture must bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

pub fn catalog_date_trunc_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot {
        version: "catalog-date-trunc:1".into(),
        inputs: vec![InputSchema {
            name: "events".into(),
            fields: vec![Field {
                id: FieldId(1),
                name: "timestamp".into(),
                value_type: ValueType::timestamp(TimeUnit::Millisecond, false),
            }],
            shape: Shape::Relation,
            row_domain: "event-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let events = builder.read("events").unwrap();
    let timestamp_source = builder.source_field(&events, FieldId(1)).unwrap();
    let timestamp = builder.field(&timestamp_source).unwrap();
    let month = builder
        .literal(&Literal::Text("month".into()), &ValueType::text(false))
        .unwrap();
    let truncated = builder
        .call(Operation::DateTrunc, &[&month, &timestamp])
        .unwrap();
    let projected = builder.project(&events, &[("month", &truncated)]).unwrap();
    let plan = match builder.bind(&projected).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("catalog DateTrunc fixture must bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

/// `ST_AsBinary(shape, 'XDR')` over a relation of Points: a test forges its
/// byte order literal into another operand.
pub fn catalog_wkb_byte_order_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot {
        version: "catalog-wkb-order:1".into(),
        inputs: vec![InputSchema {
            name: "shapes".into(),
            fields: vec![Field {
                id: FieldId(1),
                name: "shape".into(),
                value_type: ValueType::geometry([Family::Point], false),
            }],
            shape: Shape::Relation,
            row_domain: "shape-rows".into(),
            active_geometry: Some(FieldId(1)),
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let shapes = builder.read("shapes").unwrap();
    let shape_source = builder.source_field(&shapes, FieldId(1)).unwrap();
    let shape = builder.field(&shape_source).unwrap();
    let order = builder
        .literal(&Literal::Text("XDR".into()), &ValueType::text(false))
        .unwrap();
    let written = builder
        .call(Operation::AsBinary, &[&shape, &order])
        .unwrap();
    let projected = builder.project(&shapes, &[("wkb", &written)]).unwrap();
    let plan = match builder.bind(&projected).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("catalog WKB byte-order fixture must bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

pub fn repeated_read_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot {
        version: "abi-native-read-alias:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![
                Field {
                    id: FieldId(1),
                    name: "value".into(),
                    value_type: ValueType::int64(false),
                },
                Field {
                    id: FieldId(2),
                    name: "flag".into(),
                    value_type: ValueType::boolean(true),
                },
            ],
            shape: Shape::Relation,
            row_domain: "rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let left = builder.read("input").unwrap();
    let right = builder.read("input").unwrap();
    let condition = builder
        .literal(&Literal::Boolean(true), &ValueType::boolean(false))
        .unwrap();
    let joined = builder
        .join(&left, &right, EngineJoin::Inner, &condition)
        .unwrap();
    let plan = match builder.bind(&joined).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("repeated Read parity fixture must bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

pub fn spatial_fixture(srid: Option<i32>) -> CugeoGeometryCudfOwnedProgramDesc {
    let mut schema = SchemaSnapshot {
        version: "abi-spatial-order:1".into(),
        inputs: vec![
            InputSchema {
                name: "points".into(),
                fields: vec![Field {
                    id: FieldId(10),
                    name: "geom".into(),
                    value_type: ValueType::geometry([Family::Point], true),
                }],
                shape: Shape::Relation,
                row_domain: "point-rows".into(),
                active_geometry: Some(FieldId(10)),
                host: None,
            },
            InputSchema {
                name: "zones".into(),
                fields: vec![Field {
                    id: FieldId(20),
                    name: "geom".into(),
                    value_type: ValueType::geometry([Family::Polygon], true),
                }],
                shape: Shape::Relation,
                row_domain: "zone-rows".into(),
                active_geometry: Some(FieldId(20)),
                host: None,
            },
        ],
        ..Default::default()
    };
    if let Some(srid) = srid {
        for input in &mut schema.inputs {
            let cugeo_geometry_plan::DataType::Geometry(geometry) =
                &mut input.fields[0].value_type.data
            else {
                unreachable!()
            };
            geometry
                .properties
                .iter_mut()
                .find(|p| p.id == "spatial:crs")
                .unwrap()
                .value = cugeo_geometry_plan::PropertyState::Uniform(Some(
                cugeo_geometry_plan::PropertyValue::Crs(cugeo_geometry_plan::Crs::Opaque {
                    producer: "postgis:srid".into(),
                    identity: srid.to_string(),
                }),
            ));
        }
    }
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let points = builder.read("points").unwrap();
    let zones = builder.read("zones").unwrap();
    let point_source = builder.source_field(&points, FieldId(10)).unwrap();
    let zone_source = builder.source_field(&zones, FieldId(20)).unwrap();
    let point = builder.field(&point_source).unwrap();
    let zone = builder.field(&zone_source).unwrap();
    let reversed = builder
        .call(Operation::Intersects, &[&zone, &point])
        .unwrap();
    let joined = builder
        .join(&zones, &points, EngineJoin::Left, &reversed)
        .unwrap();
    let plan = match builder.bind(&joined).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("spatial fixture must bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

pub fn aggregate_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot {
        version: "abi-native-aggregate:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![
                Field {
                    id: FieldId(1),
                    name: "key".into(),
                    value_type: ValueType::int32(false),
                },
                Field {
                    id: FieldId(2),
                    name: "value".into(),
                    value_type: ValueType::int64(true),
                },
            ],
            shape: Shape::Relation,
            row_domain: "aggregate-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").unwrap();
    let key_source = builder.source_field(&input, FieldId(1)).unwrap();
    let value_source = builder.source_field(&input, FieldId(2)).unwrap();
    let key = builder.field(&key_source).unwrap();
    let value = builder.field(&value_source).unwrap();
    let aggregate = builder
        .aggregate(
            &input,
            &[("key", &key)],
            &[
                ("rows", EngineCount::Rows),
                ("valid", EngineCount::Valid(&value)),
            ],
        )
        .unwrap();
    let plan = match builder.bind(&aggregate).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("aggregate fixture must bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

pub fn grouped_spatial_count_variants() -> [(Operation, bool, &'static str); 10] {
    [
        (Operation::Intersects, false, ""),
        (Operation::Intersects, true, "intersects-region-point"),
        (Operation::Contains, false, "contains-point-region"),
        (Operation::Contains, true, "contains-region-point"),
        (Operation::Within, false, "within-point-region"),
        (Operation::Within, true, "within-region-point"),
        (Operation::Covers, false, "covers-point-region"),
        (Operation::Covers, true, "covers-region-point"),
        (Operation::CoveredBy, false, "covered-by-point-region"),
        (Operation::CoveredBy, true, "covered-by-region-point"),
    ]
}

/// Pairs each grouped spatial-count variant with its Phase 4 topology query
/// after checking that the variant table and the topology matrix agree.
pub fn grouped_spatial_count_topologies() -> Vec<(
    (Operation, bool, &'static str),
    &'static phase4_exploration_common::Phase4TopologyQuery,
)> {
    let variants = grouped_spatial_count_variants();
    let matrix = phase4_exploration_common::phase4_topology_matrix();
    assert_eq!(variants.len(), matrix.topologies.len());
    variants
        .into_iter()
        .zip(&matrix.topologies)
        .inspect(|((operation, region_point, variant), topology)| {
            let operation_name = match operation {
                Operation::Intersects => "Intersects",
                Operation::Contains => "Contains",
                Operation::Within => "Within",
                Operation::Covers => "Covers",
                Operation::CoveredBy => "CoveredBy",
                _ => panic!("unexpected grouped topology operation"),
            };
            let expected_variant = if variant.is_empty() {
                "intersects-point-region"
            } else {
                variant
            };
            assert_eq!(topology.name, expected_variant);
            assert_eq!(topology.predicate, operation_name);
            assert_eq!(
                topology.operand_order,
                if *region_point {
                    "region-point"
                } else {
                    "point-region"
                }
            );
        })
        .collect()
}

pub fn direct_projection_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot {
        version: "native-direct-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![
                Field {
                    id: FieldId(1),
                    name: "flag".into(),
                    value_type: ValueType::boolean(false),
                },
                Field {
                    id: FieldId(2),
                    name: "small".into(),
                    value_type: ValueType::int32(true),
                },
                Field {
                    id: FieldId(3),
                    name: "large".into(),
                    value_type: ValueType::int64(false),
                },
                Field {
                    id: FieldId(4),
                    name: "measure".into(),
                    value_type: ValueType::float64(true),
                },
            ],
            shape: Shape::Relation,
            row_domain: "direct-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").expect("direct projection read");
    let mut fields = Vec::new();
    for id in 1..=4 {
        let source = builder
            .source_field(&input, FieldId(id))
            .expect("direct projection source field");
        fields.push(builder.field(&source).expect("direct projection field"));
    }
    let projected = builder
        .project(
            &input,
            &[
                ("measure", &fields[3]),
                ("flag", &fields[0]),
                ("small", &fields[1]),
                ("large", &fields[2]),
            ],
        )
        .expect("direct projection");
    let plan = match builder.bind(&projected).expect("bind direct projection") {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("direct projection did not bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

pub fn literal_projection_fixture() -> CugeoGeometryCudfOwnedProgramDesc {
    let schema = SchemaSnapshot {
        version: "native-literal-projection:1".into(),
        inputs: vec![InputSchema {
            name: "input".into(),
            fields: vec![Field {
                id: FieldId(1),
                name: "source".into(),
                value_type: ValueType::int32(true),
            }],
            shape: Shape::Relation,
            row_domain: "literal-projection-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let input = builder.read("input").expect("literal projection read");
    let source = builder
        .source_field(&input, FieldId(1))
        .expect("literal projection source field");
    let field = builder.field(&source).expect("literal projection field");
    let boolean = builder
        .literal(&Literal::Boolean(true), &ValueType::boolean(false))
        .expect("Boolean literal");
    let int32 = builder
        .literal(&Literal::Int32(i32::MIN), &ValueType::int32(false))
        .expect("Int32 literal");
    let int64 = builder
        .literal(&Literal::Int64(i64::MIN + 17), &ValueType::int64(false))
        .expect("Int64 literal");
    let float64 = builder
        .literal(
            &Literal::Float64(0x7ff8_0000_0000_0042),
            &ValueType::float64(false),
        )
        .expect("Float64 literal");
    let typed_null = builder
        .literal(&Literal::Null, &ValueType::int64(true))
        .expect("typed null literal");
    let projected = builder
        .project(
            &input,
            &[
                ("float", &float64),
                ("field-alias", &field),
                ("missing", &typed_null),
                ("truth", &boolean),
                ("small", &int32),
                ("large", &int64),
                ("truth-again", &boolean),
            ],
        )
        .expect("literal projection");
    let plan = match builder.bind(&projected).expect("bind literal projection") {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("literal projection did not bind: {other:#?}"),
    };
    owned_for_plan(&plan, false)
}

pub fn literal_projection_input(rows: usize) -> CugeoGeometryCudfOwnedInputDesc {
    let domain = Arc::new(RowDomain::try_new("literal-projection-rows", rows as u64).unwrap());
    let values = (0..rows).map(|value| value as i32 + 7).collect::<Vec<_>>();
    let columns = vec![(
        Field {
            id: FieldId(1),
            name: "source".into(),
            value_type: ValueType::int32(true),
        },
        BoundColumn::try_new_host(
            domain.clone(),
            ValueType::int32(true),
            HostColumnValues::Int32(Arc::from(values)),
            HostValidity::AllValid,
        )
        .unwrap(),
    )];
    let table = BoundTable::try_new(InputId::try_new("input").unwrap(), domain, columns).unwrap();
    let input = BoundInput::try_new(table, vec![]).unwrap();
    CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap()
}

pub fn direct_projection_input() -> CugeoGeometryCudfOwnedInputDesc {
    let domain = Arc::new(RowDomain::try_new("direct-projection-rows", 3).unwrap());
    let columns = vec![
        (
            Field {
                id: FieldId(1),
                name: "flag".into(),
                value_type: ValueType::boolean(false),
            },
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::boolean(false),
                HostColumnValues::Boolean(Arc::from([1_u8, 0, 1])),
                HostValidity::AllValid,
            )
            .unwrap(),
        ),
        (
            Field {
                id: FieldId(2),
                name: "small".into(),
                value_type: ValueType::int32(true),
            },
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::int32(true),
                HostColumnValues::Int32(Arc::from([10_i32, 20, 30])),
                HostValidity::bytes(Arc::<[u8]>::from([1_u8, 0, 1])),
            )
            .unwrap(),
        ),
        (
            Field {
                id: FieldId(3),
                name: "large".into(),
                value_type: ValueType::int64(false),
            },
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::int64(false),
                HostColumnValues::Int64(Arc::from([100_i64, 200, 300])),
                HostValidity::AllValid,
            )
            .unwrap(),
        ),
        (
            Field {
                id: FieldId(4),
                name: "measure".into(),
                value_type: ValueType::float64(true),
            },
            BoundColumn::try_new_host(
                domain.clone(),
                ValueType::float64(true),
                HostColumnValues::Float64(Arc::from([1.5_f64, 2.5, 3.5])),
                HostValidity::bytes(Arc::<[u8]>::from([1_u8, 1, 0])),
            )
            .unwrap(),
        ),
    ];
    let table = BoundTable::try_new(InputId::try_new("input").unwrap(), domain, columns).unwrap();
    let input = BoundInput::try_new(table, vec![]).unwrap();
    CugeoGeometryCudfOwnedInputDesc::try_from_bound_input(&input).unwrap()
}

pub fn digest_hex(digest: CugeoGeometryCudfDigest256) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(digest.bytes.len() * 2);
    for byte in digest.bytes {
        output.push(DIGITS[(byte >> 4) as usize] as char);
        output.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    output
}

/// The ordinary-projection implementation identity for fixture programs. It
/// names the same fixed backend digest the fixtures seal with.
#[cfg(feature = "cudf-request")]
pub fn projection_implementation(
    limits: CapabilityLimits,
) -> Result<
    ImplementationIdentity,
    cugeo_geometry_execution::native_projection_request::NativeProjectionRequestError,
> {
    projection_implementation_identity(CugeoGeometryCudfDigest256 { bytes: [10; 32] }, limits)
}

/// The spatial SDK identity the loaded image reports through its build
/// identity; contexts must be created for exactly this SDK.
pub struct SdkIdentity {
    pub provider: Vec<u8>,
    pub profile: Vec<u8>,
    pub qualification: CugeoGeometryCudfDigest256,
    pub component: CugeoGeometryCudfDigest256,
}

pub fn sdk_identity(native: &NativeApi) -> SdkIdentity {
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
    assert_eq!(
        build.component_count,
        CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS
    );
    // SAFETY: the library owns `component_count` static records.
    let components =
        unsafe { std::slice::from_raw_parts(build.components, build.component_count as usize) };
    let record = |kind: u32| {
        let component = &components[(kind - 1) as usize];
        assert_eq!(component.component_kind, kind);
        // SAFETY: build component spans reference static library storage.
        let version = unsafe {
            std::slice::from_raw_parts(component.version.data, component.version.size as usize)
        };
        (version.to_vec(), component.identity)
    };
    let (provider, component) = record(CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER);
    let (profile, qualification) = record(CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE);
    SdkIdentity {
        provider,
        profile,
        qualification,
        component,
    }
}

pub fn assert_handle_failure(diagnostic: &CugeoGeometryCudfDiagnostic, status: i32) {
    assert_eq!(
        diagnostic.struct_size,
        size_of::<CugeoGeometryCudfDiagnostic>() as u32
    );

    assert_eq!(diagnostic.status, status);
    assert_eq!(diagnostic.reason, CUGEO_GEOMETRY_CUDF_REASON_NONE);
    assert_eq!(diagnostic.reserved, [0; 2]);
    assert_eq!(
        diagnostic.message[CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES as usize - 1],
        0
    );
}

pub fn assert_diagnostic_unchanged(
    before: &CugeoGeometryCudfDiagnostic,
    after: &CugeoGeometryCudfDiagnostic,
) {
    assert_eq!(after.struct_size, before.struct_size);
    assert_eq!(after.status, before.status);
    assert_eq!(after.reason, before.reason);
    assert_eq!(after.message, before.message);
    assert_eq!(after.reserved, before.reserved);
}

/// The relation ID of the one Read of `owned` whose source is `input_id`.
#[cfg(feature = "cudf-request")]
pub fn read_of(owned: &CugeoGeometryCudfOwnedProgramDesc, input_id: &[u8]) -> u64 {
    let reads = owned
        .operations()
        .iter()
        .zip(owned.operation_name_bytes())
        .filter(|(operation, name)| {
            operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ && *name == input_id
        })
        .map(|(operation, _)| operation.subject_id)
        .collect::<Vec<_>>();
    let [read] = reads[..] else {
        panic!("the fixture program reads {input_id:?} once");
    };
    read
}

/// The relation ID of the program's one Read.
pub fn sole_read(owned: &CugeoGeometryCudfOwnedProgramDesc) -> u64 {
    let [read] = owned
        .operations()
        .iter()
        .filter(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_READ)
        .map(|operation| operation.subject_id)
        .collect::<Vec<_>>()[..]
    else {
        panic!("the fixture program has one Read");
    };
    read
}

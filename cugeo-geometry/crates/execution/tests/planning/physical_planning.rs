// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    engine::{EngineBuilder, EngineCount, EngineJoin},
    planning::physical::{
        capability::{
            CapabilityLimits, ImplementationIdentity, JoinNullExtensionContract,
            RowIdentityContract,
        },
        contract::{derive_required_capabilities, ContractTarget},
        ir::{
            BoundaryDomain, Disposition, OrderingContract, PhysicalAggregateKind, PhysicalLimits,
            PhysicalOperation, Residency, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        },
        lower, lower_with_options, LoweringErrorCode, ProgramVerificationCode,
    },
};
use cugeo_geometry_plan::{
    catalog::Operation, BindingOutcome, BoundExprKind, BoundRelationKind, CanonicalPlan,
    CompilerLimits, EvaluationDomain, Family, Field, FieldId, InputSchema, Literal, SchemaSnapshot,
    SemanticEnvironment, Shape, ValueType,
};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn capability_schema_covers_imported_serialized_declarations() {
    use sha2::{Digest, Sha256};
    let plan_schema = cugeo_geometry_plan::plan_schema_digest().to_string();
    // The public schema contract includes the IR declarations and upstream plan schema.
    let declarations = BTreeMap::from([
        ("domain", "cugeo/capability-schema"),
        (
            "capability",
            include_str!("../../src/planning/physical/capability.rs"),
        ),
        (
            "identity",
            include_str!("../../src/planning/physical/capability/identity.rs"),
        ),
        (
            "contracts",
            include_str!("../../src/planning/physical/capability/contracts.rs"),
        ),
        (
            "window",
            include_str!("../../src/planning/physical/capability/window.rs"),
        ),
        (
            "ir_boundary",
            include_str!("../../src/planning/physical/ir/boundary.rs"),
        ),
        (
            "ir_operation",
            include_str!("../../src/planning/physical/ir/operation.rs"),
        ),
        (
            "failure",
            include_str!("../../src/planning/physical/mod.rs"),
        ),
        ("plan_schema", plan_schema.as_str()),
    ]);
    assert_eq!(
        cugeo_geometry_execution::planning::physical::capability::capability_schema_digest()
            .to_string(),
        format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&declarations).unwrap())
        )
    );
}

fn canonical_plan(schema_version: &str) -> CanonicalPlan {
    let field = |id, name: &str, value_type| Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    };
    let schema = SchemaSnapshot {
        version: schema_version.into(),
        inputs: vec![
            InputSchema {
                name: "events".into(),
                fields: vec![
                    field(7, "group_id", ValueType::int64(false)),
                    field(8, "value", ValueType::int64(true)),
                    field(9, "geom", ValueType::geometry([Family::Point], true)),
                ],
                shape: Shape::Relation,
                row_domain: "event-rows".into(),
                active_geometry: Some(FieldId(9)),
                host: None,
            },
            InputSchema {
                name: "zones".into(),
                fields: vec![
                    field(17, "group_id", ValueType::int64(false)),
                    field(
                        19,
                        "geom",
                        ValueType::geometry([Family::Polygon, Family::MultiPolygon], true),
                    ),
                ],
                shape: Shape::Relation,
                row_domain: "zone-rows".into(),
                active_geometry: Some(FieldId(19)),
                host: None,
            },
        ],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let events = builder.read("events").unwrap();
    let zones = builder.read("zones").unwrap();

    let event_group = builder
        .field(&builder.source_field(&events, FieldId(7)).unwrap())
        .unwrap();
    let zero = builder
        .literal(&Literal::Int64(0), &ValueType::int64(false))
        .unwrap();
    let keep = builder
        .call(Operation::Equal, &[&event_group, &zero])
        .unwrap();
    let filtered = builder.filter(&events, &keep).unwrap();

    let event_geom = builder
        .field(&builder.source_field(&events, FieldId(9)).unwrap())
        .unwrap();
    let zone_geom = builder
        .field(&builder.source_field(&zones, FieldId(19)).unwrap())
        .unwrap();
    let intersects = builder
        .call(Operation::Intersects, &[&event_geom, &zone_geom])
        .unwrap();
    let joined = builder
        .join(&filtered, &zones, EngineJoin::Left, &intersects)
        .unwrap();

    let key = builder
        .field(&builder.source_field(&zones, FieldId(17)).unwrap())
        .unwrap();
    let valid = builder
        .field(&builder.source_field(&events, FieldId(8)).unwrap())
        .unwrap();
    let grouped = builder
        .aggregate(
            &joined,
            &[("group_id", &key)],
            &[
                ("rows", EngineCount::Rows),
                ("valid", EngineCount::Valid(&valid)),
            ],
        )
        .unwrap();
    let out_key = builder
        .field(&builder.output_field(&grouped, 0).unwrap())
        .unwrap();
    let out_rows = builder
        .field(&builder.output_field(&grouped, 1).unwrap())
        .unwrap();
    let out_valid = builder
        .field(&builder.output_field(&grouped, 2).unwrap())
        .unwrap();
    let root = builder
        .project(
            &grouped,
            &[
                ("group_id", &out_key),
                ("rows", &out_rows),
                ("valid", &out_valid),
            ],
        )
        .unwrap();
    match builder.bind(&root).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("fixture must bind to canonical authority: {other:#?}"),
    }
}

fn required(
    plan: &CanonicalPlan,
) -> Vec<cugeo_geometry_execution::planning::physical::contract::RequiredCapability> {
    derive_required_capabilities(
        plan,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap()
    .requirements()
    .to_vec()
}

fn implementation_for(plan: &CanonicalPlan, provider: &str) -> ImplementationIdentity {
    ImplementationIdentity::try_new(
        provider,
        "physical-v1",
        1,
        format!(
            "{:064x}",
            provider.bytes().fold(1_u128, |n, b| n + u128::from(b))
        ),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), format!("{:064x}", provider.len() + 1))]),
        CapabilityLimits::default(),
    )
    .unwrap()
}

#[test]
fn eager_length_executes_only_measures_required_by_declared_families() {
    use cugeo_geometry_execution::engine::geometry::{self, GeometryRequest};
    use cugeo_geometry_plan::{DataType, Family::*};
    use Operation::{Add, Length, Perimeter};

    for (value_type, wanted) in [
        (ValueType::geometry([Point], true), vec![Perimeter]),
        (ValueType::geometry([MultiPoint], true), vec![Perimeter]),
        (ValueType::geometry([Polygon], true), vec![Perimeter]),
        (
            ValueType::geometry([Polygon, MultiPolygon], true),
            vec![Perimeter],
        ),
        (ValueType::geometry([Point, Polygon], true), vec![Perimeter]),
        (ValueType::geometry([LineString], true), vec![Length]),
        (ValueType::geometry([MultiLineString], true), vec![Length]),
        (ValueType::geometry([Point, LineString], true), vec![Length]),
        (
            ValueType::geometry([LineString, Polygon], true),
            vec![Length, Perimeter, Add],
        ),
        (
            ValueType::geometry(Family::all(), true),
            vec![Length, Perimeter, Add],
        ),
        (ValueType::binary(true), vec![Length, Perimeter, Add]),
    ] {
        let schema = SchemaSnapshot {
            inputs: vec![InputSchema {
                name: "rows".into(),
                fields: vec![Field {
                    id: FieldId(7),
                    name: "geom".into(),
                    value_type,
                }],
                shape: Shape::Relation,
                row_domain: "occurrences".into(),
                active_geometry: None,
                host: None,
            }],
            ..Default::default()
        };
        let BindingOutcome::Bound { plan, .. } = geometry::compile(
            &GeometryRequest::Length {
                column: "geom".into(),
            },
            "rows",
            "unused",
            &BTreeMap::new(),
            &schema,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        )
        .unwrap() else {
            panic!("length must bind")
        };
        let calls = plan
            .graph()
            .expressions
            .iter()
            .filter_map(|expression| match expression.kind {
                BoundExprKind::Call { operation, .. }
                    if matches!(operation, Length | Perimeter | Add) =>
                {
                    Some((expression.id, operation))
                }
                _ => None,
            })
            .collect::<BTreeMap<_, _>>();
        let physical = lower(&plan, &implementation_for(&plan, "length-provider")).unwrap();
        let executed = physical
            .graph()
            .stages()
            .iter()
            .flat_map(|stage| stage.operations())
            .filter_map(|operation| match operation {
                PhysicalOperation::ScalarCall { occurrence, .. } => calls.get(occurrence).copied(),
                _ => None,
            })
            .collect::<Vec<_>>();
        let mut bound_calls = calls.values().copied().collect::<Vec<_>>();
        let mut executed = executed;
        let mut wanted = wanted;
        for operations in [&mut bound_calls, &mut executed, &mut wanted] {
            operations.sort_by_key(|operation| operation.id());
        }
        let domain = match &schema.inputs[0].fields[0].value_type.data {
            DataType::Geometry(ty) => format!("{:?}", ty.families),
            _ => "Binary".into(),
        };
        println!("type={domain} bound={bound_calls:?} physical={executed:?}");
        assert_eq!(bound_calls, wanted);
        assert_eq!(executed, wanted);
        assert_eq!(
            plan.graph().result.fields[0].value_type,
            ValueType::float64(true)
        );
    }
}

#[test]
fn binary_wkb_decode_lowers_as_an_explicit_geometry_scalar_call() {
    let schema = SchemaSnapshot {
        version: "binary-wkb-physical-test:1".into(),
        inputs: vec![InputSchema {
            name: "source".into(),
            fields: vec![Field {
                id: FieldId(7),
                name: "geom_wkb".into(),
                value_type: ValueType::binary(false),
            }],
            shape: Shape::Relation,
            row_domain: "source-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let source = builder.read("source").unwrap();
    let source_field = builder.source_field(&source, FieldId(7)).unwrap();
    let wkb = builder.field(&source_field).unwrap();
    let geometry = builder.call(Operation::GeomFromWkb, &[&wkb]).unwrap();
    let projected = builder.project(&source, &[("geom", &geometry)]).unwrap();
    let BindingOutcome::Bound { plan, .. } = builder.bind(&projected).unwrap() else {
        panic!("binary WKB plan must bind")
    };

    let physical = lower_with_options(
        &plan,
        &implementation_for(&plan, "binary-wkb-provider"),
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();
    assert!(physical.graph().stages().iter().any(|stage| {
        stage.operations().iter().any(|operation| {
            let PhysicalOperation::ScalarCall { occurrence, .. } = operation else {
                return false;
            };
            plan.graph().expressions.iter().any(|expression| {
                expression.id == *occurrence
                    && matches!(
                        expression.kind,
                        BoundExprKind::Call {
                            operation: Operation::GeomFromWkb,
                            ..
                        }
                    )
            })
        })
    }));
}

fn semantic_graph_json(
    program: &cugeo_geometry_execution::planning::physical::PhysicalProgram,
) -> serde_json::Value {
    let mut graph = serde_json::to_value(program.graph()).unwrap();
    for stage in graph["stages"].as_array_mut().unwrap() {
        stage.as_object_mut().unwrap().remove("implementation");
    }
    graph
}

#[test]
fn exact_lowering_is_ready_verified_and_assigns_one_stage_per_canonical_subject() {
    let plan = canonical_plan("physical-fixture:1");
    let required = required(&plan);
    assert!(!plan.graph().requirements.is_empty());
    let implementation = implementation_for(&plan, "cpu");
    let program = lower(&plan, &implementation).expect("every canonical requirement lowers");

    program.verify(&plan).unwrap();
    assert_eq!(plan.graph().relations.len(), 6);
    assert_eq!(plan.graph().expressions.len(), 11);
    assert_eq!(plan.graph().requirements.len(), 1);
    assert_eq!(required.len(), 19);
    assert_eq!(program.graph().stages().len(), required.len());
    assert_eq!(program.selected_capabilities().len(), required.len());
    assert_eq!(program.graph().result(), &plan.graph().result);
    assert_eq!(
        program.graph().contract_digest().as_bytes(),
        CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(
        program.contract_digest(),
        cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(program.contract_target(), ContractTarget::default());
    assert_eq!(
        program
            .graph()
            .stages()
            .iter()
            .map(|s| s.id().get())
            .collect::<Vec<_>>(),
        (0..required.len() as u32).collect::<Vec<_>>()
    );
    assert!(program
        .graph()
        .stages()
        .iter()
        .all(|stage| stage.operations().len() == 1));
    assert!(program
        .selected_capabilities()
        .iter()
        .zip(program.graph().stages())
        .all(|(selection, stage)| selection.stage() == stage.id()
            && selection.operation_index() == 0
            && selection.identity() == stage.implementation()
            && selection.contract().operation().kind() == stage.operations()[0].kind()));
    assert!(program
        .graph()
        .stages()
        .iter()
        .all(|stage| stage.output().id()
            == cugeo_geometry_execution::planning::physical::ir::PhysicalBoundaryId::new(
                stage.id().get(),
                PhysicalLimits::default().boundaries()
            )
            .unwrap()));

    let relation_ids = plan
        .graph()
        .relations
        .iter()
        .map(|r| r.id)
        .collect::<BTreeSet<_>>();
    let occurrence_ids = plan
        .graph()
        .expressions
        .iter()
        .map(|e| e.id)
        .collect::<BTreeSet<_>>();
    let requirement_ids = plan
        .graph()
        .requirements
        .iter()
        .map(|r| r.id)
        .collect::<BTreeSet<_>>();
    assert_eq!(
        program
            .graph()
            .dispositions()
            .relations()
            .keys()
            .copied()
            .collect::<BTreeSet<_>>(),
        relation_ids
    );
    assert_eq!(
        program
            .graph()
            .dispositions()
            .occurrences()
            .keys()
            .copied()
            .collect::<BTreeSet<_>>(),
        occurrence_ids
    );
    assert_eq!(
        program
            .graph()
            .dispositions()
            .requirements()
            .keys()
            .copied()
            .collect::<BTreeSet<_>>(),
        requirement_ids
    );
    assert!(program
        .graph()
        .dispositions()
        .relations()
        .values()
        .chain(program.graph().dispositions().occurrences().values())
        .chain(program.graph().dispositions().requirements().values())
        .all(|d| matches!(d, Disposition::Assigned { .. })));

    for relation in &plan.graph().relations {
        let Disposition::Assigned { stage } =
            program.graph().dispositions().relations()[&relation.id]
        else {
            panic!("ready relation must be assigned")
        };
        let physical = &program.graph().stages()[stage.get() as usize];
        assert_eq!(physical.owned_relations(), &BTreeSet::from([relation.id]));
        assert_eq!(physical.output().residency(), Residency::Device);
        assert_eq!(
            physical
                .output()
                .fields()
                .iter()
                .map(|f| f.field().clone())
                .collect::<Vec<_>>(),
            relation
                .fields
                .iter()
                .map(|f| f.field.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            physical.output().domain(),
            &BoundaryDomain::RelationRows {
                relation: relation.id,
                row_identity: relation.row_identity.clone()
            }
        );
        let capability = required
            .iter()
            .find(|required| {
                required.subject()
                    == cugeo_geometry_execution::planning::physical::contract::RequiredSubject::Relation(
                        relation.id,
                    )
            })
            .unwrap()
            .contract();
        assert_eq!(physical.output().ordering(), capability.output_ordering());
        match (&relation.kind, &physical.operations()[0]) {
            (BoundRelationKind::Read { .. }, PhysicalOperation::Read { relation: id }) => {
                assert_eq!(id, &relation.id);
                assert_eq!(capability.output_ordering(), OrderingContract::Unspecified);
                assert_eq!(capability.row_identity(), RowIdentityContract::Source);
            }
            (
                BoundRelationKind::Filter { input, condition },
                PhysicalOperation::Filter {
                    relation: id,
                    input: got_input,
                    condition: got_condition,
                },
            ) => {
                assert_eq!(
                    (id, got_input, got_condition),
                    (&relation.id, input, condition)
                );
                assert_eq!(
                    capability.output_ordering(),
                    OrderingContract::PreserveInput
                );
                assert_eq!(
                    capability.row_identity(),
                    RowIdentityContract::PreserveInput
                );
            }
            (
                BoundRelationKind::Join {
                    left,
                    right,
                    condition,
                    ..
                },
                PhysicalOperation::RelationalJoin {
                    relation: id,
                    left: got_left,
                    right: got_right,
                    condition: got_condition,
                },
            ) => {
                assert_eq!(
                    (id, got_left, got_right, got_condition),
                    (&relation.id, left, right, condition)
                );
                assert_eq!(capability.output_ordering(), OrderingContract::Unspecified);
                assert_eq!(
                    capability.row_identity(),
                    RowIdentityContract::Join {
                        null_extension: JoinNullExtensionContract::Right,
                    }
                );
            }
            (
                BoundRelationKind::Aggregate {
                    input,
                    keys,
                    aggregates,
                },
                PhysicalOperation::Aggregate {
                    relation: id,
                    input: got_input,
                    keys: got_keys,
                    aggregates: got_aggregates,
                },
            ) => {
                assert_eq!((id, got_input, got_keys), (&relation.id, input, keys));
                assert_eq!(got_aggregates.len(), 2);
                for (logical, physical) in aggregates.iter().zip(got_aggregates) {
                    assert_eq!(physical.output(), logical.output);
                    assert_eq!(physical.argument(), logical.argument);
                    assert_eq!(
                        physical.kind(),
                        if logical.argument.is_some() {
                            PhysicalAggregateKind::CountValid
                        } else {
                            PhysicalAggregateKind::CountRows
                        }
                    );
                }
                assert_eq!(got_aggregates[0].argument(), None);
                assert!(got_aggregates[1].argument().is_some());
                assert_eq!(capability.output_ordering(), OrderingContract::Unspecified);
                assert_eq!(capability.row_identity(), RowIdentityContract::Group);
            }
            (
                BoundRelationKind::Project { input, expressions },
                PhysicalOperation::Project {
                    relation: id,
                    input: got_input,
                    expressions: got_expressions,
                },
            ) => {
                assert_eq!(
                    (id, got_input, got_expressions),
                    (&relation.id, input, expressions)
                );
                assert_eq!(
                    capability.output_ordering(),
                    OrderingContract::PreserveInput
                );
                assert_eq!(
                    capability.row_identity(),
                    RowIdentityContract::PreserveInput
                );
            }
            pair => panic!("relation meaning changed during lowering: {pair:#?}"),
        }
    }

    for expression in &plan.graph().expressions {
        let Disposition::Assigned { stage } =
            program.graph().dispositions().occurrences()[&expression.id]
        else {
            panic!("ready occurrence must be assigned")
        };
        let physical = &program.graph().stages()[stage.get() as usize];
        assert_eq!(
            physical.owned_occurrences(),
            &BTreeSet::from([expression.id])
        );
        assert_eq!(
            physical.output().domain(),
            &BoundaryDomain::Scalar {
                domain: expression.domain.clone()
            }
        );
        let capability = required
            .iter()
            .find(|required| {
                required.subject()
                    == cugeo_geometry_execution::planning::physical::contract::RequiredSubject::Occurrence(
                        expression.id,
                    )
            })
            .unwrap()
            .contract();
        match &expression.domain {
            EvaluationDomain::Scalar => {
                assert_eq!(capability.output_ordering(), OrderingContract::Unspecified);
                assert_eq!(
                    capability.row_identity(),
                    RowIdentityContract::NotApplicable
                );
            }
            EvaluationDomain::Rows { .. }
            | EvaluationDomain::JoinPairs { .. }
            | EvaluationDomain::Pair { .. } => {
                assert_eq!(
                    capability.output_ordering(),
                    OrderingContract::PreserveInput
                );
                assert_eq!(
                    capability.row_identity(),
                    RowIdentityContract::PreserveDomain
                );
                assert_eq!(
                    physical.output().ordering(),
                    OrderingContract::PreserveInput
                );
            }
        }
        match (&expression.kind, &physical.operations()[0]) {
            (
                BoundExprKind::Field { field },
                PhysicalOperation::Field {
                    occurrence,
                    field: got,
                },
            ) => assert_eq!((occurrence, got), (&expression.id, field)),
            (BoundExprKind::Literal { .. }, PhysicalOperation::Literal { occurrence }) => {
                assert_eq!(occurrence, &expression.id)
            }
            (
                BoundExprKind::Call { arguments, .. },
                PhysicalOperation::ScalarCall {
                    occurrence,
                    arguments: got,
                },
            ) => assert_eq!((occurrence, got), (&expression.id, arguments)),
            pair => panic!("expression meaning changed during lowering: {pair:#?}"),
        }
    }

    for requirement in &plan.graph().requirements {
        let Disposition::Assigned { stage } =
            program.graph().dispositions().requirements()[&requirement.id]
        else {
            panic!("ready requirement must be assigned")
        };
        let physical = &program.graph().stages()[stage.get() as usize];
        assert_eq!(physical.requirements(), &BTreeSet::from([requirement.id]));
        assert_eq!(
            physical.output().domain(),
            &BoundaryDomain::Scalar {
                domain: requirement.domain.clone()
            }
        );
        assert!(
            matches!(&physical.operations()[0], PhysicalOperation::ValidateRequirements { requirements } if requirements == &[requirement.id])
        );
        let capability = required
            .iter()
            .find(|required| {
                required.subject()
                    == cugeo_geometry_execution::planning::physical::contract::RequiredSubject::Requirement(
                        requirement.id,
                    )
            })
            .unwrap()
            .contract();
        assert_eq!(capability.output_ordering(), OrderingContract::Unspecified);
        assert_eq!(
            capability.row_identity(),
            RowIdentityContract::NotApplicable
        );
    }

    let result_stages = program.graph().stages().iter().filter(|stage| matches!(&stage.operations()[0], PhysicalOperation::Result { root } if root == &plan.graph().root)).collect::<Vec<_>>();
    assert_eq!(result_stages.len(), 1);
    let result_contract = required
        .iter()
        .find(|required| {
            required.subject()
                == cugeo_geometry_execution::planning::physical::contract::RequiredSubject::Result
        })
        .unwrap()
        .contract();
    assert_eq!(
        result_contract.output_ordering(),
        OrderingContract::PreserveInput
    );
    assert_eq!(
        result_contract.row_identity(),
        RowIdentityContract::PreserveInput
    );
    assert_eq!(
        result_stages[0].output().ordering(),
        OrderingContract::PreserveInput
    );
    assert_eq!(
        result_stages[0]
            .output()
            .fields()
            .iter()
            .map(|field| field.field().clone())
            .collect::<Vec<_>>(),
        plan.graph().result.fields
    );
    assert!(program.explain_json().contains("\"status\": \"ready\""));
    assert!(program
        .explain_json()
        .contains("\"executable_authority\": false"));
}

#[test]
fn lowering_is_deterministic_and_backend_names_do_not_change_graph_semantics() {
    let plan = canonical_plan("physical-fixture:1");
    let implementation = implementation_for(&plan, "cpu");
    let first = lower(&plan, &implementation).unwrap();
    let second = lower(&plan, &implementation).unwrap();
    assert_eq!(first.explain_json(), second.explain_json());
    assert_eq!(first.seal(), second.seal());

    let providers = ["cpu", "libcudf", "cugeo-geometry-cuda", "cuda-oxide"];
    let graphs = providers.map(|provider| {
        let program = lower(&plan, &implementation_for(&plan, provider)).unwrap();
        program.verify(&plan).unwrap();
        semantic_graph_json(&program)
    });
    assert!(graphs.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn verification_requires_the_exact_plan_snapshot() {
    let plan = canonical_plan("physical-fixture:1");
    let rebound_plan = canonical_plan("physical-fixture:2");
    assert_eq!(plan.graph(), rebound_plan.graph());
    assert_ne!(
        plan.declaration_fingerprint(),
        rebound_plan.declaration_fingerprint()
    );
    let program = lower(&plan, &implementation_for(&plan, "cpu")).unwrap();

    let plan_error = program.verify(&rebound_plan).unwrap_err();
    assert_eq!(
        plan_error.code(),
        ProgramVerificationCode::CanonicalPlanMismatch
    );

    program.verify(&plan).unwrap();
}

#[test]
fn physical_and_capability_limits_fail_closed() {
    let plan = canonical_plan("physical-fixture:1");
    let implementation = implementation_for(&plan, "cpu");
    let tiny_physical =
        PhysicalLimits::try_new(1, 1, 10_000, 10_000, 10_000, 10_000, 1_000_000).unwrap();
    let stage_error = lower_with_options(
        &plan,
        &implementation,
        ContractTarget::default(),
        tiny_physical,
        CapabilityLimits::default(),
    )
    .unwrap_err();
    assert_eq!(stage_error.code(), LoweringErrorCode::LimitExceeded);
    assert!(!stage_error.executable_authority());

    let tiny_capabilities = CapabilityLimits::try_new(256, 1, 1_024, 1_024, 1_000_000).unwrap();
    let capability_error = lower_with_options(
        &plan,
        &implementation,
        ContractTarget::default(),
        PhysicalLimits::default(),
        tiny_capabilities,
    )
    .unwrap_err();
    assert_eq!(capability_error.code(), LoweringErrorCode::LimitExceeded);
    assert!(!capability_error.executable_authority());
}

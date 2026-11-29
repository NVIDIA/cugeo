// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;
use cugeo_geometry_plan::{evidence::Dependency, *};

#[test]
fn expression_facts_reject_changed_context_and_invalid_children_without_poisoning_retry() {
    let schema = SchemaSnapshot::default();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let input = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![relation(0, RelationKind::Unit)],
        expressions: vec![],
        root: Root::Relation {
            relation: RelationId(0),
        },
    };
    let plan = bound(&input, &schema);
    let mut changed = env.clone();
    changed
        .symbols
        .insert("host:not".into(), catalog::Operation::Not.id().into());
    assert!(
        matches!(ExpressionTypes::new(&plan, &schema, &changed, &limits), Err(d) if d.code == DiagnosticCode::CachedPlanMismatch)
    );
    let mut facts = ExpressionTypes::new(&plan, &schema, &env, &limits).unwrap();
    let value = expression(
        1,
        ExprKind::Literal {
            value: Literal::Null,
            value_type: ValueType::boolean(true),
        },
    );
    let not = call(2, catalog::Operation::Not.id(), &[1]);
    assert_eq!(
        facts.push(&not).unwrap_err().code,
        DiagnosticCode::DanglingReference
    );
    facts.push(&value).unwrap();
    assert_eq!(
        facts.push(&value).unwrap_err().code,
        DiagnosticCode::DuplicateId
    );
    facts.push(&not).unwrap();
    assert_eq!(facts.get(ExprId(2)), Some(&ValueType::boolean(true)));
    let invalid = expression(
        3,
        ExprKind::Literal {
            value: Literal::Null,
            value_type: ValueType::boolean(false),
        },
    );
    assert_eq!(
        facts.push(&invalid).unwrap_err().code,
        DiagnosticCode::TypeMismatch
    );
    assert!(facts.get(ExprId(3)).is_none());
    let valid = expression(
        3,
        ExprKind::Literal {
            value: Literal::Boolean(true),
            value_type: ValueType::boolean(false),
        },
    );
    facts.push(&valid).unwrap();
    assert_eq!(facts.get(ExprId(3)), Some(&ValueType::boolean(false)));
    let small = CompilerLimits {
        wire_bytes: 1,
        ..Default::default()
    };
    assert!(
        matches!(ExpressionTypes::new(&plan, &schema, &env, &small), Err(d) if d.code == DiagnosticCode::LimitExceeded)
    );
}

#[test]
fn empty_input_identity_is_rejected_before_read_binding() {
    let mut declarations = schema(Shape::Relation);
    declarations.inputs[0].name.clear();
    let mut plan = paired(PairPolicy::Positional);
    let RelationKind::Read { input, .. } = &mut plan.relations[0].kind else {
        panic!("fixture relation must be a read");
    };
    input.clear();
    assert_eq!(
        reject(&plan, &declarations),
        DiagnosticCode::InvalidProperty
    );
}

#[test]
fn declaration_map_keys_and_semantic_annotations_cannot_bypass_limits() {
    let s = schema(Shape::Vector);
    let mut p = paired(PairPolicy::Positional);
    p.expressions[0]
        .presentation
        .annotations
        .insert("x".repeat(1_048_577), String::new());
    assert_eq!(reject(&p, &s), DiagnosticCode::LimitExceeded);
    let mut s = s;
    let g = geometry(&mut s, 0);
    g.properties.extend((0..10_001).map(|i| SemanticProperty {
        id: format!("host:{i}"),
        definition_digest: ContentDigest::of(&"opaque property definition"),
        affects_meaning: false,
        value: PropertyState::PerValue(FieldId(0)),
    }));
    let limits = CompilerLimits {
        payload_bytes: 4 * 1024 * 1024,
        ..hostile_limits()
    };
    assert_eq!(
        code(bind(
            &paired(PairPolicy::Positional),
            &s,
            &SemanticEnvironment::default(),
            &limits
        )),
        DiagnosticCode::LimitExceeded
    );
}

#[test]
fn depth_limit_spans_relations_and_their_scalar_expressions() {
    let mut p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![read(0, "points", &[(0, 10)])],
        expressions: vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::Boolean(true),
                value_type: ValueType::boolean(false),
            },
        )],
        root: Root::Relation {
            relation: RelationId(80),
        },
    };
    for i in 1..80 {
        p.expressions.push(call(i, "core:not", &[i - 1]));
    }
    for i in 1..=80 {
        p.relations.push(relation(
            i,
            RelationKind::Filter {
                input: RelationId(i - 1),
                condition: ExprId(79),
            },
        ));
    }
    assert_eq!(
        reject(&p, &schema(Shape::Relation)),
        DiagnosticCode::LimitExceeded
    );
}

#[test]
fn wide_carried_schemas_and_repeated_properties_have_expansion_limits() {
    let mut s = schema(Shape::Relation);
    s.inputs[0].fields = (0..100)
        .map(|i| field(i, &format!("column_{i}"), ValueType::int64(false)))
        .collect();
    s.inputs[0].active_geometry = None;
    let mut p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![read(
            0,
            "points",
            &(0..100).map(|i| (i, i + 100)).collect::<Vec<_>>(),
        )],
        expressions: vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::Boolean(true),
                value_type: ValueType::boolean(false),
            },
        )],
        root: Root::Relation {
            relation: RelationId(110),
        },
    };
    for id in 1..=110 {
        p.relations.push(relation(
            id,
            RelationKind::Filter {
                input: RelationId(id - 1),
                condition: ExprId(0),
            },
        ));
    }
    assert_eq!(reject(&p, &s), DiagnosticCode::LimitExceeded);
    let mut s = schema(Shape::Relation);
    geometry(&mut s, 0).properties.push(SemanticProperty {
        id: "host:large-declaration".into(),
        definition_digest: cugeo_geometry_plan::ContentDigest::of(&"custom property definition"),
        affects_meaning: false,
        value: PropertyState::Uniform(Some(PropertyValue::Opaque {
            type_id: "opaque".into(),
            payload: "x".repeat(400_000),
        })),
    });
    let p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "points", &[(0, 10)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: (0..100).map(|i| named(100 + i, "copy", 0)).collect(),
                },
            ),
        ],
        expressions: vec![reference(0, 10)],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    assert_eq!(reject(&p, &s), DiagnosticCode::LimitExceeded);
}

#[test]
fn descriptor_requirements_depend_on_row_filter_parameters_and_host_versions() {
    let mut s = schema(Shape::Vector);
    s.parameters.insert("keep".into(), ValueType::boolean(true));
    s.inputs[0].host = Some(host("transform", Cardinality::Preserved));
    let mut p = paired(PairPolicy::Positional);
    p.expressions.push(expression(
        3,
        ExprKind::Parameter {
            name: "keep".into(),
        },
    ));
    p.relations.push(relation(
        2,
        RelationKind::Filter {
            input: RelationId(0),
            condition: ExprId(3),
        },
    ));
    if let Root::Evaluate { left, .. } = &mut p.root {
        *left = Some(RelationId(2));
    }
    let b = bound(&p, &s);
    let requirement = b
        .requirements()
        .iter()
        .find(|r| r.kind == RequirementKind::EqualLength)
        .unwrap();
    assert!(requirement.dependencies.contains(&Dependency::Parameter {
        name: "keep".into()
    }));
    assert!(requirement.dependencies.contains(&Dependency::Host {
        token: "host:transform".into()
    }));
    assert!(requirement.dependencies.contains(&Dependency::Input {
        name: "points".into()
    }));
    let spatial = b
        .requirements()
        .iter()
        .find(|r| r.kind == RequirementKind::ProfileEvaluation)
        .unwrap();
    assert!(spatial.dependencies.contains(&Dependency::Host {
        token: "host:transform".into()
    }));
}

#[test]
fn cached_wire_cannot_fabricate_scopes_guards_outer_nullability_or_result_shape() {
    let s = schema(Shape::Relation);
    let original = bound(&joined(JoinKind::Left, true), &s).to_wire();
    let mut mutations = vec![];
    let mut w = original.clone();
    w.graph.requirements[0].guard = Guard::Always;
    mutations.push(w);
    let mut w = original.clone();
    w.graph.requirements[0].domain = EvaluationDomain::Scalar;
    mutations.push(w);
    let mut w = original.clone();
    w.graph.result.shape = Shape::Scalar;
    mutations.push(w);
    let mut w = original.clone();
    w.graph.relations[2].fields[1].field.value_type.nullable = false;
    mutations.push(w);
    let mut w = original.clone();
    w.graph.expressions[0].id = OccurrenceId(500);
    mutations.push(w);
    for w in mutations {
        assert_eq!(
            code(restore(
                &w,
                &s,
                &SemanticEnvironment::default(),
                &CompilerLimits::default()
            )),
            DiagnosticCode::CachedPlanMismatch
        );
    }
    let limits = CompilerLimits {
        payload_bytes: 0,
        ..Default::default()
    };
    assert_eq!(
        code(restore(
            &original,
            &s,
            &SemanticEnvironment::default(),
            &limits
        )),
        DiagnosticCode::LimitExceeded
    );
}

#[test]
fn required_versions_and_parameter_property_scopes_are_checked() {
    let p = paired(PairPolicy::Positional);
    let s = schema(Shape::Vector);
    for id in ["future:meaning", "SPATIAL:AXIS"] {
        let mut env = SemanticEnvironment::default();
        env.required_properties.insert(
            id.into(),
            cugeo_geometry_plan::property_digest(id).unwrap_or_default(),
        );
        let BindingOutcome::Invalid { diagnostics } =
            bind(&p, &s, &env, &CompilerLimits::default())
        else {
            panic!("unregistered required property accepted: {id}");
        };
        assert_eq!(
            diagnostics[0].code,
            DiagnosticCode::UnsupportedSemanticProperty
        );
        assert_eq!(diagnostics[0].subject, DiagnosticSubject::Text(id.into()));
    }
    let mut s = s;
    let mut ty = s.inputs[0].fields[0].value_type.clone();
    if let DataType::Geometry(g) = &mut ty.data {
        g.properties[0].value = PropertyState::PerValue(FieldId(999));
    }
    s.parameters.insert("bad".into(), ty);
    assert_eq!(reject(&p, &s), DiagnosticCode::InvalidProperty);
}

#[test]
fn decimal_frame_offsets_keep_38_digits_through_json() {
    let widest = 10i128.pow(38) - 1;
    for coefficient in [widest, -widest, 0, i128::from(u64::MAX) + 1] {
        let offset = FrameOffset::Numeric {
            coefficient,
            exponent: -3,
        };
        let json = serde_json::to_string(&offset).unwrap();
        assert!(json.contains(&format!("\"{coefficient}\"")), "{json}");
        assert_eq!(serde_json::from_str::<FrameOffset>(&json).unwrap(), offset);
    }
    for text in [
        "\"100000000000000000000000000000000000000\"",
        "\"+1\"",
        "\"01\"",
        "\"-0\"",
        "1",
    ] {
        let json = format!(r#"{{"type":"Numeric","value":{{"coefficient":{text},"exponent":0}}}}"#);
        assert!(
            serde_json::from_str::<FrameOffset>(&json).is_err(),
            "{json}"
        );
    }
}

#[test]
fn literal_boundaries_are_required_validated_and_restored_without_runtime_identity() {
    let schema = SchemaSnapshot::default();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut input = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(0, RelationKind::Unit),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(1, "n", 0)],
                },
            ),
        ],
        expressions: vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::Int32(1),
                value_type: ValueType::int32(false),
            },
        )],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let transparent = bound(&input, &schema);
    input.relations[1].literal_boundary = true;
    let boundary = bound(&input, &schema);
    assert!(boundary
        .graph()
        .relations
        .iter()
        .any(|r| r.literal_boundary));
    assert_ne!(transparent.graph(), boundary.graph());
    let mut without_proof = boundary.graph().clone();
    without_proof
        .relations
        .iter_mut()
        .for_each(|r| r.literal_boundary = false);
    assert_eq!(transparent.graph(), &without_proof);
    assert_ne!(transparent.to_wire(), boundary.to_wire());
    assert!(transparent.semantically_equivalent(&boundary));
    assert_eq!(transparent.plan_fingerprint(), boundary.plan_fingerprint());
    let wire = boundary.to_wire();
    assert!(
        matches!(restore(&wire, &schema, &env, &limits), BindingOutcome::Bound { plan, .. } if plan.graph() == boundary.graph())
    );
    let mut forged = wire.clone();
    forged
        .graph
        .relations
        .iter_mut()
        .for_each(|r| r.literal_boundary = false);
    assert_eq!(
        code(restore(&forged, &schema, &env, &limits)),
        DiagnosticCode::CachedPlanMismatch
    );
    let mut json = serde_json::to_value(&wire).unwrap();
    json["graph"]["relations"][0]
        .as_object_mut()
        .unwrap()
        .remove("literal_boundary");
    assert_eq!(
        code(restore_json(
            &serde_json::to_vec(&json).unwrap(),
            &schema,
            &env,
            &limits
        )),
        DiagnosticCode::InvalidWire
    );
    let mut json = serde_json::to_value(&input).unwrap();
    json["relations"][0]
        .as_object_mut()
        .unwrap()
        .remove("literal_boundary");
    assert_eq!(
        code(bind_json(
            &serde_json::to_vec(&json).unwrap(),
            &schema,
            &env,
            &limits
        )),
        DiagnosticCode::InvalidWire
    );
    let mut old = wire;
    old.schema_digest = cugeo_geometry_plan::ContentDigest::of(&"changed schema");
    assert_eq!(
        code(restore_json(
            &serde_json::to_vec(&old).unwrap(),
            &schema,
            &env,
            &limits
        )),
        DiagnosticCode::UnsupportedVersion
    );
    input.relations[0].literal_boundary = true;
    assert_eq!(reject(&input, &schema), DiagnosticCode::InvalidProperty);
}

#[test]
fn registered_property_declarations_separate_structure_from_interpretation() {
    let intent = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![read(0, "points", &[(0, 10)])],
        expressions: vec![],
        root: Root::Relation {
            relation: RelationId(0),
        },
    };
    let declarations = schema(Shape::Vector);
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    for declaration in geometry(&mut declarations.clone(), 0).properties.clone() {
        let mut changed = declarations.clone();
        let property = geometry(&mut changed, 0)
            .properties
            .iter_mut()
            .find(|p| p.id == declaration.id)
            .unwrap();
        property.definition_digest = cugeo_geometry_plan::ContentDigest::of(&"changed definition");
        bound(&intent, &changed);
        common::property(
            &mut changed,
            0,
            &declaration.id,
            PropertyState::Uniform(Some(PropertyValue::Text("uninterpreted".into()))),
        );
        if declaration.id != "spatial:crs" {
            bound(&intent, &changed);
        }
        let mut required = env.clone();
        required
            .required_properties
            .insert(declaration.id.clone(), declaration.definition_digest);
        bound_env(&intent, &declarations, &required);
        for version in [
            cugeo_geometry_plan::ContentDigest::default(),
            cugeo_geometry_plan::ContentDigest::of(&"changed property"),
        ] {
            required
                .required_properties
                .insert(declaration.id.clone(), version);
            let BindingOutcome::Invalid { diagnostics } =
                bind(&intent, &declarations, &required, &limits)
            else {
                panic!("unsupported required version accepted");
            };
            assert_eq!(
                diagnostics[0].code,
                DiagnosticCode::UnsupportedSemanticProperty
            );
            assert_eq!(
                diagnostics[0].subject,
                DiagnosticSubject::Text(declaration.id.clone())
            );
        }
    }
    for affects_meaning in [false, true] {
        for id in ["spatial:unknown", "spatial:storage"] {
            let mut changed = declarations.clone();
            geometry(&mut changed, 0).properties.retain(|p| p.id != id);
            geometry(&mut changed, 0).properties.push(SemanticProperty {
                id: id.into(),
                definition_digest: cugeo_geometry_plan::ContentDigest::of(
                    &"custom property definition",
                ),
                value: PropertyState::Absent,
                affects_meaning,
            });
            assert_eq!(reject(&intent, &changed), DiagnosticCode::InvalidProperty);
        }
    }
    for value in [
        PropertyValue::Text("EPSG:4326".into()),
        PropertyValue::Integer(4326),
    ] {
        let mut changed = declarations.clone();
        property(
            &mut changed,
            0,
            "spatial:crs",
            PropertyState::Uniform(Some(value)),
        );
        assert_eq!(reject(&intent, &changed), DiagnosticCode::InvalidProperty);
    }
    let mut changed = declarations.clone();
    geometry(&mut changed, 0).properties[0].definition_digest = ContentDigest::default();
    assert_eq!(reject(&intent, &changed), DiagnosticCode::InvalidProperty);
    let mut changed = declarations.clone();
    let duplicate = geometry(&mut changed, 0).properties[0].clone();
    geometry(&mut changed, 0).properties.push(duplicate);
    assert_eq!(reject(&intent, &changed), DiagnosticCode::InvalidProperty);
    let mut changed = declarations;
    property(
        &mut changed,
        0,
        "spatial:axis",
        PropertyState::PerValue(FieldId(999)),
    );
    assert_eq!(reject(&intent, &changed), DiagnosticCode::InvalidProperty);
}

#[test]
fn content_identities_reject_missing_unknown_and_same_shape_meaning_changes() {
    use sha2::{Digest, Sha256};
    let intent = paired(PairPolicy::Positional);
    let declarations = schema(Shape::Vector);
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let plan = bound(&intent, &declarations);
    let code = |outcome| match outcome {
        BindingOutcome::Invalid { diagnostics } => diagnostics[0].code,
        other => panic!("untrusted identity accepted: {other:?}"),
    };
    for identity in [
        ContentDigest::default(),
        ContentDigest::of(&"unknown content"),
    ] {
        let mut changed = intent.clone();
        changed.schema_digest = identity;
        assert_eq!(
            code(bind(&changed, &declarations, &environment, &limits)),
            DiagnosticCode::UnsupportedVersion
        );
        let mut changed = environment.clone();
        changed.catalog_digest = identity;
        assert_eq!(
            code(bind(&intent, &declarations, &changed, &limits)),
            DiagnosticCode::UnsupportedVersion
        );
        let mut changed = environment.clone();
        changed.profile_digest = identity;
        assert_eq!(
            code(bind(&intent, &declarations, &changed, &limits)),
            DiagnosticCode::UnsupportedProfile
        );
        let mut cached = plan.to_wire();
        cached.profile_digest = identity;
        assert_eq!(
            code(restore(&cached, &declarations, &environment, &limits)),
            DiagnosticCode::UnsupportedVersion
        );
    }
    let bytes = serde_json::to_vec(&plan).unwrap();
    assert_eq!(bytes, serde_json::to_vec(&plan.to_wire()).unwrap());
    let wire: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let mut uppercase = serde_json::to_value(&intent).unwrap();
    uppercase["schema_digest"] = serde_json::json!(intent.schema_digest.to_string().to_uppercase());
    assert_eq!(
        code(bind_json(
            &serde_json::to_vec(&uppercase).unwrap(),
            &declarations,
            &environment,
            &limits
        )),
        DiagnosticCode::InvalidWire
    );
    for field in ["schema_digest", "catalog_digest", "profile_digest"] {
        let mut missing = wire.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert_eq!(
            code(restore_json(
                &serde_json::to_vec(&missing).unwrap(),
                &declarations,
                &environment,
                &limits
            )),
            DiagnosticCode::InvalidWire
        );
    }
    for field in ["schema_digest", "unknown_field"] {
        let mut invalid = serde_json::to_value(&intent).unwrap();
        if field == "schema_digest" {
            invalid.as_object_mut().unwrap().remove(field);
        } else {
            invalid[field] = serde_json::json!(true);
        }
        assert_eq!(
            code(bind_json(
                &serde_json::to_vec(&invalid).unwrap(),
                &declarations,
                &environment,
                &limits
            )),
            DiagnosticCode::InvalidWire
        );
    }
    let matrix = catalog::support_matrix();
    let canonical = serde_json::to_vec(&matrix).unwrap();
    assert_eq!(
        catalog::catalog_digest().to_string(),
        format!("{:x}", Sha256::digest(&canonical))
    );
    let mut profile = catalog::Profile::Postgis.definition();
    profile["operations"][0]["nulls"] = serde_json::json!("NULL operand yields false");
    let mut changed = environment.clone();
    changed.profile_digest = ContentDigest::of(&profile);
    assert_eq!(
        code(bind(&intent, &declarations, &changed, &limits)),
        DiagnosticCode::UnsupportedProfile
    );
    let mut operation = catalog::operations().into_iter().next().unwrap();
    let original = operation.digest();
    operation.nulls = "NULL operand yields false";
    assert_ne!(operation.digest(), original);
    let mut definition = matrix["properties"][0].clone();
    definition["value"] = serde_json::json!("text CRS label with an implicit authority");
    let mut changed = declarations.clone();
    geometry(&mut changed, 0).properties[0].definition_digest = ContentDigest::of(&definition);
    assert_eq!(
        code(bind(&intent, &changed, &environment, &limits)),
        DiagnosticCode::UnsupportedSemanticProperty
    );
    let mut missing = serde_json::to_value(&declarations).unwrap();
    missing["inputs"][0]["fields"][0]["value_type"]["data"]["detail"]["properties"][0]
        .as_object_mut()
        .unwrap()
        .remove("definition_digest");
    assert!(serde_json::from_value::<SchemaSnapshot>(missing).is_err());
}

#[test]
fn plan_schema_covers_imported_serialized_declarations() {
    use sha2::{Digest, Sha256};
    // The public schema contract hashes the complete declaration-source closure.
    let declarations = std::collections::BTreeMap::from([
        ("domain", "cugeo/plan-schema"),
        ("intent", include_str!("../../src/dto.rs")),
        ("bound", include_str!("../../src/plan.rs")),
        ("evidence", include_str!("../../src/evidence.rs")),
        ("catalog", include_str!("../../src/catalog.rs")),
        ("identity", include_str!("../../src/identity.rs")),
    ]);
    assert_eq!(
        cugeo_geometry_plan::plan_schema_digest().to_string(),
        format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&declarations).unwrap())
        )
    );
}

#[test]
fn digest_display_and_json_preserve_every_byte_as_lowercase_hex() {
    use std::fmt::Write;
    for start in (0_u16..256).step_by(32) {
        let mut expected = String::new();
        for byte in start..start + 32 {
            write!(expected, "{byte:02x}").unwrap();
        }
        let encoded = serde_json::to_string(&expected).unwrap();
        let digest: ContentDigest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(digest.to_string(), expected);
        assert_eq!(format!("{digest:?}"), expected);
        assert_eq!(serde_json::to_string(&digest).unwrap(), encoded);
    }
}

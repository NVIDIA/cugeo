// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use cugeo_geometry_execution::planning::physical::select::*;
use cugeo_geometry_plan::{CanonicalPlan, Literal};

fn plan(option: Option<Literal>, nullable: [bool; 2], shape: &str) -> CanonicalPlan {
    let input = |name: &str, id, nullable| InputSchema {
        name: name.into(),
        fields: vec![
            Field {
                id: FieldId(id),
                name: "g".into(),
                value_type: ValueType::geometry([Family::Point], nullable),
            },
            Field {
                id: FieldId(id + 1),
                name: "q".into(),
                value_type: ValueType::int32(false),
            },
        ],
        shape: Shape::Relation,
        row_domain: name.into(),
        active_geometry: Some(FieldId(id)),
        host: None,
    };
    let schema = SchemaSnapshot {
        inputs: vec![input("a", 1, nullable[0]), input("b", 3, false)],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let a = builder.read("a").unwrap();
    let geometry = builder
        .field(&builder.source_field(&a, FieldId(1)).unwrap())
        .unwrap();
    let distance = builder
        .literal(
            &Literal::Float64(1f64.to_bits()),
            &ValueType::float64(nullable[1]),
        )
        .unwrap();
    let option = option.map(|value| {
        let ty = if matches!(value, Literal::Text(_)) {
            ValueType::text(false)
        } else {
            ValueType::int32(false)
        };
        builder.literal(&value, &ty).unwrap()
    });
    let mut arguments = vec![&geometry, &distance];
    if let Some(option) = &option {
        arguments.push(option);
    }
    let buffer = builder.call(Operation::Buffer, &arguments).unwrap();
    let rows = if shape == "join" {
        let b = builder.read("b").unwrap();
        let point = builder
            .field(&builder.source_field(&b, FieldId(3)).unwrap())
            .unwrap();
        let condition = builder
            .call(Operation::Intersects, &[&point, &buffer])
            .unwrap();
        builder.join(&a, &b, EngineJoin::Inner, &condition).unwrap()
    } else {
        let q = builder
            .field(&builder.source_field(&a, FieldId(2)).unwrap())
            .unwrap();
        let null = builder
            .literal(&Literal::Null, &ValueType::int32(true))
            .unwrap();
        builder
            .project(&a, &[("g", &buffer), ("q", &q), ("nil", &null)])
            .unwrap()
    };
    let root = if shape == "limit" {
        builder.limit(&rows, 1).unwrap()
    } else {
        rows
    };
    let outcome = builder.bind(&root).unwrap();
    let BindingOutcome::Bound { plan, .. } = outcome else {
        panic!("{shape}: {outcome:?}")
    };
    plan
}

fn buffer_call(records: &StageRecords<'_>) -> usize {
    records
        .semantic_names
        .iter()
        .position(|name| *name == b"spatial:buffer")
        .unwrap()
}

fn option_producer(records: &StageRecords<'_>, call: usize) -> usize {
    let reference = &records.references[records.operations[call].reference_offset as usize + 2];
    records
        .operations
        .iter()
        .position(|op| {
            op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL && op.subject_id == reference.id
        })
        .unwrap()
}

// crates/plan/src/functions.rs: Buffer overloads and result nullability.
#[test]
fn buffer_closed_options_and_default_identity_validate() {
    for nullable in [[false, false], [false, true], [true, false], [true, true]] {
        let plain = plan(None, nullable, "plain");
        assert_eq!(
            plain.plan_fingerprint(),
            plan(Some(Literal::Int32(8)), nullable, "plain").plan_fingerprint()
        );
        for option in [
            None,
            Some(Literal::Int32(1)),
            Some(Literal::Int32(8)),
            Some(Literal::Int32(65536)),
            Some(Literal::Text("invalid".into())),
        ] {
            let owned = owned_for_plan(&plan(option, nullable, "plain"));
            let records = StageRecords::from_owned(&owned);
            records.validate().unwrap();
            let call = buffer_call(&records);
            assert_eq!(
                records.operations[call].nullable,
                u32::from(nullable[0] || nullable[1])
            );
            if records.operations[call].input0 == 3
                && records.semantic_details[call] == b"geometry_float64_int32"
            {
                let mut q8 = records.clone();
                let literal = option_producer(&q8, call);
                q8.operations[literal].value_bits = 8;
                q8.validate().unwrap();
            }
        }
    }
}

#[test]
fn buffer_rejects_forged_closed_literal_payloads() {
    for option in [Literal::Int32(1), Literal::Text("invalid".into())] {
        let owned = owned_for_plan(&plan(Some(option), [false, false], "plain"));
        let records = StageRecords::from_owned(&owned);
        records.validate().unwrap();
        let call = buffer_call(&records);
        let literal = option_producer(&records, call);
        for bad in 0..10 {
            let mut forged = records.clone();
            match bad {
                0 => forged.operations[literal].value_bits = 0,
                1 => forged.operations[literal].value_bits = 65537,
                2 => forged.operations[literal].value_bits = u64::MAX,
                3 => forged.operations[literal].value_bits = 1 << 32,
                4 => {
                    forged.operations[literal].value_valid = 0;
                    forged.operations[literal].nullable = 1;
                    forged.operations[literal].value_bits = 0;
                    forged.semantic_names[literal] = b"";
                    forged.operations[literal].semantic_name = span(b"");
                }
                5 => forged.operations[literal].nullable = 1,
                6 => {
                    forged.semantic_names[literal] = b"other";
                    forged.operations[literal].semantic_name = span(b"other");
                }
                7 => {
                    forged.semantic_details[literal] = b"other";
                    forged.operations[literal].semantic_detail = span(b"other");
                }
                8 => {
                    forged.operations[literal].semantic_kind =
                        CUGEO_GEOMETRY_CUDF_SEMANTIC_PARAMETER
                }
                9 => forged.operations[literal].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                _ => unreachable!(),
            }
            if bad == 0 && records.operations[literal].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
            {
                continue;
            }
            assert_eq!(
                forged.status(),
                match (records.operations[literal].logical_type, bad) {
                    (_, 4 | 5 | 9) => CugeoGeometryCudfStatusCode::ContractMismatch,
                    (_, 3 | 7)
                    | (CUGEO_GEOMETRY_CUDF_TYPE_TEXT, 1 | 2)
                    | (CUGEO_GEOMETRY_CUDF_TYPE_INT32, 6) =>
                        CugeoGeometryCudfStatusCode::TypeMismatch,
                    _ => CugeoGeometryCudfStatusCode::ProgramMismatch,
                },
                "payload {bad}, literal type {}",
                records.operations[literal].logical_type
            );
        }
    }
}

#[test]
fn buffer_requires_an_actual_bound_literal_reference() {
    let owned = owned_for_plan(&plan(Some(Literal::Int32(1)), [false, false], "plain"));
    let records = StageRecords::from_owned(&owned);
    records.validate().unwrap();
    let call = buffer_call(&records);
    let literal = option_producer(&records, call);
    let reference = records.operations[call].reference_offset as usize + 2;
    let field = records
        .operations
        .iter()
        .find(|op| {
            let start = op.semantic_offset as usize;
            let end = start + op.semantic_count as usize;
            op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_FIELD
                && records.semantics[start..end].iter().any(|record| {
                    record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT
                        && record.arguments[1] == u64::from(CUGEO_GEOMETRY_CUDF_TYPE_INT32)
                })
        })
        .unwrap()
        .subject_id;
    let null = records
        .operations
        .iter()
        .find(|op| op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL && op.value_valid == 0)
        .unwrap()
        .subject_id;
    for bad in 0..5 {
        let mut forged = records.clone();
        match bad {
            0 => forged.references[reference].id = u64::MAX,
            1 => forged.references[reference].id = field,
            2 => forged.references[reference].kind = CUGEO_GEOMETRY_CUDF_REF_FIELD,
            3 => forged.operations[literal].subject_id = u64::MAX,
            4 => forged.references[reference].id = null,
            _ => unreachable!(),
        }
        assert_eq!(
            forged.status(),
            CugeoGeometryCudfStatusCode::ProgramMismatch,
            "reference {bad}"
        );
    }
}

#[test]
fn buffer_rejects_mismatched_overloads_and_call_contracts() {
    let owned = owned_for_plan(&plan(Some(Literal::Int32(1)), [false, false], "plain"));
    let records = StageRecords::from_owned(&owned);
    records.validate().unwrap();
    let call = buffer_call(&records);
    for bad in 0..7 {
        let mut forged = records.clone();
        match bad {
            0 => forged.operations[call].input0 = 2,
            1 => {
                forged.semantic_details[call] = b"geometry_float64";
                forged.operations[call].semantic_detail = span(b"geometry_float64");
            }
            2 => forged.operations[call].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
            3 => forged.operations[call].nullable = 1,
            4 => forged.operations[call].value_bits = 1,
            5 => forged.operations[call].value_valid = 1,
            6 => {
                forged.semantic_names[call] = b"spatial:centroid";
                forged.operations[call].semantic_name = span(b"spatial:centroid");
            }
            _ => unreachable!(),
        }
        assert_eq!(
            forged.status(),
            if bad == 2 {
                CugeoGeometryCudfStatusCode::ContractMismatch
            } else {
                CugeoGeometryCudfStatusCode::ProgramMismatch
            },
            "call {bad}"
        );
    }
}

#[test]
fn buffer_invalid_style_keeps_limit_and_computed_join_demand() {
    for shape in ["plain", "limit", "join"] {
        for option in [
            None,
            Some(Literal::Int32(1)),
            Some(Literal::Int32(8)),
            Some(Literal::Text("invalid".into())),
        ] {
            let plan = plan(option, [true, false], shape);
            let program = lower(&plan, &abi_hostile_identity(&plan)).unwrap();
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let decision = select(
                    &plan,
                    &program,
                    SelectOptions {
                        fusion,
                        ..SelectOptions::default()
                    },
                    &GeometryHints::new(),
                    &UniqueKeys::new(),
                );
                assert!(
                    matches!(decision, Selection::Stage(_)),
                    "{shape} {fusion:?}: {decision:?}"
                );
            }
        }
    }
}

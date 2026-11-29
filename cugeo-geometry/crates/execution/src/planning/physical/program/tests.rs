// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use super::{
    capability::{CapabilityLimits, ImplementationIdentity},
    ir::{BoundaryDomain, PhysicalOperation},
};
use crate::engine::EngineBuilder;
use crate::planning::physical::{capability::RowIdentityContract, ir::OrderingContract, lower};
use cugeo_geometry_plan::{
    catalog::Operation, BindingOutcome, CanonicalPlan, CompilerLimits, EvaluationDomain, Field,
    FieldId, InputSchema, NullConversion, PairPolicy, SchemaSnapshot, SemanticEnvironment, Shape,
    ValueType,
};
use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits, SqlTable};
use std::collections::BTreeMap;

fn plan(sql: &str) -> CanonicalPlan {
    match compile(sql, &SqlCatalog::default(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan,
        other => panic!("physical authority fixture did not compile: {other:#?}"),
    }
}

fn row_plan(sql: &str) -> CanonicalPlan {
    let mut sql_catalog = SqlCatalog::default();
    sql_catalog.tables.push(SqlTable {
        schema: "public".into(),
        name: "rows".into(),
        source_types: [(
            FieldId(1),
            cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int8"),
        )]
        .into(),
        declaration: InputSchema {
            name: "rows".into(),
            fields: vec![Field {
                id: FieldId(1),
                name: "value".into(),
                value_type: ValueType::int64(false),
            }],
            shape: Shape::Relation,
            row_domain: "rows:identity".into(),
            active_geometry: None,
            host: None,
        },
        plain_relation: true,
        geometry_typmods: BTreeMap::new(),
    });
    match compile(sql, &sql_catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled.plan,
        other => panic!("row-domain authority fixture did not compile: {other:#?}"),
    }
}

fn vector_plan() -> CanonicalPlan {
    let value_type = ValueType::int64(true);
    let schema = SchemaSnapshot {
        version: "vector-boundary:1".into(),
        inputs: ["left", "right"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| InputSchema {
                name: name.into(),
                fields: vec![Field {
                    id: FieldId(index as u32 + 1),
                    name: "value".into(),
                    value_type: value_type.clone(),
                }],
                shape: Shape::Vector,
                row_domain: format!("{name}:rows"),
                active_geometry: None,
                host: None,
            })
            .collect(),
        ..SchemaSnapshot::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let left = builder.read("left").unwrap();
    let right = builder.read("right").unwrap();
    let left_field = builder.source_field(&left, FieldId(1)).unwrap();
    let right_field = builder.source_field(&right, FieldId(2)).unwrap();
    let left_value = builder.field(&left_field).unwrap();
    let right_value = builder.field(&right_field).unwrap();
    let equal = builder
        .call(Operation::Equal, &[&left_value, &right_value])
        .unwrap();
    let outcome = builder
        .bind_pairs(
            &left,
            &right,
            &equal,
            PairPolicy::Positional,
            NullConversion::Preserve,
        )
        .unwrap();
    match outcome {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("vector authority fixture did not bind: {other:#?}"),
    }
}

fn digest(byte: char) -> String {
    std::iter::repeat_n(byte, 64).collect()
}

fn identity(
    profile: &str,
    profile_digest: cugeo_geometry_plan::ContentDigest,
    source_digest: char,
) -> ImplementationIdentity {
    ImplementationIdentity::try_new(
        "authority-test",
        "pure-rust",
        1,
        digest('a'),
        "authority-test-abi-v1",
        [(profile, profile_digest)],
        BTreeMap::new(),
        BTreeMap::from([("implementation.rs".into(), digest(source_digest))]),
        CapabilityLimits::default(),
    )
    .unwrap()
}

fn implementation(plan: &CanonicalPlan, source_digest: char) -> ImplementationIdentity {
    identity(
        plan.semantic_profile(),
        plan.semantic_profile_digest(),
        source_digest,
    )
}

#[test]
fn opaque_program_rebinds_every_authority_and_rejects_mutation() {
    let canonical = plan("SELECT 1");
    let capabilities = implementation(&canonical, 'b');
    let program = lower(&canonical, &capabilities).unwrap();
    program.verify(&canonical).unwrap();

    let mut changed = program.clone();
    changed.contract_digest[0] ^= 1;
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::UnsupportedFormat
    );

    let mut changed = program.clone();
    changed.contract_digest = [0; 64];
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::UnsupportedFormat
    );

    let mut changed = program.clone();
    changed.canonical_plan_fingerprint = digest('c');
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::CanonicalPlanMismatch
    );

    let mut changed = program.clone();
    changed.selections[0].operation_index = 1;
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::SemanticMismatch
    );

    let project_stage = program
        .graph
        .stages()
        .iter()
        .find(|stage| matches!(stage.operations()[0], PhysicalOperation::Project { .. }))
        .expect("SELECT result projection")
        .id();
    let mut changed = program.clone();
    changed
        .graph
        .test_set_stage_output_ordering(project_stage, OrderingContract::Unspecified);
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::BoundaryMismatch
    );

    let mut changed = program.clone();
    changed.selections[project_stage.get() as usize]
        .contract
        .test_set_output_ordering(OrderingContract::Unspecified);
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::SemanticMismatch
    );

    let mut changed = program.clone();
    changed.selections[project_stage.get() as usize]
        .contract
        .test_set_row_identity(RowIdentityContract::Source);
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::SemanticMismatch
    );

    let mut changed = program.clone();
    changed.selections[0].identity = identity(
        canonical.semantic_profile(),
        canonical.semantic_profile_digest(),
        'c',
    );
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::CapabilitySelectionMismatch
    );

    let mut changed = program.clone();
    changed.seal = digest('0');
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::SealMismatch
    );

    let other_plan = plan("SELECT 2");
    assert_eq!(
        program.verify(&other_plan).unwrap_err().code(),
        ProgramVerificationCode::CanonicalPlanMismatch
    );
    let explain: serde_json::Value = serde_json::from_str(&program.explain_json()).unwrap();
    assert_eq!(explain["status"], "ready");
    assert_eq!(explain["executable_authority"], false);
}

#[test]
fn row_domain_expression_boundary_rejects_reordering_and_detached_identity() {
    let canonical = row_plan("SELECT value = 1 FROM rows");
    let capabilities = implementation(&canonical, 'd');
    let program = lower(&canonical, &capabilities).unwrap();
    let expression_stage = program
        .graph
        .stages()
        .iter()
        .find(|stage| {
            matches!(stage.operations()[0], PhysicalOperation::ScalarCall { .. })
                && matches!(
                    stage.output().domain(),
                    BoundaryDomain::Scalar {
                        domain: EvaluationDomain::Rows { .. }
                    }
                )
        })
        .expect("row-domain scalar call")
        .id();
    let selection = &program.selections[expression_stage.get() as usize];
    assert_eq!(
        selection.contract().output_ordering(),
        OrderingContract::PreserveInput
    );
    assert_eq!(
        selection.contract().row_identity(),
        RowIdentityContract::PreserveDomain
    );

    let mut changed = program.clone();
    changed
        .graph
        .test_set_stage_output_ordering(expression_stage, OrderingContract::Unspecified);
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::BoundaryMismatch
    );

    let mut changed = program.clone();
    changed.selections[expression_stage.get() as usize]
        .contract
        .test_set_row_identity(RowIdentityContract::NotApplicable);
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::SemanticMismatch
    );
}

#[test]
fn vector_result_boundary_rejects_reordering_and_detached_domain_identity() {
    let canonical = vector_plan();
    let capabilities = implementation(&canonical, 'e');
    let program = lower(&canonical, &capabilities).unwrap();
    let result_stage = program
        .graph
        .stages()
        .iter()
        .find(|stage| matches!(stage.operations()[0], PhysicalOperation::Result { .. }))
        .expect("vector result stage")
        .id();
    let selection = &program.selections[result_stage.get() as usize];
    assert_eq!(
        selection.contract().output_ordering(),
        OrderingContract::PreserveInput
    );
    assert_eq!(
        selection.contract().row_identity(),
        RowIdentityContract::PreserveDomain
    );
    assert!(matches!(
        program.graph.stages()[result_stage.get() as usize]
            .output()
            .domain(),
        BoundaryDomain::Scalar {
            domain: EvaluationDomain::Pair { .. }
        }
    ));

    let mut changed = program.clone();
    changed
        .graph
        .test_set_stage_output_ordering(result_stage, OrderingContract::CanonicalPairOrder);
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::BoundaryMismatch
    );

    let mut changed = program.clone();
    changed.selections[result_stage.get() as usize]
        .contract
        .test_set_row_identity(RowIdentityContract::NotApplicable);
    assert_eq!(
        changed.verify(&canonical).unwrap_err().code(),
        ProgramVerificationCode::SemanticMismatch
    );
}

#[test]
fn literal_boundary_changes_complete_physical_authority() {
    let transparent = plan("SELECT 1");
    let mut input = transparent.to_wire().normalized;
    input.relations.last_mut().unwrap().literal_boundary = true;
    let BindingOutcome::Bound { plan: boundary, .. } = cugeo_geometry_plan::bind(
        &input,
        &SchemaSnapshot::default(),
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) else {
        panic!("boundary binds")
    };
    assert!(transparent.semantically_equivalent(&boundary));
    assert_eq!(transparent.plan_fingerprint(), boundary.plan_fingerprint());
    let capabilities = implementation(&transparent, 'b');
    let first = lower(&transparent, &capabilities).unwrap();
    let second = lower(&boundary, &capabilities).unwrap();
    assert_ne!(
        first.canonical_plan_fingerprint(),
        second.canonical_plan_fingerprint()
    );
    assert_ne!(first.seal(), second.seal());
    assert_eq!(
        first.verify(&boundary).unwrap_err().code(),
        ProgramVerificationCode::CanonicalPlanMismatch
    );
    first.verify(&transparent).unwrap();
    second.verify(&boundary).unwrap();
}

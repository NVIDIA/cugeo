// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::{
        BindingSnapshot, BindingSnapshotCode, BoundColumn, BoundInput, BoundTable,
        HostColumnValues, HostValidity, InputId, RowDomain, RowDomainOwner,
    },
    engine::EngineBuilder,
};
use cugeo_geometry_plan::{
    bind, BindingOutcome, CanonicalPlan, CompilerLimits, ExprId, ExprKind, Expression, Field,
    FieldId, InputSchema, JoinKind, Literal, NormalizedPlan, Presentation, ReadField, Relation,
    RelationId, RelationKind, Root, SchemaSnapshot, SemanticEnvironment, Shape, ValueType,
};
use std::sync::Arc;

fn field(id: u32, name: &str, value_type: ValueType) -> Field {
    Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    }
}

fn fixture() -> (SchemaSnapshot, SemanticEnvironment, CanonicalPlan) {
    let schema = SchemaSnapshot {
        version: "binding-snapshot:1".into(),
        inputs: vec![InputSchema {
            name: "events".into(),
            fields: vec![
                field(7, "group", ValueType::int64(false)),
                field(9, "valid", ValueType::boolean(true)),
            ],
            shape: Shape::Relation,
            row_domain: "event rows/Δ".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let root = builder.read("events").unwrap();
    let plan = match builder.bind(&root).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("fixture must bind: {other:#?}"),
    };
    (schema, environment, plan)
}

fn bind_normalized(
    plan: &NormalizedPlan,
    schema: &SchemaSnapshot,
    environment: &SemanticEnvironment,
) -> CanonicalPlan {
    match bind(plan, schema, environment, &CompilerLimits::default()) {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("normalized fixture must bind: {other:#?}"),
    }
}

fn read(id: u32, input: &str, fields: &[(u32, u32)]) -> Relation {
    Relation {
        literal_boundary: false,
        id: RelationId(id),
        kind: RelationKind::Read {
            input: input.into(),
            fields: fields
                .iter()
                .map(|(source, output)| ReadField {
                    source: FieldId(*source),
                    output: FieldId(*output),
                })
                .collect(),
        },
        presentation: Presentation::default(),
    }
}

fn table_with(domain: Arc<RowDomain>, group: BoundColumn, valid: BoundColumn) -> BoundTable {
    BoundTable::try_new(
        InputId::try_new("events").unwrap(),
        domain,
        vec![
            (field(7, "group", ValueType::int64(false)), group),
            (field(9, "valid", ValueType::boolean(true)), valid),
        ],
    )
    .unwrap()
}

fn columns(domain: &Arc<RowDomain>) -> (BoundColumn, BoundColumn) {
    let group = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::int64(false),
        HostColumnValues::Int64(Arc::from([10, 20])),
        HostValidity::AllValid,
    )
    .unwrap();
    let valid = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::boolean(true),
        HostColumnValues::Boolean(Arc::from([1, 255])),
        HostValidity::bytes(Arc::<[u8]>::from([1, 0])),
    )
    .unwrap();
    (group, valid)
}

fn table() -> BoundTable {
    let domain = Arc::new(RowDomain::try_new("event rows/Δ", 2).unwrap());
    let (group, valid) = columns(&domain);
    table_with(domain, group, valid)
}

fn bound_input(table: BoundTable) -> BoundInput {
    BoundInput::try_new(table, vec![]).unwrap()
}

#[test]
fn canonical_reconciliation_retains_exact_tables_and_versions() {
    let (schema, environment, plan) = fixture();
    let table = table();
    let table_version = table.version();
    let snapshot =
        BindingSnapshot::try_new(&plan, &schema, &environment, vec![bound_input(table)]).unwrap();

    assert_eq!(
        snapshot.declaration_fingerprint(),
        plan.declaration_fingerprint()
    );
    assert_eq!(snapshot.inputs().len(), 1);
    assert_eq!(snapshot.table_snapshots().len(), 1);
    assert_eq!(snapshot.table_snapshots()[0].table_version(), table_version);
    assert_eq!(snapshot.table_snapshots()[0].column_count(), 2);
    assert_eq!(
        snapshot
            .table(&InputId::try_new("events").unwrap())
            .unwrap()
            .row_count(),
        2
    );
    snapshot.validate_plan(&plan).unwrap();
    snapshot.validate_current(snapshot.inputs()).unwrap();
}

#[test]
fn declaration_input_and_domain_mismatches_fail_closed() {
    let (schema, environment, plan) = fixture();
    let missing = BindingSnapshot::try_new(&plan, &schema, &environment, vec![]).unwrap_err();
    assert_eq!(missing.code(), BindingSnapshotCode::MissingInput);
    assert_eq!(missing.input_slot(), Some(0));

    let bound_table = bound_input(table());
    let duplicate = BindingSnapshot::try_new(
        &plan,
        &schema,
        &environment,
        vec![bound_table.clone(), bound_table],
    )
    .unwrap_err();
    assert_eq!(duplicate.code(), BindingSnapshotCode::DuplicateInput);

    let unexpected_domain = Arc::new(RowDomain::try_new("other", 2).unwrap());
    let (group, valid) = columns(&unexpected_domain);
    let wrong = table_with(unexpected_domain, group, valid);
    let error = BindingSnapshot::try_new(&plan, &schema, &environment, vec![bound_input(wrong)])
        .unwrap_err();
    assert_eq!(error.code(), BindingSnapshotCode::RowDomainMismatch);

    let mut changed = environment.clone();
    changed.symbols.insert("eq".into(), "equal".into());
    let error =
        BindingSnapshot::try_new(&plan, &schema, &changed, vec![bound_input(table())]).unwrap_err();
    assert_eq!(error.code(), BindingSnapshotCode::PlanDeclarationMismatch);
}

#[test]
fn canonical_fields_are_required_and_exact_but_duplicate_names_are_preserved() {
    let (schema, environment, plan) = fixture();
    let domain = Arc::new(RowDomain::try_new("event rows/Δ", 2).unwrap());
    let (group, valid) = columns(&domain);
    let missing = BoundTable::try_new(
        InputId::try_new("events").unwrap(),
        domain.clone(),
        vec![(field(7, "group", ValueType::int64(false)), group.clone())],
    )
    .unwrap();
    let error = BindingSnapshot::try_new(&plan, &schema, &environment, vec![bound_input(missing)])
        .unwrap_err();
    assert_eq!(error.code(), BindingSnapshotCode::MissingRequiredField);
    assert_eq!(error.field(), Some(FieldId(9)));

    let renamed = BoundTable::try_new(
        InputId::try_new("events").unwrap(),
        domain.clone(),
        vec![
            (field(7, "different", ValueType::int64(false)), group),
            (field(9, "valid", ValueType::boolean(true)), valid),
        ],
    )
    .unwrap();
    let error = BindingSnapshot::try_new(&plan, &schema, &environment, vec![bound_input(renamed)])
        .unwrap_err();
    assert_eq!(error.code(), BindingSnapshotCode::FieldMismatch);
    assert_eq!(error.field(), Some(FieldId(7)));
}

#[test]
fn scalar_declarations_require_one_row_while_zero_column_relations_keep_rows() {
    let schema = SchemaSnapshot {
        version: "shape:1".into(),
        inputs: vec![InputSchema {
            name: "singleton".into(),
            fields: vec![],
            shape: Shape::Scalar,
            row_domain: "singleton rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &environment, &limits);
    let root = builder.read("singleton").unwrap();
    let plan = match builder.bind(&root).unwrap() {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("fixture must bind: {other:#?}"),
    };
    let wrong = BoundTable::try_new(
        InputId::try_new("singleton").unwrap(),
        Arc::new(RowDomain::try_new("singleton rows", 2).unwrap()),
        vec![],
    )
    .unwrap();
    assert_eq!(
        BindingSnapshot::try_new(&plan, &schema, &environment, vec![bound_input(wrong)])
            .unwrap_err()
            .code(),
        BindingSnapshotCode::ShapeMismatch
    );

    let exact = BoundTable::try_new(
        InputId::try_new("singleton").unwrap(),
        Arc::new(RowDomain::try_new("singleton rows", 1).unwrap()),
        vec![],
    )
    .unwrap();
    let snapshot =
        BindingSnapshot::try_new(&plan, &schema, &environment, vec![bound_input(exact)]).unwrap();
    assert_eq!(snapshot.inputs()[0].row_count(), 1);
    assert!(snapshot.inputs()[0].table().is_empty());
}

#[test]
fn stale_domain_column_and_table_versions_have_stable_precedence() {
    let (schema, environment, plan) = fixture();
    let original = bound_input(table());
    let snapshot =
        BindingSnapshot::try_new(&plan, &schema, &environment, vec![original.clone()]).unwrap();

    let new_domain = Arc::new(RowDomain::try_new("event rows/Δ", 2).unwrap());
    let (group, valid) = columns(&new_domain);
    let stale_domain = bound_input(table_with(new_domain, group, valid));
    assert_eq!(
        snapshot
            .validate_current(&[stale_domain])
            .unwrap_err()
            .code(),
        BindingSnapshotCode::StaleRowDomain
    );

    let domain = original.row_domain().clone();
    let (_, fresh_valid) = columns(&domain);
    let stale_column = bound_input(table_with(
        domain.clone(),
        original.table().columns()[0].clone(),
        fresh_valid,
    ));
    assert_eq!(
        snapshot
            .validate_current(&[stale_column])
            .unwrap_err()
            .code(),
        BindingSnapshotCode::StaleColumn
    );

    let stale_table = bound_input(table_with(
        domain,
        original.table().columns()[0].clone(),
        original.table().columns()[1].clone(),
    ));
    assert_eq!(
        snapshot
            .validate_current(&[stale_table])
            .unwrap_err()
            .code(),
        BindingSnapshotCode::StaleTable
    );
}

#[test]
fn same_owner_domain_version_rollover_is_stale_before_columns_and_wrappers() {
    let (schema, environment, plan) = fixture();
    let owner = RowDomainOwner::try_new("event rows/Δ").unwrap();
    let original_domain = owner.publish(2).unwrap();
    let (original_group, original_valid) = columns(&original_domain);
    let original = bound_input(table_with(original_domain, original_group, original_valid));
    let snapshot = BindingSnapshot::try_new(&plan, &schema, &environment, vec![original]).unwrap();

    let next_domain = owner.publish(2).unwrap();
    let (next_group, next_valid) = columns(&next_domain);
    let current = bound_input(table_with(next_domain, next_group, next_valid));
    let error = snapshot.validate_current(&[current]).unwrap_err();
    assert_eq!(error.code(), BindingSnapshotCode::StaleRowDomain);
    assert_eq!(error.input_slot(), Some(0));
}

#[test]
fn current_inventory_errors_precede_per_input_staleness() {
    let (schema, environment, plan) = fixture();
    let original = bound_input(table());
    let snapshot =
        BindingSnapshot::try_new(&plan, &schema, &environment, vec![original.clone()]).unwrap();

    let count = snapshot.validate_current(&[]).unwrap_err();
    assert_eq!(
        count.code(),
        BindingSnapshotCode::CurrentBindingCountMismatch
    );
    assert_eq!(count.expected(), Some(1));
    assert_eq!(count.actual(), Some(0));

    let duplicate_count = snapshot
        .validate_current(&[original.clone(), original.clone()])
        .unwrap_err();
    assert_eq!(
        duplicate_count.code(),
        BindingSnapshotCode::CurrentBindingCountMismatch
    );

    let two_schema = SchemaSnapshot {
        version: "current-inventory:1".into(),
        inputs: vec![
            schema.inputs[0].clone(),
            InputSchema {
                name: "other".into(),
                fields: schema.inputs[0].fields.clone(),
                shape: Shape::Relation,
                row_domain: "other rows".into(),
                active_geometry: None,
                host: None,
            },
        ],
        ..Default::default()
    };
    let normalized = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "events", &[(7, 70), (9, 90)]),
            read(1, "other", &[(7, 71), (9, 91)]),
            Relation {
                literal_boundary: false,
                id: RelationId(2),
                kind: RelationKind::Join {
                    left: RelationId(0),
                    right: RelationId(1),
                    join: JoinKind::Inner,
                    condition: ExprId(0),
                },
                presentation: Presentation::default(),
            },
        ],
        expressions: vec![Expression {
            id: ExprId(0),
            kind: ExprKind::Literal {
                value: Literal::Boolean(true),
                value_type: ValueType::boolean(false),
            },
            presentation: Presentation::default(),
        }],
        root: Root::Relation {
            relation: RelationId(2),
        },
    };
    let two_plan = bind_normalized(&normalized, &two_schema, &environment);
    let other_domain = Arc::new(RowDomain::try_new("other rows", 2).unwrap());
    let (other_group, other_valid) = columns(&other_domain);
    let other = BoundInput::try_new(
        BoundTable::try_new(
            InputId::try_new("other").unwrap(),
            other_domain,
            vec![
                (field(7, "group", ValueType::int64(false)), other_group),
                (field(9, "valid", ValueType::boolean(true)), other_valid),
            ],
        )
        .unwrap(),
        vec![],
    )
    .unwrap();
    let two_snapshot = BindingSnapshot::try_new(
        &two_plan,
        &two_schema,
        &environment,
        vec![original.clone(), other],
    )
    .unwrap();
    let duplicate = two_snapshot
        .validate_current(&[original.clone(), original])
        .unwrap_err();
    assert_eq!(duplicate.code(), BindingSnapshotCode::DuplicateInput);
}

#[test]
fn snapshot_retains_the_exact_immutable_value_buffers() {
    let (schema, environment, plan) = fixture();
    let domain = Arc::new(RowDomain::try_new("event rows/Δ", 2).unwrap());
    let group_values: Arc<[i64]> = Arc::from([10, 20]);
    let weak_group_values = Arc::downgrade(&group_values);
    let group = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::int64(false),
        HostColumnValues::Int64(group_values.clone()),
        HostValidity::AllValid,
    )
    .unwrap();
    let valid = BoundColumn::try_new_host(
        domain.clone(),
        ValueType::boolean(true),
        HostColumnValues::Boolean(Arc::from([1, 0])),
        HostValidity::bytes(Arc::<[u8]>::from([1, 1])),
    )
    .unwrap();
    let input = bound_input(table_with(domain, group, valid));
    let snapshot = BindingSnapshot::try_new(&plan, &schema, &environment, vec![input]).unwrap();

    drop(group_values);
    assert!(weak_group_values.upgrade().is_some());
    drop(snapshot);
    assert!(weak_group_values.upgrade().is_none());
}

#[test]
fn self_reads_union_source_ids_and_prune_unused_fields_and_inputs() {
    let schema = SchemaSnapshot {
        version: "self-read:1".into(),
        inputs: vec![
            InputSchema {
                name: "events".into(),
                fields: vec![
                    field(7, "group", ValueType::int64(false)),
                    field(9, "valid", ValueType::boolean(true)),
                    field(11, "declared_only", ValueType::int32(false)),
                ],
                shape: Shape::Relation,
                row_domain: "event rows/Δ".into(),
                active_geometry: None,
                host: None,
            },
            InputSchema {
                name: "unused".into(),
                fields: vec![],
                shape: Shape::Relation,
                row_domain: "unused rows".into(),
                active_geometry: None,
                host: None,
            },
        ],
        ..Default::default()
    };
    let environment = SemanticEnvironment::default();
    let normalized = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "events", &[(7, 70)]),
            read(1, "events", &[(9, 90)]),
            Relation {
                literal_boundary: false,
                id: RelationId(2),
                kind: RelationKind::Join {
                    left: RelationId(0),
                    right: RelationId(1),
                    join: JoinKind::Inner,
                    condition: ExprId(0),
                },
                presentation: Presentation::default(),
            },
        ],
        expressions: vec![Expression {
            id: ExprId(0),
            kind: ExprKind::Literal {
                value: Literal::Boolean(true),
                value_type: ValueType::boolean(false),
            },
            presentation: Presentation::default(),
        }],
        root: Root::Relation {
            relation: RelationId(2),
        },
    };
    let plan = bind_normalized(&normalized, &schema, &environment);
    let snapshot =
        BindingSnapshot::try_new(&plan, &schema, &environment, vec![bound_input(table())]).unwrap();
    assert_eq!(snapshot.inputs().len(), 1);
    assert_eq!(snapshot.inputs()[0].table().fields().len(), 2);

    let unused = BoundTable::try_new(
        InputId::try_new("unused").unwrap(),
        Arc::new(RowDomain::try_new("unused rows", 2).unwrap()),
        vec![],
    )
    .unwrap();
    assert_eq!(
        BindingSnapshot::try_new(
            &plan,
            &schema,
            &environment,
            vec![bound_input(table()), bound_input(unused)]
        )
        .unwrap_err()
        .code(),
        BindingSnapshotCode::UnexpectedInput
    );

    let subset = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![read(0, "events", &[(7, 70)])],
        expressions: vec![],
        root: Root::Relation {
            relation: RelationId(0),
        },
    };
    let subset = bind_normalized(&subset, &schema, &environment);
    assert_eq!(
        snapshot.validate_plan(&subset).unwrap_err().code(),
        BindingSnapshotCode::PlanReadMismatch
    );
}

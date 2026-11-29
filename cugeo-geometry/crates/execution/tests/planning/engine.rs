// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::engine::*;
use cugeo_geometry_plan::{catalog::Operation, *};
use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits, SqlTable};

fn fixture() -> (SchemaSnapshot, SqlCatalog) {
    let field = |id, name: &str, value_type| Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    };
    let inputs = vec![
        InputSchema {
            name: "points".into(),
            fields: vec![
                field(7, "id", ValueType::int64(true)),
                field(90, "geom", ValueType::geometry([Family::Point], true)),
            ],
            shape: Shape::Relation,
            row_domain: "point-rows".into(),
            active_geometry: Some(FieldId(90)),
            host: None,
        },
        InputSchema {
            name: "zones".into(),
            fields: vec![
                field(7, "id", ValueType::int64(false)),
                field(
                    90,
                    "geom",
                    ValueType::geometry([Family::Polygon, Family::MultiPolygon], true),
                ),
            ],
            shape: Shape::Relation,
            row_domain: "zone-rows".into(),
            active_geometry: Some(FieldId(90)),
            host: None,
        },
    ];
    let schema = SchemaSnapshot {
        version: "engine-fixture:1".into(),
        inputs,
        ..Default::default()
    };
    let mut sql = SqlCatalog {
        version: schema.version.clone(),
        ..Default::default()
    };
    sql.tables = schema
        .inputs
        .iter()
        .map(|input| {
            serde_json::from_value::<SqlTable>(serde_json::json!({
                "schema": "public", "name": input.name, "declaration": input, "plain_relation": true, "source_types": cugeo_geometry_sql::SqlSourceProfile { text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"), geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry") }.fields(&input.fields)
            }))
            .unwrap()
        })
        .collect();
    (schema, sql)
}

fn bound(outcome: BindingOutcome) -> CanonicalPlan {
    match outcome {
        BindingOutcome::Bound { plan, .. } => plan,
        other => panic!("expected verified engine plan: {other:#?}"),
    }
}
fn sql_plan(query: &str, catalog: &SqlCatalog) -> CanonicalPlan {
    match compile(query, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(result) => result.plan,
        other => panic!("{query}: {other:#?}"),
    }
}
fn equivalent(engine: &CanonicalPlan, sql: &CanonicalPlan) {
    assert!(
        engine.semantically_equivalent(sql),
        "engine:\n{}\nSQL:\n{}",
        engine.explain(),
        sql.explain()
    );
}
fn invalid(outcome: BindingOutcome, expected: DiagnosticCode) {
    let BindingOutcome::Invalid { diagnostics } = outcome else {
        panic!("expected Invalid: {outcome:#?}")
    };
    assert_eq!(diagnostics[0].code, expected, "{diagnostics:#?}");
}
fn column(b: &mut EngineBuilder<'_>, relation: &RelationHandle, source: u32) -> ExprHandle {
    b.field(&b.source_field(relation, FieldId(source)).unwrap())
        .unwrap()
}
fn output(b: &mut EngineBuilder<'_>, relation: &RelationHandle, ordinal: usize) -> ExprHandle {
    b.field(&b.output_field(relation, ordinal).unwrap())
        .unwrap()
}

#[test]
fn grouped_spatial_workloads_match_sql_for_both_join_kinds_and_operand_orders() {
    let (schema, sql) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    for (join, keyword) in [(EngineJoin::Inner, "INNER"), (EngineJoin::Left, "LEFT")] {
        for reverse in [false, true] {
            let mut b = EngineBuilder::new(&schema, &env, &limits);
            let z = b.read("zones").unwrap();
            let p = b.read("points").unwrap();
            let zg = column(&mut b, &z, 90);
            let pg = column(&mut b, &p, 90);
            let (args, sql_args) = if reverse {
                ([&zg, &pg], "z.geom,p.geom")
            } else {
                ([&pg, &zg], "p.geom,z.geom")
            };
            let intersects = b.call(Operation::Intersects, &args).unwrap();
            let joined = b.join(&z, &p, join, &intersects).unwrap();
            let zid = column(&mut b, &z, 7);
            let pid = column(&mut b, &p, 7);
            let grouped = b
                .aggregate(
                    &joined,
                    &[("bucket", &zid)],
                    &[
                        ("rows", EngineCount::Rows),
                        ("valid", EngineCount::Valid(&pid)),
                    ],
                )
                .unwrap();
            let key = output(&mut b, &grouped, 0);
            let rows = output(&mut b, &grouped, 1);
            let valid = output(&mut b, &grouped, 2);
            let root = b
                .project(
                    &grouped,
                    &[("bucket", &key), ("rows", &rows), ("valid", &valid)],
                )
                .unwrap();
            let engine = bound(b.bind(&root).unwrap());
            let query = format!("SELECT z.id AS bucket, COUNT(*) AS rows, COUNT(p.id) AS valid FROM zones z {keyword} JOIN points p ON ST_Intersects({sql_args}) GROUP BY z.id");
            equivalent(&engine, &sql_plan(&query, &sql));
        }
    }
}

#[test]
fn expanded_spatial_meanings_match_sql_and_retain_operand_orientation() {
    let (schema, sql) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    for (operation, name) in [
        (Operation::Contains, "ST_Contains"),
        (Operation::Within, "ST_Within"),
        (Operation::Covers, "ST_Covers"),
        (Operation::CoveredBy, "ST_CoveredBy"),
        (Operation::DWithin, "ST_DWithin"),
    ] {
        let mut orientations = vec![];
        for reverse in [false, true] {
            let mut b = EngineBuilder::new(&schema, &env, &limits);
            let z = b.read("zones").unwrap();
            let p = b.read("points").unwrap();
            let yes = b
                .literal(&Literal::Boolean(true), &ValueType::boolean(false))
                .unwrap();
            let joined = b.join(&z, &p, EngineJoin::Inner, &yes).unwrap();
            let zg = column(&mut b, &z, 90);
            let pg = column(&mut b, &p, 90);
            let (mut args, sql_args) = if reverse {
                (vec![&pg, &zg], "p.geom,z.geom")
            } else {
                (vec![&zg, &pg], "z.geom,p.geom")
            };
            let tolerance;
            let suffix = if operation == Operation::DWithin {
                tolerance = b
                    .literal(
                        &Literal::Float64(1.5_f64.to_bits()),
                        &ValueType::float64(false),
                    )
                    .unwrap();
                args.push(&tolerance);
                ",1.5::double precision"
            } else {
                ""
            };
            let expression = b.call(operation, &args).unwrap();
            let root = b.project(&joined, &[("predicate", &expression)]).unwrap();
            let engine = bound(b.bind(&root).unwrap());
            let query = format!(
                "SELECT {name}({sql_args}{suffix}) AS predicate FROM zones z CROSS JOIN points p"
            );
            equivalent(&engine, &sql_plan(&query, &sql));
            orientations.push(engine);
        }
        assert!(!orientations[0].semantically_equivalent(&orientations[1]));
    }
}

#[test]
fn projection_filter_nulls_parameters_and_alias_renaming_match_sql() {
    let (mut schema, mut sql) = fixture();
    schema.parameters.insert("1".into(), ValueType::int64(true));
    sql.parameters.insert(1, ValueType::int64(true));
    sql.parameter_types
        .insert(1, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int8"));
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let points = b.read("points").unwrap();
    let id = column(&mut b, &points, 7);
    let parameter = b.parameter("1").unwrap();
    let equal = b.call(Operation::Equal, &[&id, &parameter]).unwrap();
    let is_null = b.call(Operation::IsNull, &[&id]).unwrap();
    let condition = b.call(Operation::Or, &[&equal, &is_null]).unwrap();
    let filtered = b.filter(&points, &condition).unwrap();
    let root = b
        .project(&filtered, &[("engine_alias", &id), ("missing", &is_null)])
        .unwrap();
    let engine = bound(b.bind(&root).unwrap());
    equivalent(&engine, &sql_plan("SELECT q.id AS sql_alias, q.id IS NULL AS missing FROM points q WHERE q.id=$1 OR q.id IS NULL", &sql));
}

#[test]
fn global_counts_and_typed_null_match_sql() {
    let (schema, sql) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let unit = b.unit().unwrap();
    let null = b.literal(&Literal::Null, &ValueType::int64(true)).unwrap();
    let grouped = b
        .aggregate(
            &unit,
            &[],
            &[("n", EngineCount::Rows), ("v", EngineCount::Valid(&null))],
        )
        .unwrap();
    let n = output(&mut b, &grouped, 0);
    let v = output(&mut b, &grouped, 1);
    let root = b.project(&grouped, &[("n", &n), ("v", &v)]).unwrap();
    equivalent(
        &bound(b.bind(&root).unwrap()),
        &sql_plan("SELECT COUNT(*) AS n, COUNT(NULL::bigint) AS v", &sql),
    );
}

#[test]
fn self_join_uses_distinct_read_occurrences_and_preserves_right_nullability() {
    let (schema, sql) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let a = b.read("zones").unwrap();
    let z = b.read("zones").unwrap();
    let aid = column(&mut b, &a, 7);
    let zid = column(&mut b, &z, 7);
    let condition = b.call(Operation::Equal, &[&aid, &zid]).unwrap();
    let joined = b.join(&a, &z, EngineJoin::Left, &condition).unwrap();
    let root = b
        .project(&joined, &[("left_id", &aid), ("right_id", &zid)])
        .unwrap();
    let engine = bound(b.bind(&root).unwrap());
    equivalent(
        &engine,
        &sql_plan(
            "SELECT a.id AS left_id, z.id AS right_id FROM zones a LEFT JOIN zones z ON a.id=z.id",
            &sql,
        ),
    );
    let fields = &engine.graph().result.fields;
    assert!(!fields[0].value_type.nullable);
    assert!(fields[1].value_type.nullable);
}

#[test]
fn canonical_binder_rejects_out_of_scope_fields_and_wrong_types() {
    let (schema, _) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let p = b.read("points").unwrap();
    let z = b.read("zones").unwrap();
    let zid = column(&mut b, &z, 7);
    let root = b.project(&p, &[("id", &zid)]).unwrap();
    invalid(b.bind(&root).unwrap(), DiagnosticCode::InvalidScope);

    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let p = b.read("points").unwrap();
    let id = column(&mut b, &p, 7);
    let root = b.filter(&p, &id).unwrap();
    invalid(b.bind(&root).unwrap(), DiagnosticCode::TypeMismatch);

    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let p = b.read("points").unwrap();
    let id = column(&mut b, &p, 7);
    let grouped = b.aggregate(&p, &[], &[("n", EngineCount::Rows)]).unwrap();
    let root = b.project(&grouped, &[("id", &id)]).unwrap();
    invalid(b.bind(&root).unwrap(), DiagnosticCode::InvalidScope);
}

#[test]
fn canonical_binder_owns_literal_arity_and_parameter_diagnostics() {
    let schema = SchemaSnapshot::default();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let unit = b.unit().unwrap();
    let literal = b.literal(&Literal::Null, &ValueType::int64(false)).unwrap();
    let root = b.project(&unit, &[("bad", &literal)]).unwrap();
    invalid(b.bind(&root).unwrap(), DiagnosticCode::TypeMismatch);

    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let unit = b.unit().unwrap();
    let wrong = b.call(Operation::Intersects, &[]).unwrap();
    let root = b.project(&unit, &[("bad", &wrong)]).unwrap();
    invalid(b.bind(&root).unwrap(), DiagnosticCode::TypeMismatch);

    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let unit = b.unit().unwrap();
    let missing = b.parameter("engine-parameter").unwrap();
    let root = b.project(&unit, &[("pending", &missing)]).unwrap();
    assert!(matches!(
        b.bind(&root).unwrap(),
        BindingOutcome::NeedsBindings { .. }
    ));
}

#[test]
fn foreign_handles_are_rejected_before_graph_mutation() {
    let (schema, _) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut a = EngineBuilder::new(&schema, &env, &limits);
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let ar = a.read("points").unwrap();
    let br = b.read("points").unwrap();
    let bf = b.source_field(&br, FieldId(7)).unwrap();
    let be = b.field(&bf).unwrap();
    let ae = a
        .literal(&Literal::Boolean(true), &ValueType::boolean(false))
        .unwrap();
    assert!(matches!(
        a.source_field(&br, FieldId(7)),
        Err(EngineError::ForeignHandle)
    ));
    assert!(matches!(
        a.output_field(&br, 0),
        Err(EngineError::ForeignHandle)
    ));
    assert!(matches!(a.field(&bf), Err(EngineError::ForeignHandle)));
    assert!(matches!(
        a.call(Operation::IsNull, &[&be]),
        Err(EngineError::ForeignHandle)
    ));
    assert!(matches!(
        a.filter(&ar, &be),
        Err(EngineError::ForeignHandle)
    ));
    assert!(matches!(
        a.filter(&br, &ae),
        Err(EngineError::ForeignHandle)
    ));
    assert!(matches!(
        a.join(&ar, &br, EngineJoin::Inner, &ae),
        Err(EngineError::ForeignHandle)
    ));
    assert!(matches!(
        a.project(&ar, &[("bad", &be)]),
        Err(EngineError::ForeignHandle)
    ));
    assert!(matches!(
        a.aggregate(&ar, &[("bad", &be)], &[]),
        Err(EngineError::ForeignHandle)
    ));
    assert!(matches!(
        a.aggregate(&ar, &[], &[("bad", EngineCount::Valid(&be))]),
        Err(EngineError::ForeignHandle)
    ));
    let root = a.filter(&ar, &ae).unwrap();
    let plan = bound(a.bind(&root).unwrap());
    assert_eq!(plan.graph().relations.len(), 2);
    assert!(matches!(b.bind(&ar), Err(EngineError::ForeignHandle)));
}

#[test]
fn declaration_and_field_lookups_are_explicit() {
    let (mut schema, _) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    assert_eq!(
        b.read("missing").unwrap_err(),
        EngineError::MissingInput("missing".into())
    );
    let p = b.read("points").unwrap();
    assert!(matches!(
        b.source_field(&p, FieldId(0)),
        Err(EngineError::MissingField)
    ));
    assert!(matches!(
        b.output_field(&p, 2),
        Err(EngineError::MissingField)
    ));
    let unit = b.unit().unwrap();
    assert!(matches!(
        b.source_field(&unit, FieldId(7)),
        Err(EngineError::NotRead)
    ));
    schema.inputs.push(schema.inputs[0].clone());
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    assert_eq!(
        b.read("points").unwrap_err(),
        EngineError::AmbiguousInput("points".into())
    );
}

#[test]
fn incremental_allocation_limits_and_final_binder_limits_are_enforced() {
    let (schema, _) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits {
        nodes: 1,
        ..Default::default()
    };
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let p = b.read("points").unwrap();
    assert!(matches!(b.unit(), Err(EngineError::LimitExceeded("nodes"))));
    invalid(b.bind(&p).unwrap(), DiagnosticCode::LimitExceeded);

    let limits = CompilerLimits {
        fields: 1,
        ..Default::default()
    };
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    assert!(matches!(
        b.read("points"),
        Err(EngineError::LimitExceeded("fields"))
    ));
    let unit = b.unit().unwrap();
    invalid(b.bind(&unit).unwrap(), DiagnosticCode::LimitExceeded);

    let limits = CompilerLimits {
        payload_bytes: 4,
        ..Default::default()
    };
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    assert!(matches!(
        b.parameter("large-parameter"),
        Err(EngineError::LimitExceeded("payload"))
    ));
    assert!(matches!(
        b.literal(&Literal::Text("payload".into()), &ValueType::text(false)),
        Err(EngineError::LimitExceeded("payload"))
    ));

    let limits = CompilerLimits {
        depth: 5,
        ..Default::default()
    };
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let mut root = b.unit().unwrap();
    let yes = b
        .literal(&Literal::Boolean(true), &ValueType::boolean(false))
        .unwrap();
    for _ in 0..6 {
        root = b.filter(&root, &yes).unwrap();
    }
    invalid(b.bind(&root).unwrap(), DiagnosticCode::LimitExceeded);

    let limits = CompilerLimits {
        nodes: 5,
        ..Default::default()
    };
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let scalar = b
        .literal(&Literal::Boolean(true), &ValueType::boolean(false))
        .unwrap();
    b.call(Operation::And, &[&scalar, &scalar]).unwrap();
    assert!(matches!(
        b.call(Operation::And, &[&scalar, &scalar]),
        Err(EngineError::LimitExceeded("nodes"))
    ));
}

#[test]
fn failed_project_is_transactional_and_handles_survive_other_builder_drops() {
    let schema = SchemaSnapshot::default();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits {
        fields: 1,
        ..Default::default()
    };
    let mut b = EngineBuilder::new(&schema, &env, &limits);
    let unit = b.unit().unwrap();
    let one = b
        .literal(&Literal::Int32(1), &ValueType::int32(false))
        .unwrap();
    assert!(matches!(
        b.project(&unit, &[("a", &one), ("b", &one)]),
        Err(EngineError::LimitExceeded("fields"))
    ));
    let root = b.project(&unit, &[("one", &one)]).unwrap();
    assert_eq!(
        bound(b.bind(&root).unwrap()).graph().result.fields[0].value_type,
        ValueType::int32(false)
    );

    let stale = {
        let mut a = EngineBuilder::new(&schema, &env, &limits);
        a.unit().unwrap()
    };
    for _ in 0..100 {
        let b = EngineBuilder::new(&schema, &env, &limits);
        assert!(matches!(b.bind(&stale), Err(EngineError::ForeignHandle)));
    }
}

#[test]
fn deciding_causes_keep_builder_payload_and_binder_types() {
    use cugeo_geometry_execution::failure::{Cause, DecidingFields, Outcome, RefusalClass};
    let (schema, _) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut builder = EngineBuilder::new(&schema, &env, &limits);
    let missing = Cause::from(builder.read("absent").unwrap_err());
    assert_eq!(missing.outcome(), Outcome::Error);
    let fields = serde_json::to_value(DecidingFields::of(Some(&missing))).unwrap();
    assert_eq!(fields["deciding_origin"], "builder");
    assert_eq!(fields["deciding_code"], "MissingInput");
    assert_eq!(
        fields["deciding_payload"],
        serde_json::json!({"input": "absent"})
    );
    assert!(fields["deciding_subject"].is_null());
    assert!(fields["deciding_source"].is_null());
    let other = EngineBuilder::new(&schema, &env, &limits);
    let mut other = other;
    let foreign = other.unit().unwrap();
    assert_eq!(
        Cause::from(builder.output_field(&foreign, 0).unwrap_err()).outcome(),
        Outcome::Error
    );
    let unit = builder.unit().unwrap();
    let number = builder
        .literal(&Literal::Int64(1), &ValueType::int64(false))
        .unwrap();
    let root = builder.filter(&unit, &number).unwrap();
    let BindingOutcome::Invalid { diagnostics } = builder.bind(&root).unwrap() else {
        panic!("integer predicate must fail binding")
    };
    let diagnostic = diagnostics.into_iter().next().unwrap();
    assert_eq!(diagnostic.code, DiagnosticCode::TypeMismatch);
    let cause = Cause::from(diagnostic.clone());
    assert_eq!(cause.outcome(), Outcome::Error);
    assert_eq!(cause.sqlstate(), None);
    assert_eq!(cause, Cause::Binder(diagnostic));
    #[cfg(feature = "cudf-request")]
    {
        use cugeo_geometry_execution::{
            file_query::{FileQueryError, FileQueryStage},
            query_cli::{CliFailure, LocalFileQueryError},
        };
        let error = FileQueryError::caused(FileQueryStage::SourceBinding, cause);
        let record = CliFailure::Run(LocalFileQueryError::Failed(error)).record();
        assert_eq!(record["deciding_code"], "TypeMismatch");
        assert!(record["refusal_class"].is_null());
        assert!(record["sqlstate"].is_null());
        assert!(record["sql_code"].is_null());
    }
    use cugeo_geometry_plan::diagnostic::Node;
    use serde_json::json;
    for (subject, expected) in [
        (DiagnosticSubject::Node(Node::Root), json!({"Node":"Root"})),
        (
            DiagnosticSubject::Node(Node::Relation(RelationId(2))),
            json!({"Node":{"Relation":2}}),
        ),
        (
            DiagnosticSubject::Node(Node::Expression(ExprId(2))),
            json!({"Node":{"Expression":2}}),
        ),
        (
            DiagnosticSubject::Relation(RelationId(2)),
            json!({"Relation":2}),
        ),
        (
            DiagnosticSubject::Expression(ExprId(2)),
            json!({"Expression":2}),
        ),
        (DiagnosticSubject::Field(FieldId(2)), json!({"Field":2})),
        (
            DiagnosticSubject::Occurrence(OccurrenceId(2)),
            json!({"Occurrence":2}),
        ),
        (DiagnosticSubject::Text("x".into()), json!({"Text":"x"})),
    ] {
        let cause = Cause::Binder(Diagnostic {
            code: DiagnosticCode::InvalidScope,
            subject,
            source: Some(Source {
                adapter: "engine".into(),
                location: Location::Other("field:x".into()),
            }),
            detail: "scope".into(),
        });
        let fields = serde_json::to_value(DecidingFields::of(Some(&cause))).unwrap();
        assert_eq!(fields["deciding_subject"], expected);
        assert_eq!(
            fields["deciding_source"],
            json!({"adapter":"engine","location":"field:x"})
        );
        assert_eq!(fields["deciding_payload"], json!({"detail":"scope"}));
    }
    let limited = CompilerLimits { nodes: 0, ..limits };
    let mut builder = EngineBuilder::new(&schema, &env, &limited);
    let cause = Cause::from(builder.unit().unwrap_err());
    assert_eq!(
        cause.outcome(),
        Outcome::Refusal(RefusalClass::ResourceLimit)
    );
    assert_eq!(
        serde_json::to_value(DecidingFields::of(Some(&cause))).unwrap()["deciding_payload"],
        serde_json::json!({"limit": "nodes"})
    );
}

#[test]
fn shared_scalar_errors_retain_deciding_contracts() {
    use cugeo_geometry_execution::failure::{Cause, DecidingFields, Outcome, RefusalClass};
    use cugeo_geometry_plan::arithmetic::*;
    for (parts, expected) in [
        (("x", 0), Outcome::Error),
        (
            ("1", 38),
            Outcome::Refusal(RefusalClass::UnsupportedMeaning),
        ),
    ] {
        let error = decimal_from_parts(false, parts.0, parts.1).unwrap_err();
        let cause = Cause::from(error);
        assert_eq!(cause, Cause::Decimal(error));
        assert_eq!(cause.outcome(), expected);
        assert_eq!(cause.sqlstate(), None);
        let fields = DecidingFields::of(Some(&cause));
        assert_eq!(fields.deciding_origin, Some("decimal"));
        assert_eq!(fields.deciding_payload, Some(serde_json::json!({})));
    }
    let opaque = ValueType {
        data: DataType::Opaque {
            namespace: "pg_catalog".into(),
            name: "uuid".into(),
            version: 1,
        },
        nullable: true,
    };
    for (types, mode, outcome) in [
        (
            vec![ValueType::boolean(false), ValueType::int64(false)],
            CoercionMode::Equality,
            Outcome::Error,
        ),
        (
            vec![ValueType::binary(true); 2],
            CoercionMode::Equality,
            Outcome::Refusal(RefusalClass::UnsupportedMeaning),
        ),
        (
            vec![opaque; 2],
            CoercionMode::Ordering,
            Outcome::Refusal(RefusalClass::MissingCapability),
        ),
        (vec![], CoercionMode::Equality, Outcome::Error),
    ] {
        let error = operand_coercions(
            &types
                .iter()
                .map(|value_type| TypedOperand {
                    value_type,
                    literal: None,
                })
                .collect::<Vec<_>>(),
            mode,
        )
        .unwrap_err();
        let cause = Cause::from(error.clone());
        assert_eq!(cause.outcome(), outcome);
        assert_eq!(cause.sqlstate(), None);
        let fields = DecidingFields::of(Some(&cause));
        assert_eq!(fields.deciding_origin, Some("coercion"));
        assert_eq!(
            fields.deciding_payload,
            Some(
                serde_json::json!({"mode":error.mode,"reason":error.reason,"index":error.index,"types":error.types,"construction":error.construction})
            )
        );
        assert_eq!(cause, Cause::Coercion(error));
    }
}

#[test]
fn constructor_resource_cause_survives_common_transport() {
    use cugeo_geometry_execution::failure::{Cause, DecidingFields, Outcome, RefusalClass};
    use cugeo_geometry_plan::arithmetic::*;
    let error = OperandCoercionError {
        code: OperandCoercionCode::ResourceLimit,
        mode: CoercionMode::Equality,
        reason: OperandCoercionReason::Allocation,
        index: Some(0),
        types: vec![DataType::Int64, DataType::Numeric],
        construction: Some(DecimalConstructionError::ResourceLimit),
    };
    let cause = Cause::from(error.clone());
    assert_eq!(
        cause.outcome(),
        Outcome::Refusal(RefusalClass::ResourceLimit)
    );
    assert_eq!(
        DecidingFields::of(Some(&cause)).deciding_payload.unwrap()["construction"],
        "ResourceLimit"
    );
    assert_eq!(cause, Cause::Coercion(error));
}

#[test]
fn buffer_options_reject_present_nullable_literals_at_the_public_builder() {
    let (schema, _) = fixture();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    for (value, ty) in [
        (Literal::Text("invalid".into()), ValueType::text(true)),
        (Literal::Int32(4), ValueType::int32(true)),
    ] {
        let mut b = EngineBuilder::new(&schema, &env, &limits);
        let points = b.read("points").unwrap();
        let g = column(&mut b, &points, 90);
        let distance = b
            .literal(
                &Literal::Float64(1f64.to_bits()),
                &ValueType::float64(false),
            )
            .unwrap();
        let option = b.literal(&value, &ty).unwrap();
        let buffered = b
            .call(Operation::Buffer, &[&g, &distance, &option])
            .unwrap();
        let root = b.project(&points, &[("g", &buffered)]).unwrap();
        invalid(b.bind(&root).unwrap(), DiagnosticCode::TypeMismatch);
    }
    for ty in [ValueType::text(true), ValueType::int32(true)] {
        let mut b = EngineBuilder::new(&schema, &env, &limits);
        let points = b.read("points").unwrap();
        let g = column(&mut b, &points, 90);
        let distance = b
            .literal(
                &Literal::Float64(1f64.to_bits()),
                &ValueType::float64(false),
            )
            .unwrap();
        let option = b.literal(&Literal::Null, &ty).unwrap();
        let buffered = b
            .call(Operation::Buffer, &[&g, &distance, &option])
            .unwrap();
        let root = b.project(&points, &[("g", &buffered)]).unwrap();
        let plan = bound(b.bind(&root).unwrap());
        assert!(!plan.graph().expressions.iter().any(|e| matches!(
            e.kind,
            BoundExprKind::Call {
                operation: Operation::Buffer,
                ..
            }
        )));
        assert!(plan.graph().result.fields[0].value_type.nullable);
    }
}

#[test]
fn typed_geometry_centroid_has_nullable_point_output() {
    use cugeo_geometry_execution::engine::geometry::{self, GeometryRequest};

    for binary in [false, true] {
        let (mut schema, _) = fixture();
        if binary {
            schema.inputs[0].fields[1].value_type = ValueType::binary(true);
            schema.inputs[0].active_geometry = None;
        }
        let plan = bound(
            geometry::compile(
                &GeometryRequest::Centroid {
                    column: "geom".into(),
                },
                "points",
                "unused",
                &std::collections::BTreeMap::new(),
                &schema,
                &SemanticEnvironment::default(),
                &CompilerLimits::default(),
            )
            .unwrap(),
        );
        let fields = &plan.graph().result.fields;
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name, "0");
        assert!(fields[0].value_type.nullable);
        let DataType::Geometry(ref geometry) = fields[0].value_type.data else {
            panic!("Point output required")
        };
        assert_eq!(geometry.families, [Family::Point].into());
        assert_eq!(geometry.axes, [Axes::XY].into());
    }
}

#[test]
fn typed_geometry_scalar_results_keep_names_types_and_nullability() {
    use cugeo_geometry_execution::engine::geometry::{self, GeometryRequest};

    for binary in [false, true] {
        let (mut schema, _) = fixture();
        schema.inputs[1].fields[1].name = "geometry".into();
        if binary {
            schema.inputs[0].fields[1].value_type = ValueType::binary(true);
            schema.inputs[1].fields[1].value_type = ValueType::binary(true);
            for input in &mut schema.inputs {
                input.active_geometry = None;
            }
        }
        for (request, expected) in [
            (
                GeometryRequest::Disjoint {
                    column: "geom".into(),
                },
                ValueType::boolean(true),
            ),
            (
                GeometryRequest::CoveredBy {
                    column: "geom".into(),
                },
                ValueType::boolean(true),
            ),
            (
                GeometryRequest::Touches {
                    column: "geom".into(),
                },
                ValueType::boolean(true),
            ),
            (
                GeometryRequest::Within {
                    column: "geom".into(),
                },
                ValueType::boolean(true),
            ),
            (
                GeometryRequest::Distance {
                    column: "geom".into(),
                },
                ValueType::float64(true),
            ),
        ] {
            assert!(matches!(
                geometry::compile(
                    &request,
                    "points",
                    "zones",
                    &std::collections::BTreeMap::new(),
                    &schema,
                    &SemanticEnvironment::default(),
                    &CompilerLimits::default(),
                ),
                Err(cugeo_geometry_execution::engine::EngineError::MissingField)
            ));
            let plan = bound(
                geometry::compile(
                    &request,
                    "points",
                    "zones",
                    &std::collections::BTreeMap::from([
                        (("points".into(), "geom".into()), 0),
                        (("zones".into(), "geometry".into()), 0),
                    ]),
                    &schema,
                    &SemanticEnvironment::default(),
                    &CompilerLimits::default(),
                )
                .unwrap(),
            );
            assert_eq!(plan.graph().result.shape, Shape::Relation);
            assert_eq!(
                plan.graph()
                    .result
                    .fields
                    .iter()
                    .map(|f| (f.name.as_str(), &f.value_type))
                    .collect::<Vec<_>>(),
                vec![("geom", &expected)]
            );
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;
use cugeo_geometry_plan::*;
use std::collections::BTreeMap;
#[test]
fn singleton_filters_and_global_aggregation_keep_relational_cardinality() {
    let mut p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![relation(0, RelationKind::Unit)],
        expressions: vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::Boolean(false),
                value_type: ValueType::boolean(false),
            },
        )],
        root: Root::Relation {
            relation: RelationId(0),
        },
    };
    let schema = SchemaSnapshot::default();
    // Only reachable expressions are legal, so first exercise the empty unit.
    let mut unit = p.clone();
    unit.expressions.clear();
    let plan = bound(&unit, &schema);
    assert_eq!(plan.graph().result.shape, Shape::Relation);
    let eval = Evaluator::new(vec![], vec![], &[]);
    assert_eq!(eval.relations(&plan).len(), 1);
    p.relations.push(relation(
        1,
        RelationKind::Filter {
            input: RelationId(0),
            condition: ExprId(0),
        },
    ));
    p.root = Root::Relation {
        relation: RelationId(1),
    };
    assert!(eval.relations(&bound(&p, &schema)).is_empty());
    p.relations.push(relation(
        2,
        RelationKind::Aggregate {
            input: RelationId(1),
            keys: vec![],
            aggregates: vec![count(10, None)],
        },
    ));
    p.root = Root::Relation {
        relation: RelationId(2),
    };
    assert_eq!(
        eval.relations(&bound(&p, &schema))[0][&FieldId(10)],
        Value::Int(0)
    );
}

#[test]
fn scalarize_has_sql_singleton_empty_and_error_cardinality() {
    let plan = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "zones", &[(1, 10)]),
            relation(
                1,
                RelationKind::Scalarize {
                    input: RelationId(0),
                },
            ),
        ],
        expressions: vec![],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let schema = schema(Shape::Relation);
    let bound = bound(&plan, &schema);
    let scalar = &bound.graph().relations[1];
    assert!(matches!(
        scalar.kind,
        BoundRelationKind::Scalarize {
            input: RelationId(0)
        }
    ));
    assert!(scalar.fields[0].field.value_type.nullable);
    assert!(matches!(
        scalar.row_identity,
        RowIdentity::Scalarize {
            input: RelationId(0)
        }
    ));
    let bytes = serde_json::to_vec(&bound.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &bytes,
        &schema,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) else {
        panic!("Scalarize wire authority must rebind")
    };
    assert_eq!(restored.graph(), bound.graph());

    let empty = Evaluator::new(vec![], vec![], &[]);
    assert_eq!(
        empty.relations(&bound),
        [BTreeMap::from([(FieldId(10), Value::Null)])]
    );

    let singleton = Evaluator::new(
        vec![],
        vec![(Value::Geometry("z".into()), Value::Int(7))],
        &[],
    );
    assert_eq!(
        singleton.relations(&bound),
        [BTreeMap::from([(FieldId(10), Value::Int(7))])]
    );

    let multiple = Evaluator::new(
        vec![],
        vec![
            (Value::Geometry("z1".into()), Value::Int(7)),
            (Value::Geometry("z2".into()), Value::Int(8)),
        ],
        &[],
    );
    assert!(std::panic::catch_unwind(|| multiple.relations(&bound)).is_err());

    let invalid = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "zones", &[(0, 10), (1, 11)]),
            relation(
                1,
                RelationKind::Scalarize {
                    input: RelationId(0),
                },
            ),
        ],
        expressions: vec![],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    assert_eq!(reject(&invalid, &schema), DiagnosticCode::InvalidProperty);
}
#[test]
fn widening_keeps_nulls_and_minimum_int32_value_through_wire_restore() {
    let contract = catalog::operations()
        .into_iter()
        .find(|contract| contract.operation == catalog::Operation::ToInt64)
        .unwrap();
    assert_eq!(contract.signatures, ["Int32 -> Int64"]);
    let p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(0, RelationKind::Unit),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(0, "minimum", 2), named(1, "null", 3)],
                },
            ),
        ],
        expressions: vec![
            expression(
                0,
                ExprKind::Literal {
                    value: Literal::Int32(i32::MIN),
                    value_type: ValueType::int32(false),
                },
            ),
            expression(
                1,
                ExprKind::Literal {
                    value: Literal::Null,
                    value_type: ValueType::int32(true),
                },
            ),
            call(2, "core:to_int64", &[0]),
            call(3, "core:to_int64", &[1]),
        ],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let s = SchemaSnapshot::default();
    let plan = bound(&p, &s);
    let rows = Evaluator::new(vec![], vec![], &[]).relations(&plan);
    assert_eq!(rows[0][&FieldId(0)], Value::Int(i64::from(i32::MIN)));
    assert_eq!(rows[0][&FieldId(1)], Value::Null);
    let bytes = serde_json::to_vec(&plan.to_wire()).unwrap();
    assert!(matches!(
        restore_json(
            &bytes,
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        ),
        BindingOutcome::Bound { .. }
    ));
    let mut old = plan.to_wire();
    old.catalog_digest = cugeo_geometry_plan::ContentDigest::of(&"changed catalog");
    assert!(matches!(
        restore(
            &old,
            &s,
            &SemanticEnvironment::default(),
            &CompilerLimits::default()
        ),
        BindingOutcome::Invalid { .. }
    ));
}

#[test]
fn int64_identity_is_not_a_to_int64_operation() {
    let p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(0, RelationKind::Unit),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(0, "identity", 1)],
                },
            ),
        ],
        expressions: vec![
            expression(
                0,
                ExprKind::Literal {
                    value: Literal::Int64(7),
                    value_type: ValueType::int64(false),
                },
            ),
            call(1, "core:to_int64", &[0]),
        ],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    assert_eq!(
        reject(&p, &SchemaSnapshot::default()),
        DiagnosticCode::TypeMismatch
    );
}
#[test]
fn typed_null_and_text_literals_cannot_smuggle_invalid_payloads() {
    let mut p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(0, RelationKind::Unit),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(0, "value", 0)],
                },
            ),
        ],
        expressions: vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::Text("x".into()),
                value_type: ValueType::text(false),
            },
        )],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let s = SchemaSnapshot::default();
    assert_eq!(
        Evaluator::new(vec![], vec![], &[]).relations(&bound(&p, &s))[0][&FieldId(0)],
        Value::Text("x".into())
    );
    p.expressions[0].kind = ExprKind::Literal {
        value: Literal::Text("x".into()),
        value_type: ValueType::int64(false),
    };
    assert_eq!(reject(&p, &s), DiagnosticCode::TypeMismatch);
    p.expressions[0].kind = ExprKind::Literal {
        value: Literal::Null,
        value_type: ValueType::geometry([], true),
    };
    assert_eq!(reject(&p, &s), DiagnosticCode::InvalidProperty);
    p.expressions[0].kind = ExprKind::Literal {
        value: Literal::Null,
        value_type: ValueType::boolean(false),
    };
    assert_eq!(reject(&p, &s), DiagnosticCode::TypeMismatch);
}

#[test]
fn polygon_wkt_literals_bind_exact_type_and_fail_closed() {
    const WKT: &str = "POLYGON((-2 1,3 1,3 5,-2 5,-2 1))";
    for accepted in [
        WKT,
        " \t\r\nPOLYGON \t(\r\n(\n-2\t1,3 1,3\r5,-2\n5,-2 1\r\n)\t) ",
        "POLYGON((1. 1e0,.5e0 1,.5e0 .5,1. .5e0,1. 1e0))",
    ] {
        assert!(
            geometry_wkt_literal_type(accepted).is_some(),
            "PostGIS-compatible WKT form must remain admitted: {accepted:?}"
        );
    }
    for invalid in [
        "POLYGON((+1 1,2 1,2 2,+1 2,+1 1))",
        "POLYGON((1\u{b}1,2 1,2 2,1 2,1\u{b}1))",
        "POLYGON((1\u{c}1,2 1,2 2,1 2,1\u{c}1))",
        "POLYGON((1.e0 1,2 1,2 2,1 2,1.e0 1))",
    ] {
        assert!(
            geometry_wkt_literal_type(invalid).is_none(),
            "PostGIS-rejected WKT form must remain outside the literal contract: {invalid:?}"
        );
    }
    let ty = geometry_wkt_literal_type(WKT).expect("valid bounded Polygon WKT");
    let DataType::Geometry(geometry) = &ty.data else {
        panic!("WKT literal must infer Geometry")
    };
    assert_eq!(geometry.families, [Family::Polygon].into());
    assert_eq!(geometry.axes, [Axes::XY].into());
    assert!(!geometry.may_be_empty);
    assert!(!ty.nullable);

    let mut p = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(0, RelationKind::Unit),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(0, "area", 0)],
                },
            ),
        ],
        expressions: vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::GeometryWkt { text: WKT.into() },
                value_type: ty.clone(),
            },
        )],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let schema = SchemaSnapshot::default();
    let plan = bound(&p, &schema);
    assert_eq!(plan.graph().result.fields[0].value_type, ty);
    let bytes = serde_json::to_vec(&plan.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &bytes,
        &schema,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) else {
        panic!("typed WKT literal wire plan must restore")
    };
    assert_eq!(restored.graph(), plan.graph());

    for invalid in [
        "POLYGON((0 0,1 0,1 1,0 nope,0 0))",
        "POLYGON((+1 1,2 1,2 2,+1 2,+1 1))",
        "POLYGON((1\u{b}1,2 1,2 2,1 2,1\u{b}1))",
        "POLYGON((1\u{c}1,2 1,2 2,1 2,1\u{c}1))",
        "POLYGON((1.e0 1,2 1,2 2,1 2,1.e0 1))",
    ] {
        let ExprKind::Literal { value, .. } = &mut p.expressions[0].kind else {
            unreachable!()
        };
        *value = Literal::GeometryWkt {
            text: invalid.into(),
        };
        assert_eq!(reject(&p, &schema), DiagnosticCode::TypeMismatch);
        let bytes = serde_json::to_vec(&p).unwrap();
        assert_eq!(
            code(bind_json(
                &bytes,
                &schema,
                &SemanticEnvironment::default(),
                &CompilerLimits::default(),
            )),
            DiagnosticCode::TypeMismatch,
            "untrusted normalized wire must reject {invalid:?}"
        );
    }

    p.expressions[0].kind = ExprKind::Literal {
        value: Literal::GeometryWkt { text: WKT.into() },
        value_type: ValueType::geometry(Family::all(), false),
    };
    assert_eq!(reject(&p, &schema), DiagnosticCode::TypeMismatch);
}

#[test]
fn point_wkt_literals_retain_exact_nonempty_xy_type_and_numeric_grammar() {
    const WKT: &str = "POINT (-111.7610 34.8697)";
    for accepted in [
        WKT,
        "point(1 2)",
        " \t\r\nPOINT \t(\r\n-2.5e+1\t.75\r\n) ",
        "POINT(1. 2)",
    ] {
        let ty = geometry_wkt_literal_type(accepted)
            .unwrap_or_else(|| panic!("PostGIS-compatible Point WKT rejected: {accepted:?}"));
        let DataType::Geometry(geometry) = ty.data else {
            panic!("Point WKT must infer Geometry")
        };
        assert_eq!(geometry.families, [Family::Point].into());
        assert_eq!(geometry.axes, [Axes::XY].into());
        assert!(!geometry.may_be_empty);
        assert!(!ty.nullable);
    }
    for invalid in [
        "POINT EMPTY",
        "POINT(+1 2)",
        "POINT(1 2 3)",
        "POINT Z (1 2 3)",
        "POINT(1.e0 2)",
        "POINT(NaN 2)",
        "POINT(Infinity 2)",
        "POINT(1\u{b}2)",
        "LINESTRING(1 2,3 4)",
    ] {
        assert!(
            geometry_wkt_literal_type(invalid).is_none(),
            "out-of-contract Point WKT admitted: {invalid:?}"
        );
    }

    let ty = geometry_wkt_literal_type(WKT).unwrap();
    let intent = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(0, RelationKind::Unit),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(0, "center", 0)],
                },
            ),
        ],
        expressions: vec![expression(
            0,
            ExprKind::Literal {
                value: Literal::GeometryWkt { text: WKT.into() },
                value_type: ty.clone(),
            },
        )],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let schema = SchemaSnapshot::default();
    let plan = bound(&intent, &schema);
    let BoundExprKind::Literal {
        value: Literal::GeometryWkt { text },
    } = &plan.graph().expressions[0].kind
    else {
        panic!("typed Point WKT literal was not retained")
    };
    assert_eq!(text, WKT);
    assert_eq!(plan.graph().expressions[0].value_type, ty);
}

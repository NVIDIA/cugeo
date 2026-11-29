// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    evidence::Dependency, restore_json, Axes, BindingOutcome, BoundExprKind, BoundRelation,
    BoundRelationKind, DataType, EvaluationDomain, Family, FieldId, Literal, NullPlacement,
    RelationId, RequirementKind, SortDirection, TimeUnit, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits,
    SqlRelationSchema,
};

const Q1: &str = include_str!("../../../execution/tests/fixtures/spatialbench-q1/q1.sql");
const CENTER: &str = "POINT (-111.7610 34.8697)";

fn source(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
    let columns: Vec<_> = columns.into_iter().collect();
    let source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    SqlRelationSchema::new(
        "public",
        name,
        format!("local:{name}"),
        format!("local:{name}:rows"),
        columns,
        source_types,
    )
}

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([source(
            "trip",
            [
                SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                SqlColumnSchema::new(
                    "t_pickuptime",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
            ],
        )])
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q1 semantics did not compile: {other:?}"),
    }
}

fn rejected(sql: &str, catalog: &SqlCatalog) -> cugeo_geometry_sql::SqlDiagnostic {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic
        }
        other => panic!("out-of-contract Q1 expression compiled: {other:?}"),
    }
}

fn bound_relation(relations: &[BoundRelation], id: RelationId) -> &BoundRelation {
    relations.iter().find(|relation| relation.id == id).unwrap()
}

#[test]
fn canonical_q1_compiles_distance_filter_ordinates_timestamp_and_bounded_order() {
    let catalog = catalog();
    let compiled = compiled(Q1, &catalog);
    let graph = compiled.plan.graph();

    let operations = graph
        .expressions
        .iter()
        .filter_map(|expression| match expression.kind {
            BoundExprKind::Call { operation, .. } => Some(operation),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        operations,
        [
            cugeo_geometry_plan::catalog::Operation::GeomFromWkb,
            cugeo_geometry_plan::catalog::Operation::DWithin,
            cugeo_geometry_plan::catalog::Operation::GeomFromWkb,
            cugeo_geometry_plan::catalog::Operation::X,
            cugeo_geometry_plan::catalog::Operation::GeomFromWkb,
            cugeo_geometry_plan::catalog::Operation::Y,
            cugeo_geometry_plan::catalog::Operation::GeomFromWkb,
            cugeo_geometry_plan::catalog::Operation::Distance,
        ]
    );
    assert_eq!(
        operations
            .iter()
            .filter(|operation| **operation == cugeo_geometry_plan::catalog::Operation::Distance)
            .count(),
        1
    );
    assert_eq!(
        operations
            .iter()
            .filter(|operation| **operation == cugeo_geometry_plan::catalog::Operation::DWithin)
            .count(),
        1
    );

    let literals = graph
        .expressions
        .iter()
        .filter(|expression| {
            matches!(
                &expression.kind,
                BoundExprKind::Literal {
                    value: Literal::GeometryWkt { text }
                } if text == CENTER
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(literals.len(), 2, "each SQL occurrence remains distinct");
    for literal in literals {
        let DataType::Geometry(geometry) = &literal.value_type.data else {
            panic!("Point WKT literal must be Geometry")
        };
        assert_eq!(geometry.families, [Family::Point].into());
        assert_eq!(geometry.axes, [Axes::XY].into());
        assert!(!geometry.may_be_empty);
        assert!(!literal.value_type.nullable);
    }

    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::int64(false),
            ValueType::float64(true),
            ValueType::float64(true),
            ValueType::timestamp(TimeUnit::Millisecond, false),
            ValueType::float64(true),
        ]
    );

    let cugeo_geometry_plan::BoundRoot::Relation { relation: root } = graph.root else {
        panic!("Q1 must return a relation")
    };
    let BoundRelationKind::Limit { input, count } = bound_relation(&graph.relations, root).kind
    else {
        panic!("Q1 root must retain LIMIT")
    };
    assert_eq!(count, 100);
    let BoundRelationKind::Sort { input, ref keys } = bound_relation(&graph.relations, input).kind
    else {
        panic!("Q1 LIMIT input must retain deterministic ordering")
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0].direction, SortDirection::Ascending);
    assert_eq!(keys[0].nulls, NullPlacement::Last);
    assert_eq!(keys[1].direction, SortDirection::Ascending);
    assert_eq!(keys[1].nulls, NullPlacement::Last);
    let project = bound_relation(&graph.relations, input);
    let BoundRelationKind::Project { input, .. } = project.kind else {
        panic!("Q1 sort must consume the selected outputs")
    };
    assert!(matches!(
        bound_relation(&graph.relations, input).kind,
        BoundRelationKind::Filter { .. }
    ));

    let dwithin = graph
        .expressions
        .iter()
        .find(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: cugeo_geometry_plan::catalog::Operation::DWithin,
                    ..
                }
            )
        })
        .unwrap();
    assert!(matches!(dwithin.domain, EvaluationDomain::Rows { .. }));
    assert!(dwithin.dependencies.contains(&Dependency::Input {
        name: "local:trip".into()
    }));

    let distance = graph
        .expressions
        .iter()
        .find(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: cugeo_geometry_plan::catalog::Operation::Distance,
                    ..
                }
            )
        })
        .unwrap();
    assert_eq!(distance.value_type, ValueType::float64(true));
    // The decoded WKB's records decide its SRID, so its Distance to the SRID 0
    // literal carries PostGIS's mixed-SRID obligation.
    assert!(compiled.plan.requirements().iter().any(|requirement| {
        requirement.occurrence == Some(distance.id)
            && requirement.kind == RequirementKind::CompatibleCrs
    }));
    for operation in [
        cugeo_geometry_plan::catalog::Operation::X,
        cugeo_geometry_plan::catalog::Operation::Y,
    ] {
        let occurrence = graph
            .expressions
            .iter()
            .find(|expression| {
                matches!(
                    expression.kind,
                    BoundExprKind::Call { operation: found, .. } if found == operation
                )
            })
            .unwrap();
        assert_eq!(occurrence.value_type, ValueType::float64(true));
        assert!(!compiled.plan.requirements().iter().any(|requirement| {
            requirement.occurrence == Some(occurrence.id)
                && requirement.kind == RequirementKind::CompatibleCrs
        }));
    }

    let projections = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(projections.len(), 1);
    assert_eq!(projections[0].input, "local:trip");
    assert_eq!(
        projections[0]
            .fields
            .iter()
            .map(|field| (field.id, field.name.as_str()))
            .collect::<Vec<_>>(),
        [
            (FieldId(0), "t_tripkey"),
            (FieldId(1), "t_pickuploc"),
            (FieldId(2), "t_pickuptime"),
        ]
    );
    assert_eq!(projections[0].wkb_decodes.len(), 1);
    assert_eq!(projections[0].wkb_decodes[0].source_field, FieldId(1));

    let wire = serde_json::to_vec(&compiled.plan.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &wire,
        &compiled.declarations,
        &catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("Q1 Point/Distance/X/Y wire plan must restore")
    };
    assert_eq!(restored.graph(), graph);
    assert!(restored.semantically_equivalent(&compiled.plan));

    #[cfg(feature = "reference")]
    {
        let sql = cugeo_geometry_sql::reference::emit_compiled(&compiled, &catalog, 1 << 20)
            .expect("Q1 must remain reference-emittable");
        assert!(sql.contains("\"public\".\"st_distance\""));
        assert!(sql.contains("\"public\".\"st_x\""));
        assert!(sql.contains("\"public\".\"st_y\""));
        assert!(sql.contains("\"public\".\"st_dwithin\""));
        assert_eq!(sql.matches(CENTER).count(), 2);
    }
}

#[test]
fn renamed_q1_shape_uses_the_same_generic_operations() {
    const RENAMED: &str = r#"
SELECT
  j.journey_id,
  ST_X(ST_GeomFromWKB(j.origin_wkb)) AS longitude,
  ST_Y(ST_GeomFromWKB(j.origin_wkb)) AS latitude,
  j.started_at,
  ST_Distance(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromText('POINT (8.25 -4.5)')) AS separation
FROM journey AS j
WHERE ST_DWithin(
  ST_GeomFromWKB(j.origin_wkb),
  ST_GeomFromText('POINT (8.25 -4.5)'),
  12.75
)
ORDER BY separation ASC, j.journey_id ASC
LIMIT 100
"#;
    let mut renamed = SqlCatalog::default();
    renamed
        .register_relations([source(
            "journey",
            [
                SqlColumnSchema::new("journey_id", ValueType::int64(false)),
                SqlColumnSchema::new("origin_wkb", ValueType::binary(false)),
                SqlColumnSchema::new(
                    "started_at",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
            ],
        )])
        .unwrap();
    let signature = |compiled: &CompiledSql| {
        let graph = compiled.plan.graph();
        (
            graph
                .relations
                .iter()
                .map(|relation| match relation.kind {
                    BoundRelationKind::Read { .. } => "read",
                    BoundRelationKind::Filter { .. } => "filter",
                    BoundRelationKind::Project { .. } => "project",
                    BoundRelationKind::Sort { .. } => "sort",
                    BoundRelationKind::Limit { .. } => "limit",
                    _ => "other",
                })
                .collect::<Vec<_>>(),
            graph
                .expressions
                .iter()
                .filter_map(|expression| match expression.kind {
                    BoundExprKind::Call { operation, .. } => Some(operation),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            graph
                .result
                .fields
                .iter()
                .map(|field| field.value_type.clone())
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(
        signature(&compiled(Q1, &catalog())),
        signature(&compiled(RENAMED, &renamed))
    );
}

#[test]
fn q1_frontend_separates_body_checks_from_invalid_types_and_dynamic_wkt() {
    let catalog = catalog();
    for sql in [
        "SELECT ST_X(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 0))'))",
        "SELECT ST_Y(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 0))'))",
    ] {
        compiled(sql, &catalog);
    }
    for sql in [
        "SELECT ST_X(t.t_tripkey) FROM trip t",
        "SELECT ST_Distance(t.t_tripkey, ST_GeomFromText('POINT (0 0)')) FROM trip t",
        "SELECT ST_Distance(ST_GeomFromWKB(t.t_pickuploc), t.t_tripkey) FROM trip t",
        "SELECT ST_GeomFromText(t.t_pickuploc) FROM trip t",
        "SELECT ST_GeomFromText('POINT EMPTY')",
        "SELECT ST_GeomFromText('POINT Z (1 2 3)')",
        "SELECT ST_GeomFromText('POINT (NaN 2)')",
    ] {
        let diagnostic = rejected(sql, &catalog);
        assert!(
            matches!(
                diagnostic.code,
                SqlCode::Unsupported | SqlCode::TypeMismatch | SqlCode::UndefinedFunction
            ),
            "unexpected diagnostic for {sql}: {diagnostic:?}"
        );
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    evidence::Dependency, restore_json, BindingOutcome, BoundAggregateFunction, BoundExprKind,
    BoundRelation, BoundRelationKind, DataType, EvaluationDomain, Family, FieldId, Literal,
    NullPlacement, RelationId, SortDirection, TimeUnit, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits,
    SqlRelationSchema, SqlSubject,
};

// Before this slice, the exact statement stops at ST_GeomFromText because the
// frontend has no admitted WKT-literal constructor contract.
const Q6: &str = r#"
-- Q6: Zone statistics for trips intersecting a bounding box
SELECT
   z.z_zonekey, z.z_name,
   COUNT(t.t_tripkey) AS total_pickups, AVG(t.t_distance) AS avg_distance,
   AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration
FROM trip t, zone z
WHERE ST_Intersects(ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))'), ST_GeomFromWKB(z.z_boundary))
 AND ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY total_pickups DESC, z.z_zonekey ASC
"#;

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
        .register_relations([
            source(
                "trip",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new(
                        "t_dropofftime",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
                ],
            ),
            source(
                "zone",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q6 semantics did not compile: {other:?}"),
    }
}

fn bound_relation(relations: &[BoundRelation], id: RelationId) -> &BoundRelation {
    relations.iter().find(|relation| relation.id == id).unwrap()
}

#[test]
fn canonical_q6_compiles_to_typed_literal_prefilter_and_grouped_averages() {
    const WKT: &str = "POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))";
    let catalog = catalog();
    let compiled = compiled(Q6, &catalog);
    let graph = compiled.plan.graph();

    let cross = graph
        .relations
        .iter()
        .find(|relation| {
            matches!(
                relation.kind,
                BoundRelationKind::Join {
                    join: cugeo_geometry_plan::JoinKind::Inner,
                    ..
                }
            )
        })
        .expect("comma FROM must bind an inner join");
    let BoundRelationKind::Join {
        condition, right, ..
    } = cross.kind
    else {
        unreachable!()
    };
    assert!(matches!(
        graph.expressions[condition.0 as usize].kind,
        BoundExprKind::Call {
            operation: cugeo_geometry_plan::catalog::Operation::Contains,
            ..
        }
    ));
    assert!(graph.relations.iter().any(|relation| relation.id == right
        && matches!(relation.kind, BoundRelationKind::Filter { .. })));

    let intersects = graph
        .expressions
        .iter()
        .find(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: cugeo_geometry_plan::catalog::Operation::Intersects,
                    ..
                }
            )
        })
        .expect("literal-zone Intersects prefilter");
    let BoundExprKind::Call { arguments, .. } = &intersects.kind else {
        unreachable!()
    };
    assert!(matches!(
        graph.expressions[arguments[0].0 as usize].kind,
        BoundExprKind::Call {
            operation: cugeo_geometry_plan::catalog::Operation::GeomFromWkb,
            ..
        }
    ));
    let literal = &graph.expressions[arguments[1].0 as usize];
    assert_eq!(
        literal.kind,
        BoundExprKind::Literal {
            value: Literal::GeometryWkt { text: WKT.into() }
        }
    );
    let DataType::Geometry(literal_geometry) = &literal.value_type.data else {
        panic!("ST_GeomFromText literal must be Geometry")
    };
    assert_eq!(literal_geometry.families, [Family::Polygon].into());
    assert_eq!(
        literal_geometry.axes,
        [cugeo_geometry_plan::Axes::XY].into()
    );
    assert!(!literal_geometry.may_be_empty);
    assert!(!literal.value_type.nullable);
    assert!(matches!(intersects.domain, EvaluationDomain::Rows { .. }));
    assert!(intersects.dependencies.contains(&Dependency::Input {
        name: "local:zone".into()
    }));
    assert!(!intersects.dependencies.contains(&Dependency::Input {
        name: "local:trip".into()
    }));

    let aggregate = graph
        .relations
        .iter()
        .find_map(|relation| match &relation.kind {
            BoundRelationKind::Aggregate { aggregates, .. } => Some(aggregates),
            _ => None,
        })
        .expect("Q6 grouped aggregate");
    assert_eq!(
        aggregate
            .iter()
            .map(|aggregate| aggregate.function)
            .collect::<Vec<_>>(),
        [
            BoundAggregateFunction::Count,
            BoundAggregateFunction::Average,
            BoundAggregateFunction::Average,
        ]
    );
    assert!(aggregate
        .iter()
        .all(|aggregate| aggregate.argument.is_some()));
    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::int64(false),
            ValueType::text(false),
            ValueType::int64(false),
            ValueType::numeric(true),
            ValueType::duration(TimeUnit::Microsecond, true),
        ]
    );

    let cugeo_geometry_plan::BoundRoot::Relation { relation: root } = graph.root else {
        panic!("Q6 must return a relation")
    };
    let BoundRelationKind::Sort { input, ref keys } = bound_relation(&graph.relations, root).kind
    else {
        panic!("Q6 root must preserve its terminal ordering")
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0].direction, SortDirection::Descending);
    assert_eq!(keys[0].nulls, NullPlacement::First);
    assert_eq!(keys[1].direction, SortDirection::Ascending);
    assert_eq!(keys[1].nulls, NullPlacement::Last);
    assert!(matches!(
        bound_relation(&graph.relations, input).kind,
        BoundRelationKind::Project { .. }
    ));

    let projections = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(projections.len(), 2);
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
            (FieldId(3), "t_dropofftime"),
            (FieldId(4), "t_distance"),
        ]
    );
    assert_eq!(projections[0].wkb_decodes.len(), 1);
    assert_eq!(projections[0].wkb_decodes[0].source_field, FieldId(1));
    assert_eq!(projections[1].input, "local:zone");
    assert_eq!(
        projections[1]
            .fields
            .iter()
            .map(|field| (field.id, field.name.as_str()))
            .collect::<Vec<_>>(),
        [
            (FieldId(0), "z_zonekey"),
            (FieldId(1), "z_name"),
            (FieldId(2), "z_boundary"),
        ]
    );
    assert_eq!(projections[1].wkb_decodes.len(), 1);
    assert_eq!(projections[1].wkb_decodes[0].source_field, FieldId(2));

    let wire = serde_json::to_vec(&compiled.plan.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &wire,
        &compiled.declarations,
        &catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("Q6 typed literal wire plan must restore")
    };
    assert_eq!(restored.graph(), compiled.plan.graph());
    assert!(restored.semantically_equivalent(&compiled.plan));

    #[cfg(feature = "reference")]
    {
        let sql = cugeo_geometry_sql::reference::emit_compiled(&compiled, &catalog, 1 << 20)
            .expect("Q6 typed WKT literal must remain reference-emittable");
        assert!(sql.contains("\"public\".\"st_geomfromtext\""));
        assert!(sql.contains(WKT));
    }
}

#[test]
fn renamed_q6_shape_uses_the_same_literal_spatial_and_aggregate_meanings() {
    const RENAMED: &str = r#"
SELECT r.region_id, r.label,
       COUNT(j.journey_id) AS starts,
       AVG(j.length_exact) AS mean_length,
       AVG(j.ended_at - j.started_at) AS mean_elapsed
FROM journey j, region r
WHERE ST_Intersects(
        ST_GeomFromText('POLYGON((-5 -4, 9 -4, 9 8, -5 8, -5 -4))'),
        ST_GeomFromWKB(r.area_wkb))
  AND ST_Within(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromWKB(r.area_wkb))
GROUP BY r.region_id, r.label
ORDER BY starts DESC, r.region_id ASC
"#;
    let mut renamed = SqlCatalog::default();
    renamed
        .register_relations([
            source(
                "journey",
                [
                    SqlColumnSchema::new("journey_id", ValueType::int64(false)),
                    SqlColumnSchema::new("origin_wkb", ValueType::binary(false)),
                    SqlColumnSchema::new(
                        "started_at",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new(
                        "ended_at",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new("length_exact", ValueType::decimal(15, 5, false)),
                ],
            ),
            source(
                "region",
                [
                    SqlColumnSchema::new("region_id", ValueType::int64(false)),
                    SqlColumnSchema::new("label", ValueType::text(false)),
                    SqlColumnSchema::new("area_wkb", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();

    let signature = |compiled: &CompiledSql| {
        let graph = compiled.plan.graph();
        (
            graph
                .relations
                .iter()
                .map(|relation| match relation.kind {
                    BoundRelationKind::Read { .. } => "read",
                    BoundRelationKind::Join { .. } => "cross",
                    BoundRelationKind::Filter { .. } => "filter",
                    BoundRelationKind::Aggregate { .. } => "aggregate",
                    BoundRelationKind::Project { .. } => "project",
                    BoundRelationKind::Sort { .. } => "sort",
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
                .relations
                .iter()
                .flat_map(|relation| match &relation.kind {
                    BoundRelationKind::Aggregate { aggregates, .. } => aggregates
                        .iter()
                        .map(|aggregate| aggregate.function)
                        .collect(),
                    _ => Vec::new(),
                })
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(
        signature(&compiled(Q6, &catalog())),
        signature(&compiled(RENAMED, &renamed))
    );
}

#[test]
fn q6_wkt_literal_contract_fails_closed() {
    let replace_wkt = |replacement: &str| {
        Q6.replace(
            "POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))",
            replacement,
        )
    };
    for accepted in [
        " \t\r\nPOLYGON \t(\r\n(\n-2\t1,3 1,3\r5,-2\n5,-2 1\r\n)\t) ",
        "POLYGON((1. 1e0,.5e0 1,.5e0 .5,1. .5e0,1. 1e0))",
        "POINT(-112.2110 34.4197)",
    ] {
        assert!(
            matches!(
                compile(&replace_wkt(accepted), &catalog(), &SqlLimits::default()),
                CompileOutcome::Compiled { .. }
            ),
            "PostGIS-compatible WKT form must compile: {accepted:?}"
        );
    }
    for invalid in [
        "POLYGON((-112.2110 34.4197, -111.3110 nope, -111.3110 35.3197, -112.2110 34.4197))",
        "POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2100 34.4197))",
        "POLYGON EMPTY",
        "POLYGON((+1 1,2 1,2 2,+1 2,+1 1))",
        "POLYGON((1\u{b}1,2 1,2 2,1 2,1\u{b}1))",
        "POLYGON((1\u{c}1,2 1,2 2,1 2,1\u{c}1))",
        "POLYGON((1.e0 1,2 1,2 2,1 2,1.e0 1))",
    ] {
        let CompileOutcome::Invalid(diagnostic) =
            compile(&replace_wkt(invalid), &catalog(), &SqlLimits::default())
        else {
            panic!("invalid or out-of-contract WKT must not compile: {invalid}")
        };
        assert_eq!(diagnostic.code, SqlCode::Unsupported);
        assert_eq!(
            diagnostic.subject,
            SqlSubject::Text("ST_GeomFromText".into())
        );
    }

    // A text column is valid SQL outside the literal-folding contract.
    for (replacement, expected) in [
        ("ST_GeomFromText(z.z_name)", SqlCode::Unsupported),
        ("ST_GeomFromText(42)", SqlCode::UndefinedFunction),
    ] {
        let invalid_type = Q6.replace(
            "ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))')",
            replacement,
        );
        let CompileOutcome::Invalid(diagnostic) =
            compile(&invalid_type, &catalog(), &SqlLimits::default())
        else {
            panic!("nonliteral or mistyped WKT must not enter the literal contract")
        };
        assert_eq!(diagnostic.code, expected, "{replacement}");
        if expected == SqlCode::Unsupported {
            assert_eq!(
                diagnostic.subject,
                SqlSubject::Text("ST_GeomFromText".into())
            );
        }
    }
}

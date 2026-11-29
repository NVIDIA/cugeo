// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    restore_json, BindingOutcome, BoundAggregateFunction, BoundExprKind, BoundRelationKind, Family,
    FieldLineage, KnnAbsent, KnnDistanceMode, NullPlacement, RowIdentity, SortDirection, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits,
    SqlRelationSchema,
};

const Q12: &str = include_str!("../../../execution/tests/fixtures/spatialbench-q12/q12.sql");

const RENAMED_Q12: &str = r#"
WITH journeys AS (
  SELECT journey_id, ST_GeomFromWKB(origin_wkb) AS query_geom FROM ride_log
), regions AS (
  SELECT ST_GeomFromWKB(area_wkb) AS target_geom FROM region_dim
), nearest AS (
  SELECT j.journey_id, ST_Distance(j.query_geom, r.target_geom) AS separation
  FROM journeys j JOIN regions r ON ST_KNN(j.query_geom, r.target_geom, 5, FALSE)
)
SELECT journey_id, AVG(separation) AS mean_separation
FROM nearest GROUP BY journey_id
ORDER BY mean_separation DESC, journey_id ASC LIMIT 100
"#;

fn relation(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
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

fn q12_catalog(trip: &str, building: &str, renamed: bool) -> SqlCatalog {
    let (key, pickup, boundary) = if renamed {
        ("journey_id", "origin_wkb", "area_wkb")
    } else {
        ("t_tripkey", "t_pickuploc", "b_boundary")
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                trip,
                [
                    SqlColumnSchema::new(key, ValueType::int64(false)),
                    SqlColumnSchema::new(pickup, ValueType::binary(true)),
                    SqlColumnSchema::new("unused_trip", ValueType::text(true)),
                ],
            ),
            relation(
                building,
                [
                    SqlColumnSchema::new(boundary, ValueType::binary(true)),
                    SqlColumnSchema::new("unused_building", ValueType::int64(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q12 must compile: {other:?}"),
    }
}

fn rejected(sql: &str, catalog: &SqlCatalog) -> cugeo_geometry_sql::SqlDiagnostic {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic
        }
        other => panic!("out-of-profile KNN compiled: {other:?}"),
    }
}

fn shape(
    compiled: &CompiledSql,
) -> (
    Vec<&'static str>,
    Vec<BoundAggregateFunction>,
    Vec<ValueType>,
) {
    let graph = compiled.plan.graph();
    (
        graph
            .relations
            .iter()
            .map(|relation| match relation.kind {
                BoundRelationKind::Read { .. } => "read",
                BoundRelationKind::Project { .. } => "project",
                BoundRelationKind::KnnJoin { .. } => "knn_join",
                BoundRelationKind::Aggregate { .. } => "aggregate",
                BoundRelationKind::Sort { .. } => "sort",
                BoundRelationKind::Limit { .. } => "limit",
                _ => "other",
            })
            .collect(),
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
            .collect(),
        graph
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect(),
    )
}

#[test]
fn canonical_q12_is_a_planar_fixed_k_relation_with_float64_average() {
    let catalog = q12_catalog("trip", "building", false);
    let compiled = compiled(Q12, &catalog);
    let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(compiled_requirements.len(), 2);
    assert_eq!(compiled_requirements[0].fields.len(), 2);
    assert_eq!(compiled_requirements[1].fields.len(), 1);
    let graph = compiled.plan.graph();

    let knn = graph
        .relations
        .iter()
        .find(|relation| matches!(relation.kind, BoundRelationKind::KnnJoin { .. }))
        .unwrap();
    let BoundRelationKind::KnnJoin {
        left,
        right,
        query,
        target,
        selection: cugeo_geometry_plan::KnnSelection::FixedK(k),
        distance,
        absent,
    } = knn.kind
    else {
        unreachable!()
    };
    assert_eq!(k, 5);
    assert_eq!(distance, KnnDistanceMode::Planar);
    assert_eq!(absent, KnnAbsent::Skip);
    assert!(matches!(
        knn.row_identity,
        RowIdentity::Join {
            left: row_left,
            right: row_right,
            null_extended: false,
        } if row_left == left && row_right == right
    ));
    assert_eq!(
        graph.expressions[query.0 as usize].domain,
        cugeo_geometry_plan::EvaluationDomain::JoinPairs {
            join: knn.id,
            left,
            right
        }
    );
    assert_eq!(
        graph.expressions[target.0 as usize].domain,
        cugeo_geometry_plan::EvaluationDomain::JoinPairs {
            join: knn.id,
            left,
            right
        }
    );

    let aggregate = graph
        .relations
        .iter()
        .find(|relation| matches!(relation.kind, BoundRelationKind::Aggregate { .. }))
        .unwrap();
    let BoundRelationKind::Aggregate { ref aggregates, .. } = aggregate.kind else {
        unreachable!()
    };
    assert_eq!(aggregates.len(), 1);
    assert_eq!(aggregates[0].function, BoundAggregateFunction::Average);
    let average = aggregate
        .fields
        .iter()
        .find(|field| field.field.id == aggregates[0].output)
        .unwrap();
    assert_eq!(average.field.value_type, ValueType::float64(true));
    assert!(matches!(
        average.lineage,
        FieldLineage::Average { argument, .. } if Some(argument) == aggregates[0].argument
    ));

    let cugeo_geometry_plan::BoundRoot::Relation { relation: root } = graph.root else {
        panic!("Q12 must return a relation")
    };
    let limit = graph
        .relations
        .iter()
        .find(|relation| relation.id == root)
        .unwrap();
    let BoundRelationKind::Limit {
        input: sort,
        count: 100,
    } = limit.kind
    else {
        panic!("Q12 root must be LIMIT 100")
    };
    let sort = graph
        .relations
        .iter()
        .find(|relation| relation.id == sort)
        .unwrap();
    let BoundRelationKind::Sort { ref keys, .. } = sort.kind else {
        panic!("Q12 LIMIT must consume Sort")
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(
        (keys[0].direction, keys[0].nulls),
        (SortDirection::Descending, NullPlacement::First)
    );
    assert_eq!(
        (keys[1].direction, keys[1].nulls),
        (SortDirection::Ascending, NullPlacement::Last)
    );
    assert_eq!(graph.result.fields[0].value_type, ValueType::int64(false));
    assert_eq!(graph.result.fields[1].value_type, ValueType::float64(true));

    assert!(graph.expressions.iter().any(|expression| matches!(
        expression.kind,
        BoundExprKind::Call {
            operation: cugeo_geometry_plan::catalog::Operation::Distance,
            ..
        }
    )));
}

#[test]
fn q12_is_name_independent_and_roundtrips_exactly() {
    let canonical_catalog = q12_catalog("trip", "building", false);
    let canonical = compiled(Q12, &canonical_catalog);
    let renamed_catalog = q12_catalog("ride_log", "region_dim", true);
    let renamed = compiled(RENAMED_Q12, &renamed_catalog);
    assert_eq!(shape(&canonical), shape(&renamed));

    let wire = serde_json::to_vec(&canonical.plan.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &wire,
        &canonical.declarations,
        &canonical_catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("Q12 canonical wire form must restore")
    };
    assert_eq!(canonical.plan.graph(), restored.graph());
    assert!(canonical.plan.semantically_equivalent(&restored));
}

#[test]
fn knn_rejects_invalid_arity_k_mode_and_scalar_near_misses() {
    let catalog = q12_catalog("trip", "building", false);
    for mutation in [
        "ST_KNN(t.pickup_geom, b.boundary_geom, 5, TRUE)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, 0, FALSE)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, -1, FALSE)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, 2147483648, FALSE)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, NULL, FALSE)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, t.t_tripkey, FALSE)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, 5, t.t_tripkey = 0)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, 5, NULL)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, 5)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, 5, FALSE, FALSE)",
        "my_st_knn(t.pickup_geom, b.boundary_geom, 5, FALSE)",
    ] {
        let sql = Q12.replace("ST_KNN(t.pickup_geom, b.boundary_geom, 5, FALSE)", mutation);
        let diagnostic = rejected(&sql, &catalog);
        assert!(matches!(
            diagnostic.code,
            SqlCode::Unsupported
                | SqlCode::TypeMismatch
                | SqlCode::Binder
                | SqlCode::UndefinedFunction
        ));
    }

    let scalar = Q12.replace(
        "AVG(distance_to_building) AS avg_distance_to_5_nearest",
        "ST_KNN(distance_to_building, distance_to_building, 5, FALSE)",
    );
    assert_eq!(rejected(&scalar, &catalog).code, SqlCode::Unsupported);

    let conjunction = Q12.replace(
        "ST_KNN(t.pickup_geom, b.boundary_geom, 5, FALSE)",
        "ST_KNN(t.pickup_geom, b.boundary_geom, 5, FALSE) AND TRUE",
    );
    assert_eq!(rejected(&conjunction, &catalog).code, SqlCode::Unsupported);
    let outer = Q12.replace(
        "FROM trip_with_geom t JOIN building_with_geom b",
        "FROM trip_with_geom t LEFT JOIN building_with_geom b",
    );
    assert_eq!(rejected(&outer, &catalog).code, SqlCode::Unsupported);
}

#[test]
fn typed_profile_rejects_wrong_geometry_type_and_operand_orientation() {
    let point = ValueType::geometry([Family::Point], true);
    let region = ValueType::geometry([Family::Polygon, Family::MultiPolygon], true);
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "points",
                [
                    SqlColumnSchema::new("id", ValueType::int64(false)),
                    SqlColumnSchema::new("geom", point),
                ],
            ),
            relation("regions", [SqlColumnSchema::new("geom", region)]),
        ])
        .unwrap();
    let valid = "SELECT p.id, AVG(ST_Distance(p.geom, r.geom)) FROM points p JOIN regions r ON ST_KNN(p.geom, r.geom, 5, FALSE) GROUP BY p.id";
    compiled(valid, &catalog);
    let reversed = valid.replace("ST_KNN(p.geom, r.geom", "ST_KNN(r.geom, p.geom");
    assert_eq!(rejected(&reversed, &catalog).code, SqlCode::Binder);
    let non_geometry = valid.replace("ST_KNN(p.geom, r.geom", "ST_KNN(p.id, r.geom");
    assert_eq!(
        rejected(&non_geometry, &catalog).code,
        SqlCode::TypeMismatch
    );
}

#[test]
fn float64_average_is_nullable_for_nullable_and_nonnullable_inputs() {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "measurements",
            [
                SqlColumnSchema::new("group_id", ValueType::int64(false)),
                SqlColumnSchema::new("required_value", ValueType::float64(false)),
                SqlColumnSchema::new("optional_value", ValueType::float64(true)),
            ],
        )])
        .unwrap();
    let query = "SELECT group_id, AVG(required_value), AVG(optional_value) FROM measurements GROUP BY group_id";
    let averages = compiled(query, &catalog);
    assert_eq!(
        averages
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::int64(false),
            ValueType::float64(true),
            ValueType::float64(true)
        ]
    );
    // PostgreSQL avg(int8) is numeric division.
    assert_eq!(
        compiled("SELECT AVG(group_id) FROM measurements", &catalog)
            .plan
            .graph()
            .result
            .fields[0]
            .value_type,
        ValueType::numeric(true)
    );

    let all_null = compiled("SELECT AVG(NULL::float8)", &SqlCatalog::default());
    assert_eq!(
        all_null.plan.graph().result.fields[0].value_type,
        ValueType::float64(true)
    );
}

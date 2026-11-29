// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    restore_json, Axes, BindingOutcome, BoundExprKind, BoundRelation, BoundRelationKind, DataType,
    Family, FieldId, Guard, Literal, NullPlacement, RelationId, RequirementKind, SortDirection,
    ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, GeometryTypmod, SqlCatalog, SqlCode, SqlColumnSchema,
    SqlLimits, SqlRelationSchema,
};

const Q7: &str = include_str!("../../../execution/tests/fixtures/spatialbench-q7/q7.sql");
const RENAMED_Q7: &str = r#"
WITH route_metrics AS (
   SELECT
       r.observed_m AS meter_reading,
       ST_Length(
               ST_MakeLine(
                       ST_GeomFromWKB(r.destination_blob),
                       ST_GeomFromWKB(r.origin_blob)
               )
       ) / 0.000009 AS direct_m,
       r.ride_identifier AS journey_id
   FROM journey r
)
SELECT
   m.direct_m,
   m.journey_id,
   m.meter_reading,
   m.meter_reading / NULLIF(m.direct_m, 0) AS stretch
FROM route_metrics m
ORDER BY stretch DESC NULLS LAST, meter_reading DESC, journey_id ASC
LIMIT 100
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

fn q7_catalog(nullable: bool) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([source(
            "trip",
            [
                SqlColumnSchema::new("t_tripkey", ValueType::int64(nullable)),
                SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, nullable)),
                SqlColumnSchema::new("t_pickuploc", ValueType::binary(nullable)),
                SqlColumnSchema::new("t_dropoffloc", ValueType::binary(nullable)),
            ],
        )])
        .unwrap();
    catalog
}

fn canonical_local_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([source(
            "trip",
            [
                SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
                SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
            ],
        )])
        .unwrap();
    catalog
}

fn renamed_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([source(
            "journey",
            [
                SqlColumnSchema::new("destination_blob", ValueType::binary(true)),
                SqlColumnSchema::new("observed_m", ValueType::decimal(15, 5, true)),
                SqlColumnSchema::new("ride_identifier", ValueType::int64(true)),
                SqlColumnSchema::new("origin_blob", ValueType::binary(true)),
            ],
        )])
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q7 semantics did not compile: {other:?}"),
    }
}

fn rejected(sql: &str, catalog: &SqlCatalog) -> cugeo_geometry_sql::SqlDiagnostic {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic
        }
        other => panic!("out-of-contract Q7 expression compiled: {other:?}"),
    }
}

fn relation(relations: &[BoundRelation], id: RelationId) -> &BoundRelation {
    relations.iter().find(|relation| relation.id == id).unwrap()
}

#[test]
fn canonical_required_local_q7_fixture_has_a_nonnull_line_contract() {
    use cugeo_geometry_plan::catalog::Operation as Op;

    let catalog = canonical_local_catalog();
    let compiled = compiled(Q7, &catalog);
    let graph = compiled.plan.graph();
    let calls = graph
        .expressions
        .iter()
        .filter_map(|expression| match expression.kind {
            BoundExprKind::Call { operation, .. } => Some(operation),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        calls,
        [
            Op::GeomFromWkb,
            Op::GeomFromWkb,
            Op::MakeLine,
            Op::Length,
            Op::Divide,
            Op::ToFloat64,
            Op::NullIf,
            Op::Divide,
        ]
    );

    let make_line = graph
        .expressions
        .iter()
        .find(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Op::MakeLine,
                    ..
                }
            )
        })
        .unwrap();
    let DataType::Geometry(line) = &make_line.value_type.data else {
        panic!("ST_MakeLine must produce canonical Geometry")
    };
    assert_eq!(line.families, [Family::LineString].into());
    assert_eq!(line.axes, [Axes::XY].into());
    assert!(!make_line.value_type.nullable);

    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::int64(false),
            ValueType::decimal(15, 5, false),
            ValueType::float64(false),
            ValueType::float64(true),
        ]
    );
    let decimal_cast = graph.expressions.iter().find(|expression| {
        let BoundExprKind::Call {
            operation: Op::ToFloat64,
            arguments,
            ..
        } = &expression.kind
        else {
            return false;
        };
        graph.expressions[arguments[0].0 as usize].value_type.data
            == (DataType::Decimal {
                precision: 15,
                scale: 5,
            })
    });
    assert!(
        decimal_cast.is_some(),
        "ratio must cast a separate Decimal occurrence"
    );

    let cugeo_geometry_plan::BoundRoot::Relation { relation: root } = graph.root else {
        panic!("Q7 must return a relation")
    };
    let BoundRelationKind::Limit { input, count } = relation(&graph.relations, root).kind else {
        panic!("Q7 root must retain LIMIT")
    };
    assert_eq!(count, 100);
    let BoundRelationKind::Sort { input, ref keys } = relation(&graph.relations, input).kind else {
        panic!("Q7 LIMIT input must retain ordering")
    };
    assert_eq!(keys.len(), 3);
    assert_eq!(
        keys.iter()
            .map(|key| (key.direction, key.nulls))
            .collect::<Vec<_>>(),
        [
            (SortDirection::Descending, NullPlacement::Last),
            (SortDirection::Descending, NullPlacement::First),
            (SortDirection::Ascending, NullPlacement::Last),
        ]
    );
    assert!(matches!(
        relation(&graph.relations, input).kind,
        BoundRelationKind::Project { .. }
    ));

    let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(
        compiled_requirements[0]
            .fields
            .iter()
            .map(|field| (field.id, field.name.as_str()))
            .collect::<Vec<_>>(),
        [
            (FieldId(0), "t_tripkey"),
            (FieldId(1), "t_distance"),
            (FieldId(2), "t_pickuploc"),
            (FieldId(3), "t_dropoffloc"),
        ]
    );
    assert_eq!(compiled_requirements[0].wkb_decodes.len(), 2);

    let wire = serde_json::to_vec(&compiled.plan.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &wire,
        &compiled.declarations,
        &catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("Q7 catalog wire plan must restore")
    };
    assert_eq!(restored.graph(), graph);

    #[cfg(feature = "reference")]
    {
        let sql =
            cugeo_geometry_sql::reference::emit_compiled(&compiled, &catalog, 1 << 20).unwrap();
        assert!(sql.contains("\"public\".\"st_makeline\""));
        assert!(sql.contains("\"public\".\"st_length\""));
        assert!(sql.contains("NULLIF("));
        assert!(sql.contains("::pg_catalog.float8"));
    }
}

#[test]
fn fully_renamed_reordered_q7_compiles_without_query_identity_assumptions() {
    use cugeo_geometry_plan::catalog::Operation as Op;

    let compiled = compiled(RENAMED_Q7, &renamed_catalog());
    assert_eq!(
        compiled
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| (&*field.name, field.value_type.clone()))
            .collect::<Vec<_>>(),
        [
            ("direct_m", ValueType::float64(true)),
            ("journey_id", ValueType::int64(true)),
            ("meter_reading", ValueType::decimal(15, 5, true)),
            ("stretch", ValueType::float64(true)),
        ]
    );
    let calls = compiled
        .plan
        .graph()
        .expressions
        .iter()
        .filter_map(|expression| match expression.kind {
            BoundExprKind::Call { operation, .. } => Some(operation),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        calls
            .iter()
            .filter(|operation| **operation == Op::MakeLine)
            .count(),
        1
    );
    assert_eq!(
        calls
            .iter()
            .filter(|operation| **operation == Op::Length)
            .count(),
        1
    );
    assert_eq!(
        calls
            .iter()
            .filter(|operation| **operation == Op::Divide)
            .count(),
        2
    );
    assert_eq!(
        calls
            .iter()
            .filter(|operation| **operation == Op::NullIf)
            .count(),
        1
    );
}

#[test]
fn q7_frontend_rejects_non_geometry_length_input() {
    let catalog = q7_catalog(false);
    let sql = "SELECT ST_Length(t.t_tripkey) FROM trip t";
    let diagnostic = rejected(sql, &catalog);
    assert_eq!(diagnostic.code, SqlCode::UndefinedFunction);
    assert_eq!(diagnostic.offset, sql.find("ST_Length"));
}

/// numeric / numeric (an int8 operand cast to numeric) is PostgreSQL's
/// numeric_div: NUMERIC, raising division by zero at evaluation.
#[test]
fn numeric_division_binds_numeric_div() {
    use cugeo_geometry_plan::catalog::Operation as Op;
    let catalog = q7_catalog(false);
    for sql in [
        "SELECT t.t_distance / t.t_tripkey FROM trip t",
        "SELECT t.t_distance / 0 FROM trip t",
    ] {
        let compiled = compiled(sql, &catalog);
        let graph = compiled.plan.graph();
        assert!(graph.expressions.iter().any(|expression| matches!(
            &expression.kind,
            BoundExprKind::Call { operation: Op::Divide, overload, .. } if overload == "numeric_numeric"
        ) && expression.value_type.data
            == DataType::Numeric), "{sql}");
    }
}

#[test]
fn integer_division_and_integer_nullif_are_not_retyped_as_float8() {
    use cugeo_geometry_plan::catalog::Operation as Op;
    let catalog = SqlCatalog::default();
    // PostgreSQL resolves `1 / 2` to int4div, which truncates to 0.
    let truncating = compiled("SELECT 1 / 2", &catalog);
    let graph = truncating.plan.graph();
    assert_eq!(graph.result.fields[0].value_type.data, DataType::Int32);
    assert!(graph.expressions.iter().any(|expression| matches!(
        expression.kind,
        BoundExprKind::Literal {
            value: Literal::Int32(0)
        }
    )));
    // An int8 NULLIF compares and returns int8 (CASE WHEN a = b THEN NULL
    // ELSE a END), never through float8, where these two values are equal.
    let sql = "SELECT NULLIF(9007199254740993::int8, 9007199254740992::int8)";
    let nullif = compiled(sql, &catalog);
    let graph = nullif.plan.graph();
    assert_eq!(graph.result.fields[0].value_type.data, DataType::Int64);
    assert!(!graph.expressions.iter().any(|expression| matches!(
        &expression.kind,
        BoundExprKind::Call {
            operation: Op::NullIf | Op::ToFloat64,
            ..
        }
    )));
    // numeric / NULLIF(int8, 1) is numeric_div over the int8 CASE.
    let division = compiled(
        "SELECT t.t_distance / NULLIF(t.t_tripkey, 1) FROM trip t",
        &q7_catalog(false),
    );
    assert_eq!(
        division.plan.graph().result.fields[0].value_type.data,
        DataType::Numeric
    );
}

#[test]
fn constant_nullif_folds_under_postgresql_signed_zero_and_nan_equality() {
    use cugeo_geometry_plan::catalog::Operation as Op;

    let catalog = SqlCatalog::default();
    let compiled = compiled(
        "SELECT NULLIF('-0'::float8, 0), NULLIF('NaN'::float8, 'NaN'::float8)",
        &catalog,
    );
    // Both fold at plan time under float8 equality (-0 equals 0, NaN
    // equals NaN), so each is a NULL float8 literal and no NULLIF remains.
    let graph = compiled.plan.graph();
    assert!(!graph.expressions.iter().any(|expression| matches!(
        expression.kind,
        BoundExprKind::Call {
            operation: Op::NullIf,
            ..
        }
    )));
    let nulls = graph
        .expressions
        .iter()
        .filter(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Literal {
                    value: Literal::Null
                }
            ) && expression.value_type == ValueType::float64(true)
        })
        .count();
    assert_eq!(nulls, 2);
}

#[test]
fn make_line_guards_mixed_srid_errors_after_nulls() {
    let point = |name, axes, srid| {
        let typmod = GeometryTypmod {
            family: Some(Family::Point),
            axes,
            srid,
        };
        SqlColumnSchema::new(name, typmod.value_type(true)).with_geometry_typmod(typmod)
    };
    let mut mixed = SqlCatalog::default();
    mixed
        .register_relations([source(
            "located_points",
            [
                point("wgs84", Axes::XY, 4326),
                point("web_mercator", Axes::XY, 3857),
            ],
        )])
        .unwrap();
    let compiled = compiled(
        "SELECT ST_MakeLine(p.wgs84, p.web_mercator) FROM located_points p",
        &mixed,
    );
    let make_line = compiled
        .plan
        .graph()
        .expressions
        .iter()
        .find(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: cugeo_geometry_plan::catalog::Operation::MakeLine,
                    ..
                }
            )
        })
        .unwrap();
    let requirement = compiled
        .plan
        .requirements()
        .iter()
        .find(|requirement| {
            requirement.occurrence == Some(make_line.id)
                && requirement.kind == RequirementKind::CompatibleCrs
        })
        .expect("mixed present SRIDs require a guarded operation-body check");
    let BoundExprKind::Call { arguments, .. } = &make_line.kind else {
        unreachable!()
    };
    assert_eq!(
        requirement.guard,
        Guard::OperandsNonNull {
            operands: arguments.clone()
        }
    );
}

fn shapes_catalog() -> SqlCatalog {
    let column = |name, family, axes| {
        let typmod = GeometryTypmod {
            family: Some(family),
            axes,
            srid: 0,
        };
        SqlColumnSchema::new(name, typmod.value_type(true)).with_geometry_typmod(typmod)
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([source(
            "shapes",
            [
                column("line_xy", Family::LineString, Axes::XY),
                column("line_z", Family::LineString, Axes::XYZ),
                column("line_m", Family::LineString, Axes::XYM),
                column("line_zm", Family::LineString, Axes::XYZM),
                column("point_xy", Family::Point, Axes::XY),
                column("point_z", Family::Point, Axes::XYZ),
                column("multipoint_xy", Family::MultiPoint, Axes::XY),
                column("multiline_xy", Family::MultiLineString, Axes::XY),
                column("polygon_xy", Family::Polygon, Axes::XY),
                column("polygon_z", Family::Polygon, Axes::XYZ),
                column("multipolygon_xy", Family::MultiPolygon, Axes::XY),
                column("collection_xy", Family::GeometryCollection, Axes::XY),
                SqlColumnSchema::new("generic_xy", ValueType::geometry(Family::all(), true)),
                SqlColumnSchema::new("wkb", ValueType::binary(true)),
            ],
        )])
        .unwrap();
    catalog
}

/// The SQL oracle evaluates ST_Length of a non-XY LineString and ST_MakeLine of Z
/// Points; the frontend admits only their planar XY overloads, so a non-XY
/// operand of the required family is `Unsupported`.
#[test]
fn non_xy_length_and_make_line_are_unsupported() {
    let catalog = shapes_catalog();
    for sql in [
        "SELECT ST_Length(line_xy) FROM shapes",
        "SELECT ST_MakeLine(point_xy, point_xy) FROM shapes",
    ] {
        compiled(sql, &catalog);
    }
    for sql in [
        "SELECT ST_Length(line_z) FROM shapes",
        "SELECT ST_Length(line_m) FROM shapes",
        "SELECT ST_Length(line_zm) FROM shapes",
        "SELECT ST_MakeLine(point_z, point_z) FROM shapes",
    ] {
        assert_eq!(rejected(sql, &catalog).code, SqlCode::Unsupported, "{sql}");
    }
}

/// The SQL oracle measures every family (0 for points and areas, a collection by its
/// lines), so ST_Length binds over any planar XY operand.
#[test]
fn length_binds_over_every_xy_family() {
    let catalog = shapes_catalog();
    for sql in [
        "SELECT ST_Length(point_xy) FROM shapes",
        "SELECT ST_Length(line_xy) FROM shapes",
        "SELECT ST_Length(multipoint_xy) FROM shapes",
        "SELECT ST_Length(multiline_xy) FROM shapes",
        "SELECT ST_Length(polygon_xy) FROM shapes",
        "SELECT ST_Length(multipolygon_xy) FROM shapes",
        "SELECT ST_Length(collection_xy) FROM shapes",
        "SELECT ST_Length(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 0))'))",
        "SELECT ST_Length(COALESCE(point_xy, polygon_xy)) FROM shapes",
    ] {
        compiled(sql, &catalog);
    }
}

/// The SQL oracle binds ST_MakeLine(geometry, geometry) for every family: Points and
/// LineStrings join, and any other present value raises per row. A per-row
/// operand of any XY family therefore binds; the family decides only what
/// can execute.
#[test]
fn make_line_binds_per_row_operands_of_every_xy_family() {
    let catalog = shapes_catalog();
    for sql in [
        "SELECT ST_MakeLine(line_xy, point_xy) FROM shapes",
        "SELECT ST_MakeLine(point_xy, line_xy) FROM shapes",
        "SELECT ST_MakeLine(line_xy, line_xy) FROM shapes",
        "SELECT ST_MakeLine(COALESCE(line_xy, polygon_xy), point_xy) FROM shapes",
        "SELECT ST_MakeLine(generic_xy, line_xy) FROM shapes",
        "SELECT ST_MakeLine(ST_GeomFromWKB(wkb), line_xy) FROM shapes",
        "SELECT ST_MakeLine(polygon_xy, point_xy) FROM shapes",
        "SELECT ST_MakeLine(point_xy, polygon_xy) FROM shapes",
        "SELECT ST_MakeLine(multipoint_xy, collection_xy) FROM shapes",
        "SELECT ST_MakeLine(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 0))'), point_xy) FROM shapes",
    ] {
        compiled(sql, &catalog);
    }
}

/// Constant-family body checks remain subject to row demand; non-XY operands
/// remain outside the admitted planar overload.
#[test]
fn make_line_constant_polygon_binds_with_demanded_body_checks() {
    let catalog = shapes_catalog();
    for sql in [
        "SELECT ST_MakeLine(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 0))'), ST_GeomFromText('POINT(0 0)'))",
        "SELECT ST_MakeLine(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 0))'), ST_GeomFromText('POINT(0 0)')) FROM shapes WHERE false",
        "SELECT ST_MakeLine(ST_MakeEnvelope(0, 0, 1, 1), ST_MakePoint(0, 0)) FROM shapes WHERE false",
    ] {
        compiled(sql, &catalog);
    }
    for sql in [
        "SELECT ST_MakeLine(polygon_z, point_z) FROM shapes",
        "SELECT ST_MakeLine(point_z, polygon_z) FROM shapes",
    ] {
        assert_eq!(rejected(sql, &catalog).code, SqlCode::Unsupported, "{sql}");
    }
}

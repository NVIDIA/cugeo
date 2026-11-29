// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{catalog::Operation, *};
use cugeo_geometry_sql::*;
use std::collections::BTreeMap;

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    let typmod = GeometryTypmod {
        family: Some(Family::Point),
        axes: Axes::XYZM,
        srid: 4326,
    };
    let geometry = typmod.value_type(true);
    let DataType::Geometry(shape) = geometry.data.clone() else {
        unreachable!()
    };
    let geography = ValueType {
        data: DataType::Geography(shape),
        nullable: true,
    };
    let columns = vec![
        SqlColumnSchema::new("id", ValueType::int64(false)),
        SqlColumnSchema::new("g", geography).with_geometry_typmod(typmod.clone()),
        SqlColumnSchema::new("p", geometry).with_geometry_typmod(typmod),
        SqlColumnSchema::new("mode", ValueType::boolean(true)),
    ];
    let identities = BTreeMap::from([
        ("id".into(), SqlTypeKey::new("pg_catalog", "int8")),
        ("g".into(), SqlTypeKey::new("public", "geography")),
        ("p".into(), SqlTypeKey::new("public", "geometry")),
        ("mode".into(), SqlTypeKey::new("pg_catalog", "bool")),
    ]);
    catalog
        .register_relations([SqlRelationSchema::new(
            "public", "points", "points", "rows", columns, identities,
        )])
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(c) => c,
        other => panic!("{sql}: {other:?}"),
    }
}

#[test]
fn explicit_geography_sources_keep_statement_identity_and_typmod() {
    let catalog = catalog();
    let c = compiled("SELECT id,g,p,g::geography FROM points", &catalog);
    assert_eq!(
        c.result_columns()[1].sql_type,
        Some(SqlTypeKey::new("public", "geography"))
    );
    assert_eq!(
        c.result_columns()[1].typmod,
        catalog.tables[0].geometry_typmods[&FieldId(1)].postgres_typmod()
    );
    assert_eq!(c.result_columns()[3].typmod, -1);
    #[cfg(feature = "reference")]
    reference::emit_compiled(&c, &catalog, 1_000_000).unwrap();
    assert_eq!(
        c.plan.graph().result.fields[1].value_type,
        catalog.tables[0].declaration.fields[1].value_type
    );
    assert_eq!(
        c.plan.graph().result.fields[3].value_type,
        c.plan.graph().result.fields[1].value_type
    );
    let requirements =
        derive_input_requirements(&c.plan, &c.declarations, &catalog.semantics).unwrap();
    assert!(requirements[0].wkb_decodes.is_empty());
    let mut invalid = catalog.clone();
    invalid.tables[0]
        .source_types
        .insert(FieldId(1), SqlTypeKey::new("public", "geometry"));
    assert!(
        matches!(compile("SELECT g FROM points", &invalid, &SqlLimits::default()),
        CompileOutcome::Invalid(d) if d.code == SqlCode::Namespace)
    );
}

#[test]
fn geography_distance_modes_compose_and_preserve_typed_operands() {
    let catalog = catalog();
    for (suffix, overload) in [
        ("", "geography_geography"),
        (",true", "geography_geography_boolean"),
        (",false", "geography_geography_boolean"),
        (",mode", "geography_geography_boolean"),
    ] {
        for (left, right) in [
            ("g", "g"),
            ("p::geography", "g"),
            ("g", "p::geography"),
            ("p", "g"),
        ] {
            let sql = format!("SELECT id, ST_Distance({left},{right}{suffix}) AS meters FROM points WHERE id > 0 ORDER BY id");
            let c = compiled(&sql, &catalog);
            assert_eq!(
                c.plan.graph().result.fields[1].value_type,
                ValueType::float64(true)
            );
            assert_eq!(
                c.result_columns()[1].sql_type,
                Some(SqlTypeKey::new("pg_catalog", "float8"))
            );
            let distance = c
                .plan
                .graph()
                .expressions
                .iter()
                .find(|e| {
                    matches!(
                        e.kind,
                        BoundExprKind::Call {
                            operation: Operation::Distance,
                            ..
                        }
                    )
                })
                .unwrap();
            let BoundExprKind::Call {
                overload: actual,
                arguments,
                ..
            } = &distance.kind
            else {
                unreachable!()
            };
            assert_eq!(actual, overload);
            if matches!(suffix, ",true" | ",false") {
                let mode = c
                    .plan
                    .graph()
                    .expressions
                    .iter()
                    .find(|e| e.id == arguments[2])
                    .unwrap();
                assert_eq!(
                    mode.kind,
                    BoundExprKind::Literal {
                        value: Literal::Boolean(suffix == ",true")
                    }
                );
            }
            for argument in &arguments[..2] {
                assert!(matches!(
                    c.plan
                        .graph()
                        .expressions
                        .iter()
                        .find(|e| e.id == *argument)
                        .unwrap()
                        .value_type
                        .data,
                    DataType::Geography(_)
                ));
            }
            #[cfg(feature = "reference")]
            {
                let emitted = reference::emit_compiled(&c, &catalog, 1_000_000).unwrap();
                assert!(emitted.contains("\"public\".\"st_distance\""));
                assert_eq!(
                    emitted.contains("::\"public\".\"geography\""),
                    left.contains("p") || right.contains("p")
                );
            }
        }
    }
    for sql in [
        "SELECT ST_Distance(p,p,false) FROM points",
        "SELECT a.id,b.id,ST_Distance(a.g,b.g,false) FROM points a JOIN points b ON a.id=b.id",
        "SELECT id,CASE WHEN mode THEN ST_Distance(g,g,false) END FROM points",
        "SELECT ST_Distance(g,(SELECT ST_MakePoint(1,2))::geography) FROM points",
    ] {
        compiled(sql, &catalog);
    }
}

#[test]
fn scalar_geography_casts_remain_construction_and_null_modes_match_frozen_rows() {
    let catalog = SqlCatalog::default();
    for srid in [0, 4326, 4269, 3857] {
        let sql = format!("SELECT ST_Distance(ST_SetSRID(ST_MakePoint(181,91),{srid})::geography, ST_MakePoint(-179,89)::geography,false)");
        let c = compiled(&sql, &catalog);
        assert_eq!(c.plan.graph().result.shape, Shape::Relation);
        assert_eq!(
            c.plan.graph().result.fields[0].value_type,
            ValueType::float64(true)
        );
        assert!(c.plan.graph().expressions.iter().any(|e| matches!(
            e.kind,
            BoundExprKind::Call {
                operation: Operation::ToGeography,
                ..
            }
        )));
    }
    let rows: Vec<serde_json::Value> =
        include_str!("../../../../tests/fixtures/geography-point/base.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    let expected = rows
        .iter()
        .find(|row| row["id"] == "null-mode/distance")
        .unwrap();
    assert_eq!(expected["sqlstate"], "00000");
    assert!(expected["row"]["distance_m"].is_null());
    for sql in [
        "SELECT ST_Distance(ST_MakePoint(0,0)::geography,ST_MakePoint(1,1)::geography,NULL::boolean)",
        "SELECT ST_Distance(NULL::geography,ST_MakePoint(1,1)::geography,false)",
        "SELECT ST_Distance(ST_MakePoint(1,1)::geography,NULL::geography)",
        "SELECT ST_Distance(NULL::geometry::geography,ST_MakePoint(1,1)::geography)",
    ] {
        let c = compiled(sql, &catalog);
        assert_eq!(c.plan.graph().result.fields[0].value_type, ValueType::float64(true));
        assert!(!c.plan.graph().expressions.iter().any(|e| matches!(e.kind,
            BoundExprKind::Call { operation: Operation::Distance | Operation::ToGeography, .. })), "{sql}");
    }
}

#[test]
fn geometry_stays_planar_and_parameters_infer_from_the_selected_overload() {
    let catalog = catalog();
    for (sql, key) in [
        ("SELECT ST_Distance(p,$1) FROM points", "geometry"),
        ("SELECT ST_Distance(g,$1) FROM points", "geography"),
        ("SELECT ST_Distance($1,g,$2) FROM points", "geography"),
    ] {
        let c = compiled(sql, &catalog);
        assert_eq!(c.parameter_types()["1"], SqlTypeKey::new("public", key));
        if sql.contains("$2") {
            assert_eq!(
                c.parameter_types()["2"],
                SqlTypeKey::new("pg_catalog", "bool")
            );
        }
    }
    let c = compiled("SELECT ST_Distance(p,p),p <-> p FROM points", &catalog);
    assert!(c
        .plan
        .graph()
        .expressions
        .iter()
        .filter_map(|e| match &e.kind {
            BoundExprKind::Call {
                operation: Operation::Distance,
                overload,
                ..
            } => Some(overload),
            _ => None,
        })
        .all(|overload| overload == "geometry_geometry"));
    for (sql, expected) in [
        (
            "SELECT ST_Distance(g,g,1) FROM points",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT ST_Distance(g,1) FROM points",
            SqlCode::UndefinedFunction,
        ),
        ("SELECT ST_Distance(NULL,NULL)", SqlCode::UnadmittedFunction),
        (
            "SELECT ST_Distance(NULL::bytea,NULL::bytea)",
            SqlCode::AmbiguousFunction,
        ),
        ("SELECT g <-> g FROM points", SqlCode::UnadmittedFunction),
    ] {
        let outcome = compile(sql, &catalog, &SqlLimits::default());
        assert!(
            matches!(&outcome, CompileOutcome::Invalid(d) if d.code == expected),
            "{sql}: {outcome:?}"
        );
    }
}

#[test]
fn constrained_spatial_casts_are_capability_refusals() {
    let catalog = catalog();
    for target in ["geometry", "geography"] {
        for family in ["Point", "PointZM"] {
            let sql = format!("SELECT p::{target}({family},4326) FROM points");
            let outcome = compile(&sql, &catalog, &SqlLimits::default());
            assert!(
                matches!(&outcome, CompileOutcome::Invalid(d) if d.code == SqlCode::Unsupported),
                "{sql}: {outcome:?}"
            );
        }
    }
}

#[test]
fn geography_dwithin_keeps_typed_radius_modes_and_sql_emission() {
    let catalog = catalog();
    for suffix in ["", ",true", ",false", ",mode", ",NULL::boolean"] {
        for (left, right) in [("g", "g"), ("p::geography", "g"), ("g", "p"), ("p", "p")] {
            if left == "p" && suffix.is_empty() {
                continue;
            }
            for radius in [
                "1",
                "id",
                "1.25",
                "'-1'::float8",
                "'NaN'::float8",
                "'Infinity'::float8",
                "NULL::float8",
            ] {
                let sql = format!("SELECT id,ST_DWithin({left},{right},{radius}{suffix}) AS nearby FROM points ORDER BY id");
                let c = compiled(&sql, &catalog);
                assert_eq!(
                    c.plan.graph().result.fields[1].value_type,
                    ValueType::boolean(true)
                );
                assert_eq!(
                    c.result_columns()[1].sql_type,
                    Some(SqlTypeKey::new("pg_catalog", "bool"))
                );
                let predicate = c
                    .plan
                    .graph()
                    .expressions
                    .iter()
                    .find(|e| {
                        matches!(
                            e.kind,
                            BoundExprKind::Call {
                                operation: Operation::DWithin,
                                ..
                            }
                        )
                    })
                    .unwrap();
                let BoundExprKind::Call {
                    arguments,
                    overload,
                    ..
                } = &predicate.kind
                else {
                    unreachable!()
                };
                assert_eq!(
                    overload,
                    if suffix.is_empty() {
                        "geography_geography_float64"
                    } else {
                        "geography_geography_float64_boolean"
                    }
                );
                let ty = |id| {
                    &c.plan
                        .graph()
                        .expressions
                        .iter()
                        .find(|e| e.id == id)
                        .unwrap()
                        .value_type
                        .data
                };
                assert!(arguments[..2]
                    .iter()
                    .all(|id| matches!(ty(*id), DataType::Geography(_))));
                assert_eq!(ty(arguments[2]), &DataType::Float64);
                if !suffix.is_empty() {
                    assert_eq!(ty(arguments[3]), &DataType::Boolean);
                }
                if matches!(suffix, ",true" | ",false") {
                    assert!(c
                        .plan
                        .graph()
                        .expressions
                        .iter()
                        .any(|e| e.id == arguments[3]
                            && e.kind
                                == BoundExprKind::Literal {
                                    value: Literal::Boolean(suffix == ",true")
                                }));
                }
                #[cfg(feature = "reference")]
                {
                    let emitted = reference::emit_compiled(&c, &catalog, 1_000_000).unwrap();
                    assert!(emitted.contains("\"public\".\"st_dwithin\""));
                    compiled(&emitted, &catalog);
                }
            }
        }
    }
    for (sql, spatial_type) in [
        ("SELECT ST_DWithin(p,$1,$2) FROM points", "geometry"),
        ("SELECT ST_DWithin(g,$1,$2) FROM points", "geography"),
        ("SELECT ST_DWithin($1,g,$2,$3) FROM points", "geography"),
    ] {
        let c = compiled(sql, &catalog);
        assert_eq!(
            c.parameter_types()["1"],
            SqlTypeKey::new("public", spatial_type)
        );
        assert_eq!(
            c.parameter_types()["2"],
            SqlTypeKey::new("pg_catalog", "float8")
        );
        if sql.contains("$3") {
            assert_eq!(
                c.parameter_types()["3"],
                SqlTypeKey::new("pg_catalog", "bool")
            );
        }
    }
}

#[test]
fn geography_dwithin_nulls_and_overload_restrictions_remain_canonical_only() {
    let catalog = catalog();
    for sql in [
        "SELECT ST_DWithin(NULL::geography,g,1) FROM points",
        "SELECT ST_DWithin(g,NULL::geography,1) FROM points",
        "SELECT ST_DWithin(g,g,NULL) FROM points",
        "SELECT ST_DWithin(g,g,1,NULL) FROM points",
        "SELECT a.id,b.id FROM points a JOIN points b ON ST_DWithin(a.g,b.g,1,false)",
        "SELECT id FROM points WHERE ST_DWithin(g,p,1,mode)",
        "SELECT CASE WHEN mode THEN ST_DWithin(g,g,1,false) END FROM points",
    ] {
        let c = compiled(sql, &catalog);
        assert!(
            c.plan.graph().expressions.iter().any(|e| matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: Operation::DWithin,
                    ..
                }
            )),
            "{sql}"
        );
    }
    for (args, expected) in [
        ("g,g", SqlCode::UndefinedFunction),
        ("g,g,1,true,false", SqlCode::UndefinedFunction),
        ("g,g,true", SqlCode::UndefinedFunction),
        ("g,g,1,1", SqlCode::UndefinedFunction),
        ("g,id,1", SqlCode::UndefinedFunction),
        ("id,g,1", SqlCode::UndefinedFunction),
        ("NULL,NULL,1", SqlCode::UnadmittedFunction),
        ("NULL::bytea,NULL::bytea,1", SqlCode::AmbiguousFunction),
    ] {
        let sql = format!("SELECT ST_DWithin({args}) FROM points");
        let outcome = compile(&sql, &catalog, &SqlLimits::default());
        assert!(
            matches!(&outcome, CompileOutcome::Invalid(d) if d.code == expected),
            "{sql}: {outcome:?}"
        );
    }
    let c = compiled("SELECT ST_DWithin(p,p,1) FROM points", &catalog);
    assert!(c.plan.graph().expressions.iter().any(|e| matches!(&e.kind,
        BoundExprKind::Call { operation: Operation::DWithin, overload, .. } if overload == "geometry_geometry_float64")));
}

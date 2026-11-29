// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

fn source(columns: Vec<SqlColumnSchema>) -> SqlRelationSchema {
    let source_types = SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "text"),
        geometry: SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    SqlRelationSchema::new("public", "data", "data", "rows", columns, source_types)
}

fn catalog(axes: Axes, family: Family, srid: Option<i32>) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    let mut ty = ValueType::geometry([family], true);
    let DataType::Geometry(g) = &mut ty.data else {
        unreachable!()
    };
    g.axes = [axes].into();
    g.properties
        .iter_mut()
        .find(|p| p.id == "spatial:crs")
        .unwrap()
        .value = srid.map_or(PropertyState::Unknown, |s| {
        if s == 0 {
            PropertyState::Absent
        } else {
            PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                producer: "postgis:srid".into(),
                identity: s.to_string(),
            })))
        }
    });
    catalog
        .register_relations([source(vec![
            SqlColumnSchema::new("g", ty),
            SqlColumnSchema::new("target", ValueType::int32(true)),
            SqlColumnSchema::new("keep", ValueType::boolean(true)),
        ])])
        .unwrap();
    catalog
}
fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(c) => c,
        other => panic!("{sql}: {other:?}"),
    }
}
fn invalid(sql: &str, catalog: &SqlCatalog) -> SqlCode {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(d) => d.code,
        other => panic!("{sql}: {other:?}"),
    }
}
#[test]
fn transform_sql_full_geometry_literal_target_and_composition() {
    for axes in Axes::all() {
        for family in Family::all() {
            for source in [None, Some(0), Some(4326), Some(123456)] {
                let catalog = catalog(axes, family, source);
                for target in [
                    i32::MIN,
                    -1,
                    0,
                    3857,
                    4326,
                    123456,
                    999000,
                    999999,
                    i32::MAX,
                ] {
                    let query = format!("SELECT ST_Transform(g, {target}) AS result FROM data");
                    let c = compiled(&query, &catalog);
                    let mut expected = catalog.tables[0].declaration.fields[0].value_type.clone();
                    let DataType::Geometry(g) = &mut expected.data else {
                        unreachable!()
                    };
                    g.properties
                        .iter_mut()
                        .find(|p| p.id == "spatial:crs")
                        .unwrap()
                        .value = if target == 0 {
                        PropertyState::Absent
                    } else {
                        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                            producer: "postgis:srid".into(),
                            identity: target.to_string(),
                        })))
                    };
                    assert_eq!(c.plan.graph().result.fields[0].value_type, expected);
                    let requirements = derive_input_requirements(
                        &c.plan,
                        &c.declarations,
                        &SemanticEnvironment::default(),
                    )
                    .unwrap();
                    assert_eq!(requirements.len(), 1);
                    assert_eq!(requirements[0].fields.len(), 1);
                    assert_eq!(requirements[0].fields[0].name, "g");
                    #[cfg(feature = "reference")]
                    {
                        let emitted = reference::emit_compiled(&c, &catalog, 1_000_000).unwrap();
                        assert_eq!(
                            emitted.contains("\"public\".\"st_transform\""),
                            source != Some(target) || target == 0
                        );
                        let mut tampered = c.declarations.clone();
                        tampered.version.push('x');
                        assert_eq!(
                            reference::emit(&c.plan, &catalog, &tampered, 1_000_000)
                                .unwrap_err()
                                .code,
                            SqlCode::Unsupported
                        );
                    }
                }
                for expression in [
                    "ST_Intersects(ST_Transform(g,3857),ST_SetSRID(g,3857))",
                    "ST_Transform(ST_SetSRID(g,4326),3857)",
                    "CASE WHEN keep THEN ST_Transform(g,3857) ELSE ST_SetSRID(g,3857) END",
                    "COALESCE(ST_Transform(g,3857),ST_SetSRID(g,3857))",
                ] {
                    compiled(&format!("SELECT {expression} FROM data"), &catalog);
                }
            }
        }
    }
}
#[test]
fn transform_nulls_wrong_types_and_valid_unsupported_nonliteral_targets() {
    let catalog = catalog(Axes::XYZM, Family::GeometryCollection, None);
    for expression in [
        "ST_Transform(g,NULL)",
        "ST_Transform(NULL::geometry,0)",
        "ST_Transform(NULL,0)",
        "ST_Transform(ST_MakePoint(1,2),NULL)",
    ] {
        let c = compiled(&format!("SELECT {expression} FROM data"), &catalog);
        assert!(c.plan.graph().result.fields[0].value_type.nullable);
        assert!(!c.plan.graph().expressions.iter().any(|e| matches!(
            e.kind,
            BoundExprKind::Call {
                operation: catalog::Operation::Transform,
                ..
            }
        )));
    }
    for target in [
        "target",
        "$1",
        "0::integer",
        "NULL::integer",
        "CASE WHEN keep THEN 4326 ELSE 3857 END",
    ] {
        assert_eq!(
            invalid(
                &format!("SELECT ST_Transform(g,{target}) FROM data"),
                &catalog
            ),
            SqlCode::Unsupported
        );
    }
    for arguments in [
        "g,true",
        "g,1::bigint",
        "g,2147483648",
        "g,1.5",
        "1,4326",
        "g",
        "g,1,2",
    ] {
        assert_eq!(
            invalid(
                &format!("SELECT ST_Transform({arguments}) FROM data"),
                &catalog
            ),
            SqlCode::UndefinedFunction,
            "{arguments}"
        );
    }
    assert_eq!(
        invalid("SELECT ST_Transform(g,1::smallint) FROM data", &catalog),
        SqlCode::UnadmittedType
    );
}
#[test]
fn transform_guards_keep_real_occurrences_and_domains_and_unused_demand() {
    let catalog = catalog(Axes::XY, Family::Point, None);
    for query in [
        "SELECT ST_Transform(g,0) FROM data WHERE keep",
        "SELECT CASE WHEN keep THEN ST_Transform(g,0) ELSE ST_SetSRID(g,0) END FROM data",
        "SELECT false AND ST_IsEmpty(ST_Transform(g,0)) FROM data",
    ] {
        let c = compiled(query, &catalog);
        let calls: Vec<_> = c
            .plan
            .graph()
            .expressions
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    BoundExprKind::Call {
                        operation: catalog::Operation::Transform,
                        ..
                    }
                )
            })
            .collect();
        assert!(!calls.is_empty());
        for call in calls {
            let BoundExprKind::Call { arguments, .. } = &call.kind else {
                unreachable!()
            };
            let requirements: Vec<_> = c
                .plan
                .requirements()
                .iter()
                .filter(|r| r.occurrence == Some(call.id))
                .collect();
            assert!(!requirements.is_empty());
            for r in requirements {
                assert_eq!(r.error_phase, ErrorPhase::OperationBody);
                assert_eq!(r.domain, call.domain);
                assert_eq!(
                    r.guard,
                    Guard::OperandsNonNull {
                        operands: arguments.clone()
                    }
                );
                assert_ne!(r.kind, RequirementKind::CompatibleCrs);
            }
        }
    }
    let c = compiled(
        "SELECT keep FROM (SELECT keep,ST_Transform(g,0) AS unused FROM data) s",
        &catalog,
    );
    assert!(!c.plan.graph().expressions.iter().any(|e| matches!(
        e.kind,
        BoundExprKind::Call {
            operation: catalog::Operation::Transform,
            ..
        }
    )));
}

#[test]
fn transform_overloads_match_independent_resolution_and_profile_capabilities() {
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../plan/tests/fixtures/transform-srid-oracle/oracle.json"
    ))
    .unwrap();
    let mut catalog = SqlCatalog::default();
    let mut data = source(vec![
        SqlColumnSchema::new("g", ValueType::geometry(Family::all(), true)),
        SqlColumnSchema::new("t", ValueType::text(true)),
        SqlColumnSchema::new("v", ValueType::text(true)),
        SqlColumnSchema::new("s8", ValueType::int64(true)),
    ]);
    data.source_types
        .insert("v".into(), SqlTypeKey::new("pg_catalog", "varchar"));
    catalog.register_relations([data]).unwrap();
    let cases = oracle["overloads"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let call = case["call"].as_str().unwrap();
        // The profile has no int2 column contract; the cast reaches its
        // existing unadmitted-type authority without declaring one.
        let sql = format!("SELECT {} FROM data", call.replace("s2", "3857::smallint"));
        let outcome = &case["outcome"];
        let admitted = matches!(
            call,
            "ST_Transform(g, 3857)"
                | "ST_Transform(g, -3857)"
                | "ST_Transform(NULL, 4326)"
                | "ST_Transform(g, NULL)"
        );
        let result = compile(&sql, &catalog, &SqlLimits::default());
        if admitted {
            assert!(outcome["resolved"]
                .as_array()
                .is_some_and(|r| !r.is_empty()));
            assert!(
                matches!(result, CompileOutcome::Compiled(_)),
                "{call}: {result:?}"
            );
        } else if let Some(error) = outcome.get("error").filter(|e| e["sqlstate"] == "42883") {
            assert_eq!(error["error_kind"]["kind"], "no_function");
            assert_eq!(
                invalid(&sql, &catalog),
                SqlCode::UndefinedFunction,
                "{call}"
            );
        } else {
            assert!(outcome["resolved"]
                .as_array()
                .is_some_and(|r| !r.is_empty()));
            // The reference's text projection overloads are signatures the
            // dialect does not admit; the int4 overload refuses the
            // target's form.
            let text_projection = outcome["resolved"]
                .as_array()
                .unwrap()
                .iter()
                .any(|signature| signature.as_str().unwrap().contains("text"));
            let expected = if call.contains("s2") {
                SqlCode::UnadmittedType
            } else if text_projection {
                SqlCode::UnadmittedFunction
            } else {
                SqlCode::Unsupported
            };
            assert_eq!(invalid(&sql, &catalog), expected, "{call}");
        }
    }
    assert_eq!(
        invalid("SELECT missing.ST_Transform(g,t,t) FROM data", &catalog),
        SqlCode::Unsupported
    );
    let c = compiled(
        "SELECT ST_Transform(ST_Transform(g,0),NULL) FROM data",
        &catalog,
    );
    assert!(c.plan.requirements().is_empty());
}

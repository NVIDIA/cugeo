// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    functions::WkbDecodePolicy, Crs, DataType, PropertyState, PropertyValue, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "t",
            "t",
            "rows",
            [
                SqlColumnSchema::new("g", ValueType::binary(true)),
                SqlColumnSchema::new("s", ValueType::int32(false)),
            ],
            [
                (
                    "g".into(),
                    cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bytea"),
                ),
                (
                    "s".into(),
                    cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int4"),
                ),
            ]
            .into(),
        )])
        .unwrap();
    catalog
}

fn compiled(sql: &str) -> cugeo_geometry_sql::CompiledSql {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(value) => value,
        other => panic!("{sql}: {other:?}"),
    }
}

#[test]
fn every_source_policy_survives_projection_and_normalization() {
    for source in [
        "t",
        "(SELECT g FROM t) q",
        "(WITH q AS (SELECT g FROM t) SELECT g FROM q) q",
    ] {
        let query = format!("SELECT g, ST_GeomFromWKB(g), ST_GeomFromWKB(g,0), ST_GeomFromWKB(g,4326), ST_GeomFromWKB(g,-1) FROM {source}");
        let result = compiled(&query);
        let requirements = cugeo_geometry_plan::derive_input_requirements(
            &result.plan,
            &result.declarations,
            &catalog().semantics,
        )
        .unwrap();
        let decodes = &requirements[0].wkb_decodes;
        assert_eq!(
            decodes.iter().map(|d| d.policy).collect::<Vec<_>>(),
            [
                WkbDecodePolicy::Unary,
                WkbDecodePolicy::Explicit { srid: 0 },
                WkbDecodePolicy::Explicit { srid: 4326 }
            ]
        );
        for field in &result.plan.graph().result.fields[1..] {
            let DataType::Geometry(geometry) = &field.value_type.data else {
                panic!("geometry result")
            };
            let crs = &geometry
                .properties
                .iter()
                .find(|p| p.id == "spatial:crs")
                .unwrap()
                .value;
            if field == &result.plan.graph().result.fields[1] {
                assert_eq!(crs, &PropertyState::Unknown);
            } else if field == &result.plan.graph().result.fields[3] {
                assert_eq!(
                    crs,
                    &PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                        producer: "postgis:srid".into(),
                        identity: "4326".into()
                    })))
                );
            } else {
                assert_eq!(crs, &PropertyState::Absent);
            }
        }
        assert_eq!(requirements[0].raw_wkb.len(), 1);
    }
}

fn crs(ty: &ValueType) -> &PropertyState {
    let DataType::Geometry(geometry) = &ty.data else {
        panic!("geometry result")
    };
    &geometry
        .properties
        .iter()
        .find(|p| p.id == "spatial:crs")
        .unwrap()
        .value
}

fn srid_crs(srid: i64) -> PropertyState {
    if srid == 0 {
        PropertyState::Absent
    } else {
        PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: srid.to_string(),
        })))
    }
}

/// Geometry reaches the SQL WKB constructor through the implicit EWKB bytea
/// cast and is labeled as ST_SetSRID; retained captures pin stored SRIDs.
#[test]
fn geometry_operand_label_relabels_as_captured() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/srid-label/manifest.json"
    ))
    .unwrap();
    let cases: Vec<_> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| {
            c["name"]
                .as_str()
                .unwrap()
                .starts_with("geometry_relabel_point_")
        })
        .collect();
    assert!(!cases.is_empty(), "captured geometry relabels are required");
    for case in cases {
        let sql = case["sql"].as_str().unwrap();
        let label = sql.rsplit_once(", ").unwrap().1.trim_end_matches(')');
        let expected = srid_crs(case["answer"]["srid"].as_i64().unwrap());
        let column = format!("ST_GeomFromWKB(ST_GeomFromWKB(g,3857),{label})");
        for (expression, nullable) in [(sql, false), (column.as_str(), true)] {
            let query = format!("SELECT {expression} FROM t");
            let result = compiled(&query);
            let field = &result.plan.graph().result.fields[0].value_type;
            assert_eq!(crs(field), &expected, "{query}");
            assert_eq!(field.nullable, nullable, "{query}");
            for context in [
                format!("CASE WHEN true THEN {expression} ELSE $1 END"),
                format!("COALESCE({expression}, $1)"),
                format!("COALESCE($1, {expression})"),
            ] {
                let query = format!("SELECT {context} FROM t");
                let result = compiled(&query);
                let field = &result.plan.graph().result.fields[0].value_type;
                assert_eq!(crs(field), &expected, "{query}");
                assert_eq!(
                    crs(&result.declarations.parameters["1"]),
                    &expected,
                    "{query}"
                );
            }
        }
    }
    let decodes: Vec<_> = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["name"].as_str().unwrap().starts_with("encoded_override_"))
        .collect();
    assert!(!decodes.is_empty(), "captured Binary labels are required");
    for case in decodes {
        let sql = case["sql"].as_str().unwrap();
        let label = sql.rsplit_once(", ").unwrap().1.trim_end_matches(')');
        let expected = srid_crs(case["answer"]["srid"].as_i64().unwrap());
        for context in [
            format!("CASE WHEN true THEN ST_GeomFromWKB(g,{label}) ELSE $1 END"),
            format!("COALESCE($1, ST_GeomFromWKB(g,{label}))"),
        ] {
            let query = format!("SELECT {context} FROM t");
            let result = compiled(&query);
            assert_eq!(
                crs(&result.plan.graph().result.fields[0].value_type),
                &expected,
                "{query}"
            );
            assert_eq!(
                crs(&result.declarations.parameters["1"]),
                &expected,
                "{query}"
            );
        }
    }
    let null = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "geometry_relabel_null_geometry")
        .unwrap();
    assert_eq!(null["answer"]["ewkb"], serde_json::Value::Null);
    let result = compiled(&format!("SELECT {}", null["sql"].as_str().unwrap()));
    assert!(result.plan.graph().result.fields[0].value_type.nullable);
}

#[test]
fn valid_unimplemented_labels_are_separate_from_invalid_signatures() {
    for (sql, code) in [
        (
            "SELECT ST_GeomFromWKB(ST_GeomFromWKB(g),true) FROM t",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT ST_GeomFromWKB(ST_GeomFromWKB(g),NULL) FROM t",
            SqlCode::Unsupported,
        ),
        (
            "SELECT ST_GeomFromWKB(ST_GeomFromWKB(g),s) FROM t",
            SqlCode::Unsupported,
        ),
        (
            "SELECT ST_GeomFromWKB(ST_GeomFromWKB(g),0,1) FROM t",
            SqlCode::UndefinedFunction,
        ),
        ("SELECT ST_GeomFromWKB(g,s) FROM t", SqlCode::Unsupported),
        (
            "SELECT ST_GeomFromWKB(g,0::integer) FROM t",
            SqlCode::Unsupported,
        ),
        ("SELECT ST_GeomFromWKB(g,NULL) FROM t", SqlCode::Unsupported),
        (
            "SELECT ST_GeomFromWKB(g,true) FROM t",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT ST_GeomFromWKB(g,2147483648) FROM t",
            SqlCode::UndefinedFunction,
        ),
        (
            "SELECT ST_GeomFromWKB(g,0,1) FROM t",
            SqlCode::UndefinedFunction,
        ),
    ] {
        let CompileOutcome::Invalid(diagnostics) = compile(sql, &catalog(), &SqlLimits::default())
        else {
            panic!("{sql}")
        };
        assert_eq!(diagnostics.code, code, "{sql}: {diagnostics:?}");
    }
}

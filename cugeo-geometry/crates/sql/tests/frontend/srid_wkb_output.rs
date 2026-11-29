// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL binding of ST_SRID, ST_AsBinary and ST_AsEWKB: their PostgreSQL
//! result types over every geometry source the frontend binds, the
//! literal-only byte order and its strict NULL, and the reference emitter's
//! spelling of each call.
use cugeo_geometry_plan::catalog::Operation;
use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

fn catalog() -> SqlCatalog {
    let mut outline = ValueType::geometry([Family::Polygon], true);
    let DataType::Geometry(geometry) = &mut outline.data else {
        unreachable!()
    };
    geometry.axes = [Axes::XY].into();
    let columns = vec![
        SqlColumnSchema::new("id", ValueType::int64(false)),
        SqlColumnSchema::new("wkb", ValueType::binary(true)),
        SqlColumnSchema::new("required_wkb", ValueType::binary(false)),
        SqlColumnSchema::new("outline", outline),
        SqlColumnSchema::new("label", ValueType::text(true)),
    ];
    let source_types = SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "text"),
        geometry: SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "shapes",
            "shapes",
            "shapes:rows",
            columns,
            source_types,
        )])
        .unwrap();
    catalog
}

fn compiled(sql: &str) -> CompiledSql {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:#?}"),
    }
}

fn refused(sql: &str) -> SqlDiagnostic {
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d,
        CompileOutcome::Compiled(_) => panic!("expected rejection: {sql}"),
    }
}

fn result_types(sql: &str) -> Vec<ValueType> {
    compiled(sql)
        .plan
        .graph()
        .result
        .fields
        .iter()
        .map(|field| field.value_type.clone())
        .collect()
}

/// The overload and argument kinds of the one call of `operation`.
fn call(compiled: &CompiledSql, operation: Operation) -> (String, Vec<BoundExprKind>) {
    let graph = compiled.plan.graph();
    let calls: Vec<_> = graph
        .expressions
        .iter()
        .filter_map(|e| match &e.kind {
            BoundExprKind::Call {
                operation: op,
                overload,
                arguments,
                ..
            } if *op == operation => Some((
                overload.clone(),
                arguments
                    .iter()
                    .map(|id| graph.expressions[id.0 as usize].kind.clone())
                    .collect(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1, "{operation:?}");
    calls.into_iter().next().unwrap()
}

#[test]
fn srid_is_int4_and_wkb_output_is_bytea_over_every_geometry_source() {
    for (source, nullable) in [
        ("ST_GeomFromWKB(wkb)", true),
        ("ST_GeomFromWKB(required_wkb)", false),
        ("outline", true),
        ("ST_Centroid(ST_GeomFromWKB(required_wkb))", false),
        ("ST_Buffer(outline, 1.0)", true),
        ("ST_GeomFromText('POINT (1 2)')", false),
    ] {
        let sql = format!(
            "SELECT ST_SRID({source}), ST_AsBinary({source}), ST_AsBinary({source}, 'XDR'), \
             ST_AsEWKB({source}), ST_AsEWKB({source}, 'ndr') FROM shapes"
        );
        assert_eq!(
            result_types(&sql),
            vec![
                ValueType::int32(nullable),
                ValueType::binary(nullable),
                ValueType::binary(nullable),
                ValueType::binary(nullable),
                ValueType::binary(nullable),
            ],
            "{source}"
        );
    }
}

#[test]
fn the_byte_order_is_a_text_literal_operand() {
    for order in ["'XDR'", "'xdr'::text", "'NDR'", "''", "'Xdr'"] {
        for (function, operation) in [
            ("ST_AsBinary", Operation::AsBinary),
            ("ST_AsEWKB", Operation::AsEwkb),
        ] {
            let sql = format!("SELECT {function}(outline, {order}) FROM shapes");
            let compiled = compiled(&sql);
            let (overload, arguments) = call(&compiled, operation);
            assert_eq!(overload, "geometry_text", "{sql}");
            assert!(
                matches!(
                    &arguments[1],
                    BoundExprKind::Literal {
                        value: Literal::Text(_)
                    }
                ),
                "{sql}: {arguments:?}"
            );
        }
    }
    let compiled = compiled("SELECT ST_AsBinary(outline) FROM shapes");
    assert_eq!(call(&compiled, Operation::AsBinary).0, "geometry");
    for sql in [
        "SELECT ST_AsBinary(outline, label) FROM shapes",
        "SELECT ST_AsEWKB(outline, label) FROM shapes",
        "SELECT ST_AsBinary(outline, $1::text) FROM shapes",
    ] {
        let diagnostic = match compile(sql, &catalog(), &SqlLimits::default()) {
            CompileOutcome::Invalid(d) | CompileOutcome::NeedsBindings(d) => d,
            CompileOutcome::Compiled(_) => panic!("expected rejection: {sql}"),
        };
        assert_eq!(diagnostic.code, SqlCode::Unsupported, "{sql}");
    }
}

#[test]
fn a_null_operand_folds_to_typed_null_bytea() {
    for sql in [
        "SELECT ST_AsBinary(outline, NULL) FROM shapes",
        "SELECT ST_AsEWKB(outline, NULL::text) FROM shapes",
        "SELECT ST_AsBinary(NULL::geometry, 'XDR') FROM shapes",
    ] {
        let compiled = compiled(sql);
        let field = &compiled.plan.graph().result.fields[0];
        assert_eq!(field.value_type, ValueType::binary(true), "{sql}");
        assert!(
            !compiled.plan.graph().expressions.iter().any(|e| matches!(
                &e.kind,
                BoundExprKind::Call {
                    operation: Operation::AsBinary | Operation::AsEwkb,
                    ..
                }
            )),
            "{sql}"
        );
    }
}

/// SQL spatial extension 3.6.4 geography overloads make an unknown first
/// operand ambiguous (42725); an unknown column wins earlier (42703).
/// Geometry-only ST_AsEWKB instead types NULL as geometry.
#[test]
fn an_untyped_first_operand_is_not_unique_except_for_ewkb() {
    for sql in [
        "SELECT ST_AsBinary(NULL) FROM shapes",
        "SELECT ST_AsBinary(NULL, 'XDR') FROM shapes",
        "SELECT ST_SRID(NULL) FROM shapes",
        "SELECT ST_AsBinary('POINT(1 2)') FROM shapes",
        "SELECT ST_SRID('POINT(1 2)') FROM shapes",
        "SELECT GeometryType(NULL) FROM shapes",
        "SELECT GeometryType('POINT(1 2)') FROM shapes",
    ] {
        assert_eq!(refused(sql).code, SqlCode::AmbiguousFunction, "{sql}");
    }
    for sql in [
        "SELECT ST_AsBinary(NULL, nosuchcol) FROM shapes",
        "SELECT ST_AsBinary('POINT(1 2)', nosuchcol) FROM shapes",
    ] {
        assert_eq!(refused(sql).code, SqlCode::InvalidName, "{sql}");
    }
    for sql in [
        "SELECT ST_AsEWKB(NULL) FROM shapes",
        "SELECT ST_AsEWKB(NULL, 'XDR') FROM shapes",
    ] {
        assert_eq!(result_types(sql), vec![ValueType::binary(true)], "{sql}");
    }
}

#[test]
fn other_arities_name_no_function() {
    for sql in [
        "SELECT ST_SRID(outline, 'XDR') FROM shapes",
        "SELECT ST_AsBinary(outline, 'XDR', 'NDR') FROM shapes",
        "SELECT ST_AsEWKB() FROM shapes",
    ] {
        assert_ne!(refused(sql).code, SqlCode::Unsupported, "{sql}");
    }
}

#[cfg(feature = "reference")]
#[test]
fn the_reference_emits_the_postgis_calls() {
    let catalog = catalog();
    let compiled = compiled(
        "SELECT ST_SRID(outline), ST_AsBinary(outline, 'XDR'), ST_AsEWKB(outline) FROM shapes",
    );
    let emitted = reference::emit_compiled(&compiled, &catalog, 1_000_000).unwrap();
    for name in ["st_srid", "st_asbinary", "st_asewkb"] {
        assert!(
            emitted.contains(&format!("\"public\".\"{name}\"(")),
            "{emitted}"
        );
    }
    assert!(emitted.contains("'XDR'"), "{emitted}");
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;

#[cfg(feature = "reference")]
use cugeo_geometry_plan::ValueType;
#[cfg(feature = "reference")]
use cugeo_geometry_sql::reference;
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlLimits, SqlMeaning, SqlSymbol,
    SqlTypeMeaning,
};

fn compiled(query: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(query, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{query}: {other:?}"),
    }
}

fn rejected(query: &str, catalog: &SqlCatalog) -> SqlCode {
    match compile(query, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic.code
        }
        other => panic!("{query}: {other:?}"),
    }
}

fn relocated_catalog() -> SqlCatalog {
    let mut catalog = common::catalog();
    catalog.search_path.retain(|schema| schema != "public");
    catalog.search_path.push("spatial_ext".into());
    for symbol in &mut catalog.symbols {
        if symbol.schema == "public" {
            symbol.schema = "spatial_ext".into();
        }
    }
    for ty in &mut catalog.types {
        if ty.meaning == SqlTypeMeaning::Geometry {
            ty.schema = "spatial_ext".into();
        }
    }
    for table in &mut catalog.tables {
        table
            .source_types
            .get_mut(&cugeo_geometry_plan::FieldId(4))
            .unwrap()
            .schema = "spatial_ext".into();
    }
    catalog
}

#[cfg(feature = "reference")]
fn emitted(query: &str, catalog: &SqlCatalog) -> String {
    let sql = reference::emit_compiled(&compiled(query, catalog), catalog, 100_000).unwrap();
    pg_query::parse(&sql).unwrap_or_else(|error| panic!("{query}: {error}: {sql}"));
    sql
}

#[cfg(feature = "reference")]
#[test]
fn reference_ctes_precede_consumers_after_normalization() {
    let catalog = common::catalog();
    let queries = [
        "SELECT count(*) AS rows, count(z.id) AS valid, count(p.geom) AS geoms \
         FROM points p INNER JOIN zones z ON false AND p.flag \
         WHERE NOT p.flag OR z.n IS NOT NULL",
        "WITH a AS (SELECT id, flag FROM points), \
         b AS (SELECT id FROM a WHERE flag) \
         SELECT count(*) AS rows FROM a JOIN b ON a.id=b.id",
        "WITH a AS (SELECT id, flag FROM points), \
         b AS (SELECT id FROM a WHERE flag), \
         c AS (SELECT id FROM a WHERE NOT flag) \
         SELECT count(*) AS rows FROM b JOIN c ON b.id=c.id JOIN a ON a.id=b.id",
    ];
    let mut forward_graph_edge = false;
    for query in queries {
        let compiled = compiled(query, &catalog);
        let graph = compiled.plan.graph();
        let sql = reference::emit_compiled(&compiled, &catalog, 100_000).unwrap();
        pg_query::parse(&sql).unwrap();
        for relation in &graph.relations {
            let definition = format!("\"r{}\" AS ", relation.id.0);
            let position = sql.find(&definition).unwrap();
            let body = &sql[position + definition.len()..];
            assert!(
                body.starts_with(if relation.literal_boundary {
                    "MATERIALIZED ("
                } else {
                    "("
                }),
                "{query}: {sql}"
            );
            assert_eq!(sql.matches(&definition).count(), 1, "{query}: {sql}");
            for input in relation.kind.inputs() {
                let input_definition = format!("\"r{}\" AS ", input.0);
                let input_position = sql.find(&input_definition).unwrap();
                assert!(input_position < position, "{query}: {sql}");
                forward_graph_edge |= input.0 > relation.id.0;
            }
        }
    }
    assert!(forward_graph_edge);
}

#[cfg(feature = "reference")]
#[test]
fn declared_postgis_symbols_emit_in_public_and_relocated_schemas() {
    for (schema, catalog) in [
        ("public", common::catalog()),
        ("spatial_ext", relocated_catalog()),
    ] {
        let function = |name: &str| format!("\"{schema}\".\"{name}\"");
        let sql = emitted(
            "SELECT ST_Intersects(p.geom, z.geom), ST_Distance(p.geom, z.geom) \
             FROM points p, zones z",
            &catalog,
        );
        assert!(sql.contains(&function("st_intersects")), "{sql}");
        assert!(sql.contains(&function("st_distance")), "{sql}");

        let sql = emitted("SELECT ST_GeomFromText('POINT (1 2)')", &catalog);
        assert!(
            sql.contains(&format!("{}(E'POINT (1 2)')", function("st_geomfromtext"))),
            "{sql}"
        );
        let sql = emitted("SELECT ST_MakePoint(1, 2)", &catalog);
        assert!(sql.contains(&function("st_geomfromtext")), "{sql}");

        let mut binary = catalog.clone();
        binary.tables[0].declaration.fields[4].value_type = ValueType::binary(true);
        binary.tables[0].source_types.insert(
            cugeo_geometry_plan::FieldId(4),
            cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bytea"),
        );
        binary.tables[0].declaration.active_geometry = None;
        let sql = emitted("SELECT ST_GeomFromWKB(p.geom) FROM points p", &binary);
        assert!(sql.contains(&function("st_geomfromwkb")), "{sql}");

        let sql = emitted("SELECT ST_Collect(geom) FROM points", &catalog);
        assert!(sql.contains(&function("st_collect")), "{sql}");
        let sql = emitted("SELECT ST_Union(geom) FROM zones", &catalog);
        assert!(sql.contains(&function("st_union")), "{sql}");

        let sql = emitted(
            "SELECT p.id FROM points p JOIN zones z ON ST_KNN(p.geom, z.geom, 1, FALSE)",
            &catalog,
        );
        assert!(sql.contains(&function("st_knn")), "{sql}");

        let sql = emitted(
            "SELECT p.id, n.id FROM points p CROSS JOIN LATERAL \
             (SELECT z.id FROM zones z ORDER BY p.geom <-> z.geom LIMIT 1) n",
            &catalog,
        );
        assert!(
            sql.contains(&format!("OPERATOR(\"{schema}\".<->)")),
            "{sql}"
        );

        let sql = emitted("SELECT NULL::geometry", &catalog);
        assert_eq!(
            sql.matches(&format!("::{}", function("geometry"))).count(),
            2,
            "{sql}"
        );
    }
}

#[test]
fn each_declared_postgis_contract_validates_outside_public() {
    for meaning in [
        SqlMeaning::GeomFromWkb,
        SqlMeaning::GeomFromText,
        SqlMeaning::Collect,
        SqlMeaning::Knn,
        SqlMeaning::Distance,
    ] {
        let mut catalog = common::catalog();
        let symbol = catalog
            .symbols
            .iter_mut()
            .find(|symbol| {
                symbol.meaning == meaning && (meaning != SqlMeaning::Distance || symbol.operator)
            })
            .unwrap();
        symbol.schema = "spatial_ext".into();
        catalog.search_path.push("spatial_ext".into());
        compiled("SELECT 1", &catalog);
    }
}

#[test]
fn declared_names_flags_and_builtin_schemas_remain_exact() {
    for meaning in [
        SqlMeaning::GeomFromWkb,
        SqlMeaning::GeomFromText,
        SqlMeaning::Collect,
        SqlMeaning::Knn,
        SqlMeaning::Distance,
    ] {
        let mut catalog = relocated_catalog();
        let symbol = catalog
            .symbols
            .iter_mut()
            .find(|symbol| {
                symbol.meaning == meaning && (meaning != SqlMeaning::Distance || symbol.operator)
            })
            .unwrap();
        symbol.name.push('x');
        assert_eq!(rejected("SELECT 1", &catalog), SqlCode::Namespace);

        let mut catalog = relocated_catalog();
        let symbol = catalog
            .symbols
            .iter_mut()
            .find(|symbol| {
                symbol.meaning == meaning && (meaning != SqlMeaning::Distance || symbol.operator)
            })
            .unwrap();
        symbol.operator = !symbol.operator;
        assert_eq!(rejected("SELECT 1", &catalog), SqlCode::Namespace);
    }
    let mut catalog = relocated_catalog();
    catalog
        .types
        .iter_mut()
        .find(|ty| ty.meaning == SqlTypeMeaning::Int32)
        .unwrap()
        .schema = "spatial_ext".into();
    assert_eq!(rejected("SELECT 1", &catalog), SqlCode::Namespace);
    let mut catalog = relocated_catalog();
    catalog
        .types
        .iter_mut()
        .find(|ty| ty.meaning == SqlTypeMeaning::Geometry)
        .unwrap()
        .name = "not_geometry".into();
    assert_eq!(rejected("SELECT 1", &catalog), SqlCode::Namespace);
}

#[cfg(feature = "reference")]
#[test]
fn absent_declared_emission_symbols_fail_closed() {
    for (query, missing) in [
        (
            "SELECT ST_GeomFromText('POINT (1 2)')",
            SqlMeaning::GeomFromText,
        ),
        ("SELECT ST_Collect(geom) FROM points", SqlMeaning::Collect),
        ("SELECT ST_Union(geom) FROM zones", SqlMeaning::Union),
        (
            "SELECT p.id FROM points p JOIN zones z ON ST_KNN(p.geom, z.geom, 1, FALSE)",
            SqlMeaning::Knn,
        ),
        (
            "SELECT p.id, n.id FROM points p CROSS JOIN LATERAL \
             (SELECT z.id FROM zones z ORDER BY p.geom <-> z.geom LIMIT 1) n",
            SqlMeaning::Distance,
        ),
    ] {
        let catalog = relocated_catalog();
        let compiled = compiled(query, &catalog);
        let mut absent = catalog.clone();
        absent.symbols.retain(|symbol| symbol.meaning != missing);
        assert_eq!(
            reference::emit(&compiled.plan, &absent, &compiled.declarations, 100_000)
                .unwrap_err()
                .code,
            SqlCode::Unsupported
        );
    }
    let mut catalog = relocated_catalog();
    catalog.tables[0].declaration.fields[4].value_type = ValueType::binary(true);
    catalog.tables[0].source_types.insert(
        cugeo_geometry_plan::FieldId(4),
        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bytea"),
    );
    catalog.tables[0].declaration.active_geometry = None;
    let compiled = compiled("SELECT ST_GeomFromWKB(p.geom) FROM points p", &catalog);
    catalog
        .symbols
        .retain(|symbol| symbol.meaning != SqlMeaning::GeomFromWkb);
    assert_eq!(
        reference::emit(&compiled.plan, &catalog, &compiled.declarations, 100_000)
            .unwrap_err()
            .code,
        SqlCode::Unsupported
    );
}

#[cfg(feature = "reference")]
#[test]
fn referenced_geometry_type_symbol_is_required_by_source_declarations() {
    let mut catalog = common::catalog();
    catalog
        .types
        .retain(|ty| ty.meaning != SqlTypeMeaning::Geometry);
    for query in [
        "SELECT ST_Intersects(p.geom, z.geom) FROM points p, zones z",
        "SELECT ST_Distance(p.geom, z.geom) FROM points p, zones z",
        "SELECT p.id FROM points p JOIN zones z ON ST_Intersects(p.geom, z.geom)",
    ] {
        assert_eq!(rejected(query, &catalog), SqlCode::Namespace);
    }
    for query in [
        "SELECT p.geom FROM points p",
        "SELECT ST_Intersects(NULL, p.geom) FROM points p",
    ] {
        assert_eq!(rejected(query, &catalog), SqlCode::Namespace);
    }
}

#[cfg(feature = "reference")]
#[test]
fn scalar_functions_emit_from_verified_declarations() {
    let mut catalog = common::catalog();
    let queries = [
        ("SELECT floor(-1.25::float8)", "floor"),
        (
            "SELECT EXTRACT(year FROM TIMESTAMP '2024-05-06')",
            "extract",
        ),
        (
            "SELECT date_part('hour', TIMESTAMP '2024-05-06 12:34:56.123456')",
            "date_part",
        ),
    ];
    for (query, name) in queries {
        let compiled = compiled(query, &catalog);
        let low =
            reference::emit(&compiled.plan, &catalog, &compiled.declarations, 100_000).unwrap();
        let full = reference::emit_compiled(&compiled, &catalog, 100_000).unwrap();
        let identity = format!("\"pg_catalog\".\"{name}\"(");
        assert!(low.contains(&identity), "{low}");
        assert!(full.contains(&identity), "{full}");
        pg_query::parse(&full).unwrap();
    }

    for meaning in [SqlMeaning::Floor, SqlMeaning::Extract, SqlMeaning::DatePart] {
        catalog
            .symbols
            .iter_mut()
            .find(|s| s.meaning == meaning)
            .unwrap()
            .schema = "analytics".into();
    }
    catalog.search_path = vec!["analytics".into(), "pg_catalog".into(), "public".into()];
    for (query, name) in [
        ("SELECT floor(7::float8)", "floor"),
        ("SELECT analytics.floor(7::float8)", "floor"),
        (
            "SELECT \"extract\"('year', TIMESTAMP '2024-05-06')",
            "extract",
        ),
        (
            "SELECT analytics.extract('year', TIMESTAMP '2024-05-06')",
            "extract",
        ),
        (
            "SELECT date_part('year', TIMESTAMP '2024-05-06')",
            "date_part",
        ),
        (
            "SELECT analytics.date_part('year', TIMESTAMP '2024-05-06')",
            "date_part",
        ),
    ] {
        let sql = emitted(query, &catalog);
        assert!(sql.contains(&format!("\"analytics\".\"{name}\"(")), "{sql}");
    }
    assert_eq!(
        rejected("SELECT EXTRACT(year FROM TIMESTAMP '2024-05-06')", &catalog),
        SqlCode::UnadmittedFunction
    );
}

#[test]
fn scalar_function_namespace_and_syntax_guards() {
    let mut catalog = common::catalog();
    catalog.search_path = vec!["shadow".into(), "pg_catalog".into(), "public".into()];
    for (name, query, qualified) in [
        (
            "floor",
            "SELECT floor(2::float8)",
            "SELECT pg_catalog.floor(2::float8)",
        ),
        (
            "extract",
            "SELECT \"extract\"('year', TIMESTAMP '2024-05-06')",
            "SELECT pg_catalog.\"extract\"('year', TIMESTAMP '2024-05-06')",
        ),
        (
            "date_part",
            "SELECT date_part('year', TIMESTAMP '2024-05-06')",
            "SELECT pg_catalog.date_part('year', TIMESTAMP '2024-05-06')",
        ),
    ] {
        let mut shadowed = catalog.clone();
        shadowed.symbols.push(SqlSymbol {
            schema: "shadow".into(),
            name: name.into(),
            operator: false,
            meaning: SqlMeaning::Unsupported,
        });
        assert_eq!(rejected(query, &shadowed), SqlCode::Namespace);
        compiled(qualified, &shadowed);
        let mut off_path = shadowed.clone();
        off_path.search_path.retain(|schema| schema != "shadow");
        compiled(query, &off_path);
        if name == "extract" {
            compiled(
                "SELECT EXTRACT(year FROM TIMESTAMP '2024-05-06')",
                &shadowed,
            );
            shadowed.symbols.push(SqlSymbol {
                schema: "pg_catalog".into(),
                name: name.into(),
                operator: false,
                meaning: SqlMeaning::Unsupported,
            });
            assert_eq!(
                rejected(
                    "SELECT EXTRACT(year FROM TIMESTAMP '2024-05-06')",
                    &shadowed
                ),
                SqlCode::Namespace
            );
        }
    }
    for query in [
        "SELECT extract('year', TIMESTAMP '2024-05-06')",
        "SELECT shadow.extract(year FROM TIMESTAMP '2024-05-06')",
    ] {
        assert_eq!(rejected(query, &catalog), SqlCode::Syntax);
    }
    assert_eq!(
        rejected("SELECT floor(1.5)", &catalog),
        SqlCode::Unsupported
    );
    assert_eq!(
        rejected("SELECT EXTRACT(hour FROM DATE '2024-05-06')", &catalog),
        SqlCode::Unsupported
    );
}

#[test]
fn extract_parser_names_and_flags_are_pinned() {
    use pg_query::protobuf::{node::Node as N, CoercionForm};
    for (query, expected_name, expected_form) in [
        (
            "SELECT EXTRACT(year FROM TIMESTAMP '2024-05-06')",
            vec!["pg_catalog", "extract"],
            CoercionForm::CoerceSqlSyntax,
        ),
        (
            "SELECT analytics.extract('year', TIMESTAMP '2024-05-06')",
            vec!["analytics", "extract"],
            CoercionForm::CoerceExplicitCall,
        ),
        (
            "SELECT \"extract\"('year', TIMESTAMP '2024-05-06')",
            vec!["extract"],
            CoercionForm::CoerceExplicitCall,
        ),
    ] {
        let parsed = pg_query::parse(query).unwrap();
        let Some(N::SelectStmt(select)) = parsed.protobuf.stmts[0]
            .stmt
            .as_ref()
            .unwrap()
            .node
            .as_ref()
        else {
            panic!("{query}")
        };
        let Some(N::ResTarget(target)) = select.target_list[0].node.as_ref() else {
            panic!("{query}")
        };
        let Some(N::FuncCall(call)) = target.val.as_ref().unwrap().node.as_ref() else {
            panic!("{query}")
        };
        let names: Vec<_> = call
            .funcname
            .iter()
            .map(|name| match name.node.as_ref().unwrap() {
                N::String(value) => value.sval.as_str(),
                _ => panic!("{query}"),
            })
            .collect();
        assert_eq!(names, expected_name, "{query}");
        assert_eq!(call.funcformat, expected_form as i32, "{query}");
        assert_eq!(call.args.len(), 2, "{query}");
        assert!(
            !call.agg_within_group
                && !call.agg_star
                && !call.agg_distinct
                && !call.func_variadic
                && call.agg_order.is_empty()
                && call.agg_filter.is_none()
                && call.over.is_none(),
            "{query}"
        );
    }
}

#[cfg(feature = "reference")]
#[test]
fn scalar_emission_keeps_declaration_and_environment_guards() {
    let catalog = common::catalog();
    for query in [
        "SELECT floor(2::float8)",
        "SELECT EXTRACT(year FROM TIMESTAMP '2024-05-06')",
        "SELECT date_part('year', TIMESTAMP '2024-05-06')",
    ] {
        let bound = compiled(query, &catalog);
        let mut declarations = bound.declarations.clone();
        declarations.version.push('x');
        assert_eq!(
            reference::emit(&bound.plan, &catalog, &declarations, 100_000)
                .unwrap_err()
                .code,
            SqlCode::Unsupported
        );

        let mut custom = catalog.clone();
        custom.semantics.required_properties.insert(
            "spatial:crs".into(),
            cugeo_geometry_plan::property_digest("spatial:crs").unwrap(),
        );
        let bound = compiled(query, &custom);
        assert_eq!(
            reference::emit(&bound.plan, &custom, &bound.declarations, 100_000)
                .unwrap_err()
                .code,
            SqlCode::Unsupported
        );
    }
}

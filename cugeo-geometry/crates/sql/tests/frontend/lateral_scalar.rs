// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::catalog;
#[cfg(feature = "reference")]
use cugeo_geometry_sql::reference;
use cugeo_geometry_sql::{compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlLimits};

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("{sql}: {other:?}"),
    }
}

fn refused(sql: &str, catalog: &SqlCatalog) -> SqlCode {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic.code
        }
        CompileOutcome::Compiled(_) => panic!("accepted {sql}"),
    }
}

#[test]
fn scalar_lateral_forms_keep_outer_payload_and_nullable_outputs() {
    let catalog = catalog();
    for from in [
        "points a CROSS JOIN LATERAL (SELECT a.n AS value) x",
        "points a INNER JOIN LATERAL (SELECT a.n AS value) x ON true",
        "points a, LATERAL (SELECT a.n AS value) x",
    ] {
        let sql = format!("SELECT a.id, a.label, x.value FROM {from}");
        let result = compiled(&sql, &catalog);
        let fields = &result.plan.graph().result.fields;
        assert_eq!(fields.len(), 3);
        assert_eq!(fields[0].name, "id");
        assert_eq!(fields[1].name, "label");
        assert_eq!(fields[2].name, "value");
        assert!(fields[2].value_type.nullable);
        #[cfg(feature = "reference")]
        reference::emit_compiled(&result, &catalog, 1 << 20).unwrap();
    }
}

#[test]
fn chained_aliases_and_earlier_comma_items_are_visible() {
    let catalog = catalog();
    for (sql, fields) in [
        ("SELECT x.* FROM points a CROSS JOIN LATERAL (SELECT a.*) x", 5),
        ("SELECT a.id, a.label, y.value FROM points a \
         CROSS JOIN LATERAL (SELECT a.n AS value) x \
         CROSS JOIN LATERAL (SELECT CASE WHEN x.value IS NULL THEN a.id ELSE x.value END AS value) y", 3),
        ("SELECT a.id, a.label, y.value FROM points a, zones AS b \
         CROSS JOIN LATERAL (SELECT a.n AS value) x, \
         LATERAL (SELECT x.value AS value) y", 3),
        ("SELECT a.id, j.value FROM points a, \
         (zones AS b CROSS JOIN LATERAL (SELECT b.n AS value) x) j", 2),
    ] {
        let result = compiled(sql, &catalog);
        #[cfg(feature = "reference")]
        reference::emit_compiled(&result, &catalog, 1 << 20).unwrap();
        assert_eq!(result.plan.graph().result.fields.len(), fields);
    }
}

#[test]
fn geometry_expression_aliases_compile_in_natural_lateral_form() {
    let catalog = catalog();
    let sql = "SELECT a.id, g.geom FROM points a \
               CROSS JOIN LATERAL (SELECT ST_Intersection(a.geom, a.geom) AS geom) i \
               CROSS JOIN LATERAL (SELECT CASE WHEN ST_IsEmpty(i.geom) \
                   THEN a.geom ELSE i.geom END AS geom) g";
    let result = compiled(sql, &catalog);
    #[cfg(feature = "reference")]
    reference::emit_compiled(&result, &catalog, 1 << 20).unwrap();
    assert_eq!(result.plan.graph().result.fields.len(), 2);
    assert!(result.plan.graph().result.fields[1].value_type.nullable);
}

#[test]
fn scalar_lateral_scope_and_one_row_boundary() {
    let catalog = catalog();
    for sql in [
        "SELECT x.* FROM points a CROSS JOIN LATERAL (SELECT *) x",
        "SELECT y.value FROM points a CROSS JOIN LATERAL (SELECT y.value AS value) x \
         CROSS JOIN LATERAL (SELECT x.value AS value) y",
        "SELECT a.id FROM points a CROSS JOIN LATERAL (SELECT a.n AS value) x \
         CROSS JOIN LATERAL (SELECT x.missing AS value) y",
        "SELECT x.value FROM points a CROSS JOIN LATERAL (SELECT a.n AS value) x \
         WHERE x.missing IS NULL",
    ] {
        assert_eq!(refused(sql, &catalog), SqlCode::InvalidName, "{sql}");
    }
    for inner in [
        "SELECT a.n AS value WHERE false",
        "SELECT a.n AS value ORDER BY a.n",
        "SELECT a.n AS value LIMIT 0",
        "SELECT count(*) AS value",
        "SELECT a.n AS value FROM zones AS b",
    ] {
        let sql = format!("SELECT x.value FROM points a CROSS JOIN LATERAL ({inner}) x");
        assert_eq!(refused(&sql, &catalog), SqlCode::Unsupported, "{sql}");
    }
    assert_eq!(
        refused(
            "SELECT x.value FROM points a LEFT JOIN LATERAL (SELECT a.n AS value) x ON true",
            &catalog,
        ),
        SqlCode::Unsupported,
    );
}

#[test]
fn scalar_lateral_subqueries_use_the_ordinary_select_contract() {
    let catalog = catalog();
    for sql in [
        "SELECT x.w FROM points a CROSS JOIN LATERAL (SELECT (SELECT max(b.id) FROM zones b) AS w) x",
        "SELECT x.e FROM points a CROSS JOIN LATERAL (SELECT EXISTS (SELECT 1 FROM zones b) AS e) x",
    ] {
        let _result = compiled(sql, &catalog);
        #[cfg(feature = "reference")]
        reference::emit_compiled(&_result, &catalog, 1 << 20).unwrap();
    }
    for sql in [
        "SELECT x.w FROM points a CROSS JOIN LATERAL (SELECT (SELECT max(b.id) FROM zones b WHERE b.id = a.id) AS w) x",
        "SELECT x.w FROM points a CROSS JOIN LATERAL (SELECT a.id IN (SELECT b.id FROM zones b) AS w) x",
    ] {
        assert_eq!(refused(sql, &catalog), SqlCode::Unsupported, "{sql}");
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A refusal carries what it is about as typed data, and its rendered text and
//! serialized form stay the strings callers saw before the data was typed.
//!
//! A name diagnostic keeps the identifier components the parser produced, so a
//! quoted identifier that contains a dot is one component, not a qualified
//! name. A refusal raised by the binder reports the byte offset of the
//! expression it is about and the binder's `DiagnosticCode`, apart from its
//! detail. Owns: the `SqlSubject`, binder code and offset of `SqlDiagnostic`.
//! Does not own: which SQL is refused (`tests/frontend/frontend_gaps.rs`).

use crate::common;
use cugeo_geometry_plan::diagnostic::Node;
use cugeo_geometry_plan::{Axes, DataType, DiagnosticCode, DiagnosticSubject, Family, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlCode, SqlColumnSchema, SqlDiagnostic, SqlLimits,
    SqlMeaning, SqlRelationSchema, SqlSubject, SqlSymbol,
};

fn relation(name: &str, columns: &[&str]) -> SqlRelationSchema {
    let columns: Vec<_> = (columns
        .iter()
        .map(|column| SqlColumnSchema::new(*column, ValueType::int64(true))))
    .collect();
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

fn relation_of(name: &str, column: &str, value_type: ValueType) -> SqlRelationSchema {
    let columns: Vec<_> = ([SqlColumnSchema::new(column, value_type)])
        .into_iter()
        .collect();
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

fn shape3d() -> SqlCatalog {
    let mut value_type = ValueType::geometry([Family::Polygon], false);
    let DataType::Geometry(geometry) = &mut value_type.data else {
        unreachable!()
    };
    geometry.axes = [Axes::XYZ].into();
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation_of("shape3d", "a", value_type)])
        .unwrap();
    catalog
}

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation("t", &["id", "a.b"]),
            relation("u", &["id", "a.b"]),
            relation("v", &["id"]),
        ])
        .unwrap();
    catalog
}

fn rejected(sql: &str, catalog: &SqlCatalog) -> SqlDiagnostic {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic
        }
        CompileOutcome::Compiled(_) => panic!("accepted: {sql}"),
    }
}

fn name(parts: &[&str]) -> SqlSubject {
    SqlSubject::Name(parts.iter().map(|part| part.to_string()).collect())
}

fn type_name(parts: &[&str]) -> SqlSubject {
    SqlSubject::TypeName(parts.iter().map(|part| part.to_string()).collect())
}

#[test]
fn a_quoted_name_with_a_dot_is_one_component_in_every_name_diagnostic() {
    let catalog = catalog();
    let cases = [
        (
            "SELECT \"a.b\" FROM v",
            SqlCode::InvalidName,
            name(&["a.b"]),
        ),
        (
            "SELECT \"a.b\" FROM t, u",
            SqlCode::AmbiguousName,
            name(&["a.b"]),
        ),
        (
            "SELECT \"a.b\" FROM t GROUP BY id",
            SqlCode::InvalidAggregate,
            name(&["a.b"]),
        ),
        (
            "SELECT CAST(1 AS \"a.b\")",
            SqlCode::Namespace,
            type_name(&["a.b"]),
        ),
    ];
    for (sql, code, subject) in cases {
        let diagnostic = rejected(sql, &catalog);
        assert_eq!(
            (diagnostic.code, diagnostic.subject.clone()),
            (code, subject),
            "{sql}"
        );
        assert_eq!(diagnostic.subject.to_string(), "a.b", "{sql}");
    }
}

#[test]
fn a_qualified_name_keeps_its_components_and_the_same_rendered_subject() {
    let catalog = catalog();
    let cases = [
        ("SELECT x.y FROM v", SqlCode::InvalidName, name(&["x", "y"])),
        (
            "SELECT t.\"a.b\" FROM t GROUP BY id",
            SqlCode::InvalidAggregate,
            name(&["t", "a.b"]),
        ),
        (
            "SELECT CAST(1 AS pg_catalog.money)",
            SqlCode::UnadmittedType,
            type_name(&["pg_catalog", "money"]),
        ),
        (
            "SELECT CAST(1 AS no_schema.no_type)",
            SqlCode::Namespace,
            type_name(&["no_schema", "no_type"]),
        ),
    ];
    for (sql, code, subject) in cases {
        let diagnostic = rejected(sql, &catalog);
        assert_eq!(
            (diagnostic.code, diagnostic.subject.clone()),
            (code, subject.clone()),
            "{sql}"
        );
        let rendered = match &subject {
            SqlSubject::Name(parts) | SqlSubject::TypeName(parts) => parts.join("."),
            other => panic!("{other:?}"),
        };
        assert_eq!(diagnostic.subject.to_string(), rendered, "{sql}");
    }
    for (sql, subject) in [
        ("SELECT id FROM t, u", name(&["id"])),
        (
            "SELECT s.id FROM (SELECT t.id, u.id FROM t, u) AS s",
            name(&["s", "id"]),
        ),
    ] {
        let ambiguous = rejected(sql, &catalog);
        assert_eq!(
            (ambiguous.code, ambiguous.subject),
            (SqlCode::AmbiguousName, subject),
            "{sql}"
        );
    }
}

#[test]
fn an_unresolved_star_qualifier_is_typed_and_renders_as_star() {
    let diagnostic = rejected("SELECT \"x.y\".* FROM v", &catalog());
    assert_eq!(diagnostic.code, SqlCode::InvalidName);
    assert_eq!(diagnostic.subject, SqlSubject::Star(vec!["x.y".into()]));
    assert_eq!(diagnostic.subject.to_string(), "star");
}

#[test]
fn a_clause_subject_is_text() {
    let diagnostic = rejected("SELECT DISTINCT id FROM v ORDER BY id + 1", &catalog());
    assert_eq!(diagnostic.subject, SqlSubject::Text("ORDER BY".into()));
}

#[test]
fn a_binder_refusal_reports_its_offset_and_binder_code() {
    let sql = "SELECT 1, ST_Area(a) FROM shape3d";
    let diagnostic = rejected(sql, &shape3d());
    assert_eq!(diagnostic.code, SqlCode::Unsupported);
    assert_eq!(diagnostic.offset, sql.find("ST_Area"));
    assert_eq!(
        diagnostic.binder.as_ref().map(|d| d.code),
        Some(DiagnosticCode::UnsupportedSemanticProperty)
    );
    assert_eq!(
        diagnostic.rendered_detail(),
        format!("UnsupportedSemanticProperty: {}", diagnostic.detail)
    );
    let SqlSubject::Binder(DiagnosticSubject::Expression(expression)) = diagnostic.subject else {
        panic!("{:?}", diagnostic.subject)
    };
    assert_eq!(
        SqlSubject::Binder(DiagnosticSubject::Expression(expression)).to_string(),
        expression.to_string()
    );
}

#[test]
fn binder_missing_declaration_and_depth_limit_keep_their_sql_outcomes() {
    let mut geometry = ValueType::geometry([Family::Point], true);
    let DataType::Geometry(detail) = &mut geometry.data else {
        unreachable!()
    };
    detail
        .properties
        .retain(|property| property.id != "spatial:units");
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = ([
                SqlColumnSchema::new("id", ValueType::int64(false)),
                SqlColumnSchema::new("geom", geometry),
            ])
            .into_iter()
            .collect();
            let source_types = cugeo_geometry_sql::SqlSourceProfile {
                text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
            }
            .columns(&columns);
            SqlRelationSchema::new(
                "public",
                "pts",
                "local:pts",
                "local:pts:rows",
                columns,
                source_types,
            )
        }])
        .unwrap();

    let sql = "SELECT ST_DWithin(geom, geom, 1) FROM pts";
    let CompileOutcome::NeedsBindings(missing) = compile(sql, &catalog, &SqlLimits::default())
    else {
        panic!("binder missing declaration must need bindings")
    };
    assert_eq!(missing.code, SqlCode::MissingDeclaration);
    assert_eq!(
        missing.binder.as_ref().map(|d| d.code),
        Some(DiagnosticCode::MissingDeclaration)
    );
    assert!(matches!(
        missing.subject,
        SqlSubject::Binder(DiagnosticSubject::Occurrence(_))
    ));
    assert_eq!(missing.offset, sql.find("ST_DWithin"));
    let CompileOutcome::NeedsBindings(frontend_missing) =
        compile("SELECT $1", &catalog, &SqlLimits::default())
    else {
        panic!("undeclared parameter must need bindings")
    };
    assert_eq!(frontend_missing.code, SqlCode::MissingDeclaration);
    assert_eq!(frontend_missing.binder.as_ref().map(|d| d.code), None);

    let mut limits = SqlLimits::default();
    limits.compiler.depth = 1;
    let sql = "SELECT x FROM (SELECT id AS x FROM pts) s";
    let CompileOutcome::Invalid(exceeded) = compile(sql, &catalog, &limits) else {
        panic!("binder depth limit must be invalid")
    };
    assert_eq!(exceeded.code, SqlCode::LimitExceeded);
    assert_eq!(
        exceeded.binder.as_ref().map(|d| d.code),
        Some(DiagnosticCode::LimitExceeded)
    );
    assert!(matches!(
        exceeded.subject,
        SqlSubject::Binder(DiagnosticSubject::Node(Node::Relation(_)))
    ));
    assert_eq!(exceeded.offset, None);
    let frontend_limits = SqlLimits {
        sql_bytes: 1,
        ..SqlLimits::default()
    };
    let CompileOutcome::Invalid(frontend_exceeded) =
        compile("SELECT 1", &catalog, &frontend_limits)
    else {
        panic!("SQL byte limit must be invalid")
    };
    assert_eq!(frontend_exceeded.code, SqlCode::LimitExceeded);
    assert_eq!(frontend_exceeded.binder.as_ref().map(|d| d.code), None);
}

#[test]
fn a_binder_refusal_about_a_relation_names_a_relation() {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation_of("points", "geom", ValueType::geometry([Family::Point], true)),
            relation_of(
                "regions",
                "geom",
                ValueType::geometry([Family::Polygon], true),
            ),
        ])
        .unwrap();
    let sql = "SELECT COUNT(*) FROM points p JOIN regions r ON ST_KNN(r.geom, p.geom, 5, FALSE)";
    let diagnostic = rejected(sql, &catalog);
    assert_eq!(diagnostic.code, SqlCode::Binder);
    assert_eq!(
        diagnostic.binder.as_ref().map(|d| d.code),
        Some(DiagnosticCode::InvalidScope)
    );
    let SqlSubject::Binder(DiagnosticSubject::Relation(relation)) = diagnostic.subject else {
        panic!("{:?}", diagnostic.subject)
    };
    assert_eq!(diagnostic.subject.to_string(), relation.to_string());
}

#[test]
fn an_uncontracted_overload_names_the_qualified_function_and_renders_its_last_component() {
    let mut catalog = common::catalog();
    catalog.symbols.push(SqlSymbol {
        schema: "sql_v1".into(),
        name: "st_dwithin".into(),
        operator: false,
        meaning: SqlMeaning::Unsupported,
    });
    for (sql, parts) in [
        (
            "SELECT st_dwithin(geom, geom, 1) FROM points",
            &["st_dwithin"][..],
        ),
        (
            "SELECT sql_v1.st_dwithin(geom, geom, 1) FROM points",
            &["sql_v1", "st_dwithin"][..],
        ),
    ] {
        let diagnostic = rejected(sql, &catalog);
        assert_eq!(diagnostic.code, SqlCode::Namespace, "{sql}");
        assert_eq!(
            diagnostic.subject,
            SqlSubject::Symbol(parts.iter().map(|part| part.to_string()).collect()),
            "{sql}"
        );
        assert_eq!(diagnostic.subject.to_string(), "st_dwithin", "{sql}");
    }
}

#[test]
fn serialized_diagnostics_render_the_subject_and_the_binder_code_as_text() {
    let diagnostic = rejected("SELECT x.y FROM v", &catalog());
    assert_eq!(
        serde_json::to_string(&diagnostic).unwrap(),
        r#"{"code":"InvalidName","offset":7,"subject":"x.y","detail":"column is outside this SQL scope"}"#
    );
    let json =
        serde_json::to_value(rejected("SELECT ST_Area(a) FROM shape3d", &shape3d())).unwrap();
    assert_eq!(json["code"], "Unsupported");
    assert_eq!(json["offset"], 7);
    assert!(
        json["detail"]
            .as_str()
            .unwrap()
            .starts_with("UnsupportedSemanticProperty: "),
        "{json}"
    );
}

/// An invalid name inside a subquery stays the invalid error PostgreSQL
/// raises; only an unresolved name that an enclosing query resolves is a
/// correlation the dialect refuses as unsupported. The outer query resolves
/// `id` in each case, so a classifier that took any named diagnostic for an
/// unresolved name would refuse these as unsupported. SQLSTATEs are those the
/// pinned reference raises for these queries over `t(id, a)`, `u(id)` and
/// `v(id, w)` (42702 ambiguous column, 42803 ungrouped column).
#[test]
fn an_ambiguous_or_ungrouped_name_in_a_subquery_is_not_a_correlation() {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation("t", &["id", "a"]),
            relation("u", &["id"]),
            relation("v", &["id", "w"]),
        ])
        .unwrap();
    for (sql, code, subject) in [
        (
            "SELECT w FROM v WHERE EXISTS (SELECT 1 FROM t, u WHERE id = 1)",
            SqlCode::AmbiguousName,
            name(&["id"]),
        ),
        (
            "SELECT w FROM v WHERE w IN (SELECT t.a FROM t, u WHERE id = 1)",
            SqlCode::AmbiguousName,
            name(&["id"]),
        ),
        (
            "SELECT (SELECT 1 FROM t, u WHERE id = 1) FROM v",
            SqlCode::AmbiguousName,
            name(&["id"]),
        ),
        (
            "SELECT w FROM v WHERE EXISTS (SELECT 1 FROM t GROUP BY t.a HAVING id > 0)",
            SqlCode::InvalidAggregate,
            name(&["id"]),
        ),
        (
            "SELECT (SELECT max(a) FROM t GROUP BY t.a HAVING id > 0) FROM v",
            SqlCode::InvalidAggregate,
            name(&["id"]),
        ),
    ] {
        let diagnostic = rejected(sql, &catalog);
        assert_eq!(
            (diagnostic.code, diagnostic.subject),
            (code, subject),
            "{sql}"
        );
    }
}

#[test]
fn canonical_type_mismatch_uses_binder_sql_code() {
    let diagnostic = rejected("SELECT 1 WHERE 1", &SqlCatalog::default());
    assert_eq!(diagnostic.code, SqlCode::Binder);
    assert_eq!(
        diagnostic.binder.as_ref().unwrap().code,
        DiagnosticCode::TypeMismatch
    );
}

#[test]
fn common_type_presentation_keeps_actual_plan_error() {
    use cugeo_geometry_plan::arithmetic::{CoercionMode, OperandCoercionCode};
    let diagnostic = rejected("SELECT coalesce(1, true)", &SqlCatalog::default());
    assert_eq!(diagnostic.subject.to_string(), "COALESCE");
    let cause = diagnostic.coercion.as_deref().unwrap();
    assert_eq!(
        (cause.code, cause.mode),
        (OperandCoercionCode::TypeMismatch, CoercionMode::CommonType)
    );
    assert_eq!(
        cause.types,
        vec![
            cugeo_geometry_plan::DataType::Int32,
            cugeo_geometry_plan::DataType::Boolean
        ]
    );
    let json = serde_json::to_value(&diagnostic).unwrap();
    assert_eq!(
        json.as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>(),
        ["code", "offset", "subject", "detail"]
            .into_iter()
            .map(str::to_owned)
            .collect()
    );
}

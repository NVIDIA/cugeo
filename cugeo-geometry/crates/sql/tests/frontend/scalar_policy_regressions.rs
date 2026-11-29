// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::*;
use cugeo_geometry_sql::*;

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(value) => value,
        other => panic!("{sql}: {other:?}"),
    }
}

#[test]
fn nonnumeric_float_contexts_keep_category_diagnostics() {
    let mut catalog = crate::common::catalog();
    catalog.tables[0].declaration.fields.push(Field {
        id: FieldId(5),
        name: "d".into(),
        value_type: ValueType::date(true),
    });
    catalog.tables[0]
        .source_types
        .insert(FieldId(5), SqlTypeKey::new("pg_catalog", "date"));
    for sql in [
        "SELECT true::float8",
        "SELECT flag::float8 FROM points",
        "SELECT DATE '2020-01-01'::float8",
        "SELECT d::float8 FROM points",
        "SELECT 'a'::text::float8",
        "SELECT label::float8 FROM points",
    ] {
        let CompileOutcome::Invalid(diagnostic) = compile(sql, &catalog, &SqlLimits::default())
        else {
            panic!("accepted {sql}")
        };
        assert_eq!(diagnostic.code, SqlCode::TypeMismatch, "{sql}");
        assert_eq!(diagnostic.subject.to_string(), "float8 conversion", "{sql}");
        assert!(diagnostic.coercion.is_none(), "{sql}: {diagnostic:?}");
        assert!(
            diagnostic.decimal.is_none() && diagnostic.binder.is_none(),
            "{sql}"
        );
    }
    // A float8 argument position takes no boolean through an implicit cast:
    // st_makepoint(boolean, integer) does not exist in PostgreSQL (42883).
    for sql in [
        "SELECT ST_MakePoint(true, 1) FROM points",
        "SELECT ST_MakePoint(flag, 1) FROM points",
    ] {
        let CompileOutcome::Invalid(diagnostic) = compile(sql, &catalog, &SqlLimits::default())
        else {
            panic!("accepted {sql}")
        };
        assert_eq!(diagnostic.code, SqlCode::UndefinedFunction, "{sql}");
    }
}

#[test]
fn opaque_ordering_subject_tracks_common_type_then_admission() {
    let mut catalog = crate::common::catalog();
    for (id, name, kind) in [(5, "o", "uuid"), (6, "o2", "jsonb")] {
        catalog.tables[0].declaration.fields.push(Field {
            id: FieldId(id),
            name: name.into(),
            value_type: ValueType {
                data: DataType::Opaque {
                    namespace: "pg_catalog".into(),
                    name: kind.into(),
                    version: 1,
                },
                nullable: true,
            },
        });
    }
    for (expression, subject) in [
        ("o < o", "ordering"),
        ("o BETWEEN o AND o", "ordering"),
        ("o < o2", "comparison"),
        ("o < 1", "comparison"),
        ("o BETWEEN o2 AND o2", "comparison"),
        ("o2 < o", "comparison"),
    ] {
        let sql = format!("SELECT {expression} FROM points");
        let CompileOutcome::Invalid(diagnostic) = compile(&sql, &catalog, &SqlLimits::default())
        else {
            panic!("{sql}")
        };
        assert_eq!(diagnostic.code, SqlCode::UnadmittedType, "{sql}");
        assert_eq!(diagnostic.subject.to_string(), subject, "{sql}");
        assert_eq!(
            diagnostic.offset,
            sql.find(if expression.contains("BETWEEN") {
                "BETWEEN"
            } else {
                "<"
            }),
            "{sql}"
        );
        assert_eq!(
            diagnostic.coercion.as_ref().unwrap().reason,
            cugeo_geometry_plan::arithmetic::OperandCoercionReason::Opaque
        );
    }
}

#[test]
fn exact_descriptors_elide_coalesce_and_nullif_arms() {
    let mut catalog = crate::common::catalog();
    catalog.tables[0].declaration.fields[0].value_type.nullable = false;
    for (sql, nullable) in [
        ("SELECT COALESCE(id, NULL::int4) AS v FROM points", false),
        ("SELECT COALESCE(n, NULL::numeric) AS v FROM points", true),
        ("SELECT COALESCE(NULL, avg(id)) AS v FROM points", true),
        (
            "SELECT NULLIF(1.5::float8, NULL::numeric) AS v FROM points",
            false,
        ),
        (
            "SELECT NULLIF(1.5::float8, 1234567890123456789::numeric) AS v FROM points",
            false,
        ),
    ] {
        let value = compiled(sql, &catalog);
        assert_eq!(
            value.plan.graph().result.fields[0].value_type.nullable,
            nullable,
            "{sql}"
        );
        assert!(
            !value.plan.graph().expressions.iter().any(|e| matches!(
                e.kind,
                BoundExprKind::Call {
                    operation: catalog::Operation::CaseWhen,
                    ..
                }
            )),
            "{sql}"
        );
    }
}

#[test]
fn exact_point_ordinates_preserve_geometry_metadata() {
    let catalog = crate::common::catalog();
    for sql in [
        "SELECT ST_MakePoint(9223372036854775807::numeric, 1) AS v",
        "SELECT ST_MakePoint(NULL::int4, 1) AS v",
    ] {
        let value = compiled(sql, &catalog);
        let ty = &value.plan.graph().result.fields[0].value_type;
        let DataType::Geometry(geometry) = &ty.data else {
            panic!("{sql}")
        };
        if !sql.contains("NULL") {
            assert!(!geometry.may_be_empty, "{sql}");
        }
        assert_eq!(ty.nullable, sql.contains("NULL"), "{sql}");
    }
}

#[test]
fn declared_modified_decimal_casts_preserve_the_requested_type() {
    let catalog = crate::common::catalog();
    for sql in [
        "SELECT (9223372036854775807.)::numeric(25,3) AS v",
        "SELECT (-9223372036854775808)::numeric(25,3) AS v",
        "SELECT (1234567890123456789::numeric)::numeric(25,3) AS v",
    ] {
        let value = compiled(sql, &catalog);
        assert_eq!(
            value.plan.graph().result.fields[0].value_type,
            ValueType::decimal(25, 3, false),
            "{sql}"
        );
    }
}

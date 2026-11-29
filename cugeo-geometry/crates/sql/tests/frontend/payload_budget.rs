// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{CompilerLimits, DiagnosticCode, DiagnosticSubject, ValueType};
use cugeo_geometry_sql::*;
#[path = "../../../plan/tests/support/payload.rs"]
mod payload;

fn compiled(sql: &str, catalog: &SqlCatalog, limits: &SqlLimits) -> CompiledSql {
    let CompileOutcome::Compiled(compiled) = compile(sql, catalog, limits) else {
        panic!("expected compiled")
    };
    compiled
}
#[test]
fn payload_budget_preserves_qualified_unused_catalog_and_sql_metadata() {
    let mut catalog = SqlCatalog::default();
    let columns: Vec<_> = (0..2303)
        .map(|i| SqlColumnSchema::new(format!("unused_{i}"), ValueType::text(true)))
        .collect();
    let profile = SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "varchar"),
        geometry: SqlTypeKey::new("public", "geometry"),
    };
    let types = profile.columns(&columns);
    catalog
        .register_relations([SqlRelationSchema::new(
            "public", "unused", "unused", "rows", columns, types,
        )])
        .unwrap();
    let sql = "SELECT 1 AS \"é雪🦀\"";
    let control = compiled(sql, &catalog, &SqlLimits::default());
    let wire = control.plan.to_wire();
    let count = payload::oracle(&(&wire.normalized, &control.declarations, &catalog.semantics));
    let limits = SqlLimits {
        compiler: CompilerLimits {
            payload_bytes: count,
            ..Default::default()
        },
        ..Default::default()
    };
    let exact = compiled(sql, &catalog, &limits);
    assert_eq!(exact.plan.to_wire(), wire);
    assert_eq!(exact.declarations, control.declarations);
    assert_eq!(
        exact.result_typmods().collect::<Vec<_>>(),
        control.result_typmods().collect::<Vec<_>>()
    );
    assert_eq!(exact.result_columns(), control.result_columns());
    assert_eq!(exact.parameter_types(), control.parameter_types());
    assert_eq!(
        cugeo_geometry_plan::derive_input_requirements(
            &exact.plan,
            &exact.declarations,
            &catalog.semantics
        )
        .unwrap(),
        cugeo_geometry_plan::derive_input_requirements(
            &control.plan,
            &control.declarations,
            &catalog.semantics
        )
        .unwrap()
    );
    assert!(exact.metadata_is_current(&catalog));
    #[cfg(feature = "reference")]
    assert_eq!(
        reference::emit_compiled(&exact, &catalog, usize::MAX).unwrap(),
        reference::emit_compiled(&control, &catalog, usize::MAX).unwrap()
    );
    let short = SqlLimits {
        compiler: CompilerLimits {
            payload_bytes: count - 1,
            ..limits.compiler
        },
        ..limits
    };
    let CompileOutcome::Invalid(error) = compile(sql, &catalog, &short) else {
        panic!("one-short must reject")
    };
    assert_eq!(error.code, SqlCode::LimitExceeded);
    assert_eq!(
        error.binder.as_deref().map(|d| d.code),
        Some(DiagnosticCode::LimitExceeded)
    );
    assert_eq!(
        error.subject,
        SqlSubject::Binder(DiagnosticSubject::Text("payload".into()))
    );
    assert_eq!(error.detail, "literal/property/provenance bytes");
    assert_eq!(error.offset, None);
    let mut changed = catalog.clone();
    changed.version.push('x');
    assert!(!exact.metadata_is_current(&changed));
}

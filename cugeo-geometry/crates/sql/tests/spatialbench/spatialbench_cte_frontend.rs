// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema, SqlSubject,
};

const Q7: &str = include_str!("../../../execution/tests/fixtures/spatialbench-q7/q7.sql");
const Q9: &str = include_str!("../../../execution/tests/fixtures/spatialbench-q9/q9.sql");
const Q12: &str = include_str!("../../../execution/tests/fixtures/spatialbench-q12/q12.sql");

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

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            source(
                "trip",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                    SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
                ],
            ),
            source(
                "building",
                [
                    SqlColumnSchema::new("b_buildingkey", ValueType::int64(false)),
                    SqlColumnSchema::new("b_boundary", ValueType::binary(false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

#[test]
fn canonical_spatialbench_ctes_reach_the_next_missing_reusable_operation() {
    for (name, sql) in [("Q7", Q7), ("Q9", Q9), ("Q12", Q12)] {
        match compile(sql, &catalog(), &SqlLimits::default()) {
            CompileOutcome::Compiled(_) => {}
            CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
                assert_ne!(
                    diagnostic.subject,
                    SqlSubject::Text("SELECT clause".into()),
                    "{name}: {diagnostic:?}"
                );
                assert!(
                    !diagnostic.detail.contains("CTE")
                        && !diagnostic.detail.contains("common-table"),
                    "{name}: {diagnostic:?}"
                );
            }
        }
    }
}

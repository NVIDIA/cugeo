// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decimal literals cross the program C ABI as their exact unscaled
//! coefficient (`value_bits`, signed 64-bit) with the literal's own
//! precision and scale in the operation's type metadata, never the compared
//! column's. Native builds a `fixed_point_scalar` from exactly these three
//! values (`stage_values.cpp`), so a coefficient emitted at the column's
//! scale, or a scale copied from the column, silently changes a filter.
//! The tier-2 case `nv-mix-tip-band-monthly` checks the same encoding against
//! a reference at SF1.

use cugeo_geometry_execution::{
    data::c_abi::{
        CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL,
        CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
    },
    planning::physical::{
        capability::{CapabilityLimits, ImplementationIdentity},
        lower, PhysicalProgram,
    },
};
use cugeo_geometry_plan::{CanonicalPlan, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = ([
                SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                // SpatialBench v0.1.0 t_tip.
                SqlColumnSchema::new("t_tip", ValueType::decimal(15, 5, false)),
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
                "trip",
                "local:trip",
                "local:trip:rows",
                columns,
                source_types,
            )
        }])
        .unwrap();
    catalog
}

fn lower_sql(sql: &str) -> (CanonicalPlan, PhysicalProgram) {
    let compiled = match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        CompileOutcome::NeedsBindings(error) | CompileOutcome::Invalid(error) => {
            panic!("decimal filter must compile: {error:?}")
        }
    };
    let implementation = ImplementationIdentity::try_new(
        "decimal-literal-test",
        "exact-contracts",
        1,
        "44".repeat(32),
        "metadata-only-v1",
        [(
            compiled.plan.semantic_profile(),
            compiled.plan.semantic_profile_digest(),
        )],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), "45".repeat(32))]),
        CapabilityLimits::default(),
    )
    .unwrap();
    let physical = lower(&compiled.plan, &implementation).expect("decimal filter lowering");
    (compiled.plan, physical)
}

/// `(coefficient, precision, scale)` of every Decimal literal operation.
fn decimal_literals(sql: &str) -> Vec<(i64, i32, i32)> {
    let (plan, physical) = lower_sql(sql);
    let owned = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [7; 32] },
    )
    .expect("decimal literals must cross the program C ABI");
    let mut literals = owned
        .operations()
        .iter()
        .filter(|operation| operation.semantic_kind == CUGEO_GEOMETRY_CUDF_SEMANTIC_LITERAL)
        .map(|operation| {
            assert_eq!(operation.logical_type, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL);
            assert_eq!(operation.value_valid, 1);
            assert_eq!(operation.nullable, 0);
            (
                operation.value_bits as i64,
                operation.decimal_precision,
                operation.decimal_scale,
            )
        })
        .collect::<Vec<_>>();
    literals.sort_unstable();
    literals
}

#[test]
fn decimal_literals_carry_their_own_coefficient_precision_and_scale() {
    // Scale 6 and scale 1 literals against a Decimal(15,5) column, one of
    // them negative, and a scale-5 literal matching the column.
    let literals = decimal_literals(
        "SELECT t.t_tripkey FROM trip t \
         WHERE t.t_tip > 0.000015 AND t.t_tip > -12.5 AND t.t_tip < 123.45678",
    );
    assert_eq!(
        literals,
        [
            // -12.5: coefficient -125 as two's-complement value bits.
            (-125, 3, 1),
            // 0.000015: not 1 or 2 (rounded to the column's scale 5).
            (15, 6, 6),
            (12_345_678, 8, 5),
        ]
    );
}

#[test]
fn decimal_band_literals_match_the_tier2_case() {
    // tools/spatialbench_generalization/cases/novel-mixed/nv-mix-tip-band-monthly.
    assert_eq!(
        decimal_literals(
            "SELECT t.t_tripkey FROM trip t WHERE t.t_tip > 0.000015 AND t.t_tip < 0.000035"
        ),
        [(15, 6, 6), (35, 6, 6)]
    );
}

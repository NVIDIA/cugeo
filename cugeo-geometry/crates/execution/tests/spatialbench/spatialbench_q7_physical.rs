// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::c_abi::CugeoGeometryCudfDigest256,
    planning::physical::{
        capability::{CapabilityLimits, ImplementationIdentity, NullContract, OperatorContract},
        contract::{derive_required_capabilities, ContractTarget},
        ir::PhysicalLimits,
        lower,
    },
};
use cugeo_geometry_plan::{catalog::Operation, DataType, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const Q7: &str = include_str!("../fixtures/spatialbench-q7/q7.sql");
const RENAMED_Q7: &str = r#"
WITH route_metrics AS (
   SELECT
       r.observed_m AS meter_reading,
       ST_Length(
               ST_MakeLine(
                       ST_GeomFromWKB(r.destination_blob),
                       ST_GeomFromWKB(r.origin_blob)
               )
       ) / 0.000009 AS direct_m,
       r.ride_identifier AS journey_id
   FROM journey r
)
SELECT
   m.direct_m,
   m.journey_id,
   m.meter_reading,
   m.meter_reading / NULLIF(m.direct_m, 0) AS stretch
FROM route_metrics m
ORDER BY stretch DESC NULLS LAST, meter_reading DESC, journey_id ASC
LIMIT 100
"#;

fn canonical_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = ([
                SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
                SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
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

fn renamed_catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = ([
                SqlColumnSchema::new("destination_blob", ValueType::binary(true)),
                SqlColumnSchema::new("observed_m", ValueType::decimal(15, 5, true)),
                SqlColumnSchema::new("ride_identifier", ValueType::int64(true)),
                SqlColumnSchema::new("origin_blob", ValueType::binary(true)),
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
                "journey",
                "local:journey",
                "local:journey:rows",
                columns,
                source_types,
            )
        }])
        .unwrap();
    catalog
}

fn implementation_for(plan: &cugeo_geometry_plan::CanonicalPlan) -> ImplementationIdentity {
    let limits = CapabilityLimits::default();
    ImplementationIdentity::try_new(
        "q7-fixture",
        "physical-contracts",
        1,
        "81".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), "82".repeat(32))]),
        limits,
    )
    .unwrap()
}

#[test]
fn required_canonical_q7_derives_exact_capabilities_and_crosses_the_rust_c_abi_boundary() {
    let catalog = canonical_catalog();
    let compiled = match compile(Q7, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q7 must compile: {other:?}"),
    };
    let required = derive_required_capabilities(
        &compiled.plan,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();

    let scalars = required
        .requirements()
        .iter()
        .filter_map(|requirement| match requirement.contract().operation() {
            OperatorContract::ScalarCall {
                operation,
                overload,
                ..
            } => Some((
                operation.operation(),
                overload.as_str(),
                requirement.contract().inputs(),
                requirement.contract().outputs(),
                requirement.contract().nulls(),
            )),
            _ => None,
        })
        .collect::<Vec<_>>();

    assert!(scalars
        .iter()
        .any(|(operation, overload, inputs, outputs, nulls)| {
            *operation == Operation::MakeLine
                && *overload == "point_point"
                && inputs.len() == 2
                && matches!(outputs[0].value_type().data, DataType::Geometry(_))
                && *nulls == NullContract::CanonicalStrict
        }));
    assert!(scalars
        .iter()
        .any(|(operation, overload, inputs, outputs, nulls)| {
            *operation == Operation::Length
                && *overload == "geometry"
                && inputs.len() == 1
                && outputs[0].value_type() == &ValueType::float64(false)
                && *nulls == NullContract::CanonicalStrict
        }));
    assert!(scalars
        .iter()
        .any(|(operation, overload, inputs, outputs, nulls)| {
            *operation == Operation::NullIf
                && *overload == "float64_equality"
                && inputs.len() == 2
                && outputs[0].value_type() == &ValueType::float64(true)
                && *nulls == NullContract::SqlThreeValued
        }));
    assert_eq!(
        scalars
            .iter()
            .filter(|(operation, ..)| *operation == Operation::Divide)
            .map(|(_, overload, ..)| *overload)
            .collect::<Vec<_>>(),
        ["float64_nonzero_literal", "float64_nullif_zero"]
    );
    assert!(scalars
        .iter()
        .any(|(operation, _, inputs, outputs, nulls)| {
            *operation == Operation::ToFloat64
                && inputs[0].value_type().data
                    == (DataType::Decimal {
                        precision: 15,
                        scale: 5,
                    })
                && outputs[0].value_type() == &ValueType::float64(false)
                && *nulls == NullContract::CanonicalStrict
        }));

    let implementation = implementation_for(&compiled.plan);
    let physical = lower(&compiled.plan, &implementation).unwrap();
    physical.verify(&compiled.plan).unwrap();
    let descriptor = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &compiled.plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [0x71; 32] },
    )
    .expect("the exact required-field Q7 descriptor must pass every Rust C-ABI cross-contract");
    assert_eq!(
        descriptor.operations().len(),
        physical.selected_capabilities().len()
    );
}

#[test]
fn fully_nullable_renamed_q7_lowers_and_crosses_the_rust_c_abi_boundary() {
    let catalog = renamed_catalog();
    let compiled = match compile(RENAMED_Q7, &catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("renamed Q7 must compile: {other:?}"),
    };
    assert_eq!(
        compiled
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::float64(true),
            ValueType::int64(true),
            ValueType::decimal(15, 5, true),
            ValueType::float64(true),
        ]
    );
    let implementation = implementation_for(&compiled.plan);
    let physical = lower(&compiled.plan, &implementation).unwrap();
    physical.verify(&compiled.plan).unwrap();
    cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &compiled.plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [0x72; 32] },
    )
    .expect("the fully nullable renamed Q7 descriptor must pass every Rust C-ABI cross-contract");
}

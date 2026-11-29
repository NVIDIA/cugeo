// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::data::c_abi::{
    CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_OP_LIMIT, CUGEO_GEOMETRY_CUDF_OP_SCALARIZE,
};
use cugeo_geometry_execution::planning::physical::{
    capability::{
        CapabilityLimits, ImplementationIdentity, NullContract, OperatorContract,
        RowIdentityContract,
    },
    contract::{derive_required_capabilities, ContractTarget},
    ir::{PhysicalLimits, PhysicalOperation},
    lower,
};
use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const SQL: &str = r#"
-- Q2: Count trips starting within Coconino County (Arizona) zone
SELECT COUNT(*) AS trip_count_in_coconino_county
FROM trip t
WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Coconino County' LIMIT 1))
               "#;

fn relation(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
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
            relation(
                "trip",
                [SqlColumnSchema::new(
                    "t_pickuploc",
                    ValueType::binary(false),
                )],
            ),
            relation(
                "zone",
                [
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn implementation_for(plan: &cugeo_geometry_plan::CanonicalPlan) -> ImplementationIdentity {
    let limits = CapabilityLimits::default();
    ImplementationIdentity::try_new(
        "q2-fixture",
        "physical-contracts",
        1,
        "11".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), "22".repeat(32))]),
        limits,
    )
    .unwrap()
}

#[test]
fn exact_q2_has_complete_limit_scalarize_physical_semantics() {
    let CompileOutcome::Compiled(compiled) = compile(SQL, &catalog(), &SqlLimits::default()) else {
        panic!("exact SpatialBench Q2 must compile to canonical authority")
    };
    let required = derive_required_capabilities(
        &compiled.plan,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();

    let limit = required
        .requirements()
        .iter()
        .find(|requirement| {
            matches!(
                requirement.contract().operation(),
                OperatorContract::Limit { count: 1 }
            )
        })
        .expect("Q2 standalone LIMIT 1 contract");
    assert_eq!(limit.contract().nulls(), NullContract::PreservesValidity);
    assert_eq!(
        limit.contract().row_identity(),
        RowIdentityContract::PreserveInput
    );

    let scalarize = required
        .requirements()
        .iter()
        .find(|requirement| {
            matches!(
                requirement.contract().operation(),
                OperatorContract::Scalarize
            )
        })
        .expect("Q2 scalar-subquery cardinality contract");
    assert_eq!(
        scalarize.contract().nulls(),
        NullContract::ScalarizeEmptyToNull
    );
    assert_eq!(
        scalarize.contract().row_identity(),
        RowIdentityContract::Scalarize
    );
    assert_eq!(scalarize.contract().inputs().len(), 1);
    assert_eq!(scalarize.contract().outputs().len(), 1);
    assert!(scalarize.contract().outputs()[0].value_type().nullable);

    let implementation = implementation_for(&compiled.plan);
    let physical = lower(&compiled.plan, &implementation).expect("Q2 physical lowering");
    assert!(physical.graph().stages().iter().any(|stage| {
        matches!(
            stage.operations(),
            [PhysicalOperation::Limit { count: 1, .. }]
        )
    }));
    assert!(physical
        .graph()
        .stages()
        .iter()
        .any(|stage| { matches!(stage.operations(), [PhysicalOperation::Scalarize { .. }]) }));
    physical.verify(&compiled.plan).unwrap();

    let descriptor = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &compiled.plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [1; 32] },
    )
    .expect("Q2 has a complete native descriptor vocabulary");
    let operations = unsafe {
        std::slice::from_raw_parts(
            descriptor.descriptor().operations,
            descriptor.descriptor().operation_count as usize,
        )
    };
    assert!(operations
        .iter()
        .any(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LIMIT));
    assert!(operations
        .iter()
        .any(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALARIZE));
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::planning::physical::{
    capability::{CapabilityLimits, ImplementationIdentity, NullContract, OperatorContract},
    contract::{derive_required_capabilities, ContractTarget, RequiredCapabilitySet},
    ir::PhysicalLimits,
    lower,
};
use cugeo_geometry_plan::{catalog::Operation, DataType, NullPlacement, SortDirection, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

type ScalarSignature = (
    Operation,
    String,
    Vec<ValueType>,
    Vec<ValueType>,
    NullContract,
);

const Q9: &str = include_str!("../fixtures/spatialbench-q9/q9.sql");
const RENAMED_Q9: &str = r#"
WITH left_shapes AS (
 SELECT shape_key AS lhs_id, ST_GeomFromWKB(shape_blob) AS lhs_geom FROM structure
),
right_shapes AS (
 SELECT shape_key AS rhs_id, ST_GeomFromWKB(shape_blob) AS rhs_geom FROM structure
),
candidate_overlaps AS (
 SELECT l.lhs_id AS first_key, r.rhs_id AS second_key,
        ST_Area(l.lhs_geom) AS lhs_area, ST_Area(r.rhs_geom) AS rhs_area,
        ST_Area(ST_Intersection(l.lhs_geom, r.rhs_geom)) AS shared_area
 FROM left_shapes l JOIN right_shapes r
 ON l.lhs_id < r.rhs_id AND ST_Intersects(l.lhs_geom, r.rhs_geom)
)
SELECT first_key, second_key, lhs_area, rhs_area, shared_area,
 CASE WHEN shared_area = 0 THEN 0.0
      WHEN (lhs_area + rhs_area - shared_area) = 0 THEN 1.0
      ELSE shared_area / (lhs_area + rhs_area - shared_area) END AS overlap_ratio
FROM candidate_overlaps
ORDER BY overlap_ratio DESC, first_key ASC, second_key ASC
LIMIT 100
"#;

fn catalog(name: &str, key: &str, boundary: &str) -> SqlCatalog {
    catalog_with_nullability(name, key, boundary, true)
}

fn catalog_with_nullability(name: &str, key: &str, boundary: &str, nullable: bool) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([{
            let columns: Vec<_> = ([
                SqlColumnSchema::new(key, ValueType::int64(nullable)),
                SqlColumnSchema::new(boundary, ValueType::binary(nullable)),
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
                name,
                format!("local:{name}"),
                format!("local:{name}:rows"),
                columns,
                source_types,
            )
        }])
        .unwrap();
    catalog
}

#[test]
fn nonnull_q9_derives_and_lowers_the_proven_guarded_case_contract() {
    let catalog = catalog_with_nullability("building", "b_buildingkey", "b_boundary", false);
    let (plan, required) = required(Q9, &catalog);
    let cases = scalar_signature(&required)
        .into_iter()
        .filter(|candidate| candidate.0 == Operation::CaseWhen)
        .collect::<Vec<_>>();
    assert_eq!(cases.len(), 2);
    assert_eq!(
        cases
            .iter()
            .filter(|candidate| candidate.1 == "searched_float64_guarded_nonnull")
            .count(),
        1
    );
    let guarded = cases
        .iter()
        .find(|candidate| candidate.1 == "searched_float64_guarded_nonnull")
        .unwrap();
    assert_eq!(
        guarded.2,
        [
            ValueType::boolean(false),
            ValueType::float64(false),
            ValueType::float64(true),
        ]
    );
    assert!(cases
        .iter()
        .all(|candidate| candidate.3 == [ValueType::float64(false)]));

    let implementation = implementation_for(&plan);
    let physical = lower(&plan, &implementation).unwrap();
    physical.verify(&plan).unwrap();
}

fn required(
    sql: &str,
    catalog: &SqlCatalog,
) -> (cugeo_geometry_plan::CanonicalPlan, RequiredCapabilitySet) {
    let compiled = match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q9 must compile before physical derivation: {other:?}"),
    };
    let required = derive_required_capabilities(
        &compiled.plan,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();
    (compiled.plan, required)
}

fn implementation_for(plan: &cugeo_geometry_plan::CanonicalPlan) -> ImplementationIdentity {
    let limits = CapabilityLimits::default();
    ImplementationIdentity::try_new(
        "q9-fixture",
        "physical-contracts",
        1,
        "91".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("spatialbench_q9_physical.rs".into(), "92".repeat(32))]),
        limits,
    )
    .unwrap()
}

fn scalar_signature(required: &RequiredCapabilitySet) -> Vec<ScalarSignature> {
    required
        .requirements()
        .iter()
        .filter_map(|requirement| match requirement.contract().operation() {
            OperatorContract::ScalarCall {
                operation,
                overload,
                ..
            } => Some((
                operation.operation(),
                overload.clone(),
                requirement
                    .contract()
                    .inputs()
                    .iter()
                    .map(|value| value.value_type().clone())
                    .collect(),
                requirement
                    .contract()
                    .outputs()
                    .iter()
                    .map(|value| value.value_type().clone())
                    .collect(),
                requirement.contract().nulls(),
            )),
            _ => None,
        })
        .collect()
}

#[test]
fn canonical_q9_derives_exact_scalar_and_top_k_capabilities() {
    let catalog = catalog("building", "b_buildingkey", "b_boundary");
    let (plan, required) = required(Q9, &catalog);
    let scalars = scalar_signature(&required);

    for (operation, overload, nulls) in [
        (Operation::LessThan, "int64", NullContract::CanonicalStrict),
        (
            Operation::Intersection,
            "geometry_geometry",
            NullContract::CanonicalStrict,
        ),
        (Operation::Area, "geometry", NullContract::CanonicalStrict),
        (Operation::Add, "float64", NullContract::CanonicalStrict),
        (
            Operation::Subtract,
            "float64",
            NullContract::CanonicalStrict,
        ),
        (
            Operation::CaseWhen,
            "searched_float64",
            NullContract::SqlThreeValued,
        ),
    ] {
        assert!(
            scalars.iter().any(|candidate| candidate.0 == operation
                && candidate.1 == overload
                && candidate.4 == nulls),
            "missing exact {operation:?}/{overload} physical contract"
        );
    }
    let intersection = scalars
        .iter()
        .find(|candidate| candidate.0 == Operation::Intersection)
        .unwrap();
    assert_eq!(intersection.2.len(), 2);
    assert!(intersection
        .2
        .iter()
        .all(|value| matches!(value.data, DataType::Geometry(_))));
    assert!(matches!(intersection.3[0].data, DataType::Geometry(_)));

    let cases = scalars
        .iter()
        .filter(|candidate| candidate.0 == Operation::CaseWhen)
        .collect::<Vec<_>>();
    assert_eq!(cases.len(), 2);
    assert!(cases.iter().all(|case| {
        case.2.len() == 3
            && case.2[0].data == DataType::Boolean
            && case.2[1..]
                .iter()
                .all(|value| value.data == DataType::Float64)
            && case.3 == [ValueType::float64(true)]
    }));

    let top_k = required
        .requirements()
        .iter()
        .find_map(|requirement| match requirement.contract().operation() {
            OperatorContract::TopK {
                directions,
                nulls,
                limit,
            } => Some((directions, nulls, *limit)),
            _ => None,
        })
        .unwrap();
    assert_eq!(top_k.2, 100);
    assert_eq!(
        top_k.0.as_slice(),
        [
            SortDirection::Descending,
            SortDirection::Ascending,
            SortDirection::Ascending,
        ]
    );
    assert_eq!(
        top_k.1.as_slice(),
        [
            NullPlacement::First,
            NullPlacement::Last,
            NullPlacement::Last,
        ]
    );

    let implementation = implementation_for(&plan);
    let physical = lower(&plan, &implementation).unwrap();
    physical.verify(&plan).unwrap();
    assert_eq!(
        physical.selected_capabilities().len(),
        required.requirements().len()
    );
}

#[test]
fn renamed_q9_derives_the_same_reusable_scalar_contracts() {
    let (_, canonical) = required(Q9, &catalog("building", "b_buildingkey", "b_boundary"));
    let (_, renamed) = required(RENAMED_Q9, &catalog("structure", "shape_key", "shape_blob"));
    assert_eq!(scalar_signature(&canonical), scalar_signature(&renamed));
}

#[test]
fn hostile_q9_order_priority_and_limit_mutations_change_physical_contracts() {
    let catalog = catalog("building", "b_buildingkey", "b_boundary");
    let (_, canonical) = required(Q9, &catalog);
    let canonical_json = serde_json::to_value(&canonical).unwrap();
    for sql in [
        Q9.replace(
            "ON b1.id < b2.id\n                          AND ST_Intersects(b1.geom, b2.geom)",
            "ON ST_Intersects(b1.geom, b2.geom)\n                          AND b1.id < b2.id",
        ),
        Q9.replace(
            "WHEN overlap_area = 0 THEN 0.0\n       WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0",
            "WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0\n       WHEN overlap_area = 0 THEN 0.0",
        ),
        Q9.replace(
            "ORDER BY iou DESC, building_1 ASC, building_2 ASC",
            "ORDER BY building_1 ASC, iou DESC, building_2 ASC",
        ),
        Q9.replace("LIMIT 100", "LIMIT 99"),
    ] {
        let (_, mutation) = required(&sql, &catalog);
        assert_ne!(serde_json::to_value(mutation).unwrap(), canonical_json);
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::c_abi::{
        CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW,
        CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8, CUGEO_GEOMETRY_CUDF_JOIN_INNER,
        CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR, CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE,
        CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN, CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE,
        CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN, CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE,
        CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
    },
    planning::physical::{
        capability::{
            capability_schema_digest, AggregateContract, AverageOverflowContract,
            AverageRoundingContract, CapabilityLimits, ImplementationIdentity, NullContract,
            OperatorContract, RowIdentityContract,
        },
        contract::{derive_required_capabilities, ContractTarget, RequiredCapabilitySet},
        ir::{OrderingContract, PhysicalAggregateKind, PhysicalLimits, PhysicalOperation},
        lower,
    },
};
use cugeo_geometry_plan::{catalog::Operation, DataType, KnnDistanceMode, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const Q12: &str = include_str!("../fixtures/spatialbench-q12/q12.sql");
const RENAMED_Q12: &str = r#"
WITH journeys AS (
  SELECT journey_id, ST_GeomFromWKB(origin_wkb) AS query_geom FROM ride_log
), regions AS (
  SELECT ST_GeomFromWKB(area_wkb) AS target_geom FROM region_dim
), nearest AS (
  SELECT j.journey_id, ST_Distance(j.query_geom, r.target_geom) AS separation
  FROM journeys j JOIN regions r ON ST_KNN(j.query_geom, r.target_geom, 5, FALSE)
)
SELECT journey_id, AVG(separation) AS mean_separation
FROM nearest GROUP BY journey_id
ORDER BY mean_separation DESC, journey_id ASC LIMIT 100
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

fn catalog(trip: &str, building: &str, renamed: bool) -> SqlCatalog {
    let (key, pickup, boundary) = if renamed {
        ("journey_id", "origin_wkb", "area_wkb")
    } else {
        ("t_tripkey", "t_pickuploc", "b_boundary")
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                trip,
                [
                    SqlColumnSchema::new(key, ValueType::int64(false)),
                    SqlColumnSchema::new(pickup, ValueType::binary(true)),
                ],
            ),
            relation(
                building,
                [SqlColumnSchema::new(boundary, ValueType::binary(true))],
            ),
        ])
        .unwrap();
    catalog
}

fn required(
    sql: &str,
    catalog: &SqlCatalog,
) -> (cugeo_geometry_plan::CanonicalPlan, RequiredCapabilitySet) {
    let compiled = match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q12 must compile before physical derivation: {other:?}"),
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
        "q12-fixture",
        "metadata-only-contracts",
        1,
        "61".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("spatialbench_q12_physical.rs".into(), "62".repeat(32))]),
        limits,
    )
    .unwrap()
}

fn reusable_contracts(required: &RequiredCapabilitySet) -> Vec<String> {
    required
        .requirements()
        .iter()
        .filter(|requirement| match requirement.contract().operation() {
            OperatorContract::KnnJoin { .. }
            | OperatorContract::Aggregate { .. }
            | OperatorContract::TopK { .. } => true,
            OperatorContract::ScalarCall { operation, .. } => {
                operation.operation() == Operation::Distance
            }
            _ => false,
        })
        .map(|requirement| serde_json::to_string(requirement.contract()).unwrap())
        .collect()
}

#[test]
fn q12_derives_distinct_exact_knn_and_float_average_contracts() {
    let (plan, required) = required(Q12, &catalog("trip", "building", false));
    let knn = required
        .requirements()
        .iter()
        .find(|requirement| {
            matches!(
                requirement.contract().operation(),
                OperatorContract::KnnJoin { .. }
            )
        })
        .unwrap();
    assert!(matches!(
        knn.contract().operation(),
        OperatorContract::KnnJoin {
            selection: cugeo_geometry_plan::KnnSelection::FixedK(5),
            distance: KnnDistanceMode::Planar,
            stable_target_row_ties: true,
            preserves_target_duplicates: true,
        }
    ));
    assert_eq!(knn.contract().nulls(), NullContract::KnnSkipsNullAndEmpty);
    assert_eq!(
        knn.contract().output_ordering(),
        OrderingContract::CanonicalPairOrder
    );
    assert_eq!(
        knn.contract().row_identity(),
        RowIdentityContract::Join {
            null_extension:
                cugeo_geometry_execution::planning::physical::capability::JoinNullExtensionContract::None,
        }
    );
    assert_eq!(
        knn.contract().inputs().len(),
        knn.contract().outputs().len() + 2
    );
    assert_eq!(
        &knn.contract().inputs()[..knn.contract().outputs().len()],
        knn.contract().outputs()
    );

    let average = required
        .requirements()
        .iter()
        .find_map(|requirement| match requirement.contract().operation() {
            OperatorContract::Aggregate { aggregates } => aggregates.iter().find_map(|aggregate| {
                let AggregateContract::Average { contract } = aggregate else {
                    return None;
                };
                Some(contract)
            }),
            _ => None,
        })
        .unwrap();
    assert_eq!(average.argument_type.data, DataType::Float64);
    assert_eq!(average.result_type, ValueType::float64(true));
    assert!(average.ignores_nulls);
    assert!(average.result_nullable);
    assert_eq!(average.rounding, AverageRoundingContract::Float8Tolerance);
    assert_eq!(
        average.overflow,
        AverageOverflowContract::PostgreSqlFloat8FiniteOverflow
    );
    average.validate().unwrap();

    let distance = required.requirements().iter().find(|requirement| {
        matches!(
            requirement.contract().operation(),
            OperatorContract::ScalarCall { operation, overload, .. }
                if operation.operation() == Operation::Distance && overload == "geometry_geometry"
        )
    });
    assert!(distance.is_some());

    let implementation = implementation_for(&plan);
    let physical = lower(&plan, &implementation).unwrap();
    physical.verify(&plan).unwrap();
    let operations = physical
        .graph()
        .stages()
        .iter()
        .flat_map(|stage| stage.operations())
        .collect::<Vec<_>>();
    assert!(operations.iter().any(|operation| matches!(
        operation,
        PhysicalOperation::KnnJoin {
            selection: cugeo_geometry_plan::KnnSelection::FixedK(5),
            distance: KnnDistanceMode::Planar,
            ..
        }
    )));
    let aggregates = operations
        .iter()
        .find_map(|operation| match operation {
            PhysicalOperation::Aggregate { aggregates, .. } => Some(aggregates),
            _ => None,
        })
        .unwrap();
    assert_eq!(aggregates.len(), 1);
    assert_eq!(aggregates[0].kind(), PhysicalAggregateKind::Average);
    assert_eq!(
        aggregates[0].argument_type(),
        Some(&ValueType::float64(true))
    );
}

#[test]
fn q12_native_descriptor_represents_exact_knn_and_float_average() {
    let (plan, _) = required(Q12, &catalog("trip", "building", false));
    let implementation = implementation_for(&plan);
    let physical = lower(&plan, &implementation).unwrap();
    // The one-operation-per-stage description Select regroups into the
    // KNN_JOIN stage program.
    let descriptor =
        cugeo_geometry_execution::data::c_abi::CugeoGeometryCudfLoweredProgram::describe(
            &physical,
            &plan,
            CugeoGeometryCudfDigest256 { bytes: [7; 32] },
        )
        .unwrap();
    let knn = descriptor
        .operations()
        .iter()
        .find(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN)
        .expect("serialized KNN operation");
    let references = &descriptor.references()
        [knn.reference_offset as usize..(knn.reference_offset + knn.reference_count) as usize];
    assert_eq!(references.len(), 2);
    assert!(references.iter().all(|reference| reference.kind
        == CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE
        && reference.auxiliary == 0));
    let records = &descriptor.semantics()
        [knn.semantic_offset as usize..(knn.semantic_offset + knn.semantic_count) as usize];
    let knn_record = records
        .iter()
        .find(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN)
        .expect("KNN semantic record");
    assert_eq!(knn_record.tag, CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR);
    assert_eq!(knn_record.arguments[0], 5);
    assert_eq!(
        knn_record.arguments[1],
        u64::from(CUGEO_GEOMETRY_CUDF_JOIN_INNER)
    );
    assert_eq!(
        knn_record.arguments[2],
        CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE
    );
    assert_eq!(&knn_record.arguments[3..5], &[1, 1]);
    let average = descriptor
        .semantics()
        .iter()
        .find(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE)
        .expect("Float64 average semantic record");
    assert_eq!(
        average.arguments[1],
        u64::from(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)
    );
    assert_eq!(
        average.arguments[2],
        u64::from(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)
    );
    assert_eq!(
        average.arguments[3],
        CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8
    );
    assert_eq!(
        average.arguments[4],
        CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW
    );
    assert!(!capability_schema_digest().is_missing());
}

#[test]
fn renamed_q12_reuses_the_same_physical_contracts() {
    let (_, canonical) = required(Q12, &catalog("trip", "building", false));
    let (_, renamed) = required(RENAMED_Q12, &catalog("ride_log", "region_dim", true));
    assert_eq!(reusable_contracts(&canonical), reusable_contracts(&renamed));
}

#[test]
fn standalone_float_average_uses_the_same_generic_descriptor_record() {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([relation(
            "measurements",
            [
                SqlColumnSchema::new("group_id", ValueType::int64(false)),
                SqlColumnSchema::new("value", ValueType::float64(true)),
            ],
        )])
        .unwrap();
    let (plan, _) = required(
        "SELECT group_id, AVG(value) FROM measurements GROUP BY group_id",
        &catalog,
    );
    let implementation = implementation_for(&plan);
    let physical = lower(&plan, &implementation).unwrap();
    physical.verify(&plan).unwrap();
    let descriptor = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [7; 32] },
    )
    .unwrap();
    let average = descriptor
        .semantics()
        .iter()
        .find(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE)
        .expect("Float64 average semantic record");
    assert_eq!(
        average.arguments[1],
        u64::from(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)
    );
    assert_eq!(
        average.arguments[2],
        u64::from(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)
    );
    assert_eq!(
        average.arguments[3],
        CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8
    );
    assert_eq!(
        average.arguments[4],
        CUGEO_GEOMETRY_CUDF_AVERAGE_POSTGRES_FLOAT8_FINITE_OVERFLOW
    );
}

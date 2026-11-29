// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::c_abi::{
        validate_program_metadata, CugeoGeometryCudfDigest256, CugeoGeometryCudfOwnedProgramDesc,
        CugeoGeometryCudfProgramMetadata, CugeoGeometryCudfSemanticRecord,
        CugeoGeometryCudfStatusCode, CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY,
        CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY,
        CUGEO_GEOMETRY_CUDF_REF_AGGREGATE, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
    },
    planning::physical::{
        capability::{
            AggregateContract, CapabilityLimits, ImplementationIdentity, OperatorContract,
        },
        contract::{derive_required_capabilities, ContractTarget, RequiredCapabilitySet},
        ir::{PhysicalAggregateKind, PhysicalLimits, PhysicalOperation},
        lower,
    },
};
use cugeo_geometry_plan::{
    catalog::Operation, DataType, NullPlacement, SortDirection, TimeUnit, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const Q5: &str = include_str!("../fixtures/spatialbench-q5/q5.sql");
const RENAMED_Q5: &str = r#"
SELECT
   a.account_id, a.display_label AS label,
   DATE_TRUNC('month', r.started_at) AS month_bucket,
   ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(r.finish_blob))))) AS spread,
   COUNT(*) AS event_total
FROM ride_log r JOIN account_dim a ON r.account_ref = a.account_id
GROUP BY a.account_id, a.display_label, month_bucket
HAVING event_total > 5
ORDER BY spread DESC, a.account_id ASC, month_bucket ASC
LIMIT 100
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

fn catalog(trip: &str, customer: &str, renamed: bool) -> SqlCatalog {
    let (pickup, dropoff, customer_ref, customer_key, customer_name) = if renamed {
        (
            "started_at",
            "finish_blob",
            "account_ref",
            "account_id",
            "display_label",
        )
    } else {
        (
            "t_pickuptime",
            "t_dropoffloc",
            "t_custkey",
            "c_custkey",
            "c_name",
        )
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                trip,
                [
                    SqlColumnSchema::new(customer_ref, ValueType::int64(true)),
                    SqlColumnSchema::new(pickup, ValueType::timestamp(TimeUnit::Millisecond, true)),
                    SqlColumnSchema::new(dropoff, ValueType::binary(true)),
                ],
            ),
            relation(
                customer,
                [
                    SqlColumnSchema::new(customer_key, ValueType::int64(false)),
                    SqlColumnSchema::new(customer_name, ValueType::text(true)),
                ],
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
        other => panic!("Q5 must compile before physical derivation: {other:?}"),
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
        "q5-fixture",
        "physical-contracts",
        1,
        "51".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("spatialbench_q5_physical.rs".into(), "52".repeat(32))]),
        limits,
    )
    .unwrap()
}

fn reusable_contracts(required: &RequiredCapabilitySet) -> Vec<String> {
    required
        .requirements()
        .iter()
        .filter(|requirement| match requirement.contract().operation() {
            OperatorContract::Aggregate { .. } => true,
            OperatorContract::ScalarCall { operation, .. } => matches!(
                operation.operation(),
                Operation::ConvexHull | Operation::Area | Operation::LessThan | Operation::ToInt64
            ),
            _ => false,
        })
        .map(|requirement| serde_json::to_string(requirement.contract()).unwrap())
        .collect()
}

fn validate_with_semantics(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    semantics: &[CugeoGeometryCudfSemanticRecord],
    semantic_text0: &[&[u8]],
    semantic_text1: &[&[u8]],
) -> Result<(), cugeo_geometry_execution::data::c_abi::CAbiError> {
    let field_names = owned.field_name_bytes();
    let semantic_names = owned.operation_name_bytes();
    let semantic_details = owned.operation_detail_bytes();
    let mut descriptor = owned.descriptor();
    descriptor.semantics = semantics.as_ptr();
    validate_program_metadata(
        &descriptor,
        CugeoGeometryCudfProgramMetadata {
            stages: owned.stages(),
            stage_inputs: owned.stage_inputs(),
            boundaries: owned.boundaries(),
            fields: owned.fields(),
            field_names: &field_names,
            operations: owned.operations(),
            references: owned.references(),
            semantic_names: &semantic_names,
            semantic_details: &semantic_details,
            semantics,
            semantic_text0,
            semantic_text1,
            demands: owned.demands(),
        },
    )
}

#[test]
fn canonical_q5_derives_and_lowers_exact_geometry_collect_contract() {
    let catalog = catalog("trip", "customer", false);
    let (plan, required) = required(Q5, &catalog);

    let aggregate = required
        .requirements()
        .iter()
        .find_map(|requirement| match requirement.contract().operation() {
            OperatorContract::Aggregate { aggregates } => Some(aggregates),
            _ => None,
        })
        .unwrap();
    assert_eq!(aggregate.len(), 2);
    let AggregateContract::CollectGeometry { contract } = &aggregate[0] else {
        panic!("Q5 first aggregate must be generic geometry collection")
    };
    assert!(contract.ignores_nulls);
    assert!(contract.preserves_duplicates);
    assert!(contract.preserves_input_geometries);
    assert!(contract.result_nullable);
    assert!(matches!(contract.argument_type.data, DataType::Geometry(_)));
    assert!(matches!(contract.result_type.data, DataType::Geometry(_)));
    let mut flattening_near_miss = contract.clone();
    flattening_near_miss.preserves_input_geometries = false;
    assert!(flattening_near_miss.validate().is_err());
    assert!(matches!(aggregate[1], AggregateContract::Count { .. }));

    for (operation, overload) in [
        (Operation::ConvexHull, "planar_geometry"),
        (Operation::Area, "geometry"),
        (Operation::LessThan, "int64"),
        (Operation::ToInt64, "integer_to_int64"),
    ] {
        assert!(required.requirements().iter().any(|requirement| {
            matches!(
                requirement.contract().operation(),
                OperatorContract::ScalarCall {
                    operation: candidate,
                    overload: candidate_overload,
                    ..
                } if candidate.operation() == operation && candidate_overload == overload
            )
        }));
    }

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
    let native = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [0x51; 32] },
    )
    .expect("Q5 CollectGeometry must serialize into the exact descriptor contract");
    let descriptor = native.descriptor();
    assert_eq!(
        descriptor.contract_digest,
        *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(
        descriptor.contract_digest,
        *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(
        descriptor.contract_digest,
        *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(
        descriptor.contract_digest,
        *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );
    assert_eq!(
        descriptor.contract_digest,
        *CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST
    );

    let collect_index = native
        .semantics()
        .iter()
        .position(|record| record.kind == CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY)
        .expect("Q5 descriptor must retain one CollectGeometry record");
    let collect = &native.semantics()[collect_index];
    assert_eq!(collect.tag, 1);
    assert_eq!(
        collect.arguments,
        [
            0,
            u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY),
            u64::from(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY),
            1,
            1,
            1,
            1,
            0,
        ]
    );
    let text0 = native.semantic_text0_bytes();
    let text1 = native.semantic_text1_bytes();
    assert_eq!(text0[collect_index].len(), 64);
    assert_eq!(text1[collect_index].len(), 64);
    assert!(text0[collect_index]
        .iter()
        .chain(text1[collect_index])
        .all(u8::is_ascii_hexdigit));
    assert!(native.references().iter().any(|reference| {
        reference.kind == CUGEO_GEOMETRY_CUDF_REF_AGGREGATE
            && reference.auxiliary == u64::from(CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY)
    }));

    let mut malformed = native.semantics().to_vec();
    malformed[collect_index].arguments[4] = 0;
    let error = validate_with_semantics(&native, &malformed, &text0, &text1).unwrap_err();
    assert_eq!(error.code(), CugeoGeometryCudfStatusCode::InvalidArgument);
    assert_eq!(error.subject(), "semantic record enum");

    let mut wrong_digest = native.semantics().to_vec();
    let mut wrong_text0 = text0.clone();
    let wrong_digest_text = [b'0'; 64];
    wrong_text0[collect_index] = &wrong_digest_text;
    wrong_digest[collect_index].text0.data = wrong_text0[collect_index].as_ptr();
    wrong_digest[collect_index].text0.size = wrong_text0[collect_index].len() as u64;
    let error = validate_with_semantics(&native, &wrong_digest, &wrong_text0, &text1).unwrap_err();
    assert_eq!(error.code(), CugeoGeometryCudfStatusCode::ProgramMismatch);
    assert_eq!(error.subject(), "opcode semantic payload");
    let aggregates = physical
        .graph()
        .stages()
        .iter()
        .flat_map(|stage| stage.operations())
        .find_map(|operation| match operation {
            PhysicalOperation::Aggregate { aggregates, .. } => Some(aggregates),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        aggregates
            .iter()
            .map(|aggregate| aggregate.kind())
            .collect::<Vec<_>>(),
        [
            PhysicalAggregateKind::CollectGeometry,
            PhysicalAggregateKind::CountRows,
        ]
    );
}

#[test]
fn renamed_and_direct_collect_q5_share_physical_contracts() {
    let (_, canonical) = required(Q5, &catalog("trip", "customer", false));
    let (_, renamed) = required(RENAMED_Q5, &catalog("ride_log", "account_dim", true));
    assert_eq!(reusable_contracts(&canonical), reusable_contracts(&renamed));

    let direct = Q5.replace(
        "ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc)))",
        "ST_Collect(ST_GeomFromWKB(t.t_dropoffloc))",
    );
    let (_, direct) = required(&direct, &catalog("trip", "customer", false));
    assert_eq!(reusable_contracts(&canonical), reusable_contracts(&direct));
}

#[test]
fn hostile_having_order_and_limit_mutations_change_q5_physical_contracts() {
    let catalog = catalog("trip", "customer", false);
    let (_, canonical) = required(Q5, &catalog);
    let canonical_json = serde_json::to_value(&canonical).unwrap();
    for sql in [
        Q5.replace("HAVING dropoff_count > 5", "HAVING dropoff_count < 5"),
        Q5.replace(
            "ORDER BY monthly_travel_hull_area DESC, c.c_custkey ASC, pickup_month ASC",
            "ORDER BY monthly_travel_hull_area ASC, c.c_custkey ASC, pickup_month ASC",
        ),
        Q5.replace("LIMIT 100", "LIMIT 99"),
    ] {
        let (_, mutation) = required(&sql, &catalog);
        assert_ne!(serde_json::to_value(mutation).unwrap(), canonical_json);
    }
}

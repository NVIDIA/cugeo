// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::c_abi::{
        CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
        CUGEO_GEOMETRY_CUDF_TYPE_DURATION, CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
    },
    planning::physical::{
        capability::{
            AggregateContract, AverageOverflowContract, AverageRoundingContract, CapabilityLimits,
            ImplementationIdentity, OperatorContract,
        },
        contract::{derive_required_capabilities, ContractTarget},
        ir::{PhysicalAggregateKind, PhysicalLimits, PhysicalOperation},
        lower,
    },
};
use cugeo_geometry_plan::{TimeUnit, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const Q10: &str = include_str!("../fixtures/spatialbench-q10/q10.sql");
const RENAMED_Q10: &str = r#"
SELECT r.region_id, r.label AS start_region,
       AVG(j.ended_at - j.started_at) AS mean_elapsed,
       AVG(j.length_exact) AS mean_length,
       COUNT(j.journey_id) AS journey_count
FROM region r LEFT JOIN journey j
  ON ST_Within(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromWKB(r.area_wkb))
GROUP BY r.region_id, r.label
ORDER BY mean_elapsed DESC NULLS LAST, r.region_id ASC
LIMIT 100
"#;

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

fn q10_catalog(renamed: bool) -> SqlCatalog {
    let (zone, trip) = if renamed {
        (
            source(
                "region",
                [
                    SqlColumnSchema::new("region_id", ValueType::int64(false)),
                    SqlColumnSchema::new("label", ValueType::text(false)),
                    SqlColumnSchema::new("area_wkb", ValueType::binary(true)),
                ],
            ),
            source(
                "journey",
                [
                    SqlColumnSchema::new("journey_id", ValueType::int64(false)),
                    SqlColumnSchema::new("origin_wkb", ValueType::binary(false)),
                    SqlColumnSchema::new(
                        "started_at",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new(
                        "ended_at",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new("length_exact", ValueType::decimal(15, 5, false)),
                ],
            ),
        )
    } else {
        (
            source(
                "zone",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
            source(
                "trip",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new(
                        "t_dropofftime",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
                ],
            ),
        )
    };
    let mut catalog = SqlCatalog::default();
    catalog.register_relations([zone, trip]).unwrap();
    catalog
}

fn implementation_for(plan: &cugeo_geometry_plan::CanonicalPlan) -> ImplementationIdentity {
    let limits = CapabilityLimits::default();
    ImplementationIdentity::try_new(
        "q10-fixture",
        "physical-contracts",
        1,
        "71".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), "72".repeat(32))]),
        limits,
    )
    .unwrap()
}

fn check_q10(sql: &str, catalog: &SqlCatalog) {
    let compiled = match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q10 must compile: {other:?}"),
    };
    let required = derive_required_capabilities(
        &compiled.plan,
        ContractTarget::default(),
        PhysicalLimits::default(),
        CapabilityLimits::default(),
    )
    .unwrap();
    let aggregate_contract = required
        .requirements()
        .iter()
        .find_map(|requirement| match requirement.contract().operation() {
            OperatorContract::Aggregate { aggregates } => Some(aggregates),
            _ => None,
        })
        .expect("Q10 aggregate contract");
    assert_eq!(aggregate_contract.len(), 3);
    let averages = aggregate_contract
        .iter()
        .filter_map(|aggregate| match aggregate {
            AggregateContract::Average { contract } => Some(contract),
            AggregateContract::Count { .. }
            | AggregateContract::CollectGeometry { .. }
            | AggregateContract::UnionGeometry { .. }
            | AggregateContract::Value { .. } => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(averages.len(), 2);
    assert!(averages.iter().any(|average| {
        average.argument_type == ValueType::duration(TimeUnit::Microsecond, true)
            && average.result_type == ValueType::duration(TimeUnit::Microsecond, true)
            && average.rounding == AverageRoundingContract::PostgreSqlIntervalMicrosecondDivision
            && average.overflow == AverageOverflowContract::ErrorBeforeSignedMicrosecondWrap
    }));
    assert!(averages.iter().any(|average| {
        average.argument_type == ValueType::decimal(15, 5, true)
            && average.result_type == ValueType::numeric(true)
            && average.rounding == AverageRoundingContract::PostgreSqlNumericDivision
            && average.overflow == AverageOverflowContract::PostgreSqlArbitraryPrecisionNumeric
    }));

    let implementation = implementation_for(&compiled.plan);
    let physical = lower(&compiled.plan, &implementation).unwrap();
    physical.verify(&compiled.plan).unwrap();
    let aggregates = physical
        .graph()
        .stages()
        .iter()
        .flat_map(|stage| stage.operations())
        .find_map(|operation| match operation {
            PhysicalOperation::Aggregate { aggregates, .. } => Some(aggregates),
            _ => None,
        })
        .expect("physical Q10 aggregate");
    assert_eq!(
        aggregates
            .iter()
            .map(|aggregate| aggregate.kind())
            .collect::<Vec<_>>(),
        [
            PhysicalAggregateKind::Average,
            PhysicalAggregateKind::Average,
            PhysicalAggregateKind::CountValid,
        ]
    );
    assert_eq!(
        aggregates[0].argument_type(),
        Some(&ValueType::duration(TimeUnit::Microsecond, true))
    );
    assert_eq!(
        aggregates[0].output_type(),
        &ValueType::duration(TimeUnit::Microsecond, true)
    );
    assert_eq!(
        aggregates[1].argument_type(),
        Some(&ValueType::decimal(15, 5, true))
    );
    assert_eq!(aggregates[1].output_type(), &ValueType::numeric(true));

    let owned = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &compiled.plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [0x73; 32] },
    )
    .unwrap();
    assert!(owned.fields().iter().any(|field| {
        field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
            && field.decimal_precision == 15
            && field.decimal_scale == 5
    }));
    assert!(owned.fields().iter().any(|field| field.logical_type
        == CUGEO_GEOMETRY_CUDF_TYPE_DURATION
        && field.time_unit != 0));
    assert!(owned
        .fields()
        .iter()
        .any(|field| field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC));
    assert_eq!(
        physical
            .graph()
            .result()
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::int64(false),
            ValueType::text(false),
            ValueType::duration(TimeUnit::Microsecond, true),
            ValueType::numeric(true),
            ValueType::int64(false),
        ]
    );
}

#[test]
fn canonical_and_renamed_q10_lower_with_exact_average_types() {
    check_q10(Q10, &q10_catalog(false));
    check_q10(RENAMED_Q10, &q10_catalog(true));
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::c_abi::{
        CugeoGeometryCudfDigest256, CUGEO_GEOMETRY_CUDF_NULLS_FIRST,
        CUGEO_GEOMETRY_CUDF_NULLS_LAST, CUGEO_GEOMETRY_CUDF_OP_SORT,
        CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE, CUGEO_GEOMETRY_CUDF_SORT_ASCENDING,
        CUGEO_GEOMETRY_CUDF_SORT_DESCENDING,
    },
    planning::physical::{
        capability::{CapabilityLimits, ImplementationIdentity},
        ir::{PhysicalOpKind, PhysicalOperation},
        lower, PhysicalProgram,
    },
};
use cugeo_geometry_plan::{BoundRelationKind, BoundRoot, DataType, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const Q4: &str = include_str!("../fixtures/spatialbench-q4/q4.sql");
const RENAMED_Q4: &str = r#"
SELECT
    regions.z_zonekey,
    regions.z_name,
    COUNT(*) AS trip_count
FROM
    zone regions
    JOIN (
        SELECT rides.t_pickuploc
        FROM trip rides
        ORDER BY rides.t_tip DESC, rides.t_tripkey ASC
        LIMIT 1000
    ) ranked
    ON ST_Within(
        ST_GeomFromWKB(ranked.t_pickuploc),
        ST_GeomFromWKB(regions.z_boundary)
    )
GROUP BY regions.z_zonekey, regions.z_name
ORDER BY trip_count DESC, regions.z_zonekey ASC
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
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                    // Decimal admission is a separate source-type concern. An Int64
                    // key exercises the exact same Sort/TopK physical lineage.
                    SqlColumnSchema::new("t_tip", ValueType::int64(false)),
                ],
            ),
            relation(
                "zone",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn lower_sql(sql: &str) -> (cugeo_geometry_plan::CanonicalPlan, PhysicalProgram) {
    let compiled = match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        CompileOutcome::NeedsBindings(error) | CompileOutcome::Invalid(error) => {
            panic!("Q4-shaped SQL must compile: {error:?}")
        }
    };
    let limits = CapabilityLimits::default();
    let implementation = ImplementationIdentity::try_new(
        "q4-physical-test",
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
        limits,
    )
    .unwrap();
    let physical = lower(&compiled.plan, &implementation).expect("Q4 physical lowering");
    physical.verify(&compiled.plan).unwrap();
    (compiled.plan, physical)
}

fn topology(program: &PhysicalProgram) -> Vec<PhysicalOpKind> {
    program
        .graph()
        .stages()
        .iter()
        .flat_map(|stage| stage.operations())
        .map(PhysicalOperation::kind)
        .collect()
}

#[test]
fn q4_retains_bounded_input_top_k_and_terminal_unbounded_sort() {
    let (plan, physical) = lower_sql(Q4);
    let operations = physical
        .graph()
        .stages()
        .iter()
        .flat_map(|stage| stage.operations())
        .collect::<Vec<_>>();
    let top_k = operations
        .iter()
        .copied()
        .find_map(|operation| match operation {
            PhysicalOperation::TopK {
                relation,
                sort_relation,
                input,
                keys,
                limit,
            } => Some((*relation, *sort_relation, *input, keys.clone(), *limit)),
            _ => None,
        })
        .expect("inner bounded ordering must lower as TopK");
    let terminal = operations
        .iter()
        .copied()
        .find_map(|operation| match operation {
            PhysicalOperation::Sort {
                relation,
                input,
                keys,
            } => Some((*relation, *input, keys.clone())),
            _ => None,
        })
        .expect("final unbounded ordering must remain Sort");

    assert_eq!(top_k.4, 1000);
    assert_ne!(top_k.0, terminal.0);
    assert_ne!(top_k.1, terminal.0);
    assert_eq!(top_k.3.len(), 2);
    assert_eq!(terminal.2.len(), 2);

    let canonical_top_k_sort = plan
        .graph()
        .relations
        .iter()
        .find(|relation| relation.id == top_k.1)
        .unwrap();
    let BoundRelationKind::Sort {
        input: canonical_input,
        keys: canonical_keys,
    } = &canonical_top_k_sort.kind
    else {
        panic!("TopK must retain its canonical Sort relation")
    };
    assert_eq!(&top_k.2, canonical_input);
    assert!(top_k
        .3
        .iter()
        .zip(canonical_keys)
        .all(|(physical, canonical)| {
            physical.occurrence() == canonical.expression
                && physical.direction() == canonical.direction
                && physical.nulls() == canonical.nulls
        }));

    let canonical_terminal = plan
        .graph()
        .relations
        .iter()
        .find(|relation| relation.id == terminal.0)
        .unwrap();
    let BoundRelationKind::Sort {
        input: canonical_input,
        keys: canonical_keys,
    } = &canonical_terminal.kind
    else {
        panic!("terminal physical Sort must own the canonical Sort")
    };
    assert_eq!(&terminal.1, canonical_input);
    assert!(terminal
        .2
        .iter()
        .zip(canonical_keys)
        .all(|(physical, canonical)| {
            physical.occurrence() == canonical.expression
                && physical.direction() == canonical.direction
                && physical.nulls() == canonical.nulls
        }));
    assert!(matches!(
        plan.graph().root,
        BoundRoot::Relation { relation } if relation == terminal.0
    ));
    assert!(physical
        .graph()
        .result()
        .fields
        .iter()
        .all(|field| !matches!(field.value_type.data, DataType::Opaque { .. })));

    let owned = cugeo_geometry_execution::planning::physical::select::select_stage_program(
        &plan,
        &physical,
        cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
        CugeoGeometryCudfDigest256 { bytes: [7; 32] },
    )
    .expect("standalone Sort must cross the validated program C ABI");
    let sort = owned
        .operations()
        .iter()
        .find(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SORT)
        .expect("program descriptor must retain standalone Sort");
    assert_eq!(sort.subject_id, u64::from(terminal.0 .0));
    assert_eq!(sort.input0, u64::from(terminal.1 .0));
    assert_eq!(sort.input1, 2);
    assert_eq!(sort.input2, 0);
    let references = &owned.references()
        [sort.reference_offset as usize..(sort.reference_offset + sort.reference_count) as usize];
    assert_eq!(references.len(), 2);
    for (reference, key) in references.iter().zip(&terminal.2) {
        assert_eq!(reference.kind, CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE);
        assert_eq!(reference.id, u64::from(key.occurrence().0));
        let direction = (reference.auxiliary >> 32) as u32;
        let nulls = reference.auxiliary as u32;
        assert!(matches!(
            direction,
            CUGEO_GEOMETRY_CUDF_SORT_ASCENDING | CUGEO_GEOMETRY_CUDF_SORT_DESCENDING
        ));
        assert!(matches!(
            nulls,
            CUGEO_GEOMETRY_CUDF_NULLS_FIRST | CUGEO_GEOMETRY_CUDF_NULLS_LAST
        ));
    }
}

#[test]
fn q4_physical_topology_is_alias_independent() {
    let (_, exact) = lower_sql(Q4);
    let (_, renamed) = lower_sql(RENAMED_Q4);
    let expected = vec![
        PhysicalOpKind::Read,
        PhysicalOpKind::Read,
        PhysicalOpKind::Field,
        PhysicalOpKind::Field,
        PhysicalOpKind::TopK,
        PhysicalOpKind::Field,
        PhysicalOpKind::Project,
        PhysicalOpKind::Field,
        PhysicalOpKind::ScalarCall,
        PhysicalOpKind::Field,
        PhysicalOpKind::ScalarCall,
        PhysicalOpKind::RequirementValidation,
        PhysicalOpKind::RequirementValidation,
        PhysicalOpKind::ScalarCall,
        PhysicalOpKind::RelationalJoin,
        PhysicalOpKind::Field,
        PhysicalOpKind::Field,
        PhysicalOpKind::Aggregate,
        PhysicalOpKind::Field,
        PhysicalOpKind::Field,
        PhysicalOpKind::Field,
        PhysicalOpKind::Project,
        PhysicalOpKind::Field,
        PhysicalOpKind::Field,
        PhysicalOpKind::Sort,
        PhysicalOpKind::Result,
    ];
    assert_eq!(topology(&exact), expected);
    assert_eq!(topology(&renamed), expected);
    assert_eq!(
        topology(&exact)
            .into_iter()
            .filter(|kind| matches!(kind, PhysicalOpKind::Sort | PhysicalOpKind::TopK))
            .collect::<Vec<_>>(),
        vec![PhysicalOpKind::TopK, PhysicalOpKind::Sort]
    );
}

#[test]
fn bigint_and_zero_limits_cross_the_program_abi() {
    use cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_OP_TOP_K;
    // PostgreSQL LIMIT is a nonnegative bigint: LIMIT 0 is an empty result and
    // a bound above 2^31-1 is carried exactly for execution to clamp.
    for limit in [0_u64, 3_000_000_000, i64::MAX as u64] {
        let sql = Q4.replace("LIMIT 1000", &format!("LIMIT {limit}"));
        let (plan, physical) = lower_sql(&sql);
        let top_k = physical
            .graph()
            .stages()
            .iter()
            .flat_map(|stage| stage.operations())
            .find_map(|operation| match operation {
                PhysicalOperation::TopK { limit, .. } => Some(*limit),
                _ => None,
            });
        assert_eq!(top_k, Some(limit));
        let owned = cugeo_geometry_execution::planning::physical::select::select_stage_program(
            &plan,
            &physical,
            cugeo_geometry_execution::planning::physical::select::SelectOptions::default(),
            CugeoGeometryCudfDigest256 { bytes: [7; 32] },
        )
        .expect("any bigint LIMIT must cross the validated program C ABI");
        let encoded = owned
            .operations()
            .iter()
            .find(|operation| operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_TOP_K)
            .expect("program descriptor must retain TopK");
        assert_eq!(encoded.input2, limit);
    }
    for rejected in ["-1", "9223372036854775808"] {
        let sql = Q4.replace("LIMIT 1000", &format!("LIMIT {rejected}"));
        assert!(!matches!(
            compile(&sql, &catalog(), &SqlLimits::default()),
            CompileOutcome::Compiled(_)
        ));
    }
}

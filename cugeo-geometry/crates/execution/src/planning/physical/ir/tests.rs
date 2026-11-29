// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::planning::physical::capability::{CapabilityLimits, ImplementationIdentity};
use cugeo_geometry_plan::{
    BoundRoot, FieldId, Location, OccurrenceId, RelationId, ResultContract, RowIdentity, Source,
    ValueType,
};
use std::collections::{BTreeMap, BTreeSet};

fn limits() -> PhysicalLimits {
    PhysicalLimits::default()
}

fn implementation() -> ImplementationIdentity {
    ImplementationIdentity::try_new(
        "provider",
        "implementation",
        1,
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "abi:1",
        [(
            "profile",
            cugeo_geometry_plan::catalog::Profile::Postgis.digest(),
        )],
        BTreeMap::new(),
        BTreeMap::from([(
            "source.rs".into(),
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into(),
        )]),
        CapabilityLimits::default(),
    )
    .unwrap()
}

fn stage_with_source(
    source: Source,
    limits: PhysicalLimits,
) -> Result<PhysicalStage, IrValidationError> {
    let stage_id = PhysicalStageId::new(0, limits.stages()).unwrap();
    let boundary_id = PhysicalBoundaryId::new(0, limits.boundaries()).unwrap();
    let relation = RelationId(7);
    let output = PhysicalBoundary::try_new(
        boundary_id,
        BoundaryDomain::RelationRows {
            relation,
            row_identity: RowIdentity::Source {
                input: "input".into(),
                domain: "rows".into(),
                occurrence: relation,
            },
        },
        Residency::Device,
        vec![],
        OrderingContract::PreserveInput,
    )
    .unwrap();
    PhysicalStage::try_new(
        stage_id,
        implementation(),
        vec![],
        output,
        vec![
            PhysicalOperation::Read { relation },
            PhysicalOperation::Result {
                root: BoundRoot::Relation { relation },
            },
        ],
        BTreeSet::from([relation]),
        BTreeSet::new(),
        BTreeSet::new(),
        BTreeMap::from([(CanonicalSubject::Relation(relation), source)]),
        limits,
    )
}

fn one_stage() -> (PhysicalStage, AssignmentDisposition, ResultContract) {
    let stage_id = PhysicalStageId::new(0, limits().stages()).unwrap();
    let relation = RelationId(7);
    let stage = stage_with_source(
        Source {
            adapter: "test".into(),
            location: Location::Other("input:1".into()),
        },
        limits(),
    )
    .unwrap();
    let dispositions = AssignmentDisposition::try_new(
        BTreeMap::from([(relation, Disposition::Assigned { stage: stage_id })]),
        BTreeMap::new(),
        BTreeMap::new(),
        limits(),
    )
    .unwrap();
    let result = ResultContract {
        shape: cugeo_geometry_plan::Shape::Relation,
        fields: vec![],
        scalar_type: None,
        multiplicity: "source rows".into(),
        order: "source order".into(),
        restoration: None,
    };
    (stage, dispositions, result)
}

#[test]
fn ids_and_limits_are_bounded() {
    assert_eq!(PhysicalStageId::new(3, 4).unwrap().get(), 3);
    assert_eq!(
        PhysicalStageId::new(4, 4).unwrap_err().code(),
        IrValidationCode::LimitExceeded
    );
    assert_eq!(
        PhysicalLimits::try_new(1, 1, 1, 1, 1, 0, 1)
            .unwrap_err()
            .code(),
        IrValidationCode::InvalidLimit
    );
    assert_eq!(
        PhysicalLimits::try_new(1, 1, 1, 1, 1, 1, MIN_PHYSICAL_STRING_BYTES - 1,)
            .unwrap_err()
            .code(),
        IrValidationCode::InvalidLimit
    );
    assert!(PhysicalLimits::try_new(1, 1, 1, 1, 1, 1, MIN_PHYSICAL_STRING_BYTES,).is_ok());
}

#[test]
fn row_index_contract_requires_a_representable_disjoint_sentinel() {
    let bad_width = RowIndexContract {
        index_type: RowIndexType::Signed32,
        maximum_inclusive: i32::MAX as u64 + 1,
        missing_sentinel: None,
        checked_conversion: true,
    };
    assert_eq!(
        bad_width.validate().unwrap_err().code(),
        IrValidationCode::InvalidBoundary
    );
    let colliding = RowIndexContract {
        index_type: RowIndexType::Unsigned64,
        maximum_inclusive: 9,
        missing_sentinel: Some(9),
        checked_conversion: false,
    };
    assert!(colliding.validate().is_err());
}

#[test]
fn aggregate_kind_and_canonical_argument_cannot_diverge() {
    let argument = OccurrenceId(19);
    let count_valid = PhysicalAggregate::try_new(
        FieldId(3),
        PhysicalAggregateKind::CountValid,
        Some(argument),
        Some(ValueType::int64(true)),
        ValueType::int64(false),
    )
    .unwrap();
    assert_eq!(count_valid.argument(), Some(argument));
    assert!(PhysicalAggregate::try_new(
        FieldId(4),
        PhysicalAggregateKind::CountRows,
        Some(argument),
        Some(ValueType::int64(true)),
        ValueType::int64(false),
    )
    .is_err());
    assert!(PhysicalAggregate::try_new(
        FieldId(5),
        PhysicalAggregateKind::CountValid,
        None,
        None,
        ValueType::int64(false),
    )
    .is_err());
    assert!(PhysicalAggregate::try_new(
        FieldId(6),
        PhysicalAggregateKind::Average,
        Some(argument),
        Some(ValueType::decimal(15, 5, true)),
        ValueType::numeric(true),
    )
    .is_ok());
}

#[test]
fn disposition_constructor_is_deterministic_and_bounded() {
    let mut relations = BTreeMap::new();
    relations.insert(
        RelationId(7),
        Disposition::Unsupported {
            reason: UnsupportedReason::try_new(
                UnsupportedReasonCode::MissingImplementation,
                "no exact offer",
                limits(),
            )
            .unwrap(),
        },
    );
    let dispositions =
        AssignmentDisposition::try_new(relations, BTreeMap::new(), BTreeMap::new(), limits())
            .unwrap();
    let json = serde_json::to_string(&dispositions).unwrap();
    assert!(json.contains("no exact offer"));
}

#[test]
fn graph_requires_canonical_topology_and_matching_ownership() {
    let (stage, dispositions, result) = one_stage();
    let graph = PhysicalGraph::try_new(
        CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        vec![stage.clone()],
        dispositions.clone(),
        result.clone(),
        limits(),
    )
    .unwrap();
    assert_eq!(graph.stages()[0].id().get(), 0);
    let error = PhysicalGraph::try_new(
        &[0; 64],
        vec![stage.clone()],
        dispositions.clone(),
        result.clone(),
        limits(),
    )
    .unwrap_err();
    assert_eq!(error.code(), IrValidationCode::ContractMismatch);

    let mut future_input = stage.clone();
    future_input.inputs = vec![PhysicalBoundaryId::new(1, limits().boundaries()).unwrap()];
    let error = PhysicalGraph::try_new(
        CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        vec![future_input],
        dispositions.clone(),
        result.clone(),
        limits(),
    )
    .unwrap_err();
    assert_eq!(error.code(), IrValidationCode::MissingOrFutureBoundary);

    let wrong_stage = PhysicalStageId::new(1, limits().stages()).unwrap();
    let mismatched = AssignmentDisposition::try_new(
        BTreeMap::from([(RelationId(7), Disposition::Assigned { stage: wrong_stage })]),
        BTreeMap::new(),
        BTreeMap::new(),
        limits(),
    )
    .unwrap();
    let error = PhysicalGraph::try_new(
        CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        vec![stage],
        mismatched,
        result,
        limits(),
    )
    .unwrap_err();
    assert_eq!(error.code(), IrValidationCode::UnknownAssignedStage);
}

#[test]
fn complex_source_keys_serialize_as_stable_ordered_entries() {
    let (stage, dispositions, result) = one_stage();
    let graph = PhysicalGraph::try_new(
        CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        vec![stage],
        dispositions,
        result,
        limits(),
    )
    .unwrap();
    let first = serde_json::to_string(&graph).unwrap();
    let second = serde_json::to_string(&graph).unwrap();
    assert_eq!(first, second);
    let json: serde_json::Value = serde_json::from_str(&first).unwrap();
    assert!(json["stages"][0]["sources"].is_array());
    assert_eq!(json["stages"][0]["sources"].as_array().unwrap().len(), 1);
}

#[test]
fn outer_graph_and_disposition_limits_revalidate_loose_children() {
    let (stage, dispositions, result) = one_stage();
    let strict = PhysicalLimits::try_new(1, 1, 2, 2, 2, 1, 32).unwrap();
    let error = PhysicalGraph::try_new(
        CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST,
        vec![stage],
        dispositions,
        result,
        strict,
    )
    .unwrap_err();
    assert!(matches!(
        error.code(),
        IrValidationCode::InvalidImplementation | IrValidationCode::LimitExceeded
    ));

    let loose_reason = UnsupportedReason::try_new(
        UnsupportedReasonCode::MissingImplementation,
        "a reason deliberately longer than the minimum structured diagnostic budget",
        limits(),
    )
    .unwrap();
    let strict = PhysicalLimits::try_new(1, 1, 1, 1, 1, 1, MIN_PHYSICAL_STRING_BYTES).unwrap();
    let error = AssignmentDisposition::try_new(
        BTreeMap::from([(
            RelationId(1),
            Disposition::Unsupported {
                reason: loose_reason,
            },
        )]),
        BTreeMap::new(),
        BTreeMap::new(),
        strict,
    )
    .unwrap_err();
    assert_eq!(error.code(), IrValidationCode::InvalidText);
}

#[test]
fn a_source_location_is_bounded_and_free_of_control_characters_as_rendered() {
    let source = |location| Source {
        adapter: "test".into(),
        location,
    };
    let tight =
        PhysicalLimits::try_new(1_024, 4_096, 16_384, 100_000, 100_000, 1_000, 1_024).unwrap();
    stage_with_source(source(Location::Byte(41)), tight).unwrap();
    let error = stage_with_source(source(Location::Other("x".repeat(1_024))), tight).unwrap_err();
    assert_eq!(error.code(), IrValidationCode::LimitExceeded);
    let error = stage_with_source(source(Location::Other("a\nb".into())), limits()).unwrap_err();
    assert_eq!(error.code(), IrValidationCode::InvalidText);
}

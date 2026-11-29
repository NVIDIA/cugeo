// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn capability(operation: u32, ordering: u32, nulls: u64) -> CugeoGeometryCudfSemanticRecord {
    let mut arguments = [0; 8];
    arguments[0] = u64::from(CUGEO_GEOMETRY_CUDF_DOMAIN_JOIN_PAIRS);
    arguments[1] = u64::from(ordering);
    arguments[2] = CUGEO_GEOMETRY_CUDF_ROW_BEHAVIOR_JOIN;
    arguments[3] = CUGEO_GEOMETRY_CUDF_NULL_EXTENSION_NONE;
    arguments[4] = nulls;
    arguments[5] = CUGEO_GEOMETRY_CUDF_SYNC_STREAM_ORDERED;
    arguments[6] = CUGEO_GEOMETRY_CUDF_DEVICE_RESOURCE_NONE
        | (CUGEO_GEOMETRY_CUDF_PINNED_RESOURCE_NONE << 8)
        | (CUGEO_GEOMETRY_CUDF_OUTPUT_STAGE_UNTIL_STREAM << 16);
    CugeoGeometryCudfSemanticRecord {
        kind: CUGEO_GEOMETRY_CUDF_RECORD_CAPABILITY,
        tag: operation,
        flags: 0,
        arguments,
        text0: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        text1: CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        },
        ..CugeoGeometryCudfSemanticRecord::new()
    }
}

fn operation(kind: u32) -> CugeoGeometryCudfProgramOperation {
    CugeoGeometryCudfProgramOperation {
        operation_kind: kind,
        ..unsafe { std::mem::zeroed() }
    }
}

#[test]
fn knn_null_contracts_belong_to_the_knn_join() {
    let knn = operation(CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN);
    let join = operation(CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN);
    let knn_record = |nulls: u64| {
        capability(
            CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN,
            CUGEO_GEOMETRY_CUDF_ORDER_CANONICAL_PAIRS,
            nulls,
        )
    };
    let join_record = |nulls: u64| {
        capability(
            CUGEO_GEOMETRY_CUDF_OP_RELATIONAL_JOIN,
            CUGEO_GEOMETRY_CUDF_ORDER_UNSPECIFIED,
            nulls,
        )
    };
    for nulls in [
        CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY,
        CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST,
    ] {
        let record = knn_record(nulls);
        assert!(validate_semantic_record_metadata(&record, b"", b"").is_ok());
        assert!(capability_cross_contract_is_valid(&knn, &record));
        assert!(!capability_cross_contract_is_valid(
            &join,
            &join_record(nulls)
        ));
    }
    assert!(!capability_cross_contract_is_valid(
        &knn,
        &knn_record(CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED)
    ));
    assert!(capability_cross_contract_is_valid(
        &join,
        &join_record(CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED)
    ));
    let past = knn_record(CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST + 1);
    assert!(validate_semantic_record_metadata(&past, b"", b"").is_err());
}

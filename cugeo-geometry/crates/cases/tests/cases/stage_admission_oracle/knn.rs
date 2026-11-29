// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use cugeo_geometry_execution::data::c_abi::{
    CugeoGeometryCudfSemanticRecord, CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8,
    CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
    CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM, CUGEO_GEOMETRY_CUDF_KNN_FIXED_K,
    CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST, CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
    CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE, CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN,
};

const PAIRS: &str = "SELECT t.t_tripkey, b.b_buildingkey FROM trip t JOIN building b \
    ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 2, FALSE)";

fn planned(sql: &str) -> PlannedFileQuery<()> {
    let mut config = FileQueryConfig::new(catalog());
    config.select = SelectOptions::stage_route(Fusion::Disabled);
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .unwrap()
}

fn selection(
    owned: &CugeoGeometryCudfOwnedProgramDesc,
    words: [u64; 4],
) -> Vec<CugeoGeometryCudfSemanticRecord> {
    let mut records = owned.semantics().to_vec();
    let record = records
        .iter_mut()
        .find(|r| r.kind == CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN)
        .unwrap();
    record.arguments[0] = words[0];
    record.arguments[5..].copy_from_slice(&words[1..]);
    records
}

#[test]
fn knn_selection_records_validate_in_rust_and_native() {
    let planned = planned(PAIRS);
    let owned = planned.descriptor();
    let fixed = u64::from(CUGEO_GEOMETRY_CUDF_KNN_FIXED_K);
    let all = u64::from(CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM);
    let admitted = [
        [1, fixed, 0, 0],
        [i32::MAX as u64, fixed, 0, 0],
        [0, all, 0, 0],
        [0, all, 1, 3.0_f64.to_bits()],
        [0, all, 1, 1],
        [0, all, 1, f64::MAX.to_bits()],
    ];
    for words in admitted {
        let records = selection(owned, words);
        rust_admission_records(owned, owned.fields(), &records).unwrap();
        let mut descriptor = owned.descriptor();
        descriptor.semantics = records.as_ptr();
        native_admission(&descriptor, &[], &[]).unwrap();
    }
    let malformed = [
        ("all-minimum nonzero k", [1, all, 0, 0]),
        ("cutoff flag", [0, all, 2, 0]),
        ("absent cutoff bits", [0, all, 0, 1]),
        ("zero cutoff", [0, all, 1, 0]),
        ("negative zero cutoff", [0, all, 1, (-0.0_f64).to_bits()]),
        ("negative cutoff", [0, all, 1, (-1.0_f64).to_bits()]),
        ("NaN cutoff", [0, all, 1, f64::NAN.to_bits()]),
        ("infinite cutoff", [0, all, 1, f64::INFINITY.to_bits()]),
        (
            "negative infinite cutoff",
            [0, all, 1, f64::NEG_INFINITY.to_bits()],
        ),
        ("fixed-k zero", [0, fixed, 0, 0]),
        ("fixed-k overflow", [i32::MAX as u64 + 1, fixed, 0, 0]),
        ("fixed-k cutoff flag", [1, fixed, 1, 0]),
        ("fixed-k cutoff bits", [1, fixed, 0, 3.0_f64.to_bits()]),
        ("unknown selection", [1, 2, 0, 0]),
        ("selection high bits", [0, all | (1 << 32), 0, 0]),
    ];
    for (name, words) in malformed {
        let records = selection(owned, words);
        assert_eq!(
            rust_admission_records(owned, owned.fields(), &records)
                .unwrap_err()
                .code(),
            CugeoGeometryCudfStatusCode::InvalidArgument,
            "{name}: Rust descriptor"
        );
        let mut descriptor = owned.descriptor();
        descriptor.semantics = records.as_ptr();
        assert_eq!(
            native_admission(&descriptor, &[], &[]).unwrap_err().status,
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            "{name}: native descriptor"
        );
    }
}

#[test]
fn all_minimum_rank_last_is_a_cross_contract_refusal() {
    let planned = planned(PAIRS);
    let owned = planned.descriptor();
    let mut records = selection(
        owned,
        [0, u64::from(CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM), 0, 0],
    );
    let operation = owned
        .operations()
        .iter()
        .find(|op| {
            op.operation_kind
                == cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN
        })
        .unwrap();
    records[operation.semantic_offset as usize].arguments[4] =
        CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST;
    assert_eq!(
        rust_admission_records(owned, owned.fields(), &records)
            .unwrap_err()
            .code(),
        CugeoGeometryCudfStatusCode::ProgramMismatch
    );
    let mut descriptor = owned.descriptor();
    descriptor.semantics = records.as_ptr();
    assert_eq!(
        native_admission(&descriptor, &[], &[]).unwrap_err().status,
        CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH
    );
}

#[test]
fn ordered_average_requires_fixed_k_partner_order() {
    // ../../../../../backends/cudf/contracts/ordered-average.md:
    // query order does not define an all-minimum partner bag's fold order.
    for suffix in [
        "",
        " WHERE t.t_fare > 0",
        " ORDER BY t.t_tripkey",
        " ORDER BY t.t_tripkey LIMIT 3",
        " LIMIT 3",
    ] {
        let sql = format!("SELECT AVG(d) FROM (SELECT ST_Distance(ST_GeomFromWKB(t.t_pickuploc), \
            ST_GeomFromWKB(b.b_boundary)) AS d FROM trip t JOIN building b \
            ON ST_KNN(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 2, FALSE){suffix}) n");
        let planned = planned(&sql);
        let owned = planned.descriptor();
        for (all_minimum, rounding, refused) in [
            (false, CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8, false),
            (true, CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8, false),
            (true, CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8, true),
        ] {
            let mut records = if all_minimum {
                selection(
                    owned,
                    [0, u64::from(CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM), 0, 0],
                )
            } else {
                owned.semantics().to_vec()
            };
            records
                .iter_mut()
                .find(|r| r.kind == CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE)
                .unwrap()
                .arguments[3] = rounding;
            rust_admission_records(owned, owned.fields(), &records).unwrap();
            let mut descriptor = owned.descriptor();
            descriptor.semantics = records.as_ptr();
            let result = native_admission(&descriptor, &[], &[]);
            if refused {
                assert_eq!(
                    result.unwrap_err().status,
                    CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                    "{suffix}"
                );
            } else {
                result.unwrap();
            }
        }
    }
}

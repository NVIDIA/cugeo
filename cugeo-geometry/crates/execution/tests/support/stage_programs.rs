// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stage programs built around a physical program's records, for tests whose
//! subject is the records, not what Select would stage.

use cugeo_geometry_execution::data::c_abi::{
    CAbiError, CugeoGeometryCudfDigest256, CugeoGeometryCudfLoweredProgram,
    CugeoGeometryCudfOwnedProgramDesc, CugeoGeometryCudfStageRegion,
    CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,
    CUGEO_GEOMETRY_CUDF_IMPL_RESULT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT,
    CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS,
};
use sha2::{Digest, Sha256};

/// Check that the normalized record digest covers the domain prefix, the
/// current ABI contract digest and the stream `normalized_records` returns.
pub fn assert_normalized_record_digest(owned: &CugeoGeometryCudfOwnedProgramDesc) {
    let records = owned.normalized_records();
    let mut framed = Sha256::new();
    framed.update(b"spatial-cudf/normalized-program-records\0");
    framed.update(CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST);
    framed.update(&records);
    assert_eq!(
        owned.normalized_record_digest(),
        CugeoGeometryCudfDigest256 {
            bytes: framed.finalize().into()
        }
    );
}

/// `program`'s operations as a stage program with one operation per stage:
/// PROJECT stages, then RESULT, each reading the previous stage's rows, or
/// the error stage-program validation returns for those records.
pub fn one_operation_stages(
    program: &cugeo_geometry_execution::planning::physical::PhysicalProgram,
    plan: &cugeo_geometry_plan::CanonicalPlan,
    digest: CugeoGeometryCudfDigest256,
) -> Result<CugeoGeometryCudfOwnedProgramDesc, CAbiError> {
    let lowered = CugeoGeometryCudfLoweredProgram::describe(program, plan, digest).unwrap();
    let count = lowered.operations().len();
    let regions = (0..count)
        .map(|position| {
            let last = position + 1 == count;
            CugeoGeometryCudfStageRegion {
                point_xy_decodes: Default::default(),
                decode_families: Default::default(),
                implementation: if last {
                    CUGEO_GEOMETRY_CUDF_IMPL_RESULT
                } else {
                    CUGEO_GEOMETRY_CUDF_IMPL_PROJECT
                },
                output_kind: if last {
                    CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT
                } else {
                    CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS
                },
                flags: 0,
                operations: vec![position],
                boundary: position,
                inputs: position
                    .checked_sub(1)
                    .map(|i| i as u32)
                    .into_iter()
                    .collect(),
                ordered_averages: Vec::new(),
                demands: Vec::new(),
            }
        })
        .collect::<Vec<_>>();
    lowered.into_stage_program(&regions)
}

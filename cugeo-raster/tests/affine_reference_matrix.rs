// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod affine_matrix;
mod bilinear_edges;

#[test]
fn partial_bilinear_edge_tiles_match_gdal() {
    bilinear_edges::check_host((3, 2));
}

use affine_matrix::{
    run_host, run_host_tiled, CudaLifecycleCase, LifecycleExpectation, MatrixLayout,
    CUDA_LIFECYCLE_CASES, DETERMINANT_GAMMA_8, REFERENCE_CASES,
};
use cugeo_raster::{AffinePlan, DataType, Interpolation, RasterMut, WarpOptions};
use std::collections::HashSet;

fn options() -> WarpOptions {
    WarpOptions {
        nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
        invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
        interpolation: Interpolation::Nearest,
        source_nodata: None,
        output_fill: 0.0,
    }
}

#[test]
fn partial_tiles_match_whole_grid_fingerprints() {
    for case in REFERENCE_CASES {
        let whole = run_host(case);
        let tiled = run_host_tiled(case, (3, 2));
        assert_eq!(tiled, whole, "{} changed under partial tiling", case.name);
    }
}

#[test]
fn host_reference_fingerprints_are_frozen() {
    let mut names = HashSet::new();
    for case in REFERENCE_CASES {
        assert!(names.insert(case.name), "duplicate case {}", case.name);
        let outcome = run_host(case);
        assert_ne!(
            case.expected_fingerprint, 0,
            "{} has no fingerprint",
            case.name
        );
        assert_eq!(
            outcome.fingerprint, case.expected_fingerprint,
            "{} semantic fingerprint changed",
            case.name
        );
    }
}

#[test]
fn matrix_has_every_frozen_axis() {
    for dtype in [DataType::U8, DataType::U16, DataType::F32] {
        assert!(REFERENCE_CASES.iter().any(|case| case.dtype == dtype));
    }
    for bands in [1, 3, 4, 8] {
        assert!(REFERENCE_CASES.iter().any(|case| case.bands == bands));
    }
    for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
        assert!(REFERENCE_CASES
            .iter()
            .any(|case| case.interpolation == interpolation));
    }
    for layout in [
        MatrixLayout::TightBip,
        MatrixLayout::PitchedBip,
        MatrixLayout::Bil,
        MatrixLayout::Bsq,
        MatrixLayout::General,
    ] {
        assert!(REFERENCE_CASES
            .iter()
            .any(|case| case.source_layout == layout));
        assert!(REFERENCE_CASES
            .iter()
            .any(|case| case.destination_layout == layout));
    }
    assert!(REFERENCE_CASES.iter().all(|case| case.seed != 0));
    assert_eq!(
        REFERENCE_CASES
            .iter()
            .map(|case| case.seed)
            .collect::<HashSet<_>>()
            .len(),
        REFERENCE_CASES.len()
    );
    for marker in [
        "identity",
        "integer-translation",
        "fractional-translation",
        "anisotropic-scale",
        "rotation",
        "shear",
        "reflection",
        "tile-origin",
        "awkward-extent",
        "large-coordinate",
        "mask",
        "nodata",
        "nan-nodata",
        "zero-weight-edge",
        "fill-status",
        "coordinate-nonfinite-status",
    ] {
        assert!(
            REFERENCE_CASES
                .iter()
                .any(|case| case.name.contains(marker)),
            "missing {marker}"
        );
    }
}

#[test]
fn fingerprints_include_fill_status_validity_and_unused_bits() {
    let mut observed_statuses = HashSet::new();
    for case in REFERENCE_CASES {
        let outcome = run_host(case);
        let fill_bits = match case.dtype {
            DataType::U8 => case.fill as u8 as u32,
            DataType::U16 => case.fill as u16 as u32,
            DataType::F32 => (case.fill as f32).to_bits(),
        };
        for (pixel, status) in outcome.status.iter().copied().enumerate() {
            observed_statuses.insert(status);
            let valid = outcome.validity[pixel / 8] & (1 << (pixel % 8)) != 0;
            assert_eq!(valid, status == 0, "{} pixel {pixel}", case.name);
            if status != 0 {
                assert!(
                    outcome.output_bits[pixel * case.bands..(pixel + 1) * case.bands]
                        .iter()
                        .all(|bits| *bits == fill_bits),
                    "{} pixel {pixel} was not filled in every band",
                    case.name,
                );
            }
        }
        let used = (case.tile.0 * case.tile.1) % 8;
        if used != 0 {
            let unused_mask = !((1u8 << used) - 1);
            assert_eq!(
                outcome.validity.last().unwrap() & unused_mask,
                0xa5 & unused_mask
            );
        }
    }
    assert!(observed_statuses.contains(&(cugeo_raster::PixelStatus::Valid as u8)));
    assert!(observed_statuses.contains(&(cugeo_raster::PixelStatus::OutsideSource as u8)));
    assert!(observed_statuses.contains(&(cugeo_raster::PixelStatus::SourceNodata as u8)));
    let zero_weight = REFERENCE_CASES
        .iter()
        .find(|case| case.name.starts_with("zero-weight-edge"))
        .unwrap();
    assert!(run_host(zero_weight)
        .status
        .iter()
        .all(|status| *status == 0));
    for name in ["nodata-u8-c4-general", "nan-nodata-f32-c8-bsq"] {
        let case = REFERENCE_CASES
            .iter()
            .find(|case| case.name == name)
            .unwrap();
        let outcome = run_host(case);
        let fill_bits = match case.dtype {
            DataType::U8 => case.fill as u8 as u32,
            DataType::U16 => case.fill as u16 as u32,
            DataType::F32 => (case.fill as f32).to_bits(),
        };
        let mut observed_nodata = false;
        for (pixel, status) in outcome.status.iter().copied().enumerate() {
            if status != cugeo_raster::PixelStatus::SourceNodata as u8 {
                continue;
            }
            observed_nodata = true;
            assert_eq!(outcome.validity[pixel / 8] & (1 << (pixel % 8)), 0);
            assert!(
                outcome.output_bits[pixel * case.bands..(pixel + 1) * case.bands]
                    .iter()
                    .all(|bits| *bits == fill_bits)
            );
        }
        assert!(observed_nodata, "{name} did not exercise source nodata");
    }
    let coordinate_nonfinite = REFERENCE_CASES
        .iter()
        .find(|case| case.name.starts_with("coordinate-nonfinite-status"))
        .unwrap();
    assert!(run_host(coordinate_nonfinite)
        .status
        .iter()
        .all(|status| *status == cugeo_raster::PixelStatus::OutsideSource as u8));
}

#[test]
fn singular_and_near_parallel_threshold_is_cancellation_aware() {
    let build = |transform| AffinePlan::new(2, 2, 2, 2, 1, DataType::U8, transform, options());
    assert!(build([0.0, 1.0, 1.0, 0.0, 1.0, 1.0]).is_err());
    let rejected_delta = DETERMINANT_GAMMA_8 / 2.0;
    assert!(build([0.0, 1.0, 1.0, 0.0, 1.0, 1.0 + rejected_delta]).is_err());
    let accepted_delta = DETERMINANT_GAMMA_8 * 8.0;
    assert!(build([0.0, 1.0, 1.0, 0.0, 1.0, 1.0 + accepted_delta]).is_ok());
    assert!(build([
        0.0,
        1.0e100,
        1.0e100,
        0.0,
        1.0e100,
        (1.0 + accepted_delta) * 1.0e100
    ])
    .is_ok());
    assert!(build([0.0, 1.0, 0.0, 0.0, 0.0, 1.0e-15]).is_ok());
    assert!(build([0.0, -1.0, 0.0, 0.0, 0.0, 1.0e-15]).is_ok());
}

#[test]
fn raster_rejects_extent_overflow() {
    let overflow_error = unsafe {
        RasterMut::from_raw(
            (usize::MAX - 3) as *mut u8,
            16,
            2,
            2,
            1,
            8,
            1,
            1,
            DataType::U8,
        )
    }
    .unwrap_err();
    assert!(overflow_error
        .to_string()
        .contains("overflows address space"));
}

#[test]
fn lifecycle_descriptors_separate_static_rejections_from_gpu_evidence() {
    let find = |expectation| -> Vec<&CudaLifecycleCase> {
        CUDA_LIFECYCLE_CASES
            .iter()
            .filter(|case| case.expectation == expectation)
            .collect()
    };
    let reserved = find(LifecycleExpectation::RejectBeforeSubmission);
    assert_eq!(
        reserved.iter().map(|case| case.stream).collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert!(reserved.iter().all(|case| !case.requires_gpu_runtime));
    for expected in [
        LifecycleExpectation::CompletesOnExplicitStream,
        LifecycleExpectation::RejectContextDrift,
        LifecycleExpectation::IndependentOwners,
        LifecycleExpectation::CloseDrainsOwnedChain,
        LifecycleExpectation::AsyncErrorObserved,
        LifecycleExpectation::CancellationNotSupported,
    ] {
        let cases = find(expected);
        assert!(!cases.is_empty());
        assert!(cases
            .iter()
            .all(|case| case.stream > 2 && case.requires_gpu_runtime));
    }
    assert_eq!(find(LifecycleExpectation::IndependentOwners)[0].owners, 2);
}

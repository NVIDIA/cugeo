// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[test]
fn abi_struct_sizes_match_the_internal_cuda_header() {
    assert_eq!(unsafe { cugeo_raster_ortho_cuda_abi_version() }, 2);
    assert_eq!(size_of::<GridParams>(), 120);
    assert_eq!(size_of::<DemParams>(), 256);
    assert_eq!(size_of::<RpcParams>(), 944);
    assert_eq!(size_of::<BoundsResult>(), 152);
    assert_eq!(align_of::<BoundsResult>(), 8);
    assert_eq!(std::mem::offset_of!(BoundsResult, valid_count), 8);
    assert_eq!(std::mem::offset_of!(BoundsResult, min_x), 16);
    assert_eq!(std::mem::offset_of!(BoundsResult, invalid_count), 48);
    assert_eq!(
        std::mem::offset_of!(BoundsResult, detailed_status_counts),
        56
    );
    assert_eq!(std::mem::offset_of!(BoundsResult, reserved), 144);
    assert_eq!(size_of::<BoundsParams>(), 136);
    assert_eq!(std::mem::offset_of!(BoundsParams, result), 120);
    assert_eq!(std::mem::offset_of!(BoundsParams, result_extent_bytes), 128);
    assert_eq!(size_of::<SampleStatusResult>(), 64);
    assert_eq!(align_of::<SampleStatusResult>(), 8);
    assert_eq!(std::mem::offset_of!(SampleStatusResult, status_counts), 8);
    assert_eq!(std::mem::offset_of!(SampleStatusResult, reserved), 56);
    assert_eq!(size_of::<SampleStatusParams>(), 64);
    assert_eq!(std::mem::offset_of!(SampleStatusParams, result), 48);
    assert_eq!(size_of::<CrsPlanOptions>(), 48);
    assert_eq!(size_of::<ProjBuffer>(), 48);
    assert_eq!(size_of::<StatusBuffer>(), 48);
    assert_eq!(size_of::<TransformIo>(), 272);
}

#[test]
fn native_orthorect_grid_rejects_empty_dimensions_before_output_mutation() {
    let mut x = [11.0];
    let mut y = [13.0];
    let params = GridParams {
        abi_size: size_of::<GridParams>() as u32,
        flags: 0,
        x: x.as_mut_ptr(),
        x_extent_bytes: size_of_val(&x),
        y: y.as_mut_ptr(),
        y_extent_bytes: size_of_val(&y),
        width: 0,
        height: 1,
        destination_x: 0,
        destination_y: 0,
        transform: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };
    for stream in 0..=2 {
        assert_ne!(
            unsafe { cugeo_raster_ortho_cuda_generate_grid(&params, stream) },
            0
        );
        assert_eq!(x, [11.0]);
        assert_eq!(y, [13.0]);
    }
}

#[test]
fn scratch_layout_is_exactly_twenty_five_bytes_per_pixel_before_reduction() {
    let layout = scratch_layout_from_parts(3, 128).unwrap();
    assert_eq!(layout.x_offset, 0);
    assert_eq!(layout.y_offset, 24);
    assert_eq!(layout.heights_offset, 48);
    assert_eq!(layout.detailed_status_offset, 72);
    assert_eq!(layout.geometry_bytes, 75);
    assert_eq!(layout.reduction_offset, 80);
    assert_eq!(layout.reduction_bytes, 128);
    assert_eq!(layout.result_offset, 208);
    assert_eq!(layout.result_bytes, 152);
    assert_eq!(layout.bytes, 360);
    assert!(scratch_layout_from_parts(usize::MAX, 64).is_err());
}

#[test]
fn cuda_preparation_inverse_accepts_extreme_representable_uniform_scales() {
    for scale in [1.0e-300, 1.0e300] {
        let inverse = inverse_transform([0.0, scale, 0.0, 0.0, 0.0, -scale]).unwrap();
        assert_eq!(inverse[1], 1.0 / scale);
        assert_eq!(inverse[5], -1.0 / scale);
    }
}

#[test]
fn reduction_scratch_query_accounts_for_fixed_detailed_counters() {
    let mut bytes = 0;
    assert_eq!(
        unsafe { cugeo_raster_ortho_cuda_bounds_scratch_bytes(1, &mut bytes) },
        0
    );
    assert_eq!(bytes, 144);
    assert_eq!(
        unsafe { cugeo_raster_ortho_cuda_bounds_scratch_bytes(257, &mut bytes) },
        0
    );
    assert_eq!(bytes, 288);
    assert_eq!(
        unsafe { cugeo_raster_ortho_cuda_bounds_scratch_bytes(usize::MAX, &mut bytes) },
        0
    );
    assert_eq!(bytes, 1024 * 144);
}

#[test]
fn capacity_and_busy_preparation_fail_before_cuda_calls() {
    assert!(validate_capacity(17, 16).is_err());
    assert!(validate_capacity(16, 16).is_ok());
    let busy = Cell::new(true);
    for stream in 0..=2 {
        assert!(validate_enqueue_gate(0, stream, &busy).is_err());
    }
    assert!(validate_enqueue_gate(0, 7, &busy).is_err());
    assert_eq!(coordinate_workspace_bytes_upper_bound(16, 2).unwrap(), 548);
    assert_eq!(coordinate_workspace_bytes_upper_bound(16, 0).unwrap(), 0);
    assert!(coordinate_workspace_bytes_upper_bound(usize::MAX, 2).is_err());
}

#[test]
fn pointer_extent_and_alignment_checks_are_prelaunch() {
    let aligned = 0x1000usize as *mut c_void;
    let misaligned = 0x1004usize as *mut c_void;
    assert!(validate_required_span(aligned, 64, 64, 8, "scratch").is_ok());
    assert!(validate_required_span(ptr::null_mut(), 64, 64, 8, "scratch").is_err());
    assert!(validate_required_span(aligned, 63, 64, 8, "scratch").is_err());
    assert!(validate_required_span(misaligned, 64, 64, 8, "scratch").is_err());
    assert!(validate_optional_span(ptr::null_mut(), 0, 8, "validity").is_ok());
    assert!(validate_optional_span(ptr::null_mut(), 1, 8, "validity").is_err());
    assert!(validate_required_span((usize::MAX - 3) as *mut c_void, 8, 8, 1, "scratch").is_err());
}

#[test]
fn terrain_view_validation_covers_extent_alignment_origin_and_validity() {
    let plan = TerrainPlan::raster(
        TerrainGrid::new(4, 3, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:4326").unwrap(),
        TerrainOptions::default(),
    )
    .unwrap();
    let valid = OrthorectifyCudaTerrain {
        data: 0x1000usize as *const c_void,
        extent_bytes: 48,
        width: 4,
        height: 3,
        row_stride: 16,
        pixel_stride: 4,
        dtype: TerrainDataType::F32,
        validity: ptr::null(),
        validity_extent_bytes: 0,
        origin: (0, 0),
    };
    assert_eq!(validate_terrain(&plan, valid).unwrap(), 48);
    assert!(validate_terrain(
        &plan,
        OrthorectifyCudaTerrain {
            extent_bytes: 47,
            ..valid
        }
    )
    .is_err());
    assert!(validate_terrain(
        &plan,
        OrthorectifyCudaTerrain {
            data: 0x1002usize as *const c_void,
            ..valid
        }
    )
    .is_err());
    assert!(validate_terrain(
        &plan,
        OrthorectifyCudaTerrain {
            width: 2,
            origin: (3, 0),
            ..valid
        }
    )
    .is_err());
    assert!(validate_terrain(
        &plan,
        OrthorectifyCudaTerrain {
            validity_extent_bytes: 1,
            ..valid
        }
    )
    .is_err());
}

#[test]
fn bounds_result_validation_requires_exact_counts_and_abi() {
    let tile = OrthorectifyTile::new(0, 0, 3, 1).unwrap();
    let valid = BoundsResult {
        abi_size: size_of::<BoundsResult>() as u32,
        flags: ORTHO_BOUNDS_HAS_VALID,
        valid_count: 1,
        min_x: 0.5,
        min_y: 1.5,
        max_x: 0.5,
        max_y: 1.5,
        invalid_count: 2,
        detailed_status_counts: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        reserved: 0,
    };
    let result = validate_bounds_result(valid, 3, 4, 4, Interpolation::Bilinear, tile).unwrap();
    assert_eq!(
        result.source_window,
        Some(PixelWindow::new(0, 1, 1, 1).unwrap())
    );
    assert_eq!(result.eligible_pixels, 1);
    assert_eq!(result.rejected_pixels, 2);
    assert_eq!(result.failures.terrain_coordinate, 1);
    assert_eq!(result.failures.source_coverage, 1);
    assert_eq!(result.receipt().failures, result.failures);
    assert!(validate_bounds_result(
        BoundsResult {
            invalid_count: 1,
            ..valid
        },
        3,
        4,
        4,
        Interpolation::Bilinear,
        tile,
    )
    .is_err());
    assert!(validate_bounds_result(
        BoundsResult {
            abi_size: 0,
            ..valid
        },
        3,
        4,
        4,
        Interpolation::Bilinear,
        tile,
    )
    .is_err());
    assert!(validate_bounds_result(
        BoundsResult {
            detailed_status_counts: [0; ORTHO_DETAIL_FAILURE_COUNT],
            ..valid
        },
        3,
        4,
        4,
        Interpolation::Bilinear,
        tile,
    )
    .is_err());
    let empty = BoundsResult {
        abi_size: size_of::<BoundsResult>() as u32,
        flags: 0,
        valid_count: 0,
        min_x: f64::NAN,
        min_y: f64::NAN,
        max_x: f64::NAN,
        max_y: f64::NAN,
        invalid_count: 3,
        detailed_status_counts: [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        reserved: 0,
    };
    assert_eq!(
        validate_bounds_result(empty, 3, 4, 4, Interpolation::Nearest, tile)
            .unwrap()
            .source_window,
        None
    );
}

#[test]
fn detailed_cuda_counters_map_exactly_to_the_host_geometry_receipt() {
    let tile = OrthorectifyTile::new(0, 0, 67, 1).unwrap();
    let result = validate_bounds_result(
        BoundsResult {
            abi_size: size_of::<BoundsResult>() as u32,
            flags: ORTHO_BOUNDS_HAS_VALID,
            valid_count: 1,
            min_x: 2.0,
            min_y: 3.0,
            max_x: 2.0,
            max_y: 3.0,
            invalid_count: 66,
            detailed_status_counts: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            reserved: 0,
        },
        67,
        8,
        8,
        Interpolation::Nearest,
        tile,
    )
    .unwrap();
    assert_eq!(result.rejected_pixels, 66);
    assert_eq!(result.failures.horizontal_coordinate, 8);
    assert_eq!(result.failures.terrain_coordinate, 8);
    assert_eq!(result.failures.terrain_coverage, 2);
    assert_eq!(result.failures.terrain_nodata, 12);
    assert_eq!(result.failures.terrain_vertical, 6);
    assert_eq!(result.failures.sensor_footprint, 9);
    assert_eq!(result.failures.sensor_numerical, 10);
    assert_eq!(result.failures.source_coverage, 11);
    assert_eq!(result.failures.source_nodata, 0);
    assert_eq!(result.receipt().eligible_pixels, 1);
}

#[test]
fn final_status_result_maps_sampling_counts_without_host_scanning() {
    let tile = OrthorectifyTile::new(3, 4, 6, 1).unwrap();
    let geometry = OrthorectifyCudaGeometryResult {
        tile,
        source_window: Some(PixelWindow::new(1, 2, 4, 3).unwrap()),
        eligible_pixels: 3,
        rejected_pixels: 3,
        detailed_status_counts: [0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1],
        failures: OrthorectifyFailureCounts {
            horizontal_coordinate: 1,
            sensor_footprint: 1,
            source_coverage: 1,
            ..OrthorectifyFailureCounts::default()
        },
    };
    let reduced = SampleStatusResult {
        abi_size: size_of::<SampleStatusResult>() as u32,
        flags: 0,
        status_counts: [2, 1, 1, 1, 0, 1],
        reserved: 0,
    };
    let receipt = validate_sample_status_result(reduced, &geometry, 6).unwrap();
    assert_eq!(receipt.tile, tile);
    assert_eq!(receipt.source_origin, Some((1, 2)));
    assert_eq!(receipt.valid_pixels, 2);
    assert_eq!(receipt.failures.source_coverage, 1);
    assert_eq!(receipt.failures.source_nodata, 1);
    assert!(validate_sample_status_result(
        SampleStatusResult {
            status_counts: [1, 1, 1, 1, 0, 1],
            ..reduced
        },
        &geometry,
        6,
    )
    .is_err());
    assert!(validate_sample_status_result(
        SampleStatusResult {
            status_counts: [2, 1, 1, 0, 1, 1],
            ..reduced
        },
        &geometry,
        6,
    )
    .is_err());
}

#[test]
fn exact_extrema_preserve_zero_weight_bilinear_edges() {
    let extent = RasterExtent::new(8, 8).unwrap();
    assert_eq!(
        exact_window_from_extrema(0.5, 0.5, 3.5, 3.5, extent, SamplingFootprint::Bilinear,)
            .unwrap(),
        Some(PixelWindow::new(0, 3, 1, 1).unwrap())
    );
    assert_eq!(
        exact_window_from_extrema(0.75, 2.25, 1.25, 3.75, extent, SamplingFootprint::Bilinear,)
            .unwrap(),
        Some(PixelWindow::new(0, 0, 3, 5).unwrap())
    );
}

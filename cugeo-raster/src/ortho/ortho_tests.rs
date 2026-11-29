// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn identity_rpc() -> RpcModel {
    let mut values = [0.0; GEOTIFF_RPC_VALUE_COUNT];
    values[2] = -0.5; // LINE_OFF cancels RPC centre-to-corner +0.5.
    values[3] = -0.5; // SAMP_OFF cancels RPC centre-to-corner +0.5.
    values[7] = 1.0;
    values[8] = 1.0;
    values[9] = 1.0;
    values[10] = 1.0;
    values[11] = 1.0;
    values[14] = 1.0; // line numerator P
    values[32] = 1.0; // line denominator 1
    values[53] = 1.0; // sample numerator L
    values[72] = 1.0; // sample denominator 1
    RpcModel::from_geotiff_tag(&values).unwrap()
}

fn terrain_plan(width: usize, height: usize, transform: [f64; 6]) -> Arc<TerrainPlan> {
    Arc::new(
        TerrainPlan::raster(
            TerrainGrid::new(width, height, transform, "EPSG:4326").unwrap(),
            TerrainOptions {
                interpolation: Interpolation::Nearest,
                dtype: TerrainDataType::F64,
                scale: 1.0,
                offset: 0.0,
                nodata: None,
                units: TerrainUnit::Metre,
                vertical_reference: TerrainVerticalReference::Wgs84Ellipsoid,
            },
        )
        .unwrap(),
    )
}

fn plan(
    width: usize,
    height: usize,
    transform: [f64; 6],
    interpolation: Interpolation,
) -> Arc<OrthorectifyPlan> {
    let destination = OrthorectifyGrid::new(width, height, transform, "EPSG:4326").unwrap();
    let options = OrthorectifyOptions::new(
        width,
        height,
        1,
        DataType::U8,
        destination,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation,
            source_nodata: None,
            output_fill: 255.0,
        },
    )
    .unwrap();
    Arc::new(
        OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(identity_rpc())),
            terrain_plan(width, height, transform),
            options,
        )
        .unwrap(),
    )
}

unsafe fn terrain_view<'a>(
    values: &'a [f64],
    width: usize,
    height: usize,
    validity: Option<&'a [u8]>,
) -> TerrainView<'a> {
    TerrainView::from_raw(
        values.as_ptr().cast(),
        std::mem::size_of_val(values),
        width,
        height,
        width * std::mem::size_of::<f64>(),
        std::mem::size_of::<f64>(),
        TerrainDataType::F64,
        validity,
    )
    .unwrap()
}

unsafe fn source_view(values: &[u8], width: usize, height: usize) -> Raster<'_> {
    Raster::from_raw(
        values.as_ptr(),
        values.len(),
        width,
        height,
        1,
        width,
        1,
        1,
        DataType::U8,
    )
    .unwrap()
}

unsafe fn destination_view(values: &mut [u8], width: usize, height: usize) -> RasterMut<'_> {
    let extent = values.len();
    RasterMut::from_raw(
        values.as_mut_ptr(),
        extent,
        width,
        height,
        1,
        width,
        1,
        1,
        DataType::U8,
    )
    .unwrap()
}

#[test]
fn terrain_window_is_exact_and_supports_caller_workspace() {
    let plan = plan(4, 3, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], Interpolation::Nearest);
    let tile = OrthorectifyTile::new(1, 1, 2, 1).unwrap();
    let expected = Some(PixelWindow::new(1, 1, 2, 1).unwrap());
    assert_eq!(plan.terrain_window_host(tile).unwrap(), expected);

    let mut x = [f64::NAN; 2];
    let mut y = [f64::NAN; 2];
    let mut status = [255u8; 2];
    assert_eq!(
        plan.terrain_window_host_into(tile, &mut x, &mut y, &mut status)
            .unwrap(),
        expected
    );
    assert_eq!(x, [1.5, 2.5]);
    assert_eq!(y, [1.5, 1.5]);
    assert_eq!(status, [0, 0]);

    for axis in 0..3 {
        for extent in [1, 3] {
            let mut lengths = [2; 3];
            lengths[axis] = extent;
            let mut x = [42.0; 3];
            let mut y = [43.0; 3];
            let mut status = [255u8; 3];
            assert!(matches!(
                plan.terrain_window_host_into(
                    tile,
                    &mut x[..lengths[0]],
                    &mut y[..lengths[1]],
                    &mut status[..lengths[2]],
                ),
                Err(Error::Buffer(_))
            ));
            assert_eq!(x, [42.0; 3]);
            assert_eq!(y, [43.0; 3]);
            assert_eq!(status, [255; 3]);
        }
    }
}

#[test]
fn geometry_reports_exact_roi_and_full_source_convenience_samples() {
    let (width, height) = (4, 3);
    let plan = plan(
        width,
        height,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Bilinear,
    );
    let terrain_values = vec![0.0; width * height];
    let geometry = plan
        .geometry_host(
            unsafe { terrain_view(&terrain_values, width, height, None) },
            OrthorectifyTile::new(1, 1, 2, 2).unwrap(),
        )
        .unwrap();
    assert_eq!(
        geometry.source_window(),
        Some(PixelWindow::new(1, 1, 2, 2).unwrap())
    );
    assert_eq!(geometry.receipt().eligible_pixels, 4);

    let source_values = (0..width * height)
        .map(|value| value as u8)
        .collect::<Vec<_>>();
    let mut destination_values = vec![0u8; width * height];
    let mut statuses = vec![PixelStatus::SensorFailure; width * height];
    let mut validity = vec![0u8; (width * height).div_ceil(8)];
    let receipt = plan
        .orthorectify_host(
            unsafe { source_view(&source_values, width, height) },
            unsafe { terrain_view(&terrain_values, width, height, None) },
            unsafe { destination_view(&mut destination_values, width, height) },
            None,
            Some(&mut validity),
            &mut statuses,
        )
        .unwrap();
    assert_eq!(destination_values, source_values);
    assert!(statuses.iter().all(|status| *status == PixelStatus::Valid));
    assert_eq!(receipt.valid_pixels, (width * height) as u64);
    assert_eq!(validity, vec![0xff, 0x0f]);
}

#[test]
fn caller_scratch_geometry_is_exact_and_retained_through_sampling() {
    let (width, height) = (3, 2);
    let plan = plan(
        width,
        height,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
    );
    let tile = OrthorectifyTile::new(1, 0, 2, 2).unwrap();
    let layout = plan.geometry_host_scratch_layout(tile).unwrap();
    assert_eq!(layout.pixels, 4);
    assert_eq!(layout.bytes, 26 * layout.pixels);
    assert_eq!(layout.alignment, 8);

    let mut words = vec![0u64; layout.bytes.div_ceil(std::mem::size_of::<u64>())];
    let scratch =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), layout.bytes) };
    let terrain_values = vec![0.0; width * height];
    let geometry = plan
        .geometry_host_into(
            unsafe { terrain_view(&terrain_values, width, height, None) },
            tile,
            scratch,
        )
        .unwrap();
    assert_eq!(
        geometry.source_window(),
        Some(PixelWindow::new(1, 0, 2, 2).unwrap())
    );
    assert!(geometry
        .detailed_status()
        .iter()
        .all(|status| *status == OrthorectifyDetailedStatus::Valid));
    let (source_x, source_y) = geometry.source_coordinates();
    assert_eq!(source_x, [1.5, 2.5, 1.5, 2.5]);
    assert_eq!(source_y, [0.5, 0.5, 1.5, 1.5]);

    let source_roi = [1u8, 2, 3, 4];
    let mut output = [0u8; 4];
    let mut status = [PixelStatus::SensorFailure; 4];
    let receipt = plan
        .sample_host_view(
            &geometry,
            Some(unsafe { source_view(&source_roi, 2, 2) }),
            Some((1, 0)),
            unsafe { destination_view(&mut output, 2, 2) },
            None,
            None,
            &mut status,
        )
        .unwrap();
    assert_eq!(output, source_roi);
    assert_eq!(receipt.valid_pixels, 4);
    assert_eq!(status, [PixelStatus::Valid; 4]);

    let mut short = vec![0xabab_abab_abab_ababu64; layout.bytes.div_ceil(8)];
    let short_bytes = unsafe {
        std::slice::from_raw_parts_mut(
            short.as_mut_ptr().cast::<u8>(),
            layout.bytes.saturating_sub(1),
        )
    };
    assert!(matches!(
        plan.geometry_host_into(
            unsafe { terrain_view(&terrain_values, width, height, None) },
            tile,
            short_bytes,
        ),
        Err(Error::Buffer(_))
    ));
    assert!(short.iter().all(|word| *word == 0xabab_abab_abab_abab));
}

#[test]
fn caller_geometry_scratch_misalignment_is_buffer_and_nonmutating() {
    let plan = plan(3, 2, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], Interpolation::Nearest);
    let tile = OrthorectifyTile::new(1, 0, 2, 2).unwrap();
    let layout = plan.geometry_host_scratch_layout(tile).unwrap();
    let terrain_values = [0.0; 6];
    let mut words = vec![0xabab_abab_abab_ababu64; layout.bytes.div_ceil(8) + 1];
    let scratch =
        unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 8) };
    assert!(matches!(
        plan.geometry_host_into(
            unsafe { terrain_view(&terrain_values, 3, 2, None) },
            tile,
            &mut scratch[1..layout.bytes + 1],
        ),
        Err(Error::Buffer(_))
    ));
    assert!(scratch.iter().all(|byte| *byte == 0xab));
}

#[test]
fn terrain_vertical_reference_selects_the_plan_constructor() {
    let sensor = Arc::new(SensorModelHandle::rpc(identity_rpc()));
    let options = OrthorectifyOptions::new(
        1,
        1,
        1,
        DataType::U8,
        OrthorectifyGrid::new(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:4326").unwrap(),
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
        },
    )
    .unwrap();
    let ellipsoidal = terrain_plan(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let mut orthometric_options = *ellipsoidal.options();
    orthometric_options.vertical_reference = TerrainVerticalReference::Orthometric;
    let orthometric =
        Arc::new(TerrainPlan::raster(ellipsoidal.grid().clone(), orthometric_options).unwrap());
    let datum = TerrainVerticalDatum::new("EPSG:4326+5703", std::env::temp_dir(), Some(2010.0));

    assert!(matches!(
        OrthorectifyPlan::new(
            Arc::clone(&sensor),
            Arc::clone(&orthometric),
            options.clone()
        ),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        OrthorectifyPlan::with_vertical_datum(
            Arc::clone(&sensor),
            ellipsoidal,
            options.clone(),
            datum.clone()
        ),
        Err(Error::InvalidArgument(_))
    ));
    let missing = TerrainVerticalDatum::new(
        "EPSG:4326+5703",
        std::env::temp_dir().join("cugeo-raster-missing-grid-directory"),
        None,
    );
    assert!(matches!(
        OrthorectifyPlan::with_vertical_datum(
            Arc::clone(&sensor),
            Arc::clone(&orthometric),
            options.clone(),
            missing
        ),
        Err(Error::InvalidArgument(_))
    ));
    let invalid_epoch =
        TerrainVerticalDatum::new("EPSG:4326+5703", std::env::temp_dir(), Some(f64::NAN));
    assert!(matches!(
        OrthorectifyPlan::with_vertical_datum(sensor, orthometric, options, invalid_epoch),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn cugeo_proj_transforms_projected_destination_coordinates_for_both_host_stages() {
    let mut values = *identity_rpc().geotiff_tag();
    values[2] = 0.0;
    values[3] = 0.0;
    values[5] = 3.0;
    let sensor = Arc::new(SensorModelHandle::rpc(
        RpcModel::from_geotiff_tag(&values).unwrap(),
    ));
    let terrain = terrain_plan(1, 1, [2.5, 1.0, 0.0, -0.5, 0.0, 1.0]);
    let destination =
        OrthorectifyGrid::new(1, 1, [499_999.5, 1.0, 0.0, -0.5, 0.0, 1.0], "EPSG:32631").unwrap();
    let options = OrthorectifyOptions::new(
        1,
        1,
        1,
        DataType::U8,
        destination,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 255.0,
        },
    )
    .unwrap();
    let plan = Arc::new(OrthorectifyPlan::new(sensor, terrain, options).unwrap());
    let terrain_values = [12.0f64];
    let geometry = plan
        .geometry_host(
            unsafe { terrain_view(&terrain_values, 1, 1, None) },
            OrthorectifyTile::new(0, 0, 1, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(
        geometry.source_window(),
        Some(PixelWindow::new(0, 0, 1, 1).unwrap())
    );
    assert_eq!(
        geometry.detailed_status,
        [OrthorectifyDetailedStatus::Valid]
    );
    assert!((geometry.source_x[0] - 0.5).abs() < 1e-9);
    assert!((geometry.source_y[0] - 0.5).abs() < 1e-9);

    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<OrthorectifyPlan>();
    assert_send_sync::<OrthorectifyGeometry>();
}

#[test]
fn exact_bilinear_roi_includes_only_nonzero_weight_contributors() {
    let mut values = *identity_rpc().geotiff_tag();
    values[3] = -0.25; // destination x=0.5 maps to source x=0.75.
    let destination =
        OrthorectifyGrid::new(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:4326").unwrap();
    let options = OrthorectifyOptions::new(
        2,
        2,
        1,
        DataType::U8,
        destination,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Bilinear,
            source_nodata: None,
            output_fill: 255.0,
        },
    )
    .unwrap();
    let plan = Arc::new(
        OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(
                RpcModel::from_geotiff_tag(&values).unwrap(),
            )),
            terrain_plan(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            options,
        )
        .unwrap(),
    );
    let terrain_values = [0.0f64];
    let geometry = plan
        .geometry_host(
            unsafe { terrain_view(&terrain_values, 1, 1, None) },
            OrthorectifyTile::new(0, 0, 1, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(
        geometry.source_window(),
        Some(PixelWindow::new(0, 0, 2, 1).unwrap())
    );
    let source = [0u8, 100];
    let mut destination = [0u8];
    let mut status = [PixelStatus::SensorFailure];
    plan.sample_host(
        &geometry,
        Some(unsafe { source_view(&source, 2, 1) }),
        Some((0, 0)),
        unsafe { destination_view(&mut destination, 1, 1) },
        None,
        None,
        &mut status,
    )
    .unwrap();
    assert_eq!(destination, [25]);
    assert_eq!(status, [PixelStatus::Valid]);
}

#[test]
fn sampling_honors_positive_planar_and_padded_multiband_strides() {
    let destination =
        OrthorectifyGrid::new(2, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:4326").unwrap();
    let options = OrthorectifyOptions::new(
        2,
        1,
        2,
        DataType::U16,
        destination,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 65535.0,
        },
    )
    .unwrap();
    let plan = Arc::new(
        OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(identity_rpc())),
            terrain_plan(2, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            options,
        )
        .unwrap(),
    );
    let terrain_values = [0.0f64; 2];
    let geometry = plan
        .geometry_host(
            unsafe { terrain_view(&terrain_values, 2, 1, None) },
            OrthorectifyTile::new(0, 0, 2, 1).unwrap(),
        )
        .unwrap();

    // Two planar bands: band 0 = [10, 20], band 1 = [30, 40].
    let source_values = [10u16, 20, 30, 40];
    let source = unsafe {
        Raster::from_raw(
            source_values.as_ptr().cast(),
            std::mem::size_of_val(&source_values),
            2,
            1,
            2,
            4,
            2,
            4,
            DataType::U16,
        )
        .unwrap()
    };
    // Interleaved output has one u16 padding slot after every pixel.
    let mut destination_values = [999u16; 6];
    let destination_extent = std::mem::size_of_val(&destination_values);
    let destination = unsafe {
        RasterMut::from_raw(
            destination_values.as_mut_ptr().cast(),
            destination_extent,
            2,
            1,
            2,
            12,
            6,
            2,
            DataType::U16,
        )
        .unwrap()
    };
    let mut status = [PixelStatus::SensorFailure; 2];
    plan.sample_host(
        &geometry,
        Some(source),
        Some((0, 0)),
        destination,
        None,
        None,
        &mut status,
    )
    .unwrap();
    assert_eq!(destination_values, [10, 30, 999, 20, 40, 999]);
    assert_eq!(status, [PixelStatus::Valid; 2]);
}

#[test]
fn sampled_terrain_height_changes_rpc_geometry_before_image_sampling() {
    let mut values = *identity_rpc().geotiff_tag();
    values[55] = 1.0; // sample numerator H
    let destination =
        OrthorectifyGrid::new(2, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], "EPSG:4326").unwrap();
    let options = OrthorectifyOptions::new(
        3,
        1,
        1,
        DataType::U8,
        destination,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 255.0,
        },
    )
    .unwrap();
    let plan = Arc::new(
        OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(
                RpcModel::from_geotiff_tag(&values).unwrap(),
            )),
            terrain_plan(2, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            options,
        )
        .unwrap(),
    );
    let terrain_values = [0.0f64, 1.0];
    let geometry = plan
        .geometry_host(
            unsafe { terrain_view(&terrain_values, 2, 1, None) },
            OrthorectifyTile::new(0, 0, 2, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(geometry.source_x, [0.5, 2.5]);
    assert_eq!(
        geometry.source_window(),
        Some(PixelWindow::new(0, 0, 3, 1).unwrap())
    );
    let source = [10u8, 20, 30];
    let mut destination = [0u8; 2];
    let mut status = [PixelStatus::SensorFailure; 2];
    plan.sample_host(
        &geometry,
        Some(unsafe { source_view(&source, 3, 1) }),
        Some((0, 0)),
        unsafe { destination_view(&mut destination, 2, 1) },
        None,
        None,
        &mut status,
    )
    .unwrap();
    assert_eq!(destination, [10, 30]);
    assert_eq!(status, [PixelStatus::Valid; 2]);
}

#[test]
fn tiled_and_whole_execution_agree_including_partial_final_tiles() {
    let (width, height) = (5, 3);
    let plan = plan(
        width,
        height,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
    );
    let terrain_values = vec![25.0; width * height];
    let source_values = (0..width * height)
        .map(|value| (value * 7) as u8)
        .collect::<Vec<_>>();
    let mut whole = vec![0u8; width * height];
    let mut whole_status = vec![PixelStatus::SensorFailure; width * height];
    plan.orthorectify_host(
        unsafe { source_view(&source_values, width, height) },
        unsafe { terrain_view(&terrain_values, width, height, None) },
        unsafe { destination_view(&mut whole, width, height) },
        None,
        None,
        &mut whole_status,
    )
    .unwrap();

    let tiles = plan.tiles(2, 2).unwrap();
    assert_eq!(tiles.last().unwrap().width, 1);
    assert_eq!(tiles.last().unwrap().height, 1);
    let mut tiled = vec![0u8; width * height];
    for tile in tiles {
        let geometry = plan
            .geometry_host(
                unsafe { terrain_view(&terrain_values, width, height, None) },
                tile,
            )
            .unwrap();
        let window = geometry.source_window().unwrap();
        assert_eq!(
            window,
            PixelWindow::new(tile.x, tile.y, tile.width, tile.height).unwrap()
        );
        let mut roi = Vec::with_capacity(window.width * window.height);
        for row in window.y..window.y + window.height {
            roi.extend_from_slice(
                &source_values[row * width + window.x..row * width + window.x + window.width],
            );
        }
        let mut output = vec![0u8; tile.width * tile.height];
        let mut tile_status = vec![PixelStatus::SensorFailure; output.len()];
        plan.sample_host(
            &geometry,
            Some(unsafe { source_view(&roi, window.width, window.height) }),
            Some((window.x, window.y)),
            unsafe { destination_view(&mut output, tile.width, tile.height) },
            None,
            None,
            &mut tile_status,
        )
        .unwrap();
        assert!(tile_status
            .iter()
            .all(|status| *status == PixelStatus::Valid));
        for row in 0..tile.height {
            tiled[(tile.y + row) * width + tile.x..(tile.y + row) * width + tile.x + tile.width]
                .copy_from_slice(&output[row * tile.width..(row + 1) * tile.width]);
        }
    }
    assert_eq!(tiled, whole);
    assert_eq!(whole, source_values);
}

#[test]
fn failures_remain_distinct_and_unused_validity_bits_are_preserved() {
    let (width, height) = (2, 2);
    let plan = plan(
        width,
        height,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
    );
    let terrain_values = vec![0.0; width * height];
    let terrain_validity = [0b1111_1110];
    let source_values = [1u8, 2, 3, 4];
    let source_validity = [0b1111_1101];
    let mut destination = [99u8; 4];
    let mut status = [PixelStatus::Valid; 4];
    let mut destination_validity = [0b1111_0000];
    let receipt = plan
        .orthorectify_host(
            unsafe { source_view(&source_values, width, height) },
            unsafe { terrain_view(&terrain_values, width, height, Some(&terrain_validity)) },
            unsafe { destination_view(&mut destination, width, height) },
            Some(&source_validity),
            Some(&mut destination_validity),
            &mut status,
        )
        .unwrap();
    assert_eq!(destination, [255, 255, 3, 4]);
    assert_eq!(
        status,
        [
            PixelStatus::TerrainFailure,
            PixelStatus::SourceNodata,
            PixelStatus::Valid,
            PixelStatus::Valid,
        ]
    );
    assert_eq!(destination_validity, [0b1111_1100]);
    assert_eq!(receipt.valid_pixels, 2);
    assert_eq!(receipt.failures.terrain_nodata, 1);
    assert_eq!(receipt.failures.source_nodata, 1);
}

#[test]
fn exact_roi_origin_is_required_before_any_destination_write() {
    let (width, height) = (4, 2);
    let plan = plan(
        width,
        height,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        Interpolation::Nearest,
    );
    let terrain_values = vec![0.0; width * height];
    let geometry = plan
        .geometry_host(
            unsafe { terrain_view(&terrain_values, width, height, None) },
            OrthorectifyTile::new(2, 0, 2, 2).unwrap(),
        )
        .unwrap();
    let source = [1u8, 2, 3, 4];
    let mut destination = [77u8; 4];
    let mut status = [PixelStatus::SensorFailure; 4];
    let error = plan
        .sample_host(
            &geometry,
            Some(unsafe { source_view(&source, 2, 2) }),
            Some((0, 0)),
            unsafe { destination_view(&mut destination, 2, 2) },
            None,
            None,
            &mut status,
        )
        .unwrap_err();
    assert!(matches!(error, Error::InvalidArgument(_)));
    assert_eq!(destination, [77; 4]);
    assert_eq!(status, [PixelStatus::SensorFailure; 4]);
}

#[test]
fn empty_source_roi_can_be_sampled_without_a_source_view() {
    let transform = [10.0, 1.0, 0.0, 10.0, 0.0, 1.0];
    let plan = plan(1, 1, transform, Interpolation::Nearest);
    let terrain_values = [0.0f64];
    let geometry = plan
        .geometry_host(
            unsafe { terrain_view(&terrain_values, 1, 1, None) },
            OrthorectifyTile::new(0, 0, 1, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(geometry.source_window(), None);
    assert_eq!(geometry.receipt().failures.source_coverage, 1);
    let mut destination = [0u8];
    let mut status = [PixelStatus::Valid];
    let receipt = plan
        .sample_host(
            &geometry,
            None,
            None,
            unsafe { destination_view(&mut destination, 1, 1) },
            None,
            None,
            &mut status,
        )
        .unwrap();
    assert_eq!(destination, [255]);
    assert_eq!(status, [PixelStatus::OutsideSource]);
    assert_eq!(receipt.valid_pixels, 0);
}

mod bilinear_edge_oracle {
    pub struct Case {
        pub name: &'static str,
        pub source_shape: [usize; 2],
        pub destination_shape: [usize; 2],
        pub transform: [f64; 6],
        pub source: &'static [f32],
        pub values: &'static [f32],
        pub status: &'static [u8],
    }
    include!("../../tests/bilinear_edges/cases.rs");
}

#[test]
fn image_edges_and_degenerate_sources_match_gdal() {
    for case in bilinear_edge_oracle::CASES {
        let [sh, sw] = case.source_shape;
        let [dh, dw] = case.destination_shape;
        let destination = OrthorectifyGrid::new(dw, dh, case.transform, "EPSG:4326").unwrap();
        let options = OrthorectifyOptions::new(
            sw,
            sh,
            1,
            DataType::F32,
            destination,
            WarpOptions {
                nodata_policy: crate::warp::NodataPolicy::AnyBand,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Bilinear,
                source_nodata: None,
                output_fill: -999.0,
            },
        )
        .unwrap();
        let plan = Arc::new(
            OrthorectifyPlan::new(
                Arc::new(SensorModelHandle::rpc(identity_rpc())),
                terrain_plan(dw, dh, case.transform),
                options,
            )
            .unwrap(),
        );
        let terrain_values = vec![0f64; dw * dh];
        let mut output = vec![0f32; dw * dh];
        let mut status = vec![PixelStatus::SensorFailure; output.len()];
        let mut validity = vec![0xa5; output.len().div_ceil(8)];
        unsafe {
            let source = Raster::from_raw(
                case.source.as_ptr().cast(),
                std::mem::size_of_val(case.source),
                sw,
                sh,
                1,
                sw * 4,
                4,
                4,
                DataType::F32,
            )
            .unwrap();
            let destination = RasterMut::from_raw(
                output.as_mut_ptr().cast(),
                output.len() * 4,
                dw,
                dh,
                1,
                dw * 4,
                4,
                4,
                DataType::F32,
            )
            .unwrap();
            plan.orthorectify_host(
                source,
                terrain_view(&terrain_values, dw, dh, None),
                destination,
                None,
                Some(&mut validity),
                &mut status,
            )
            .unwrap();
        }
        assert_eq!(output, case.values, "{}", case.name);
        for (index, expected) in case.status.iter().copied().enumerate() {
            assert_eq!(status[index] as u8, expected, "{} pixel {index}", case.name);
            assert_eq!(
                (validity[index / 8] >> (index % 8)) & 1,
                u8::from(expected == 0),
                "{} pixel {index}",
                case.name
            );
        }
    }
}

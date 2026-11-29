// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::memory::Layout;
use cugeo_raster::{
    ComputeRoute, DataType, Error, GeoGrid, Interpolation, PixelStatus, Raster, RasterMut,
    ReprojectPlan, WarpOptions,
};

fn raster(values: &[u16], width: usize, height: usize) -> Raster<'_> {
    unsafe {
        Raster::from_raw(
            values.as_ptr().cast(),
            values.len() * 2,
            width,
            height,
            1,
            width * 2,
            2,
            2,
            DataType::U16,
        )
        .unwrap()
    }
}

fn raster_mut(values: &mut [u16], width: usize, height: usize) -> RasterMut<'_> {
    unsafe {
        RasterMut::from_raw(
            values.as_mut_ptr().cast(),
            values.len() * 2,
            width,
            height,
            1,
            width * 2,
            2,
            2,
            DataType::U16,
        )
        .unwrap()
    }
}

fn options() -> WarpOptions {
    WarpOptions {
        nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
        invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
        interpolation: Interpolation::Nearest,
        source_nodata: None,
        output_fill: 65535.0,
    }
}

#[test]
fn imagery_grids_share_the_frozen_near_singular_boundary() {
    let unit_roundoff = f64::EPSILON / 2.0;
    let gamma_8 = (8.0 * unit_roundoff) / (1.0 - 8.0 * unit_roundoff);
    assert!(GeoGrid::new(1, 1, [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]).is_err());
    assert!(GeoGrid::new(1, 1, [0.0, 1.0, 1.0, 0.0, 1.0, 1.0 + gamma_8],).is_err());
    assert!(GeoGrid::new(1, 1, [0.0, 1.0, 1.0, 0.0, 1.0, 1.0 + gamma_8 * 8.0],).is_ok());
    assert!(GeoGrid::new(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0e-15]).is_ok());
    assert!(GeoGrid::new(1, 1, [0.0, -1.0, 0.0, 0.0, 0.0, 1.0e-15]).is_ok());
}

#[test]
fn plan_revalidates_public_grid_fields_and_inverse_representability() {
    let identity = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let invalid_source = GeoGrid {
        width: 0,
        height: 1,
        transform: identity,
    };
    let destination = GeoGrid::new(1, 1, identity).unwrap();
    assert!(ReprojectPlan::new(
        invalid_source,
        "EPSG:4326",
        destination,
        "EPSG:4326",
        1,
        DataType::U16,
        options(),
        None
    )
    .is_err());

    let source = GeoGrid::new(1, 1, identity).unwrap();
    let invalid_destination = GeoGrid {
        width: 1,
        height: 1,
        transform: [0.0; 6],
    };
    assert!(ReprojectPlan::new(
        source,
        "EPSG:4326",
        invalid_destination,
        "EPSG:4326",
        1,
        DataType::U16,
        options(),
        None
    )
    .is_err());

    let unrepresentable_inverse = GeoGrid {
        width: 1,
        height: 1,
        transform: [0.0, 1.0e-310, 0.0, 0.0, 0.0, 1.0e-310],
    };
    assert!(ReprojectPlan::new(
        unrepresentable_inverse,
        "EPSG:4326",
        destination,
        "EPSG:4326",
        1,
        DataType::U16,
        options(),
        None
    )
    .is_err());
}

#[test]
fn a_crs_proj_refuses_is_an_invalid_argument() {
    // PROJ 9.8.1's database has no EPSG:999999; cugeo-proj reports INVALID_CRS.
    let grid = GeoGrid::new(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let error = ReprojectPlan::new(
        grid,
        "EPSG:4326",
        grid,
        "EPSG:999999",
        1,
        DataType::U16,
        options(),
        None,
    )
    .err()
    .expect("EPSG:999999 must not plan");
    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

#[test]
fn plan_separates_forward_destination_from_inverse_required_source() {
    let identity = GeoGrid::new(1, 1, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let forward_only_destination = GeoGrid {
        width: 1,
        height: 1,
        transform: [0.0, 1.0e-310, 0.0, 0.0, 0.0, 1.0e-310],
    };
    ReprojectPlan::new(
        identity,
        "EPSG:32631",
        forward_only_destination,
        "EPSG:4326",
        1,
        DataType::U16,
        options(),
        None,
    )
    .unwrap();

    for scale in [1.0e-300, 1.0e300] {
        let source = GeoGrid::new(1, 1, [0.0, scale, 0.0, 0.0, 0.0, -scale]).unwrap();
        ReprojectPlan::new(
            source,
            "EPSG:32631",
            identity,
            "EPSG:4326",
            1,
            DataType::U16,
            options(),
            None,
        )
        .unwrap();
    }
}

#[test]
fn destination_grid_coordinates_flow_through_cugeo_proj_before_sampling() {
    let source_grid = GeoGrid::new(1, 1, [499995.0, 10.0, 0.0, -5.0, 0.0, 10.0]).unwrap();
    let destination_grid = GeoGrid::new(1, 1, [2.9995, 0.001, 0.0, -0.0005, 0.0, 0.001]).unwrap();
    let plan = ReprojectPlan::new(
        source_grid,
        "EPSG:32631",
        destination_grid,
        "EPSG:4326",
        1,
        DataType::U16,
        options(),
        None,
    )
    .unwrap();
    let source = [42];
    let mut destination = [0];
    let mut status = [PixelStatus::CoordinateFailure];
    plan.warp_host(
        raster(&source, 1, 1),
        raster_mut(&mut destination, 1, 1),
        None,
        None,
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(destination, [42]);
    assert_eq!(status, [PixelStatus::Valid]);
    assert!(plan
        .explain_json()
        .contains("\"coordinate_backend\":\"cugeo_proj\""));
    assert_eq!(plan.cuda_scratch_bytes(3, 2).unwrap(), 198);
}

#[test]
fn coordinate_failures_are_distinct_from_source_coverage() {
    let source_grid = GeoGrid::new(1, 1, [499995.0, 10.0, 0.0, -5.0, 0.0, 10.0]).unwrap();
    let destination_grid = GeoGrid::new(1, 1, [2.9995, 0.001, 0.0, 90.9995, 0.0, 0.001]).unwrap();
    let plan = ReprojectPlan::new(
        source_grid,
        "EPSG:32631",
        destination_grid,
        "EPSG:4326",
        1,
        DataType::U16,
        options(),
        None,
    )
    .unwrap();
    let source = [42];
    let mut destination = [0];
    let mut status = [PixelStatus::Valid];
    plan.warp_host(
        raster(&source, 1, 1),
        raster_mut(&mut destination, 1, 1),
        None,
        None,
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(destination, [65535]);
    assert_eq!(status, [PixelStatus::CoordinateFailure]);
}

#[test]
fn rotated_grids_preserve_identity_without_axis_reordering() {
    let source_grid = GeoGrid::new(1, 1, [499_994.0, 10.0, 2.0, -4.0, -2.0, 10.0]).unwrap();
    let destination_grid = GeoGrid::new(1, 1, [2.9995, 0.001, 0.0, -0.0005, 0.0, 0.001]).unwrap();
    let plan = ReprojectPlan::new(
        source_grid,
        "EPSG:32631",
        destination_grid,
        "EPSG:4326",
        1,
        DataType::U16,
        options(),
        None,
    )
    .unwrap();
    let source = [11];
    let mut destination = [0];
    let mut status = [PixelStatus::CoordinateFailure];
    plan.warp_host(
        raster(&source, 1, 1),
        raster_mut(&mut destination, 1, 1),
        None,
        None,
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(destination, source);
    assert_eq!(status, [PixelStatus::Valid]);
}

#[test]
fn antimeridian_edge_is_valid_geometry_but_outside_the_source_tile() {
    let source_grid = GeoGrid::new(1, 1, [499995.0, 10.0, 0.0, -5.0, 0.0, 10.0]).unwrap();
    let destination_grid = GeoGrid::new(1, 1, [179.9995, 0.001, 0.0, -0.0005, 0.0, 0.001]).unwrap();
    let plan = ReprojectPlan::new(
        source_grid,
        "EPSG:32660",
        destination_grid,
        "EPSG:4326",
        1,
        DataType::U16,
        options(),
        None,
    )
    .unwrap();
    let source = [7];
    let mut destination = [0];
    let mut status = [PixelStatus::Valid];
    plan.warp_host(
        raster(&source, 1, 1),
        raster_mut(&mut destination, 1, 1),
        None,
        None,
        &mut status,
        (0, 0),
    )
    .unwrap();
    assert_eq!(destination, [65535]);
    assert_eq!(status, [PixelStatus::OutsideSource]);
}

#[test]
fn bsq_source_reprojects_directly_into_bip_without_conversion() {
    let source_grid = GeoGrid::new(2, 1, [499_995.0, 10.0, 0.0, -5.0, 0.0, 10.0]).unwrap();
    let destination_grid =
        GeoGrid::new(2, 1, [2.99996, 0.00008, 0.0, -0.0005, 0.0, 0.001]).unwrap();
    let plan = ReprojectPlan::new(
        source_grid,
        "EPSG:32631",
        destination_grid,
        "EPSG:4326",
        3,
        DataType::U16,
        options(),
        None,
    )
    .unwrap();
    let source = [10u16, 20, 30, 40, 50, 60];
    let mut destination = [0u16; 6];
    let source = unsafe {
        Raster::from_raw(
            source.as_ptr().cast(),
            std::mem::size_of_val(&source),
            2,
            1,
            3,
            2 * std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            2 * std::mem::size_of::<u16>(),
            DataType::U16,
        )
    }
    .unwrap();
    let destination_view = unsafe {
        RasterMut::from_raw(
            destination.as_mut_ptr().cast(),
            std::mem::size_of_val(&destination),
            2,
            1,
            3,
            2 * 3 * std::mem::size_of::<u16>(),
            3 * std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            DataType::U16,
        )
    }
    .unwrap();
    let mut status = [PixelStatus::CoordinateFailure; 2];
    let receipt = plan
        .warp_host_with_receipt(source, destination_view, None, None, &mut status, (0, 0))
        .unwrap();
    assert_eq!(destination, [10, 30, 50, 20, 40, 60]);
    assert_eq!(status, [PixelStatus::Valid; 2]);
    assert_eq!(receipt.source_layout, Some(Layout::TightlyPackedBsq));
    assert_eq!(receipt.destination_layout, Layout::TightlyPackedBip);
    assert_eq!(receipt.route, ComputeRoute::Bsq);
    assert_eq!(receipt.layout_conversion_bytes, 0);
    assert_eq!(receipt.copy_bytes, 0);
}

mod bilinear_edges;
mod reproject_edges {
    use super::bilinear_edges::Case;
    include!("bilinear_edges/reproject_cases.rs");
}

#[test]
fn windowed_bilinear_edges_and_degenerate_sources_match_gdal() {
    bilinear_edges::check_host((1, 1));
    for case in reproject_edges::CASES {
        let [sh, sw] = case.source_shape;
        let [dh, dw] = case.destination_shape;
        let plan = ReprojectPlan::new(
            GeoGrid::new(sw, sh, reproject_edges::SOURCE_GRID).unwrap(),
            &format!("EPSG:{}", reproject_edges::SOURCE_EPSG),
            GeoGrid::new(dw, dh, case.transform).unwrap(),
            &format!("EPSG:{}", reproject_edges::DESTINATION_EPSG),
            1,
            DataType::F32,
            WarpOptions {
                nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Bilinear,
                source_nodata: None,
                output_fill: -999.0,
            },
            None,
        )
        .unwrap();
        let layout = plan.host_scratch_layout((1, 1)).unwrap();
        let mut scratch = vec![0u64; layout.bytes.div_ceil(8)];
        for row in 0..dh {
            for column in 0..dw {
                let coordinates = plan
                    .coordinates_host_into((column, row), (1, 1), unsafe {
                        std::slice::from_raw_parts_mut(
                            scratch.as_mut_ptr().cast(),
                            scratch.len() * 8,
                        )
                    })
                    .unwrap();
                let window = coordinates.source_window();
                let source_values: Vec<f32> = window
                    .map(|w| {
                        (w.y..w.y + w.height)
                            .flat_map(|y| {
                                case.source[y * sw + w.x..y * sw + w.x + w.width]
                                    .iter()
                                    .copied()
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let source = window.map(|w| unsafe {
                    Raster::from_raw(
                        source_values.as_ptr().cast(),
                        source_values.len() * 4,
                        w.width,
                        w.height,
                        1,
                        w.width * 4,
                        4,
                        4,
                        DataType::F32,
                    )
                    .unwrap()
                });
                let mut output = [0f32];
                let mut status = [PixelStatus::CoordinateFailure];
                let mut validity = [0xa5u8];
                let destination = unsafe {
                    RasterMut::from_raw(
                        output.as_mut_ptr().cast(),
                        4,
                        1,
                        1,
                        1,
                        4,
                        4,
                        4,
                        DataType::F32,
                    )
                    .unwrap()
                };
                plan.warp_host_window(
                    &coordinates,
                    source,
                    destination,
                    None,
                    Some(&mut validity),
                    &mut status,
                )
                .unwrap();
                let index = row * dw + column;
                assert_eq!(
                    status[0] as u8,
                    case.status[index],
                    "{} pixel {index}: {:?} {:?} {:?}",
                    case.name,
                    coordinates.source_coordinates(),
                    coordinates.coordinate_status(),
                    window
                );
                assert!(
                    (output[0] - case.values[index]).abs() <= reproject_edges::ABSOLUTE_TOLERANCE,
                    "{} pixel {index}: {} != {}",
                    case.name,
                    output[0],
                    case.values[index]
                );
                assert_eq!(
                    status[0] as u8, case.status[index],
                    "{} pixel {index}",
                    case.name
                );
                assert_eq!(
                    validity[0] & 1,
                    u8::from(case.status[index] == 0),
                    "{} pixel {index}",
                    case.name
                );
            }
        }
    }
}

#[test]
fn bounded_preparation_preserves_complete_literal_identity_and_pixels() {
    for name in [
        "declared chart ".repeat(4096),
        "définition 地図 ".repeat(4096),
    ] {
        let definition = format!(
            "GEOGCRS[\"{name}\",DATUM[\"World Geodetic System 1984\",ELLIPSOID[\"WGS 84\",6378137,298.257223563]],PRIMEM[\"Greenwich\",0],CS[ellipsoidal,2],AXIS[\"latitude\",north,ORDER[1],ANGLEUNIT[\"degree\",0.0174532925199433]],AXIS[\"longitude\",east,ORDER[2],ANGLEUNIT[\"degree\",0.0174532925199433]]]"
        );
        let grid = GeoGrid::new(3, 2, [0., 1., 0., 0., 0., 1.]).unwrap();
        let create = |budget| {
            ReprojectPlan::new(
                grid,
                &definition,
                grid,
                &definition,
                1,
                DataType::U16,
                options(),
                Some(budget),
            )
        };
        assert!(matches!(create((1024, 0)), Err(Error::ResourceLimit(_))));
        assert!(matches!(
            create((16 << 20, 16 << 20)),
            Err(Error::ResourceLimit(_))
        ));
        let plan = create((16 << 20, 137)).unwrap();
        let facts = plan.host_memory().unwrap().unwrap();
        assert!(facts.retained_bytes >= 2 * definition.len());
        assert!(facts.known_peak_bytes <= facts.budget_bytes);
        assert_eq!(facts.retained_input_bytes, 137);
        let explanation: serde_json::Value = serde_json::from_str(&plan.explain_json()).unwrap();
        assert_eq!(
            explanation["source_crs"].as_str(),
            Some(definition.as_str())
        );
        assert_eq!(
            explanation["destination_crs"].as_str(),
            Some(definition.as_str())
        );
        let values = [1, 7, 401, 18, 65534, 213];
        let mut output = [977; 8];
        let mut status = [PixelStatus::OutsideSource; 6];
        plan.warp_host(
            raster(&values, 3, 2),
            raster_mut(&mut output[1..7], 3, 2),
            None,
            None,
            &mut status,
            (0, 0),
        )
        .unwrap();
        assert_eq!(output, [977, 1, 7, 401, 18, 65534, 213, 977]);
        assert_eq!(status, [PixelStatus::Valid; 6]);
    }
}

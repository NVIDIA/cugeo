// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "orthorect")]
use std::sync::Arc;

#[cfg(feature = "orthorect")]
use cugeo_raster::{
    DataType, Interpolation, OrthorectifyGrid, OrthorectifyOptions, OrthorectifyPlan,
    OrthorectifyTile, PixelStatus, Raster, RasterMut, RpcModel, SensorModelHandle, TerrainDataType,
    TerrainGrid, TerrainOptions, TerrainPlan, TerrainUnit, TerrainVerticalReference, TerrainView,
    WarpOptions, GEOTIFF_RPC_VALUE_COUNT,
};

#[cfg(not(feature = "orthorect"))]
fn main() {
    eprintln!("run with: cargo run --features orthorect --example orthorectify");
}

#[cfg(feature = "orthorect")]
fn main() -> cugeo_raster::Result<()> {
    let width = 3;
    let height = 2;
    let transform = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    let terrain_plan = Arc::new(TerrainPlan::raster(
        TerrainGrid::new(width, height, transform, "EPSG:4326")?,
        TerrainOptions {
            interpolation: Interpolation::Nearest,
            dtype: TerrainDataType::F64,
            scale: 1.0,
            offset: 0.0,
            nodata: None,
            units: TerrainUnit::Metre,
            vertical_reference: TerrainVerticalReference::Wgs84Ellipsoid,
        },
    )?);

    let destination = OrthorectifyGrid::new(width, height, transform, "EPSG:4326")?;
    let options = OrthorectifyOptions::new(
        width,
        height,
        1,
        DataType::U8,
        destination,
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 255.0,
        },
    )?;
    let plan = Arc::new(OrthorectifyPlan::new(
        Arc::new(SensorModelHandle::rpc(identity_rpc()?)),
        terrain_plan,
        options,
    )?);

    let terrain = [0.0_f64; 6];
    let terrain_view = unsafe {
        TerrainView::from_raw(
            terrain.as_ptr().cast(),
            std::mem::size_of_val(&terrain),
            width,
            height,
            width * std::mem::size_of::<f64>(),
            std::mem::size_of::<f64>(),
            TerrainDataType::F64,
            None,
        )?
    };

    // Geometry is reusable independently of I/O: it reports the exact image
    // ROI that an application should decode for this destination tile.
    let tile = OrthorectifyTile::new(1, 0, 2, 2)?;
    let geometry = plan.geometry_host(terrain_view, tile)?;
    let window = geometry
        .source_window()
        .expect("the analytic tile is inside the sensor footprint");

    let source_roi = [1_u8, 2, 3, 4];
    let source = unsafe {
        Raster::from_raw(
            source_roi.as_ptr(),
            source_roi.len(),
            window.width,
            window.height,
            1,
            window.width,
            1,
            1,
            DataType::U8,
        )?
    };
    let mut output = [0_u8; 4];
    let output_extent = output.len();
    let destination = unsafe {
        RasterMut::from_raw(
            output.as_mut_ptr(),
            output_extent,
            tile.width,
            tile.height,
            1,
            tile.width,
            1,
            1,
            DataType::U8,
        )?
    };
    let mut status = [PixelStatus::SensorFailure; 4];
    let receipt = plan.sample_host(
        &geometry,
        Some(source),
        Some((window.x, window.y)),
        destination,
        None,
        None,
        &mut status,
    )?;

    assert_eq!(output, source_roi);
    assert!(status.iter().all(|value| *value == PixelStatus::Valid));
    println!("window={window:?} valid_pixels={}", receipt.valid_pixels);
    Ok(())
}

#[cfg(feature = "orthorect")]
fn identity_rpc() -> cugeo_raster::Result<RpcModel> {
    let mut values = [0.0; GEOTIFF_RPC_VALUE_COUNT];
    values[2] = -0.5;
    values[3] = -0.5;
    values[7..12].fill(1.0);
    values[14] = 1.0; // line numerator: normalized latitude
    values[32] = 1.0; // line denominator
    values[53] = 1.0; // sample numerator: normalized longitude
    values[72] = 1.0; // sample denominator
    RpcModel::from_geotiff_tag(&values)
}

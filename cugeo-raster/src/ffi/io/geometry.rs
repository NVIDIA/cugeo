// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{normalize_read_geometry, RasterExtent, ReadGeometryRequest};

#[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
pub(crate) fn read_sampling_grid(
    geometry: Option<crate::ReadGeometry>,
    map: [f64; 6],
    shape: [usize; 2],
    interpolation: crate::Interpolation,
) -> CReadSamplingGrid {
    let mut grid: CReadSamplingGrid = unsafe { std::mem::zeroed() };
    grid.abi_size = std::mem::size_of::<CReadSamplingGrid>() as u32;
    grid.geometry.abi_size = std::mem::size_of::<CReadGeometry>() as u32;
    if let Some(geometry) = geometry {
        grid.has_geometry = 1;
        unsafe {
            fill_read_geometry(&mut grid.geometry, geometry);
        }
    }
    grid.source_height = shape[0];
    grid.source_width = shape[1];
    grid.destination_to_source = map;
    grid.interpolation = interpolation as u32;
    grid
}

pub(crate) unsafe fn read_geometry_request(
    request: *const CReadGeometryRequest,
) -> Result<ReadGeometryRequest> {
    validate_versioned_output(
        request,
        "read_geometry_request",
        |value: &CReadGeometryRequest| value.reserved.iter().all(|v| *v == 0),
    )?;
    let request = &*request;
    if request.boundless > 1 || request.has_fill_value > 1 {
        return Err(Error::InvalidArgument(
            "geometry booleans must be 0 or 1".into(),
        ));
    }
    Ok(ReadGeometryRequest {
        window: request.window,
        image: RasterExtent::new(request.image_width, request.image_height)?,
        output_shape: match (request.output_height, request.output_width) {
            (0, 0) => None,
            (h, w) => Some([h, w]),
        },
        boundless: request.boundless != 0,
        fill_value: (request.has_fill_value != 0).then_some(request.fill_value),
    })
}

pub(crate) unsafe fn fill_read_geometry(output: *mut CReadGeometry, geometry: crate::ReadGeometry) {
    (*output).abi_size = std::mem::size_of::<CReadGeometry>() as u32;
    (*output).requested = geometry.requested;
    (*output).effective = geometry.effective;
    (*output).coverage = geometry.coverage;
    (*output).output_height = geometry.output_shape[0];
    (*output).output_width = geometry.output_shape[1];
    (*output).has_source_map = geometry.destination_to_source.is_some().into();
    (*output).destination_to_source = geometry.destination_to_source.unwrap_or([0.0; 6]);
    (*output).boundless = geometry.boundless.into();
    (*output).has_fill_value = geometry.fill_value.is_some().into();
    (*output).fill_value = geometry.fill_value.unwrap_or(0.0);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_normalize_read_geometry(
    request: *const CReadGeometryRequest,
    output: *mut CReadGeometry,
    error: *mut CError,
) -> u32 {
    call(error, || {
        initialize_versioned_output(output, "read_geometry", |value: &CReadGeometry| {
            value.reserved0 == 0 && value.reserved.iter().all(|v| *v == 0)
        })?;
        let geometry = normalize_read_geometry(read_geometry_request(request)?)?;
        fill_read_geometry(output, geometry);
        Ok(())
    })
}

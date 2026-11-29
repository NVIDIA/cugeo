// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

unsafe fn affine_coefficients(transform: *const f64) -> Result<[f64; 6]> {
    if transform.is_null() {
        return Err(Error::InvalidArgument("affine transform is null".into()));
    }
    let mut coefficients = [0.0; 6];
    std::ptr::copy_nonoverlapping(transform, coefficients.as_mut_ptr(), 6);
    Ok(coefficients)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_affine_xy(
    transform: *const f64,
    rows: *const f64,
    columns: *const f64,
    count: usize,
    column_offset: f64,
    row_offset: f64,
    xs: *mut f64,
    ys: *mut f64,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let map = crate::raster_grid::AffineCoordinates::new(affine_coefficients(transform)?)?;
        if !column_offset.is_finite() || !row_offset.is_finite() {
            return Err(Error::InvalidArgument(
                "affine offsets must be finite".into(),
            ));
        }
        validate_coordinate_arrays(count, rows, columns, xs, ys)?;
        for i in 0..count {
            let (x, y) =
                map.coordinate(*columns.add(i) + column_offset, *rows.add(i) + row_offset)?;
            *xs.add(i) = x;
            *ys.add(i) = y;
        }
        Ok(())
    })
}

fn validate_coordinate_arrays(
    count: usize,
    first: *const f64,
    second: *const f64,
    out_first: *mut f64,
    out_second: *mut f64,
) -> Result<()> {
    if count > isize::MAX as usize / std::mem::size_of::<f64>() {
        return Err(Error::Buffer("coordinate length overflows".into()));
    }
    if count != 0
        && (first.is_null() || second.is_null() || out_first.is_null() || out_second.is_null())
    {
        return Err(Error::InvalidArgument("coordinate array is null".into()));
    }
    Ok(())
}

unsafe fn inverse_affine(transform: *const f64) -> Result<crate::raster_grid::AffineCoordinates> {
    crate::raster_grid::AffineCoordinates::new(affine_coefficients(transform)?)?.inverse()
}

fn pixel_coordinates(
    inverse: crate::raster_grid::AffineCoordinates,
    x: f64,
    y: f64,
    floor: u32,
) -> Result<(f64, f64)> {
    let (column, row) = inverse.coordinate(x, y)?;
    if floor == 1 {
        Ok((
            crate::window::floor_coordinate(row),
            crate::window::floor_coordinate(column),
        ))
    } else {
        Ok((row, column))
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_affine_rowcol(
    transform: *const f64,
    x: f64,
    y: f64,
    floor: u32,
    row: *mut f64,
    column: *mut f64,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if !row.is_null() {
            *row = 0.0;
        }
        if !column.is_null() {
            *column = 0.0;
        }
        if row.is_null() || column.is_null() || floor > 1 {
            return Err(Error::InvalidArgument(
                "invalid rowcol output or floor mode".into(),
            ));
        }
        (*row, *column) = pixel_coordinates(inverse_affine(transform)?, x, y, floor)?;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_affine_rowcol_batch(
    transform: *const f64,
    xs: *const f64,
    ys: *const f64,
    count: usize,
    floor: u32,
    rows: *mut f64,
    columns: *mut f64,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if floor > 1 {
            return Err(Error::InvalidArgument("invalid rowcol floor mode".into()));
        }
        let inverse = inverse_affine(transform)?;
        validate_coordinate_arrays(count, xs, ys, rows, columns)?;
        for i in 0..count {
            (*rows.add(i), *columns.add(i)) =
                pixel_coordinates(inverse, *xs.add(i), *ys.add(i), floor)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_affine_bounds(
    transform: *const f64,
    height: f64,
    width: f64,
    output: *mut f64,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument("bounds output is null".into()));
        }
        let bounds =
            crate::raster_grid::array_bounds(affine_coefficients(transform)?, height, width)?;
        std::ptr::copy_nonoverlapping(bounds.as_ptr(), output, bounds.len());
        Ok(())
    })
}

fn empty_grid() -> CGrid {
    CGrid {
        abi_size: std::mem::size_of::<CGrid>() as u32,
        reserved: 0,
        width: 0,
        height: 0,
        transform: [0.0; 6],
    }
}

pub(super) fn grid_value(grid: GeoGrid) -> CGrid {
    CGrid {
        width: grid.width,
        height: grid.height,
        transform: grid.transform,
        ..empty_grid()
    }
}

pub(super) unsafe fn grid_override(
    request: *const CGridOverride,
) -> Result<crate::raster_grid::GridOverride> {
    use crate::raster_grid::GridOverride;
    let request = request
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("grid override is null".into()))?;
    abi(
        request.abi_size,
        std::mem::size_of::<CGridOverride>(),
        "grid override",
    )?;
    match request.kind {
        0 if request.resolution == [0.0; 2] && request.width == 0 && request.height == 0 => {
            Ok(GridOverride::None)
        }
        1 if request.width == 0 && request.height == 0 => {
            Ok(GridOverride::Resolution(request.resolution))
        }
        2 if request.resolution == [0.0; 2] => Ok(GridOverride::Dimensions {
            width: request.width,
            height: request.height,
        }),
        _ => Err(Error::InvalidArgument(
            "unknown override or nonzero inactive fields".into(),
        )),
    }
}

pub(super) unsafe fn grid_output<'a>(output: *mut CGrid) -> Result<&'a mut CGrid> {
    let output = output
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("grid output is null".into()))?;
    let size = output.abi_size;
    *output = empty_grid();
    abi(size, std::mem::size_of::<CGrid>(), "output grid")?;
    Ok(output)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_suggested_output(
    source: *const CGrid,
    use_bounds_proxy: u32,
    source_crs: *const c_char,
    target_crs: *const c_char,
    request: *const CGridOverride,
    output: *mut CGrid,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let output = grid_output(output)?;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("source grid is null".into()))?;
        abi(source.abi_size, std::mem::size_of::<CGrid>(), "source grid")?;
        if source.reserved != 0 {
            return Err(Error::InvalidArgument(
                "source reserved field must be zero".into(),
            ));
        }
        let source = GeoGrid::new(source.width, source.height, source.transform)?;
        let use_bounds_proxy = match use_bounds_proxy {
            0 => false,
            1 => true,
            _ => return Err(Error::InvalidArgument("unknown source grid mode".into())),
        };
        *output = grid_value(crate::raster_grid::suggested_output(
            source,
            use_bounds_proxy,
            crate::crs::definition(source_crs)?,
            crate::crs::definition(target_crs)?,
            grid_override(request)?,
        )?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_calculate_default_transform(
    width: usize,
    height: usize,
    bounds: *const f64,
    source_crs: *const c_char,
    target_crs: *const c_char,
    request: *const CGridOverride,
    output: *mut CGrid,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let output = grid_output(output)?;
        if bounds.is_null() {
            return Err(Error::InvalidArgument("source bounds are null".into()));
        }
        *output = grid_value(crate::raster_grid::calculate_default_transform(
            width,
            height,
            [*bounds, *bounds.add(1), *bounds.add(2), *bounds.add(3)],
            crate::crs::definition(source_crs)?,
            crate::crs::definition(target_crs)?,
            grid_override(request)?,
        )?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_aligned_target(
    source: *const CGrid,
    xres: f64,
    yres: f64,
    output: *mut CGrid,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let output = grid_output(output)?;
        let source = source
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("source grid is null".into()))?;
        abi(source.abi_size, std::mem::size_of::<CGrid>(), "source grid")?;
        if source.reserved != 0 {
            return Err(Error::InvalidArgument(
                "source grid reserved must be zero".into(),
            ));
        }
        *output = grid_value(crate::raster_grid::aligned_target(
            GeoGrid::new(source.width, source.height, source.transform)?,
            [xres, yres],
        )?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_transform_bounds(
    source_crs: *const c_char,
    target_crs: *const c_char,
    bounds: *const f64,
    densify_pts: usize,
    output: *mut f64,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument("bounds output is null".into()));
        }
        std::ptr::write_bytes(output, 0, 4);
        if bounds.is_null() {
            return Err(Error::InvalidArgument("source bounds are null".into()));
        }
        let result = crate::raster_grid::transform_bounds(
            crate::crs::definition(source_crs)?,
            crate::crs::definition(target_crs)?,
            [*bounds, *bounds.add(1), *bounds.add(2), *bounds.add(3)],
            densify_pts,
        )?;
        std::ptr::copy_nonoverlapping(result.as_ptr(), output, 4);
        Ok(())
    })
}

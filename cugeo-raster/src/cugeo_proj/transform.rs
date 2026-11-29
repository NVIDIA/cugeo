// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn coordinate_source_window(
    source_x: &[f64],
    source_y: &[f64],
    status: &[u8],
    source_width: usize,
    source_height: usize,
    interpolation: crate::Interpolation,
) -> Result<Option<SourceWindow>> {
    if source_x.len() != source_y.len() || source_x.len() != status.len() {
        return Err(Error::Internal(
            "reprojection coordinate arrays have inconsistent lengths".into(),
        ));
    }
    let interpolation =
        crate::warp::imagery_interpolation(interpolation, source_width, source_height);
    let footprint = match interpolation {
        crate::Interpolation::Nearest => crate::window::SamplingFootprint::Nearest,
        crate::Interpolation::Bilinear => crate::window::SamplingFootprint::Bilinear,
    };
    let mut reduction = crate::window::CoordinateWindowAccumulator::new(
        crate::window::RasterExtent::new(source_width, source_height)?,
        footprint,
    );
    for index in 0..source_x.len() {
        if status[index] == 0
            && source_x[index] >= 0.
            && source_y[index] >= 0.
            && source_x[index] < source_width as f64
            && source_y[index] < source_height as f64
        {
            reduction.push(source_x[index], source_y[index], 0)?;
        }
    }
    Ok(reduction.finish().window.map(|window| SourceWindow {
        x: window.x,
        y: window.y,
        width: window.width,
        height: window.height,
    }))
}

#[cfg(feature = "cuda")]
fn validate_optional_buffer(
    pointer: *mut c_void,
    extent: usize,
    required: usize,
    name: &str,
) -> Result<()> {
    if pointer.is_null() {
        if extent == 0 {
            Ok(())
        } else {
            Err(Error::Buffer(format!(
                "{name} is null with a nonzero extent"
            )))
        }
    } else if extent < required {
        Err(Error::Buffer(format!("{name} is too small")))
    } else {
        (pointer as usize)
            .checked_add(required)
            .ok_or_else(|| Error::Buffer(format!("{name} address range overflows size_t")))?;
        Ok(())
    }
}

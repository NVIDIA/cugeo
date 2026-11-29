// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(clippy::too_many_arguments)]
#[cfg(feature = "orthorect")]
fn finish_candidate_conversion_region(
    mapped: &AlignedBuffer,
    dtype: DataType,
    values: &mut [f64],
    receipt: &mut PipelineReceipt,
    tile: PixelBounds,
    local: PixelBounds,
    bands: usize,
) -> Result<()> {
    let conversion_start = Instant::now();
    for row in 0..local.height {
        for column in 0..local.width {
            let pixel = (local.y + row) * tile.width + local.x + column;
            for band in 0..bands {
                let sample = pixel
                    .checked_mul(bands)
                    .and_then(|value| value.checked_add(band))
                    .ok_or_else(|| {
                        Error::ResourceLimit("candidate sample index overflows".into())
                    })?;
                values[sample] = mapped.value(sample, dtype);
            }
        }
    }
    let samples = local
        .pixel_count()?
        .checked_mul(bands)
        .ok_or_else(|| Error::ResourceLimit("candidate conversion samples overflow".into()))?;
    receipt.stages.conversion.record(
        conversion_start.elapsed(),
        samples.checked_mul(dtype.size()).ok_or_else(|| {
            Error::ResourceLimit("candidate conversion input bytes overflow".into())
        })?,
        samples.checked_mul(size_of::<f64>()).ok_or_else(|| {
            Error::ResourceLimit("candidate conversion output bytes overflow".into())
        })?,
    )?;
    Ok(())
}

#[cfg(feature = "orthorect")]
fn coordinate_candidate_capacity_requirements(
    scene: &RegisteredScene,
    source_x: &[f64],
    source_y: &[f64],
    initial_status: ScalarCoordinateStatus<'_>,
) -> Result<(usize, usize)> {
    let candidates = scene.source().candidate_sources();
    let mut source_bytes = 0;
    let mut transient_bytes = 0;
    for field in [
        candidates.validity.as_ref().map(|source| source.field()),
        candidates.qa.as_ref(),
        candidates.quality.as_ref(),
        candidates.index.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        let interpolation = field.mapped_interpolation().ok_or_else(|| {
            Error::Internal("mapped scalar field lost its interpolation policy".into())
        })?;
        let Some(window) = coordinate_window(
            source_x,
            source_y,
            &initial_status,
            field.shape(),
            interpolation,
        )?
        else {
            continue;
        };
        source_bytes = source_bytes.max(aligned_native_bytes(
            window.width,
            window.height,
            1,
            field.dtype(),
        )?);
        let (source, image_index) = field.as_native_tiff();
        transient_bytes = transient_bytes.max(
            tiff_window_plan(&source.info().images[image_index], window)?.transient_bound_bytes,
        );
    }
    Ok((source_bytes, transient_bytes))
}

#[cfg(feature = "orthorect")]
fn source_window(window: PixelWindow) -> SourceWindow {
    SourceWindow {
        x: window.x,
        y: window.y,
        width: window.width,
        height: window.height,
    }
}

#[cfg(feature = "orthorect")]
fn terrain_window_into(
    ortho: &OrthorectifyPlan,
    tile: OrthorectifyTile,
    layout: crate::OrthorectifyHostScratchLayout,
    scratch: &mut [u8],
) -> Result<Option<PixelWindow>> {
    crate::ortho::terrain_window_host_from_scratch(ortho, tile, layout, scratch)
}

#[cfg(feature = "orthorect")]
fn terrain_view<'a>(
    ortho: &OrthorectifyPlan,
    window: PixelWindow,
    bytes: &'a [u8],
) -> Result<TerrainView<'a>> {
    crate::terrain::packed_window_view(ortho.terrain(), window, bytes)
}

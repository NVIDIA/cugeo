// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy)]
enum ImagerySourceView<'a> {
    Interleaved {
        source: &'a Arc<crate::RasterSource>,
        image_index: usize,
    },
    OrderedFields(&'a SceneImagerySource),
}

impl ImagerySourceView<'_> {
    fn bands(self) -> usize {
        match self {
            Self::Interleaved {
                source,
                image_index,
            } => source.info().images[image_index].bands,
            Self::OrderedFields(imagery) => imagery.bands(),
        }
    }

    fn dtype(self) -> DataType {
        match self {
            Self::Interleaved {
                source,
                image_index,
            } => source.info().images[image_index]
                .dtype
                .expect("registered imagery dtype was validated"),
            Self::OrderedFields(imagery) => imagery.dtype(),
        }
    }

    fn has_nodata(self) -> bool {
        match self {
            Self::Interleaved { source, .. } => source.info().nodata.is_some(),
            Self::OrderedFields(fields) => fields
                .fields()
                .iter()
                .any(|field| field.as_native_tiff().0.info().nodata.is_some()),
        }
    }

    fn try_for_each_file(
        self,
        mut visit: impl FnMut(&Arc<crate::RasterSource>, usize) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Interleaved {
                source,
                image_index,
            } => visit(source, image_index),
            Self::OrderedFields(fields) => {
                for field in fields.fields() {
                    let (source, image_index) = field.as_native_tiff();
                    visit(source, image_index)?;
                }
                Ok(())
            }
        }
    }
}

fn imagery_source(scene: &RegisteredScene) -> Result<ImagerySourceView<'_>> {
    if let Some((source, image_index)) = scene.source().as_native_tiff() {
        Ok(ImagerySourceView::Interleaved {
            source,
            image_index,
        })
    } else if let Some(fields) = scene.source().as_native_tiff_fields() {
        Ok(ImagerySourceView::OrderedFields(fields))
    } else {
        Err(Error::Unsupported(
            "composite pipeline received a non-native-TIFF imagery source".into(),
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn read_imagery_window(
    imagery: ImagerySourceView<'_>,
    window: SourceWindow,
    destination: &mut AlignedBuffer,
    full_width: usize,
    full_height: usize,
    local: PixelBounds,
    receipt: &mut PipelineReceipt,
) -> Result<usize> {
    let dtype = imagery.dtype();
    let bands = imagery.bands();
    match imagery {
        ImagerySourceView::Interleaved {
            source,
            image_index,
        } => {
            let image = &source.info().images[image_index];
            let read_plan = tiff_window_plan(image, window)?;
            let read_start = Instant::now();
            {
                let mut raster =
                    destination.raster_mut_region(full_width, full_height, bands, dtype, local)?;
                source.read_host(
                    image_index,
                    [window.x, window.y, window.width, window.height],
                    &mut raster,
                )?;
            }
            receipt.stages.storage_read.record(
                read_start.elapsed(),
                selected_bytes_usize(read_plan)?,
                read_plan.decoded_bytes,
            )?;
            receipt.source_windows.record(Some(window));
            receipt.source_windows.record_tiff(read_plan);
            receipt.candidate_fields.imagery_reads += 1;
        }
        ImagerySourceView::OrderedFields(fields) => {
            for (band, field) in fields.fields().iter().enumerate() {
                let (source, image_index) = field.as_native_tiff();
                let image = &source.info().images[image_index];
                let read_plan = tiff_window_plan(image, window)?;
                let read_start = Instant::now();
                {
                    let mut raster = destination.raster_mut_band_region(
                        full_width,
                        full_height,
                        bands,
                        band,
                        dtype,
                        local,
                    )?;
                    source.read_host(
                        image_index,
                        [window.x, window.y, window.width, window.height],
                        &mut raster,
                    )?;
                }
                receipt.stages.storage_read.record(
                    read_start.elapsed(),
                    selected_bytes_usize(read_plan)?,
                    read_plan.decoded_bytes,
                )?;
                receipt.source_windows.record(Some(window));
                receipt.source_windows.record_tiff(read_plan);
                receipt.candidate_fields.imagery_reads += 1;
            }
        }
    }
    native_bytes(window.width, window.height, bands, dtype)
}

fn imagery_sample_valid(
    imagery: ImagerySourceView<'_>,
    buffer: &AlignedBuffer,
    pixel: usize,
) -> bool {
    let dtype = imagery.dtype();
    match imagery {
        ImagerySourceView::Interleaved {
            source,
            image_index,
        } => source.info().nodata.is_none_or(|nodata| {
            (0..source.info().images[image_index].bands).all(|band| {
                !nodata_matches(nodata, buffer.value(pixel * imagery.bands() + band, dtype))
            })
        }),
        ImagerySourceView::OrderedFields(fields) => {
            fields.fields().iter().enumerate().all(|(band, field)| {
                let (source, _) = field.as_native_tiff();
                source.info().nodata.is_none_or(|nodata| {
                    !nodata_matches(nodata, buffer.value(pixel * fields.bands() + band, dtype))
                })
            })
        }
    }
}

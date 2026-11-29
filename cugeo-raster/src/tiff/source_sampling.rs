// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl NativeSampleType {
    #[cfg(any(feature = "cuda", feature = "nvjpeg2k"))]
    pub(crate) fn read_warp_options(
        self,
        geometry: &crate::ReadGeometry,
        interpolation: crate::Interpolation,
        declaration: Option<f64>,
    ) -> Result<crate::WarpOptions> {
        let (nodata, default_fill) = self.normalize_nodata(declaration);
        Ok(crate::WarpOptions {
            interpolation,
            source_nodata: if interpolation == crate::Interpolation::Nearest {
                None
            } else {
                nodata
            },
            output_fill: geometry
                .fill_value
                .map(|value| self.exact_fill(value))
                .transpose()?
                .unwrap_or(default_fill),
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
        })
    }
    pub(crate) fn exact_fill(self, value: f64) -> Result<f64> {
        let representable = match self {
            Self::U8 => value.fract() == 0.0 && (0.0..=255.0).contains(&value),
            Self::U16 => value.fract() == 0.0 && (0.0..=65535.0).contains(&value),
            Self::I16 => {
                value.fract() == 0.0 && (i16::MIN as f64..=i16::MAX as f64).contains(&value)
            }
            Self::I32 => {
                value.fract() == 0.0 && (i32::MIN as f64..=i32::MAX as f64).contains(&value)
            }
            Self::F32 => value.is_nan() || value as f32 as f64 == value,
            Self::F64 => true,
        };
        if !representable {
            return Err(Error::Unsupported(
                "missing capability: fill is not exactly representable in source dtype".into(),
            ));
        }
        Ok(value)
    }

    pub(crate) unsafe fn load(self, pointer: *const u8) -> f64 {
        match self {
            Self::U8 => *pointer as f64,
            Self::U16 => pointer.cast::<u16>().read_unaligned() as f64,
            Self::I16 => pointer.cast::<i16>().read_unaligned() as f64,
            Self::I32 => pointer.cast::<i32>().read_unaligned() as f64,
            Self::F32 => pointer.cast::<f32>().read_unaligned() as f64,
            Self::F64 => pointer.cast::<f64>().read_unaligned(),
        }
    }

    pub(crate) fn sample_value(self, value: f64) -> f64 {
        match self {
            Self::U8 => value.clamp(0.0, u8::MAX as f64).round_ties_even() as u8 as f64,
            Self::U16 => value.clamp(0.0, u16::MAX as f64).round_ties_even() as u16 as f64,
            Self::I16 => value
                .clamp(i16::MIN as f64, i16::MAX as f64)
                .round_ties_even() as i16 as f64,
            Self::I32 => value
                .clamp(i32::MIN as f64, i32::MAX as f64)
                .round_ties_even() as i32 as f64,
            Self::F32 => value as f32 as f64,
            Self::F64 => value,
        }
    }

    /// Returns effective source-domain nodata and omitted padding fill.
    /// Out-of-range declarations select no nodata and zero padding. Floating
    /// NaN matches NaN; integer mask comparison and padding conversion follow
    /// the pinned GDAL sample-domain rules. The raw declaration is unchanged.
    pub fn normalize_nodata(self, declaration: Option<f64>) -> (Option<f64>, f64) {
        let Some(value) = declaration else {
            return (None, 0.0);
        };
        match self {
            Self::U8 | Self::U16 => {
                let maximum = if self == Self::U8 { 255.0 } else { 65535.0 };
                let mask = value.floor();
                let range = if self == Self::U8 { value } else { mask };
                if !value.is_finite() || !(0.0..=maximum).contains(&range) {
                    (None, 0.0)
                } else {
                    (Some(mask), (value + 0.5).floor().clamp(0.0, maximum))
                }
            }
            Self::F32 => {
                let converted = value as f32 as f64;
                if value.is_finite() && converted.is_infinite() {
                    (None, 0.0)
                } else {
                    (Some(converted), converted)
                }
            }
            Self::I16 | Self::I32 => {
                let (minimum, maximum) = if self == Self::I16 {
                    (i16::MIN as f64, i16::MAX as f64)
                } else {
                    (i32::MIN as f64, i32::MAX as f64)
                };
                if !value.is_finite() || !(minimum..=maximum).contains(&value) {
                    (None, 0.0)
                } else {
                    (Some(value.trunc()), value.round().clamp(minimum, maximum))
                }
            }
            _ => match self.exact_fill(value) {
                Ok(value) => (Some(value), value),
                Err(_) => (None, 0.0),
            },
        }
    }
}

impl RasterSource {
    /// Synchronously samples a selected TIFF image into native scalar positive-
    /// stride output. Indexes are one-based and preserve order/repetition.
    /// Nearest selects stored samples; bilinear uses shared any-band validity,
    /// physical-edge normalization and source-typed ties-to-even rounding.
    /// Storage conversion saturates with half ties away from zero. Explicit
    /// fill converts directly to destination without changing source validity.
    /// The budget includes decoded backing and the retained integer read plan.
    #[allow(clippy::too_many_arguments)]
    pub fn read_window_into(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        destination: &mut NativeRasterMut<'_>,
        policy: crate::io::ReadPolicy,
        cancellation: Option<&crate::io::ReadCancellation>,
    ) -> Result<crate::io::ScalarReadReceipt> {
        use crate::io::{
            ReadBatchCompletion, ReadDestinationSpec, ReadRequest, ReadRequestSpec, ReadResult,
        };
        use crate::{Interpolation, PixelStatus};
        let image = self.image(image_index)?;
        if let Some(reason) = host_read_unsupported_reason(image) {
            return Err(Error::Unsupported(reason));
        }
        if (geometry.image.width, geometry.image.height) != (image.width, image.height) {
            return Err(Error::InvalidArgument(
                "read geometry does not match selected image".into(),
            ));
        }
        let sampling = crate::io::ReadSampling::new(geometry, interpolation)?;
        let shape = sampling.geometry.output_shape;
        let dtype = image.sample_type.expect("host profile validated");
        if shape != [destination.height, destination.width] {
            return Err(Error::InvalidArgument(
                "read output shape disagrees with selected image geometry".into(),
            ));
        }
        let bands = crate::band_selection::BandSelection::new(
            image.bands,
            indexes,
            destination.width,
            destination.height,
            dtype,
            policy.memory_budget_bytes(),
        )?;
        if bands.output_bands() != destination.bands {
            return Err(Error::InvalidArgument(
                "read output band count disagrees with selection".into(),
            ));
        }
        let selection_bytes = if bands.is_identity() {
            0
        } else {
            bands.map_span_bytes()
        };
        let mask_budget = policy
            .memory_budget_bytes()
            .checked_sub(selection_bytes)
            .ok_or_else(|| Error::ResourceLimit("read budget cannot hold band selection".into()))?;
        let (nodata, default_fill) = dtype.normalize_nodata(image.nodata);
        let nodata = (interpolation != Interpolation::Nearest)
            .then_some(nodata)
            .flatten();
        let fill = geometry.fill_value.unwrap_or(default_fill);
        let output_bytes = destination
            .width
            .checked_mul(destination.height)
            .and_then(|v| v.checked_mul(destination.bands))
            .and_then(|v| v.checked_mul(destination.sample_type.size()))
            .ok_or_else(|| Error::ResourceLimit("read output payload overflows".into()))?;
        let mut mask_peak = 0;
        let masks = if !sampling.geometry.boundless && geometry.fill_value.is_some() {
            let mut mask_geometry = geometry;
            mask_geometry.fill_value = None;
            Some(self.sample_masks_with_peak(
                image_index,
                mask_geometry,
                interpolation,
                indexes,
                false,
                mask_budget,
                &mut mask_peak,
            )?)
        } else {
            None
        };
        let map = sampling.geometry.destination_to_source.ok_or_else(|| {
            Error::InvalidArgument("empty read must bypass nonempty raster descriptors".into())
        })?;
        let mut result = crate::io::ScalarReadReceipt {
            sampling,
            decode: None,
            staging_bytes: mask_peak,
            output_bytes,
            sampling_executed: false,
            completion: ReadBatchCompletion::Complete,
            selection_bytes,
        };
        if !sampling.geometry.boundless
            && geometry.fill_value.is_none()
            && interpolation == Interpolation::Nearest
            && bands.is_identity()
            && sampling.geometry.requested == sampling.geometry.effective
            && geometry.window.iter().all(|v| v.fract() == 0.0)
            && geometry.window[2] == destination.width as f64
            && geometry.window[3] == destination.height as f64
        {
            let window = sampling.source.expect("nonempty direct read");
            let specification = ReadRequestSpec::new(
                0,
                image_index,
                window,
                ReadDestinationSpec::from_native(destination)?,
            );
            let plan = crate::read_batch::plan_reads(self, &[specification], policy)?;
            let native = unsafe {
                NativeRasterMut::from_raw(
                    destination.data,
                    destination.extent,
                    destination.width,
                    destination.height,
                    destination.bands,
                    destination.row_stride,
                    destination.pixel_stride,
                    destination.band_stride,
                    destination.sample_type,
                )?
            };
            let mut results = [ReadResult::default()];
            let receipt = self.read_many_into(
                &plan,
                &mut [ReadRequest::new(0, image_index, window, native)],
                &mut results,
                cancellation,
            )?;
            result.completion = receipt.completion();
            result.decode = Some(receipt);
            return Ok(result);
        }
        let budget = policy
            .memory_budget_bytes()
            .checked_sub(selection_bytes)
            .and_then(|value| value.checked_sub(masks.as_ref().map_or(0, Vec::capacity)))
            .ok_or_else(|| Error::ResourceLimit("read budget cannot hold band selection".into()))?;
        if cancellation.is_some_and(crate::io::ReadCancellation::is_cancelled) {
            result.completion = ReadBatchCompletion::Cancelled;
            return Ok(result);
        }
        let mut staging = Vec::<u64>::new();
        let mut staging_bytes = 0;
        let mut source_row = 0;
        let source_pixel = image
            .bands
            .checked_mul(dtype.size())
            .ok_or_else(|| Error::ResourceLimit("source pixel size overflows".into()))?;
        if let Some(window) = sampling.source {
            source_row = window
                .width()
                .checked_mul(source_pixel)
                .ok_or_else(|| Error::ResourceLimit("source row size overflows".into()))?;
            let bytes = source_row
                .checked_mul(window.height())
                .ok_or_else(|| Error::ResourceLimit("decoded source size overflows".into()))?;
            let words = bytes.div_ceil(8);
            staging_bytes = words
                .checked_mul(8)
                .ok_or_else(|| Error::ResourceLimit("decoded backing size overflows".into()))?;
            let remaining = budget
                .checked_sub(staging_bytes)
                .filter(|v| *v != 0)
                .ok_or_else(|| {
                    Error::ResourceLimit("read budget cannot hold decoded backing".into())
                })?;
            staging
                .try_reserve_exact(words)
                .map_err(|_| Error::ResourceLimit("decoded source allocation failed".into()))?;
            staging.resize(words, 0);
            let native = unsafe {
                NativeRasterMut::from_raw(
                    staging.as_mut_ptr().cast(),
                    staging_bytes,
                    window.width(),
                    window.height(),
                    image.bands,
                    source_row,
                    source_pixel,
                    dtype.size(),
                    dtype,
                )?
            };
            let specification = ReadRequestSpec::new(
                0,
                image_index,
                window,
                ReadDestinationSpec::from_native(&native)?,
            );
            let policy = crate::io::ReadPolicy::with_max_workers(
                policy.backend(),
                remaining,
                policy.allow_sub_batches(),
                policy.max_workers(),
            )?;
            let plan = self.plan_reads(&[specification], policy)?;
            let mut results = [ReadResult::default()];
            let receipt = self.read_many_into(
                &plan,
                &mut [ReadRequest::new(0, image_index, window, native)],
                &mut results,
                cancellation,
            )?;
            result.completion = receipt.completion();
            result.decode = Some(receipt);
            result.staging_bytes =
                (staging_bytes + masks.as_ref().map_or(0, Vec::capacity)).max(mask_peak);
            if result.completion != ReadBatchCompletion::Complete {
                return Ok(result);
            }
        }
        let source = staging.as_ptr().cast::<u8>();
        let origin = sampling.source.map_or((0, 0), |w| (w.x(), w.y()));
        let load = |row: usize, col: usize, band: usize| unsafe {
            dtype.load(source.add(row * source_row + col * source_pixel + band * dtype.size()))
        };
        let valid = |row, col| {
            nodata.is_none_or(|nodata| {
                !(0..image.bands).any(|band| {
                    let value = load(row, col, band);
                    if nodata.is_nan() {
                        value.is_nan()
                    } else {
                        value == nodata
                    }
                })
            })
        };
        for row in 0..destination.height {
            for col in 0..destination.width {
                let x = map[0] + map[1] * (col as f64 + 0.5);
                let y = map[3] + map[5] * (row as f64 + 0.5);
                let output = unsafe {
                    destination
                        .data
                        .add(row * destination.row_stride + col * destination.pixel_stride)
                };
                let write = |band: usize, value: f64| unsafe {
                    destination.sample_type.store_converted(
                        output.add(band * destination.band_stride),
                        dtype.sample_value(value),
                    )
                };
                let covered =
                    x >= 0.0 && y >= 0.0 && x < image.width as f64 && y < image.height as f64;
                let mut status = PixelStatus::OutsideSource;
                if covered {
                    let lx = x - origin.0 as f64;
                    let ly = y - origin.1 as f64;
                    if sampling.interpolation == Interpolation::Nearest {
                        let (r, c) = (ly.floor() as usize, lx.floor() as usize);
                        if interpolation == Interpolation::Nearest || valid(r, c) {
                            for band in 0..destination.bands {
                                let source_band =
                                    bands.source_index(band).expect("validated selection") as usize;
                                if masks.as_ref().is_some_and(|masks| {
                                    masks[(band * destination.height + row) * destination.width
                                        + col]
                                        == 0
                                }) {
                                    unsafe {
                                        destination.sample_type.store_converted(
                                            output.add(band * destination.band_stride),
                                            fill,
                                        )
                                    };
                                    continue;
                                }
                                unsafe {
                                    dtype.convert_sample(
                                        source.add(
                                            r * source_row
                                                + c * source_pixel
                                                + source_band * dtype.size(),
                                        ),
                                        destination.sample_type,
                                        output.add(band * destination.band_stride),
                                    );
                                }
                            }
                            status = PixelStatus::Valid;
                        }
                    } else {
                        let window = sampling
                            .source
                            .expect("covered sampling has source storage");
                        status = crate::warp::bilinear_sample::sample(
                            window.width(),
                            window.height(),
                            destination.bands,
                            (lx, ly),
                            valid,
                            |r, c, band| {
                                load(
                                    r,
                                    c,
                                    bands.source_index(band).expect("validated selection") as usize,
                                )
                            },
                            write,
                        );
                    }
                }
                if status != PixelStatus::Valid {
                    for band in 0..destination.bands {
                        unsafe {
                            destination
                                .sample_type
                                .store_converted(output.add(band * destination.band_stride), fill)
                        };
                    }
                }
            }
        }
        result.staging_bytes =
            (staging_bytes + masks.as_ref().map_or(0, Vec::capacity)).max(mask_peak);
        result.sampling_executed = true;
        Ok(result)
    }
}

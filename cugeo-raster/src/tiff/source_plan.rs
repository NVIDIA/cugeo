// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

impl RasterSource {
    /// Builds the exact native host-read route into a validated destination.
    /// Destination strides and residency are authoritative for route and
    /// conversion selection.
    pub fn plan_read(
        &self,
        image_index: usize,
        window: Window,
        destination: &RasterViewMut<'_>,
    ) -> Result<ReadPlan> {
        self.plan_read_into(image_index, window, destination)
    }

    pub fn plan_read_into(
        &self,
        image_index: usize,
        window: Window,
        destination: &RasterViewMut<'_>,
    ) -> Result<ReadPlan> {
        self.build_read_plan(image_index, window, ReadDestination::from_view(destination))
    }

    /// Plans the broad six-sample native TIFF contract against its validated
    /// caller-owned destination.
    pub fn plan_read_native_into(
        &self,
        image_index: usize,
        window: Window,
        destination: &NativeRasterMut<'_>,
    ) -> Result<ReadPlan> {
        self.build_read_plan(
            image_index,
            window,
            ReadDestination::from_native(destination)?,
        )
    }

    /// Plans a convenience allocation in tightly packed BIP host storage.
    /// This method does not describe a caller-provided output; use
    /// [`Self::plan_read_into`] whenever an output view already exists.
    pub fn plan_read_default(&self, image_index: usize, window: Window) -> Result<ReadPlan> {
        let image = self.image(image_index)?;
        validate_window(image, window.as_array())?;
        let destination = ReadDestination::packed_bip(image, window)?;
        self.build_read_plan(image_index, window, destination)
    }

    fn build_read_plan(
        &self,
        image_index: usize,
        window: Window,
        destination: ReadDestination,
    ) -> Result<ReadPlan> {
        let window_value = window;
        let window = window.as_array();
        let image = self.image(image_index)?;
        validate_window(image, window)?;
        let [x, y, width, height] = window;
        if (destination.width, destination.height, destination.bands)
            != (width, height, image.bands)
        {
            return Err(Error::InvalidArgument(
                "destination shape or bands does not match the TIFF window".into(),
            ));
        }
        if let (Some(source), Some(output)) = (image.sample_type, destination.sample_type) {
            if source != output && !(destination.legacy_imagery_contract && image.dtype.is_none()) {
                return Err(Error::InvalidArgument(
                    "destination dtype does not match the TIFF image sample type".into(),
                ));
            }
        }
        let block_width = image.tile_width.unwrap_or(image.width);
        let block_height = image.tile_height.unwrap_or_else(|| {
            image
                .rows_per_strip
                .unwrap_or(image.height)
                .min(image.height)
        });
        if block_width == 0 || block_height == 0 {
            return Err(Error::Io("TIFF chunk dimensions are zero".into()));
        }
        let blocks_across = image.width.div_ceil(block_width);
        let blocks_down = image.height.div_ceil(block_height);
        let blocks_per_plane = blocks_across
            .checked_mul(blocks_down)
            .ok_or_else(|| Error::Io("TIFF chunk grid overflows size_t".into()))?;
        let planes = if image.planar_configuration == 2 {
            image.bands
        } else {
            1
        };
        let expected_chunks = blocks_per_plane
            .checked_mul(planes)
            .ok_or_else(|| Error::Io("TIFF planar chunk count overflows".into()))?;
        if image.chunk_offsets.len() != expected_chunks
            || image.chunk_byte_counts.len() != expected_chunks
        {
            return Err(Error::Io(format!(
                "TIFF declares {} offsets and {} byte counts; expected {expected_chunks}",
                image.chunk_offsets.len(),
                image.chunk_byte_counts.len()
            )));
        }
        if host_read_unsupported_reason(image).is_none() && image.compression == 1 {
            validate_selected_chunk_layout(
                image,
                window,
                block_width,
                block_height,
                blocks_across,
                blocks_down,
                blocks_per_plane,
                image
                    .sample_type
                    .expect("supported TIFF host read has a native sample type"),
            )?;
        }

        let unsupported_reason = host_read_unsupported_reason(image).or_else(|| {
            if !destination.residency.is_host_accessible() {
                Some(format!(
                    "native TIFF host reads do not support {} destinations",
                    destination.residency
                ))
            } else if destination.legacy_imagery_contract && image.dtype.is_none() {
                Some(format!(
                    "the general raster destination contract cannot represent TIFF {} samples; use NativeRasterMut",
                    sample_type_name(image)
                ))
            } else {
                None
            }
        });
        let executable = unsupported_reason.is_none();
        let backend = if executable {
            Backend::NativeTiff
        } else {
            Backend::Unavailable
        };
        let decoded_bytes = image
            .sample_type
            .map(|sample_type| {
                width
                    .checked_mul(height)
                    .and_then(|value| value.checked_mul(image.bands))
                    .and_then(|value| value.checked_mul(sample_type.size()))
                    .ok_or_else(|| Error::Io("TIFF decoded byte count overflows size_t".into()))
            })
            .transpose()?;

        let block_x0 = x / block_width;
        let block_y0 = y / block_height;
        let block_x1 = (x + width - 1) / block_width;
        let block_y1 = (y + height - 1) / block_height;
        let blocks_selected = (block_x1 - block_x0 + 1)
            .checked_mul(block_y1 - block_y0 + 1)
            .and_then(|value| value.checked_mul(planes))
            .ok_or_else(|| Error::Io("TIFF selected chunk count overflows size_t".into()))?;
        let mut selected_bytes = 0u64;
        let mut selected_chunks = Vec::with_capacity(blocks_selected);
        for plane in 0..planes {
            for block_y in block_y0..=block_y1 {
                for block_x in block_x0..=block_x1 {
                    let index = plane * blocks_per_plane + block_y * blocks_across + block_x;
                    selected_bytes = selected_bytes
                        .checked_add(image.chunk_byte_counts[index])
                        .ok_or_else(|| Error::Io("TIFF selected byte count overflows".into()))?;
                    let source_x = block_x * block_width;
                    let source_y = block_y * block_height;
                    let actual_width = block_width.min(image.width - source_x);
                    let actual_height = block_height.min(image.height - source_y);
                    let intersect_x0 = source_x.max(x);
                    let intersect_x1 = (source_x + actual_width).min(x + width);
                    let row_staging_bytes = (image.compression == 1)
                        .then(|| {
                            image
                                .sample_type
                                .map(|sample_type| {
                                    let samples_per_pixel = if image.planar_configuration == 2 {
                                        1
                                    } else {
                                        image.bands
                                    };
                                    (intersect_x1 - intersect_x0)
                                        .checked_mul(samples_per_pixel)
                                        .and_then(|value| value.checked_mul(sample_type.size()))
                                        .ok_or_else(|| {
                                            Error::Io(
                                                "TIFF row staging size overflows size_t".into(),
                                            )
                                        })
                                })
                                .transpose()
                        })
                        .transpose()?
                        .flatten()
                        .unwrap_or(0);
                    let stored_width = if image.is_tiled() {
                        block_width
                    } else {
                        image.width
                    };
                    let stored_height = if image.is_tiled() {
                        block_height
                    } else {
                        actual_height
                    };
                    let codec_scratch_bytes = if image.compression == 1 || !executable {
                        0
                    } else {
                        portable_codec_payload_bytes(
                            image,
                            decoded_chunk_bytes(image, stored_width, stored_height)?,
                            stored_width,
                        )?
                        .checked_add(
                            PortableCodecRequirements::for_compression(image.compression)
                                .owner_state_requested_bytes(),
                        )
                        .ok_or_else(|| Error::Io("TIFF codec scratch size overflows".into()))?
                    };
                    selected_chunks.push(PlannedChunkMemory {
                        key: (image.chunk_offsets[index], image.chunk_byte_counts[index]),
                        row_staging_bytes,
                        codec_scratch_bytes,
                        direct: executable
                            && can_read_chunk_direct(
                                image,
                                self.endian,
                                &destination,
                                source_x,
                                if image.is_tiled() {
                                    block_width
                                } else {
                                    image.width
                                },
                                intersect_x0,
                                intersect_x1,
                            ),
                    });
                }
            }
        }
        let amplification = decoded_bytes
            .filter(|value| *value != 0)
            .map(|value| selected_bytes as f64 / value as f64);
        let direct_strategy = if executable {
            packed_direct_strategy(
                image,
                window,
                block_width,
                block_height,
                self.endian,
                &destination,
            )
        } else {
            None
        };
        let cache = self
            .chunk_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let cache_snapshot = cache.snapshot();
        let cached_selected_chunks = selected_chunks
            .iter()
            .filter(|chunk| cache.entries.contains_key(&chunk.key))
            .count();
        let memory = if executable {
            cache.project_read_memory(&selected_chunks)?
        } else {
            ReadMemoryProjection {
                transient_high_water_bytes: 0,
                cache_high_water_bytes: cache_snapshot.resident_bytes,
                working_high_water_bytes: cache_snapshot.resident_bytes,
                has_cacheable_miss: false,
                has_uncacheable_miss: false,
            }
        };
        drop(cache);
        let io_strategy = direct_strategy.unwrap_or(if !executable {
            IoStrategy::Unavailable
        } else if image.compression != 1 {
            IoStrategy::BoundedChunkStaging
        } else if cache_snapshot.capacity_bytes == 0 {
            IoStrategy::BoundedRowStaging
        } else if memory.has_uncacheable_miss && memory.has_cacheable_miss {
            IoStrategy::BoundedCacheAndRowStaging
        } else if memory.has_uncacheable_miss {
            IoStrategy::BoundedRowStaging
        } else {
            IoStrategy::BoundedChunkCache
        });
        let mut conversions = Vec::new();
        if executable
            && image
                .sample_type
                .is_some_and(|sample_type| !is_native_endian(sample_type, self.endian))
        {
            conversions.push(Conversion::Endian);
        }
        if executable && image.predictor == 2 {
            conversions.push(Conversion::Predictor);
        }
        let source_layout = if image.planar_configuration == 2 {
            LayoutClass::Bsq
        } else {
            LayoutClass::Bip
        };
        if executable && image.bands > 1 && destination.layout_class != source_layout {
            conversions.push(Conversion::Layout);
        }
        Ok(ReadPlan {
            backend,
            output_residency: destination.residency,
            status: if executable {
                PlanStatus::Executable
            } else {
                PlanStatus::Unsupported
            },
            unsupported_reason,
            image_index,
            window: window_value,
            sample_type: SampleType::from(image.sample_type),
            sample_type_name: sample_type_name(image),
            storage_layout: if image.is_tiled() {
                BlockLayout::Tiles
            } else {
                BlockLayout::Strips
            },
            compression: Compression::from_tiff(image.compression),
            block_width,
            block_height,
            selected_chunks: blocks_selected,
            selected_bytes,
            decoded_bytes,
            read_amplification: amplification,
            io_strategy,
            destination_layout: destination.layout_class,
            destination_layout_detail: destination.layout,
            conversions,
            temporary_bytes: memory.transient_high_water_bytes,
            cached_selected_chunks,
            chunk_cache_capacity_bytes: cache_snapshot.capacity_bytes,
            chunk_cache_resident_bytes: cache_snapshot.resident_bytes,
            chunk_cache_high_water_bytes: memory.cache_high_water_bytes,
            working_memory_high_water_bytes: memory.working_high_water_bytes,
        })
    }

    pub fn plan_read_json_into(
        &self,
        image_index: usize,
        window: Window,
        destination: &RasterViewMut<'_>,
    ) -> Result<String> {
        self.plan_read_into(image_index, window, destination)
            .map(|plan| read_plan_json(&plan))
    }

    /// Serializes the authoritative plan for a broad six-sample native
    /// destination without parsing a parallel diagnostic representation.
    pub fn plan_read_json_native_into(
        &self,
        image_index: usize,
        window: Window,
        destination: &NativeRasterMut<'_>,
    ) -> Result<String> {
        self.plan_read_native_into(image_index, window, destination)
            .map(|plan| read_plan_json(&plan))
    }

    /// Compatibility diagnostic for a hypothetical tightly packed BIP host
    /// allocation. It remains allocation-oriented and must not be used to
    /// describe a caller-provided output.
    pub fn plan_read_json(&self, image_index: usize, window: [usize; 4]) -> Result<String> {
        let window = Window::try_from(window)?;
        self.plan_read_default(image_index, window)
            .map(|plan| read_plan_json(&plan))
    }
}

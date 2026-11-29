// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug)]
struct SceneTilePlan {
    overlap: PixelBounds,
    source_window: Option<SourceWindow>,
}

#[derive(Clone, Copy, Debug, Default)]
struct ExecutionCapacities {
    reducer_state: usize,
    source: usize,
    source_validity: usize,
    auxiliary_source: usize,
    mapped_native: usize,
    candidate_values: usize,
    candidate_status: usize,
    candidate_validity: usize,
    candidate_qa: usize,
    candidate_quality: usize,
    candidate_index: usize,
    geometry_status: usize,

    reproject_geometry: usize,
    #[cfg(feature = "orthorect")]
    orthorect_geometry: usize,
    tiff_transient: usize,
    output: usize,
    source_cache: usize,
    scene_control: usize,
    allocator_slack: usize,
}

impl ExecutionCapacities {
    fn max_assign(&mut self, other: Self) {
        self.reducer_state = self.reducer_state.max(other.reducer_state);
        self.source = self.source.max(other.source);
        self.source_validity = self.source_validity.max(other.source_validity);
        self.auxiliary_source = self.auxiliary_source.max(other.auxiliary_source);
        self.mapped_native = self.mapped_native.max(other.mapped_native);
        self.candidate_values = self.candidate_values.max(other.candidate_values);
        self.candidate_status = self.candidate_status.max(other.candidate_status);
        self.candidate_validity = self.candidate_validity.max(other.candidate_validity);
        self.candidate_qa = self.candidate_qa.max(other.candidate_qa);
        self.candidate_quality = self.candidate_quality.max(other.candidate_quality);
        self.candidate_index = self.candidate_index.max(other.candidate_index);
        self.geometry_status = self.geometry_status.max(other.geometry_status);

        {
            self.reproject_geometry = self.reproject_geometry.max(other.reproject_geometry);
        }
        #[cfg(feature = "orthorect")]
        {
            self.orthorect_geometry = self.orthorect_geometry.max(other.orthorect_geometry);
        }
        self.tiff_transient = self.tiff_transient.max(other.tiff_transient);
        self.output = self.output.max(other.output);
        self.source_cache = self.source_cache.max(other.source_cache);
        self.scene_control = self.scene_control.max(other.scene_control);
        self.allocator_slack = self.allocator_slack.max(other.allocator_slack);
    }

    fn contains(self, required: Self) -> bool {
        macro_rules! contains {
            ($($field:ident),+ $(,)?) => {
                $(self.$field >= required.$field)&&+
            };
        }
        contains!(
            reducer_state,
            source,
            source_validity,
            auxiliary_source,
            mapped_native,
            candidate_values,
            candidate_status,
            candidate_validity,
            candidate_qa,
            candidate_quality,
            candidate_index,
            geometry_status,
            tiff_transient,
            output,
            source_cache,
            scene_control,
            allocator_slack,
        ) && {
            {
                if self.reproject_geometry < required.reproject_geometry {
                    return false;
                }
            }
            #[cfg(feature = "orthorect")]
            {
                self.orthorect_geometry >= required.orthorect_geometry
            }
            #[cfg(not(feature = "orthorect"))]
            {
                true
            }
        }
    }
}

/// Caller-retained active-payload arena for repeated host tile execution.
/// The arena is tied to a pipeline schema by runtime validation and never
/// contains a scene cube.
pub struct CompositePipelineHostBuffers {
    dtype: DataType,
    capacities: ExecutionCapacities,
    workspace: AlignedBuffer,
    candidate: CandidateBuffers,
    executions: u64,
}

impl CompositePipelineHostBuffers {
    fn new(dtype: DataType, capacities: ExecutionCapacities) -> Result<Self> {
        Ok(Self {
            dtype,
            capacities,
            workspace: AlignedBuffer::new(capacities.reducer_state)?,
            candidate: CandidateBuffers::new(dtype, capacities)?,
            executions: 0,
        })
    }

    fn require(&self, dtype: DataType, capacities: ExecutionCapacities) -> Result<()> {
        if self.dtype != dtype || !self.capacities.contains(capacities) {
            return Err(Error::Buffer(
                "host buffer arena does not satisfy this sealed pipeline tile".into(),
            ));
        }
        Ok(())
    }

    pub const fn execution_count(&self) -> u64 {
        self.executions
    }
}

struct CandidateBuffers {
    dtype: DataType,
    source: AlignedBuffer,
    source_validity: Vec<u8>,
    auxiliary_source: AlignedBuffer,
    mapped: AlignedBuffer,
    values: Vec<f64>,
    candidate_status: Vec<CandidateStatus>,
    candidate_validity: Vec<u8>,
    candidate_qa: Vec<u32>,
    candidate_quality: Vec<f64>,
    candidate_index: Vec<f64>,
    geometry_status: Vec<PixelStatus>,

    reproject_geometry: AlignedBuffer,
    #[cfg(feature = "orthorect")]
    orthorect_geometry: AlignedBuffer,
}

impl CandidateBuffers {
    fn new(dtype: DataType, capacities: ExecutionCapacities) -> Result<Self> {
        Ok(Self {
            dtype,
            source: AlignedBuffer::new(capacities.source)?,
            source_validity: try_filled_vec(0u8, capacities.source_validity, "source validity")?,
            auxiliary_source: AlignedBuffer::new(capacities.auxiliary_source)?,
            mapped: AlignedBuffer::new(capacities.mapped_native)?,
            values: try_filled_vec(
                0.0f64,
                capacities.candidate_values / size_of::<f64>(),
                "candidate values",
            )?,
            candidate_status: try_filled_vec(
                CandidateStatus::OutsideSource,
                capacities.candidate_status / size_of::<CandidateStatus>(),
                "candidate status",
            )?,
            candidate_validity: try_filled_vec(
                0u8,
                capacities.candidate_validity,
                "candidate validity",
            )?,
            candidate_qa: try_filled_vec(
                0u32,
                capacities.candidate_qa / size_of::<u32>(),
                "candidate QA",
            )?,
            candidate_quality: try_filled_vec(
                0.0f64,
                capacities.candidate_quality / size_of::<f64>(),
                "candidate quality",
            )?,
            candidate_index: try_filled_vec(
                0.0f64,
                capacities.candidate_index / size_of::<f64>(),
                "candidate index",
            )?,
            geometry_status: try_filled_vec(
                PixelStatus::OutsideSource,
                capacities.geometry_status / size_of::<PixelStatus>(),
                "geometry status",
            )?,

            reproject_geometry: AlignedBuffer::new(capacities.reproject_geometry)?,
            #[cfg(feature = "orthorect")]
            orthorect_geometry: AlignedBuffer::new(capacities.orthorect_geometry)?,
        })
    }

    fn reset_candidate(&mut self, pixels: usize, bands: usize) -> Result<()> {
        let samples = pixels
            .checked_mul(bands)
            .ok_or_else(|| Error::ResourceLimit("candidate reset samples overflow".into()))?;
        self.mapped.fill_prefix(
            samples
                .checked_mul(self.dtype.size())
                .ok_or_else(|| Error::ResourceLimit("candidate reset bytes overflow".into()))?,
            0,
        )?;
        self.values[..samples].fill(0.0);
        self.candidate_status[..pixels].fill(CandidateStatus::OutsideSource);
        if !self.candidate_validity.is_empty() {
            self.candidate_validity[..pixels.div_ceil(8)].fill(0);
        }
        if !self.candidate_qa.is_empty() {
            self.candidate_qa[..pixels].fill(0);
        }
        if !self.candidate_quality.is_empty() {
            self.candidate_quality[..pixels].fill(0.0);
        }
        if !self.candidate_index.is_empty() {
            self.candidate_index[..pixels].fill(0.0);
        }
        Ok(())
    }
}

struct AlignedBuffer {
    words: Vec<u64>,
    bytes: usize,
}

impl AlignedBuffer {
    fn new(bytes: usize) -> Result<Self> {
        let words = bytes
            .checked_add(size_of::<u64>() - 1)
            .ok_or_else(|| Error::ResourceLimit("aligned buffer size overflows".into()))?
            / size_of::<u64>();
        Ok(Self {
            words: try_filled_vec(0u64, words, "aligned native buffer")?,
            bytes,
        })
    }

    fn fill(&mut self, value: u8) {
        unsafe {
            self.words
                .as_mut_ptr()
                .cast::<u8>()
                .write_bytes(value, self.words.len() * size_of::<u64>());
        }
    }

    fn fill_prefix(&mut self, bytes: usize, value: u8) -> Result<()> {
        if bytes > self.bytes {
            return Err(Error::Internal(
                "reusable aligned buffer prefix exceeds capacity".into(),
            ));
        }
        unsafe {
            self.words
                .as_mut_ptr()
                .cast::<u8>()
                .write_bytes(value, bytes);
        }
        Ok(())
    }

    #[cfg(feature = "orthorect")]
    fn ensure(&mut self, bytes: usize) -> Result<()> {
        if bytes <= self.bytes {
            return Ok(());
        }
        let words = bytes
            .checked_add(size_of::<u64>() - 1)
            .ok_or_else(|| Error::ResourceLimit("aligned buffer size overflows".into()))?
            / size_of::<u64>();
        if words > self.words.len() {
            self.words
                .try_reserve_exact(words - self.words.len())
                .map_err(|error| {
                    Error::ResourceLimit(format!("aligned buffer allocation failed: {error}"))
                })?;
            self.words.resize(words, 0);
        }
        self.bytes = bytes;
        Ok(())
    }

    #[cfg(feature = "orthorect")]
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast(), self.bytes) }
    }

    fn as_mut_bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.bytes) }
    }

    fn raster(
        &self,
        width: usize,
        height: usize,
        bands: usize,
        dtype: DataType,
    ) -> Result<Raster<'_>> {
        let pixel_stride = bands
            .checked_mul(dtype.size())
            .ok_or_else(|| Error::ResourceLimit("native pixel stride overflows".into()))?;
        let row_stride = width
            .checked_mul(pixel_stride)
            .ok_or_else(|| Error::ResourceLimit("native row stride overflows".into()))?;
        unsafe {
            Raster::from_raw(
                self.words.as_ptr().cast(),
                self.bytes,
                width,
                height,
                bands,
                row_stride,
                pixel_stride,
                dtype.size(),
                dtype,
            )
        }
    }

    fn raster_mut_region(
        &mut self,
        full_width: usize,
        full_height: usize,
        bands: usize,
        dtype: DataType,
        local: PixelBounds,
    ) -> Result<RasterMut<'_>> {
        let full = PixelBounds::new(0, 0, full_width, full_height)?;
        if !full.contains(local) {
            return Err(Error::Internal(
                "candidate destination region exceeds its reusable buffer".into(),
            ));
        }
        let pixel_stride = bands
            .checked_mul(dtype.size())
            .ok_or_else(|| Error::ResourceLimit("native pixel stride overflows".into()))?;
        let row_stride = full_width
            .checked_mul(pixel_stride)
            .ok_or_else(|| Error::ResourceLimit("native row stride overflows".into()))?;
        let offset = local
            .y
            .checked_mul(row_stride)
            .and_then(|value| value.checked_add(local.x.checked_mul(pixel_stride)?))
            .ok_or_else(|| Error::Buffer("native region offset overflows".into()))?;
        let extent = self
            .bytes
            .checked_sub(offset)
            .ok_or_else(|| Error::Buffer("native region offset exceeds buffer".into()))?;
        unsafe {
            RasterMut::from_raw(
                self.words.as_mut_ptr().cast::<u8>().add(offset),
                extent,
                local.width,
                local.height,
                bands,
                row_stride,
                pixel_stride,
                dtype.size(),
                dtype,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn raster_mut_band_region(
        &mut self,
        full_width: usize,
        full_height: usize,
        full_bands: usize,
        band: usize,
        dtype: DataType,
        local: PixelBounds,
    ) -> Result<RasterMut<'_>> {
        if band >= full_bands {
            return Err(Error::Internal(
                "imagery field destination band is out of range".into(),
            ));
        }
        let full = PixelBounds::new(0, 0, full_width, full_height)?;
        if !full.contains(local) {
            return Err(Error::Internal(
                "imagery field destination region exceeds its reusable buffer".into(),
            ));
        }
        let pixel_stride = full_bands
            .checked_mul(dtype.size())
            .ok_or_else(|| Error::ResourceLimit("native pixel stride overflows".into()))?;
        let row_stride = full_width
            .checked_mul(pixel_stride)
            .ok_or_else(|| Error::ResourceLimit("native row stride overflows".into()))?;
        let offset = local
            .y
            .checked_mul(row_stride)
            .and_then(|value| value.checked_add(local.x.checked_mul(pixel_stride)?))
            .and_then(|value| value.checked_add(band.checked_mul(dtype.size())?))
            .ok_or_else(|| Error::Buffer("native band-region offset overflows".into()))?;
        let extent = self
            .bytes
            .checked_sub(offset)
            .ok_or_else(|| Error::Buffer("native band-region offset exceeds buffer".into()))?;
        unsafe {
            RasterMut::from_raw(
                self.words.as_mut_ptr().cast::<u8>().add(offset),
                extent,
                local.width,
                local.height,
                1,
                row_stride,
                pixel_stride,
                dtype.size(),
                dtype,
            )
        }
    }

    #[cfg(feature = "orthorect")]
    fn native_raster_mut(
        &mut self,
        width: usize,
        height: usize,
        bands: usize,
        sample_type: NativeSampleType,
    ) -> Result<NativeRasterMut<'_>> {
        let pixel_stride = bands
            .checked_mul(sample_type.size())
            .ok_or_else(|| Error::ResourceLimit("native sample pixel stride overflows".into()))?;
        let row_stride = width
            .checked_mul(pixel_stride)
            .ok_or_else(|| Error::ResourceLimit("native sample row stride overflows".into()))?;
        unsafe {
            NativeRasterMut::from_raw(
                self.words.as_mut_ptr().cast(),
                self.bytes,
                width,
                height,
                bands,
                row_stride,
                pixel_stride,
                sample_type.size(),
                sample_type,
            )
        }
    }

    fn value(&self, sample: usize, dtype: DataType) -> f64 {
        let offset = sample * dtype.size();
        let pointer = unsafe { self.words.as_ptr().cast::<u8>().add(offset) };
        unsafe {
            match dtype {
                DataType::U8 => f64::from(*pointer),
                DataType::U16 => f64::from(pointer.cast::<u16>().read()),
                DataType::F32 => f64::from(pointer.cast::<f32>().read()),
            }
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::io::masks::discovery::{mask_sidecar_path, MaskDiscoveryFailure};
use crate::tiff::writer_session::writer_workspace;

include!("masks/packed.rs");

fn mask_metadata<'a>(
    catalog: &'a crate::io::MetadataCatalog,
    key: &str,
) -> Result<Option<&'a str>> {
    let domain = catalog.domain(None, "")?;
    if domain.is_some_and(|domain| domain.availability != crate::io::MetadataAvailability::Present)
    {
        return Err(Error::Unsupported(
            "unsupported meaning: validity metadata is not qualified".into(),
        ));
    }
    Ok(domain
        .and_then(|domain| {
            domain.items.iter().find(|item| {
                item.key
                    .as_deref()
                    .is_some_and(|name| name.eq_ignore_ascii_case(key))
            })
        })
        .map(|item| item.value.as_str()))
}

impl RasterSource {
    fn open_mask_sidecar(
        path: &Path,
        leases: &mut WriterVec<crate::MemoryAdmissionLease>,
    ) -> Option<std::result::Result<Box<Self>, MaskDiscoveryFailure>> {
        let candidate = match mask_sidecar_path(path)? {
            Ok(candidate) => candidate,
            Err(error) => return Some(Err(error)),
        };
        let mut open = || -> Result<Box<Self>> {
            let box_lease = writer_workspace(std::mem::size_of::<Self>())?;
            let child = Self::open_storage_scoped(&candidate.path, &candidate.path, 0, false)?;
            if let Some(lease) = box_lease {
                leases.push(lease)?;
            }
            let boxed = crate::ffi::try_box(child)?;
            Ok(boxed)
        };
        Some(open().map_err(MaskDiscoveryFailure::from))
    }

    fn mask_base_image(&self, index: usize) -> usize {
        self.typed_info
            .images()
            .iter()
            .find(|image| image.overview_image_indices().contains(&index))
            .map_or(index, |image| image.index())
    }

    fn internal_mask(&self, owner: usize) -> Result<Option<usize>> {
        let image = self.image(owner)?;
        let offsets = &image.sub_ifd_offsets;
        let base = self.mask_base_image(owner);
        let mut chain = writer_session::writer_zeroed::<bool>(self.info.images.len())?;
        let mut unrelated = false;
        let mut unqualified_mask = false;
        if base == 0 {
            let mut offset = self.info.images[0].next_ifd_offset;
            while let Some((index, next)) = self
                .info
                .images
                .iter()
                .enumerate()
                .find(|(_, candidate)| candidate.ifd_offset == offset)
            {
                unrelated |= !next.is_mask() && !next.is_reduced_resolution();
                if unrelated {
                    unqualified_mask |= next.is_mask();
                } else {
                    chain[index] = true;
                }
                offset = next.next_ifd_offset;
            }
        }
        if !image.is_reduced_resolution()
            && self
                .info
                .images
                .iter()
                .enumerate()
                .any(|(index, candidate)| {
                    candidate.is_mask()
                        && !candidate.is_reduced_resolution()
                        && (offsets.contains(&candidate.ifd_offset) || chain[index])
                        && (candidate.width != image.width || candidate.height != image.height)
                })
        {
            return Err(Error::Io(
                "internal mask dimensions disagree with its image".into(),
            ));
        }
        let candidates = self
            .info
            .images
            .iter()
            .enumerate()
            .filter(|(index, candidate)| {
                candidate.is_mask()
                    && (offsets.contains(&candidate.ifd_offset) || chain[*index])
                    && candidate.is_reduced_resolution() == image.is_reduced_resolution()
                    && candidate.width == image.width
                    && candidate.height == image.height
            })
            .map(|(index, _)| index);
        let count = candidates.clone().count();
        if count == 0 && unqualified_mask {
            return Err(Error::Unsupported(
                "unsupported meaning: internal mask in an unrelated image chain".into(),
            ));
        }
        if image.is_reduced_resolution()
            && count != 0
            && candidates
                .clone()
                .any(|index| !offsets.contains(&self.info.images[index].ifd_offset))
            && self.typed_info.images()[base]
                .overview_image_indices()
                .iter()
                .filter(|&&index| {
                    self.info.images[index].width == image.width
                        && self.info.images[index].height == image.height
                })
                .count()
                != 1
        {
            return Err(Error::Unsupported(
                "unsupported meaning: ambiguous mask overview image association".into(),
            ));
        }
        if count > 1 {
            return Err(Error::Unsupported(
                "unsupported meaning: ambiguous internal mask association".into(),
            ));
        }
        Ok(candidates.into_iter().next())
    }

    /// Resolves sources and flags without decoding pixels or initializing CUDA.
    /// Returned records are detached; this source owns every storage descriptor.
    pub fn mask_sources(&self, image_index: usize) -> Result<Vec<crate::io::BandMaskInfo>> {
        Ok(self.scoped_mask_sources(image_index)?.into_parts().0)
    }

    pub(crate) fn scoped_mask_sources(
        &self,
        image_index: usize,
    ) -> Result<WriterVec<crate::io::BandMaskInfo>> {
        use crate::io::{BandMaskInfo, MaskSourceKind as Kind};
        let image = self.image(image_index)?;
        if image.is_mask() {
            return Err(Error::Unsupported(
                "unsupported meaning: mask storage is not an ordinary image".into(),
            ));
        }
        let base_index = self.mask_base_image(image_index);
        let base = self.image(base_index)?;
        let internal = self
            .internal_mask(image_index)?
            .or(self.internal_mask(base_index)?);
        if let Some(storage_image) = internal {
            self.validate_internal_mask(storage_image)?;
            return writer_session::writer_repeat(
                BandMaskInfo {
                    kind: Kind::Internal,
                    flags: 2,
                    storage_image,
                    storage_band: 0,
                    nodata: None,
                },
                image.bands,
            );
        }
        if let Some(sidecar) = self.mask_sidecar.as_ref().filter(|_| base_index == 0) {
            let sidecar = sidecar.as_ref().map_err(MaskDiscoveryFailure::error)?;
            let storage = sidecar.image(0)?;
            if (storage.width, storage.height) != (base.width, base.height) {
                return Err(Error::Io(
                    "external mask dimensions disagree with its image".into(),
                ));
            }
            if storage.sample_type != Some(NativeSampleType::U8)
                || !matches!(storage.bands, 1) && storage.bands != base.bands
            {
                return Err(Error::Unsupported(
                    "unsupported meaning: external mask sample mapping".into(),
                ));
            }
            let storage_image = if image_index != base_index {
                let candidates = sidecar
                    .typed_info
                    .overview_image_indices()
                    .iter()
                    .copied()
                    .filter(|&index| {
                        let candidate = &sidecar.info.images[index];
                        candidate.width == image.width
                            && candidate.height == image.height
                            && candidate.bands == storage.bands
                    });
                if candidates.clone().count() > 1 {
                    return Err(Error::Unsupported(
                        "unsupported meaning: ambiguous external mask overview".into(),
                    ));
                }
                candidates.into_iter().next().unwrap_or(0)
            } else {
                0
            };
            let mut sources = writer_vec(base.bands)?;
            for band in 0..base.bands {
                let key = writer_session::GuardedString::from_bytes(writer_format(format_args!(
                    "INTERNAL_MASK_FLAGS_{}",
                    band + 1
                ))?)?;
                let flags = mask_metadata(&storage.metadata, &key)?
                    .ok_or_else(|| {
                        Error::Unsupported(
                            "unsupported meaning: external mask has no band flags".into(),
                        )
                    })?
                    .parse::<u32>()
                    .map_err(|_| Error::Io("external mask flags are malformed".into()))?;
                if flags & !15 != 0
                    || (flags & 1 != 0 && flags != 1)
                    || (storage.bands == 1 && flags & 2 == 0 && base.bands != 1)
                    || (storage.bands != 1 && flags & 2 != 0)
                {
                    return Err(Error::Unsupported(
                        "unsupported meaning: external mask flags/mapping".into(),
                    ));
                }
                if storage.bands == 1
                    && sources
                        .first()
                        .is_some_and(|source: &BandMaskInfo| source.flags != flags)
                {
                    return Err(Error::Unsupported(
                        "unsupported meaning: incoherent shared external mask flags".into(),
                    ));
                }
                sources.push(BandMaskInfo {
                    kind: Kind::External,
                    flags,
                    storage_image,
                    storage_band: if storage.bands == 1 { 0 } else { band },
                    nodata: None,
                })?;
            }
            return Ok(sources);
        }
        match &self.pam_validity {
            Err(error) => return Err(error.error()),
            Ok(true) => {
                return Err(Error::Unsupported(
                    "unsupported meaning: PAM validity".into(),
                ))
            }
            Ok(false) => {}
        }
        if mask_metadata(&base.metadata, "NODATA_VALUES")?.is_some() {
            return Err(Error::Unsupported(
                "unsupported meaning: NODATA_VALUES tuple mask".into(),
            ));
        }
        let dtype = base.sample_type.ok_or_else(|| {
            Error::Unsupported("unsupported meaning: mask source sample type".into())
        })?;
        let nodata = dtype.normalize_nodata(base.nodata).0;
        if nodata.is_none()
            && (base.unqualified_validity || base.extra_samples.iter().any(|&value| value > 2))
        {
            return Err(Error::Unsupported(
                "unsupported meaning: unqualified color/alpha mask metadata".into(),
            ));
        }
        let typed = self
            .typed_info
            .image(base_index)
            .expect("typed source image");
        let alpha = (0..base.bands).find(|&band| {
            typed
                .band_info(band)
                .is_some_and(|info| info.color_interpretation() == ColorInterpretation::Alpha)
        });
        if alpha.is_some()
            && nodata.is_none()
            && (!matches!((base.photometric, base.bands), (0 | 1, 2) | (2, 4))
                || !matches!(dtype, NativeSampleType::U8 | NativeSampleType::U16))
        {
            return Err(Error::Unsupported(
                "unsupported meaning: alpha mask arrangement/sample type".into(),
            ));
        }
        let mut sources = writer_vec(image.bands)?;
        for band in 0..image.bands {
            let (kind, flags, storage_band) = if nodata.is_some() {
                (Kind::Nodata, 8, band)
            } else if alpha.is_some_and(|alpha| band != alpha) {
                (Kind::Alpha, 6, alpha.unwrap())
            } else {
                (Kind::AllValid, 1, band)
            };
            sources.push(BandMaskInfo {
                kind,
                flags,
                storage_image: image_index,
                storage_band,
                nodata,
            })?;
        }
        Ok(sources)
    }

    fn validate_internal_mask(&self, index: usize) -> Result<()> {
        let image = self.image(index)?;
        if image.bands != 1
            || image.bits_per_sample != [1]
            || image.sample_format != [1]
            || image.photometric != 4
            || image.orientation != 1
            || image.predictor != 1
            || !matches!(image.fill_order, 1 | 2)
            || !matches!(image.planar_configuration, 1 | 2)
            || !matches!(image.compression, 1 | 5 | 8 | 32946)
        {
            return Err(Error::Unsupported(
                "missing capability: internal one-bit TIFF mask encoding".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn mask_storage(&self, source: &crate::io::BandMaskInfo) -> Result<&Self> {
        if source.kind == crate::io::MaskSourceKind::External {
            Ok(self
                .mask_sidecar
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("mask sidecar is absent".into()))?
                .as_ref()
                .map_err(MaskDiscoveryFailure::error)?
                .as_ref())
        } else {
            Ok(self)
        }
    }

    /// Resolves source ownership, association and checked grids once for every
    /// executor. Indexes are one-based; dataset masks require no selection.
    pub fn plan_masks(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        budget: usize,
    ) -> Result<crate::io::MaskReadPlan<'_>> {
        use crate::io::{MaskGrid, MaskReadPlan};
        let sampling = mask_sampling(geometry, interpolation)?;
        let image = self.image(image_index)?;
        if (geometry.image.width, geometry.image.height) != (image.width, image.height)
            || (dataset_mask && indexes.is_some())
        {
            return Err(Error::InvalidArgument(
                "mask geometry or selection disagrees with image".into(),
            ));
        }
        if mask_plan_record_bytes(image.bands, 0, 0)? > budget {
            return Err(Error::ResourceLimit(
                "mask source records exceed resource budget".into(),
            ));
        }
        let sources = self.mask_sources(image_index)?;
        let source_bytes = mask_plan_record_bytes(sources.capacity(), 0, 0)?;
        let [height, width] = sampling.geometry.output_shape;
        let selection = crate::band_selection::BandSelection::new(
            image.bands,
            indexes,
            width.max(1),
            height.max(1),
            NativeSampleType::U8,
            budget.checked_sub(source_bytes).ok_or_else(|| {
                Error::ResourceLimit("mask source records exceed resource budget".into())
            })?,
        )?;
        let selection_bytes = if selection.is_identity() {
            0
        } else {
            selection.map_span_bytes()
        };
        let single_band = if dataset_mask {
            if sources[0].flags & 2 != 0 {
                Some(0)
            } else if self
                .image(self.mask_base_image(image_index))?
                .unqualified_validity
            {
                return Err(Error::Unsupported(
                    "unsupported meaning: color metadata may change dataset mask combination"
                        .into(),
                ));
            } else if image.bands == 4
                && self.typed_info.images()[image_index]
                    .band_info(0)
                    .is_some_and(|band| band.color_interpretation() == ColorInterpretation::Red)
            {
                Some(3)
            } else {
                None
            }
        } else {
            None
        };
        let selected_count = single_band.map_or(selection.output_bands(), |_| 1);
        let record_bytes =
            mask_plan_record_bytes(sources.capacity(), sources.len(), selected_count)?;
        if record_bytes
            .checked_add(selection_bytes)
            .is_none_or(|bytes| bytes > budget)
        {
            return Err(Error::ResourceLimit(
                "mask plan construction exceeds resource budget".into(),
            ));
        }
        let mut selected = Vec::new();
        selected
            .try_reserve_exact(selected_count)
            .map_err(|_| Error::ResourceLimit("mask selection allocation failed".into()))?;
        if let Some(band) = single_band {
            selected.push(band);
        } else {
            selected.extend(
                (0..selection.output_bands())
                    .map(|band| selection.source_index(band).unwrap() as usize),
            );
        }
        let mut grids = Vec::new();
        grids
            .try_reserve_exact(sources.len())
            .map_err(|_| Error::ResourceLimit("mask grid allocation failed".into()))?;
        for source in &sources {
            let storage = self.mask_storage(source)?.image(source.storage_image)?;
            if source.kind == crate::io::MaskSourceKind::External
                && storage.sample_type != Some(NativeSampleType::U8)
            {
                return Err(Error::Unsupported(
                    "unsupported meaning: external mask overview is not byte storage".into(),
                ));
            }
            let scale = [
                storage.width as f64 / image.width as f64,
                storage.height as f64 / image.height as f64,
            ];
            let roi = sampling
                .source
                .map(|window| {
                    let x = (window.x() as f64 * scale[0]).floor() as usize;
                    let y = (window.y() as f64 * scale[1]).floor() as usize;
                    let end_x = ((window.x() + window.width()) as f64 * scale[0])
                        .ceil()
                        .min(storage.width as f64) as usize;
                    let end_y = ((window.y() + window.height()) as f64 * scale[1])
                        .ceil()
                        .min(storage.height as f64) as usize;
                    Window::new(x, y, end_x - x, end_y - y)
                })
                .transpose()?;
            grids.push(MaskGrid {
                width: storage.width,
                height: storage.height,
                scale,
                source: roi,
            });
        }
        let retained_host_bytes =
            mask_plan_record_bytes(sources.capacity(), grids.capacity(), selected.capacity())?;
        if retained_host_bytes
            .checked_add(selection_bytes)
            .is_none_or(|bytes| bytes > budget)
        {
            return Err(Error::ResourceLimit(
                "mask plan exceeds resource budget".into(),
            ));
        }
        Ok(MaskReadPlan {
            source: self,
            image_index,
            sampling,
            sources,
            grids,
            selection: selected,
            dataset_mask,
            retained_host_bytes,
        })
    }

    /// Reads nearest uint8 validity into caller-owned positive-stride storage.
    /// Indexes are one-based and ordered with repetitions. Dataset combination
    /// requires no indexes and one output band, and follows sampling. All
    /// preflight and storage errors leave the destination unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn read_masks_into(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        destination: &mut NativeRasterMut<'_>,
        budget: usize,
    ) -> Result<()> {
        self.masks_into(
            image_index,
            geometry,
            interpolation,
            indexes,
            dataset_mask,
            destination,
            budget,
            true,
        )
    }

    /// Admits a nearest host mask read without reading pixel payloads or writing
    /// destination. Arguments and refusal codes match [`Self::read_masks_into`].
    /// Temporary source/profile/read-plan workspace is released on return;
    /// admission reserves nothing for a later read and initializes no CUDA state.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_masks_host(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        destination: &mut NativeRasterMut<'_>,
        budget: usize,
    ) -> Result<()> {
        self.masks_into(
            image_index,
            geometry,
            interpolation,
            indexes,
            dataset_mask,
            destination,
            budget,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn masks_into(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        destination: &mut NativeRasterMut<'_>,
        budget: usize,
        decode: bool,
    ) -> Result<()> {
        let sampling = mask_sampling(geometry, interpolation)?;
        let [height, width] = sampling.geometry.output_shape;
        if destination.sample_type != NativeSampleType::U8
            || (destination.width, destination.height) != (width, height)
        {
            return Err(Error::InvalidArgument(
                "mask output must be uint8 with the requested spatial shape".into(),
            ));
        }
        let image = self.image(image_index)?;
        let count = if dataset_mask {
            1
        } else {
            indexes.map_or(image.bands, |indexes| indexes.len())
        };
        if destination.bands != count || dataset_mask && indexes.is_some() {
            return Err(Error::InvalidArgument(
                "mask output bands or dataset selection disagree".into(),
            ));
        }
        let masks = self.host_masks(
            image_index,
            geometry,
            interpolation,
            indexes,
            dataset_mask,
            budget,
            &mut 0,
            decode,
        )?;
        if !decode {
            return Ok(());
        }
        for band in 0..count {
            for row in 0..height {
                for col in 0..width {
                    unsafe {
                        *destination.data.add(
                            row * destination.row_stride
                                + col * destination.pixel_stride
                                + band * destination.band_stride,
                        ) = masks[(band * height + row) * width + col];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_masks_with_peak(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        budget: usize,
        peak: &mut usize,
    ) -> Result<Vec<u8>> {
        self.host_masks(
            image_index,
            geometry,
            interpolation,
            indexes,
            dataset_mask,
            budget,
            peak,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn host_masks(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        budget: usize,
        peak: &mut usize,
        decode: bool,
    ) -> Result<Vec<u8>> {
        use crate::io::MaskSourceKind as Kind;
        let plan = self.plan_masks(
            image_index,
            geometry,
            interpolation,
            indexes,
            dataset_mask,
            budget,
        )?;
        let sampling = plan.sampling;
        let image = self.image(image_index)?;
        if image.fill_order != 1 {
            return Err(Error::Unsupported(
                "missing capability: pixel/mask composition for noncanonical scalar TIFF bit order"
                    .into(),
            ));
        }
        let sources = &plan.sources;
        let selected = &plan.selection;
        let [height, width] = sampling.geometry.output_shape;
        let pixels = width
            .checked_mul(height)
            .ok_or_else(|| Error::ResourceLimit("mask output area overflows".into()))?;
        let mut output = mask_bytes(
            pixels
                .checked_mul(selected.len())
                .ok_or_else(|| Error::ResourceLimit("mask output size overflows".into()))?,
            budget
                .checked_sub(plan.retained_host_bytes)
                .ok_or_else(|| Error::ResourceLimit("mask plan exceeds resource budget".into()))?,
        )?;
        let remaining = budget
            .checked_sub(plan.retained_host_bytes)
            .and_then(|bytes| bytes.checked_sub(output.capacity()))
            .ok_or_else(|| Error::ResourceLimit("mask budget exhausted".into()))?;
        let base_bytes = plan.retained_host_bytes + output.capacity();
        *peak = (*peak).max(base_bytes);
        let Some(map) = sampling.geometry.destination_to_source else {
            return Ok(output);
        };
        for (output_band, band) in selected.iter().copied().enumerate() {
            let source = sources[band];
            let storage = plan.storage(band)?;
            let storage_image = storage.image(source.storage_image)?;
            if source.kind == Kind::External && storage_image.fill_order != 1 {
                return Err(Error::Unsupported(
                    "missing capability: noncanonical byte-mask TIFF bit order".into(),
                ));
            }
            let grid = plan.grids[band];
            let [sx, sy] = grid.scale;
            let mut decoded = Vec::<u64>::new();
            let mut packed = Vec::new();
            let mut roi = None;
            let dtype = storage_image.sample_type;
            let mut row_bytes = 0;
            if source.kind != Kind::AllValid {
                if let Some(window) = grid.source {
                    if source.kind == Kind::Internal {
                        let mut packed_peak = 0;
                        packed = storage.read_bit_mask(
                            source.storage_image,
                            window,
                            remaining,
                            &mut packed_peak,
                            decode,
                        )?;
                        *peak = (*peak).max(base_bytes + packed_peak);
                    } else {
                        let dtype = dtype.ok_or_else(|| {
                            Error::Unsupported("missing capability: mask storage dtype".into())
                        })?;
                        if let Some(reason) = host_read_unsupported_reason(storage_image) {
                            return Err(Error::Unsupported(reason));
                        }
                        row_bytes = window
                            .width()
                            .checked_mul(storage_image.bands)
                            .and_then(|v| v.checked_mul(dtype.size()))
                            .ok_or_else(|| {
                                Error::ResourceLimit("mask source row overflow".into())
                            })?;
                        let bytes = row_bytes.checked_mul(window.height()).ok_or_else(|| {
                            Error::ResourceLimit("mask source area overflow".into())
                        })?;
                        let words = bytes.div_ceil(8);
                        let backing = words.checked_mul(8).ok_or_else(|| {
                            Error::ResourceLimit("mask source backing overflow".into())
                        })?;
                        let plan_budget = remaining
                            .checked_sub(backing)
                            .filter(|v| *v > 0)
                            .ok_or_else(|| {
                                Error::ResourceLimit("mask source exceeds resource budget".into())
                            })?;
                        decoded.try_reserve_exact(words).map_err(|_| {
                            Error::ResourceLimit("mask source allocation failed".into())
                        })?;
                        decoded.resize(words, 0);
                        let destination = unsafe {
                            NativeRasterMut::from_raw(
                                decoded.as_mut_ptr().cast(),
                                backing,
                                window.width(),
                                window.height(),
                                storage_image.bands,
                                row_bytes,
                                storage_image.bands * dtype.size(),
                                dtype.size(),
                                dtype,
                            )?
                        };
                        let request = crate::io::ReadRequestSpec::new(
                            0,
                            source.storage_image,
                            window,
                            crate::io::ReadDestinationSpec::from_native(&destination)?,
                        );
                        let policy = crate::io::ReadPolicy::with_max_workers(
                            crate::io::BackendPolicy::Auto,
                            plan_budget,
                            true,
                            1,
                        )?;
                        let plan = storage.plan_reads(&[request], policy)?;
                        if !decode {
                            continue;
                        }
                        let mut results = [crate::io::ReadResult::default()];
                        let receipt = storage.read_many_into(
                            &plan,
                            &mut [crate::io::ReadRequest::new(
                                0,
                                source.storage_image,
                                window,
                                destination,
                            )],
                            &mut results,
                            None,
                        )?;
                        *peak = (*peak).max(
                            base_bytes
                                + backing
                                + receipt.retained_plan_requested_bytes()
                                + receipt.transient_host_high_water_bytes(),
                        );
                        if receipt.completion() != crate::io::ReadBatchCompletion::Complete {
                            return Err(Error::Io(
                                receipt
                                    .failure_message()
                                    .unwrap_or("mask source decode incomplete")
                                    .into(),
                            ));
                        }
                    }
                    roi = Some(window);
                }
            }
            if !decode {
                continue;
            }
            for row in 0..height {
                for col in 0..width {
                    let x = map[0] + map[1] * (col as f64 + 0.5);
                    let y = map[3] + map[5] * (row as f64 + 0.5);
                    if x < 0.0 || y < 0.0 || x >= image.width as f64 || y >= image.height as f64 {
                        continue;
                    }
                    let value = if source.kind == Kind::AllValid {
                        255
                    } else {
                        let roi = roi.expect("covered mask has decoded storage");
                        let c = ((x * sx).floor() as usize).min(storage_image.width - 1) - roi.x();
                        let r = ((y * sy).floor() as usize).min(storage_image.height - 1) - roi.y();
                        if source.kind == Kind::Internal {
                            packed[r * roi.width() + c]
                        } else {
                            let dtype = dtype.expect("validated mask storage");
                            let value = unsafe {
                                dtype.load(decoded.as_ptr().cast::<u8>().add(
                                    r * row_bytes
                                        + (c * storage_image.bands + source.storage_band)
                                            * dtype.size(),
                                ))
                            };
                            match source.kind {
                                Kind::External => value as u8,
                                Kind::Alpha if dtype == NativeSampleType::U16 => {
                                    if value == 0.0 {
                                        0
                                    } else {
                                        ((value * 255.0 / 65535.0).floor() as u8).max(1)
                                    }
                                }
                                Kind::Alpha => value as u8,
                                Kind::Nodata => {
                                    if source.nodata.is_some_and(|nodata| {
                                        if nodata.is_nan() {
                                            value.is_nan()
                                        } else {
                                            value == nodata
                                        }
                                    }) {
                                        0
                                    } else {
                                        255
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }
                    };
                    output[output_band * pixels + row * width + col] = value;
                }
            }
        }
        if plan.combines_dataset_masks() {
            for pixel in 0..pixels {
                output[pixel] =
                    if (0..selected.len()).any(|band| output[band * pixels + pixel] != 0) {
                        255
                    } else {
                        0
                    };
            }
            output.truncate(pixels);
        }
        Ok(output)
    }

    fn read_bit_mask(
        &self,
        index: usize,
        window: Window,
        budget: usize,
        peak: &mut usize,
        decode: bool,
    ) -> Result<Vec<u8>> {
        self.validate_internal_mask(index)?;
        let image = self.image(index)?;
        let mut output = mask_bytes(
            window
                .width()
                .checked_mul(window.height())
                .ok_or_else(|| Error::ResourceLimit("mask ROI overflow".into()))?,
            budget,
        )?;
        let blocks =
            self.mask_storage_blocks(index, window, crate::io::MaskSourceKind::Internal)?;
        let requirements = PortableCodecRequirements::for_compression(image.compression);
        let mut codecs = PortableTiffCodecs::new_if_needed(requirements);
        for block in blocks {
            let block = block?;
            let workspace = block.validate_workspace(
                output.len(),
                requirements.owner_state_requested_bytes(),
                budget,
            )?;
            *peak = (*peak).max(workspace);
            if !decode {
                continue;
            }
            let compressed = self.read_chunk(block.file_offset, block.stored_bytes as u64)?;
            let compressed = canonical_tiff_bitstream(compressed.as_ref(), block.fill_order)?;
            let compressed = compressed.as_ref();
            let decoded = if let Some(codecs) = codecs.as_mut() {
                codecs.decode_chunk(
                    image,
                    block.chunk,
                    compressed,
                    block.decoded_bytes,
                    block.width,
                    block.rows,
                    self.endian,
                )?
            } else {
                if compressed.len() < block.decoded_bytes {
                    return Err(Error::Io("packed mask chunk is truncated".into()));
                }
                compressed[..block.decoded_bytes].to_vec()
            };
            let [crop_x, crop_y, width, height] = block.crop;
            let [destination_x, destination_y] = block.destination;
            for row in 0..height {
                for col in 0..width {
                    let x = crop_x - block.origin[0] + col;
                    let shift = 7 - x % 8;
                    output[(destination_y + row) * window.width() + destination_x + col] =
                        if decoded[(crop_y - block.origin[1] + row) * block.row_bytes + x / 8]
                            & (1 << shift)
                            != 0
                        {
                            255
                        } else {
                            0
                        };
                }
            }
        }
        Ok(output)
    }
}

fn mask_plan_record_bytes(sources: usize, grids: usize, selected: usize) -> Result<usize> {
    sources
        .checked_mul(std::mem::size_of::<crate::io::BandMaskInfo>())
        .and_then(|bytes| {
            bytes.checked_add(grids.checked_mul(std::mem::size_of::<crate::io::MaskGrid>())?)
        })
        .and_then(|bytes| bytes.checked_add(selected.checked_mul(std::mem::size_of::<usize>())?))
        .ok_or_else(|| Error::ResourceLimit("mask plan record size overflows".into()))
}

fn mask_bytes(length: usize, budget: usize) -> Result<Vec<u8>> {
    if length > budget {
        return Err(Error::ResourceLimit(
            "mask allocation exceeds resource budget".into(),
        ));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| Error::ResourceLimit("mask allocation failed".into()))?;
    bytes.resize(length, 0);
    Ok(bytes)
}

fn mask_sampling(
    geometry: crate::ReadGeometryRequest,
    interpolation: crate::Interpolation,
) -> Result<crate::io::ReadSampling> {
    if interpolation != crate::Interpolation::Nearest {
        return Err(Error::Unsupported(
            "missing capability: non-nearest mask sampling".into(),
        ));
    }
    if geometry.fill_value.is_some() {
        return Err(Error::InvalidArgument(
            "mask reads have no fill value".into(),
        ));
    }
    crate::io::ReadSampling::new(geometry, interpolation)
}

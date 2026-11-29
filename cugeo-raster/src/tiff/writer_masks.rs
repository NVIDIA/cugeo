// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    block_grid, check_variant_offset, offset_tag, serialize_ifd, writer_vec, Error,
    RasterWriteDriver, RasterWriteProfile, Result, TiffWriteVariant, Window, WriteTag,
    WriterBlockSource, WriterVec, TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_LENGTH,
    TAG_IMAGE_WIDTH, TAG_NEW_SUBFILE_TYPE, TAG_PHOTOMETRIC, TAG_PLANAR_CONFIGURATION,
    TAG_ROWS_PER_STRIP, TAG_SAMPLES_PER_PIXEL, TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS,
    TAG_TILE_BYTE_COUNTS, TAG_TILE_LENGTH, TAG_TILE_OFFSETS, TAG_TILE_WIDTH,
};

#[cfg(feature = "cuda")]
mod packed_workspace;
#[cfg(feature = "cuda")]
pub(super) use packed_workspace::PackedWorkspace;

/// Packs a one-band U8 source rectangle into row-aligned, MSB-first validity.
/// Every nonzero sample is valid. `stored_shape` is [height, width], including
/// tile edge padding; bits outside the rectangle are zero. `scratch` holds at
/// least eight samples and both slices are caller-owned admitted workspace.
/// Output has exactly stored_height * ceil(stored_width / 8) bytes. No allocation
/// or source borrow survives the call. The caller validates the rectangle
/// against its mask image before calling; an I/O error may change part of output.
pub(super) fn pack_block<S: WriterBlockSource>(
    mut source: S,
    window: Window,
    stored_shape: [usize; 2],
    scratch: &mut [u8],
    output: &mut [u8],
) -> Result<()> {
    let [height, width] = stored_shape;
    if width < window.width() || height < window.height() {
        return Err(Error::InvalidArgument(
            "mask storage block is smaller than its source rectangle".into(),
        ));
    }
    let row_bytes = width.div_ceil(8);
    let bytes = row_bytes.checked_mul(height).ok_or_else(|| {
        Error::ResourceLimit("resource limit: packed mask block overflows".into())
    })?;
    if output.len() != bytes || scratch.len() < 8 {
        return Err(Error::Buffer(
            "mask block output or sample workspace extent differs".into(),
        ));
    }
    let batch = scratch.len() / 8 * 8;
    output.fill(0);
    for row in 0..window.height() {
        let mut column = 0;
        while column < window.width() {
            let count = batch.min(window.width() - column);
            source.copy_sampled_row(
                window.y() + row,
                window.x() + column,
                1,
                count,
                &mut scratch[..count],
            )?;
            for (index, samples) in scratch[..count].chunks(8).enumerate() {
                output[row * row_bytes + column / 8 + index] = samples
                    .iter()
                    .fold(0_u8, |bits, sample| (bits << 1) | u8::from(*sample != 0))
                    << (8 - samples.len());
            }
            column += count;
        }
    }
    Ok(())
}

/// One row-aligned MSB-first validity state, stored as U8 encoded-byte rows in
/// the existing native staging owner. `encoded_profile` has one U8 band and
/// width ceil(logical_width/8); its height is the logical mask height. The
/// caller creates this owner only for an accepted explicit mask mutation.
/// Source backings and method workspaces are admitted by the caller. Failed
/// I/O is terminal for this state; no caller input borrow survives a method.
pub(super) struct MaskStaging {
    storage: super::writer_staging::WriterStaging,
    width: usize,
    height: usize,
    failed: bool,
    _lease: crate::MemoryAdmissionLease,
}

impl MaskStaging {
    pub(super) fn for_profile(
        file: std::fs::File,
        profile: &RasterWriteProfile,
        buffer_bytes: usize,
        admission: &crate::MemoryAdmission,
    ) -> Result<Self> {
        let mut bands = writer_vec(1)?;
        bands.push(super::WriteBandMetadata::new(
            crate::io::ColorInterpretation::Gray,
        ))?;
        let (bands, _bands_lease) = bands.into_parts();
        let encoded = RasterWriteProfile::new(
            RasterWriteDriver::GeoTiff,
            profile.width.div_ceil(8),
            profile.height,
            super::NativeSampleType::U8,
            bands,
        )?;
        Self::new(file, profile.width, &encoded, buffer_bytes, admission)
    }

    pub(super) fn new(
        file: std::fs::File,
        logical_width: usize,
        encoded_profile: &RasterWriteProfile,
        buffer_bytes: usize,
        admission: &crate::MemoryAdmission,
    ) -> Result<Self> {
        if logical_width == 0
            || encoded_profile.width() != logical_width.div_ceil(8)
            || encoded_profile.bands().len() != 1
            || encoded_profile.sample_type() != super::NativeSampleType::U8
        {
            return Err(Error::InvalidArgument(
                "encoded mask staging schema differs".into(),
            ));
        }
        let bytes = std::mem::size_of::<Self>()
            - std::mem::size_of::<super::writer_staging::WriterStaging>();
        let lease = match admission.try_admit(bytes, std::mem::align_of::<Self>())? {
            crate::MemoryAdmissionResult::Acquired(lease) => lease,
            crate::MemoryAdmissionResult::WouldBlock => {
                return Err(Error::ResourceLimit(
                    "resource limit: encoded mask owner admission".into(),
                ))
            }
        };
        Ok(Self {
            storage: super::writer_staging::WriterStaging::new(
                file,
                encoded_profile,
                &[0],
                buffer_bytes,
                admission,
            )?,
            width: logical_width,
            height: encoded_profile.height(),
            failed: false,
            _lease: lease,
        })
    }

    fn check_window(&self, window: Window) -> Result<()> {
        if self.failed {
            return Err(Error::Io("encoded mask staging has failed".into()));
        }
        if window.x() + window.width() > self.width || window.y() + window.height() > self.height {
            return Err(Error::InvalidArgument(
                "mask window exceeds logical dimensions".into(),
            ));
        }
        Ok(())
    }

    /// Replace a logical window from positive-stride one-band U8/byte-bool
    /// samples using the existing bounded nonzero packer. Workspace needs at
    /// least eleven caller-admitted bytes; larger spans increase each batch.
    pub(super) fn write_host(
        &mut self,
        window: Window,
        source: &super::NativeRaster<'_>,
        workspace: &mut [u8],
    ) -> Result<()> {
        self.check_window(window)?;
        if source.width() != window.width()
            || source.height() != window.height()
            || source.bands() != 1
            || source.sample_type() != super::NativeSampleType::U8
        {
            return Err(Error::InvalidArgument(
                "mask source schema differs from window".into(),
            ));
        }
        if workspace.len() < 11 {
            return Err(Error::Buffer("host mask packing workspace".into()));
        }
        let batch_bytes = (workspace.len() - 1) / 10;
        let (samples, rest) = workspace.split_at_mut(batch_bytes * 8);
        let (packed, merge) = rest.split_at_mut(batch_bytes);
        for row in 0..window.height() {
            let mut column = 0;
            while column < window.width() {
                let count = (batch_bytes * 8).min(window.width() - column);
                let encoded = &mut packed[..count.div_ceil(8)];
                pack_block(
                    source,
                    Window::new(column, row, count, 1)?,
                    [1, count],
                    samples,
                    encoded,
                )?;
                self.write_packed(
                    Window::new(window.x() + column, window.y() + row, count, 1)?,
                    encoded,
                    merge,
                )?;
                column += count;
            }
        }
        Ok(())
    }

    /// Replace a logical window from completed tight MSB-first encoded rows.
    /// Each row has ceil(window.width/8) bytes; unused low source bits are
    /// ignored. A GPU producer must complete before this borrow, retaining its
    /// active resource allocation through the existing execution's close.
    /// Workspace needs two caller-admitted bytes; no decoded plane is formed.
    pub(super) fn write_packed(
        &mut self,
        window: Window,
        source: &[u8],
        workspace: &mut [u8],
    ) -> Result<()> {
        self.check_window(window)?;
        let row_bytes = window.width().div_ceil(8);
        if row_bytes.checked_mul(window.height()) != Some(source.len()) {
            return Err(Error::InvalidArgument(
                "encoded mask payload extent differs".into(),
            ));
        }
        if workspace.len() < 2 {
            return Err(Error::Buffer("encoded mask splice workspace".into()));
        }
        let batch_bits = (workspace.len() - 1).saturating_mul(8);
        self.failed = true;
        for row in 0..window.height() {
            let mut column = 0;
            while column < window.width() {
                let count = batch_bits.min(window.width() - column);
                let start = row * row_bytes + column / 8;
                self.splice_row(
                    window.y() + row,
                    window.x() + column,
                    count,
                    &source[start..start + count.div_ceil(8)],
                    workspace,
                )?;
                column += count;
            }
        }
        self.failed = false;
        Ok(())
    }

    fn splice_row(
        &mut self,
        row: usize,
        x: usize,
        width: usize,
        source: &[u8],
        workspace: &mut [u8],
    ) -> Result<()> {
        let first = x / 8;
        let count = (x % 8 + width).div_ceil(8);
        let bytes = &mut workspace[..count];
        self.storage.copy_sampled_row(row, first, 1, count, bytes)?;
        copy_bits(source, 0, bytes, x % 8, width);
        // SAFETY: this initialized byte slice covers the exact tight one-row
        // view and remains borrowed until the synchronous staging copy ends.
        let view = unsafe {
            super::NativeRaster::from_raw(
                bytes.as_ptr(),
                bytes.len(),
                count,
                1,
                1,
                count,
                1,
                1,
                super::NativeSampleType::U8,
            )?
        };
        self.storage
            .copy_window(Window::new(first, row, count, 1)?, &view)
    }

    /// Copy a logical rectangle directly into row-aligned encoded block bytes.
    /// Stored tile padding is zero; no U8 validity plane or host re-encoding of
    /// GPU samples occurs. Scratch needs two caller-admitted bytes. I/O failure
    /// may change output and makes this mask state terminal.
    pub(super) fn copy_block(
        &mut self,
        window: Window,
        stored_shape: [usize; 2],
        scratch: &mut [u8],
        output: &mut [u8],
    ) -> Result<()> {
        self.check_window(window)?;
        let [height, width] = stored_shape;
        if width < window.width() || height < window.height() {
            return Err(Error::InvalidArgument(
                "encoded mask block is smaller than window".into(),
            ));
        }
        let row_bytes = width.div_ceil(8);
        let bytes = row_bytes
            .checked_mul(height)
            .ok_or_else(|| Error::ResourceLimit("encoded mask block extent overflows".into()))?;
        if bytes != output.len() || scratch.len() < 2 {
            return Err(Error::Buffer("encoded mask block workspace".into()));
        }
        let batch_bits = (scratch.len() - 1).saturating_mul(8);
        output.fill(0);
        self.failed = true;
        for row in 0..window.height() {
            let mut column = 0;
            while column < window.width() {
                let x = window.x() + column;
                let count = batch_bits.min(window.width() - column);
                let bytes = &mut scratch[..(x % 8 + count).div_ceil(8)];
                self.storage
                    .copy_sampled_row(window.y() + row, x / 8, 1, bytes.len(), bytes)?;
                copy_bits(
                    bytes,
                    x % 8,
                    &mut output[row * row_bytes..(row + 1) * row_bytes],
                    column,
                    count,
                );
                column += count;
            }
        }
        self.failed = false;
        Ok(())
    }

    pub(super) fn disk_usage(&self) -> Result<super::writer_staging::StagingDiskUsage> {
        self.storage.disk_usage()
    }
}

pub(super) fn mutation_window(
    profile: &RasterWriteProfile,
    window: Option<[f64; 4]>,
) -> Result<Window> {
    let image = crate::RasterExtent::new(profile.width, profile.height)?;
    let window = window.unwrap_or([0., 0., image.width as f64, image.height as f64]);
    let checked = super::writer_session::writer_window(profile.width, profile.height, window)?;
    if profile.driver != RasterWriteDriver::GeoTiff || !profile.overview_factors.is_empty() {
        return Err(Error::Unsupported(
            "missing capability: explicit masks require full-resolution GTiff".into(),
        ));
    }
    Ok(checked)
}

pub(super) fn workspace(width: usize, buffer_bytes: usize) -> Result<WriterVec<u8>> {
    let bytes = width.div_ceil(8).saturating_add(1).min(buffer_bytes).max(3);
    match super::writer_session::writer_zeroed(bytes) {
        Err(Error::ResourceLimit(_)) if bytes > 3 => super::writer_session::writer_zeroed(3),
        result => result,
    }
}

/// Adds one staged mask to an already assembled private GTiff, retaining the
/// existing encoded pixel ranges and predictor. Both host and prepared CUDA
/// pixels reach this contribution before verification and publication.
pub(super) fn contribute(
    plan: &super::RasterWritePlan,
    path: &std::path::Path,
    file: &mut std::fs::File,
    state: &mut MaskStaging,
    receipt: &mut super::RasterWriteReceipt,
    buffer_bytes: usize,
) -> Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let started = std::time::Instant::now();
    let source = super::RasterSource::open(path)?;
    let image = source.image(0)?;
    if source.info.images.len() != 1 || image.is_mask() {
        return Err(Error::Io(
            "private pixel TIFF has unexpected directories".into(),
        ));
    }
    let blocks = block_grid(&plan.profile)?;
    let count = blocks
        .across
        .checked_mul(blocks.down)
        .ok_or_else(|| Error::ResourceLimit("mask chunk table overflows".into()))?;
    let mut offsets = writer_vec(count)?;
    let mut counts = writer_vec(count)?;
    let max_height = if blocks.tiled {
        blocks.height
    } else {
        blocks.height.min(plan.profile.height)
    };
    let max_bytes = blocks
        .width
        .div_ceil(8)
        .checked_mul(max_height)
        .ok_or_else(|| Error::ResourceLimit("mask block workspace overflows".into()))?;
    let mut encoded = super::writer_session::writer_zeroed::<u8>(max_bytes)?;
    let mut scratch = workspace(blocks.width, buffer_bytes)?;
    file.seek(SeekFrom::End(0))
        .map_err(|e| Error::Io(format!("seek mask contribution: {e}")))?;
    let mut payload = 0u64;
    for by in 0..blocks.down {
        for bx in 0..blocks.across {
            let x = bx * blocks.width;
            let y = by * blocks.height;
            let width = blocks.width.min(plan.profile.width - x);
            let height = blocks.height.min(plan.profile.height - y);
            let stored_height = if blocks.tiled { blocks.height } else { height };
            let length = blocks
                .width
                .div_ceil(8)
                .checked_mul(stored_height)
                .ok_or_else(|| Error::ResourceLimit("mask chunk extent overflows".into()))?;
            let encoded = &mut encoded[..length];
            state.copy_block(
                Window::new(x, y, width, height)?,
                [stored_height, blocks.width],
                &mut scratch,
                encoded,
            )?;
            let offset = file
                .stream_position()
                .map_err(|e| Error::Io(format!("query mask payload position: {e}")))?;
            check_variant_offset(receipt.variant, offset, "mask chunk offset")?;
            file.write_all(encoded)
                .map_err(|e| Error::Io(format!("write mask payload: {e}")))?;
            offsets.push(offset)?;
            counts.push(length as u64)?;
            payload = payload
                .checked_add(length as u64)
                .ok_or_else(|| Error::ResourceLimit("mask payload size overflows".into()))?;
        }
    }
    drop(encoded);
    drop(scratch);
    super::align_file(file, receipt.variant.inline_size() as u64)?;
    let mask_offset = file
        .stream_position()
        .map_err(|e| Error::Io(format!("query mask IFD position: {e}")))?;
    let directory = mask_ifd(
        &plan.profile,
        receipt.variant,
        mask_offset,
        &offsets,
        &counts,
    )?;
    file.write_all(&directory)
        .map_err(|e| Error::Io(format!("write mask directory: {e}")))?;
    drop(directory);
    super::align_file(file, receipt.variant.inline_size() as u64)?;
    let base_offset = file
        .stream_position()
        .map_err(|e| Error::Io(format!("query image IFD position: {e}")))?;
    let tags = plan.tags_for_image(
        receipt.variant,
        (plan.profile.width, plan.profile.height),
        &image.chunk_offsets,
        &image.chunk_byte_counts,
        image.predictor,
        false,
    )?;
    let directory = serialize_ifd(receipt.variant, base_offset, tags, mask_offset)?;
    file.write_all(&directory)
        .map_err(|e| Error::Io(format!("write image-mask association: {e}")))?;
    super::patch_first_ifd(file, receipt.variant, base_offset)?;
    file.flush()
        .map_err(|e| Error::Io(format!("flush mask contribution: {e}")))?;
    file.sync_all()
        .map_err(|e| Error::Io(format!("sync mask contribution: {e}")))?;
    let length = file
        .metadata()
        .map_err(|e| Error::Io(format!("inspect mask contribution: {e}")))?
        .len();
    check_variant_offset(receipt.variant, length, "masked TIFF file size")?;
    receipt.encoded_payload_bytes = receipt
        .encoded_payload_bytes
        .checked_add(payload)
        .ok_or_else(|| Error::ResourceLimit("encoded payload total overflows".into()))?;
    receipt.file_bytes = length;
    receipt.metadata_bytes = length
        .checked_sub(receipt.encoded_payload_bytes)
        .ok_or_else(|| Error::Io("encoded payload exceeds TIFF length".into()))?;
    receipt.chunk_count = receipt
        .chunk_count
        .checked_add(count)
        .ok_or_else(|| Error::ResourceLimit("TIFF chunk total overflows".into()))?;
    receipt.mask_payload_bytes = payload;
    receipt.mask_chunk_count = count;
    receipt.timings.container_assembly_ns = receipt
        .timings
        .container_assembly_ns
        .saturating_add(crate::diagnostics::elapsed_ns(started));
    Ok(())
}

pub(super) fn verify(
    source: &super::RasterSource,
    profile: &RasterWriteProfile,
    expected: Option<&mut MaskStaging>,
    buffer_bytes: usize,
) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let index = source.internal_mask(0)?;
    let Some(expected) = expected else {
        if index.is_some() || source.info.images.iter().any(|image| image.is_mask()) {
            return Err(Error::Io(
                "unexpected explicit mask in finalized TIFF".into(),
            ));
        }
        return Ok(());
    };
    let index =
        index.ok_or_else(|| Error::Io("finalized TIFF dropped the explicit mask".into()))?;
    let image = source.image(index)?;
    if (image.width, image.height) != (profile.width, profile.height)
        || image.compression != 1
        || image.fill_order != 1
    {
        return Err(Error::Io("finalized mask storage differs".into()));
    }
    let _flags_lease = super::writer_session::writer_workspace(
        profile
            .bands
            .len()
            .checked_mul(std::mem::size_of::<crate::io::BandMaskInfo>())
            .ok_or_else(|| Error::ResourceLimit("mask flags extent overflows".into()))?,
    )?;
    let flags = source.mask_sources(0)?;
    if flags.len() != profile.bands.len()
        || flags.iter().any(|f| {
            f.kind != crate::io::MaskSourceKind::Internal
                || f.flags != 2
                || f.storage_image != index
                || f.storage_band != 0
        })
    {
        return Err(Error::Io(
            "finalized mask association or flags differ".into(),
        ));
    }
    let blocks = source.mask_storage_blocks(
        index,
        Window::new(0, 0, profile.width, profile.height)?,
        crate::io::MaskSourceKind::Internal,
    )?;
    let max_bytes = blocks.clone().try_fold(0, |max, block| -> Result<usize> {
        Ok(max.max(block?.decoded_bytes))
    })?;
    let mut actual = super::writer_session::writer_zeroed::<u8>(max_bytes)?;
    let mut wanted = super::writer_session::writer_zeroed::<u8>(max_bytes)?;
    let mut scratch = workspace(image.tile_width.unwrap_or(image.width), buffer_bytes)?;
    for block in blocks {
        let block = block?;
        if block.stored_bytes != block.decoded_bytes {
            return Err(Error::Io("finalized mask chunk length differs".into()));
        }
        let actual = &mut actual[..block.stored_bytes];
        let wanted = &mut wanted[..block.decoded_bytes];
        source
            .file
            .read_exact_at(actual, block.file_offset)
            .map_err(|e| Error::Io(format!("read finalized mask bytes: {e}")))?;
        let [x, y, width, height] = block.crop;
        expected.copy_block(
            Window::new(x, y, width, height)?,
            [block.rows, block.width],
            &mut scratch,
            wanted,
        )?;
        for row in 0..height {
            for byte in 0..width.div_ceil(8) {
                let keep = if byte == width / 8 && width % 8 != 0 {
                    0xff << (8 - width % 8)
                } else {
                    0xff
                };
                if (actual[row * block.row_bytes + byte] ^ wanted[row * block.row_bytes + byte])
                    & keep
                    != 0
                {
                    return Err(Error::Io(
                        "finalized mask validity differs from staged mask".into(),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn copy_bits(source: &[u8], source_bit: usize, target: &mut [u8], target_bit: usize, count: usize) {
    let copied = if source_bit % 8 == 0 && target_bit % 8 == 0 {
        let bytes = count / 8;
        target[target_bit / 8..target_bit / 8 + bytes]
            .copy_from_slice(&source[source_bit / 8..source_bit / 8 + bytes]);
        bytes * 8
    } else {
        0
    };
    for index in copied..count {
        let source_index = source_bit + index;
        let target_index = target_bit + index;
        let bit = (source[source_index / 8] >> (7 - source_index % 8)) & 1;
        let mask = 1 << (7 - target_index % 8);
        target[target_index / 8] =
            (target[target_index / 8] & !mask) | (bit << (7 - target_index % 8));
    }
}

/// Serializes an uncompressed full-resolution dataset mask directory using the
/// admitted pixel profile's dimensions and block grid. Offsets/counts describe
/// one packed payload per block, in row-major order. The caller owns placement,
/// IFD linking and publication. Metadata from pixel bands is never copied here.
pub(super) fn mask_ifd(
    profile: &RasterWriteProfile,
    variant: TiffWriteVariant,
    ifd_offset: u64,
    offsets: &[u64],
    counts: &[u64],
) -> Result<WriterVec<u8>> {
    if profile.driver != RasterWriteDriver::GeoTiff || !profile.overview_factors.is_empty() {
        return Err(Error::Unsupported(
            "missing capability: explicit masks require full-resolution GTiff".into(),
        ));
    }
    if variant == TiffWriteVariant::Auto {
        return Err(Error::InvalidArgument(
            "mask TIFF variant must be resolved".into(),
        ));
    }
    let blocks = block_grid(profile)?;
    let block_count = blocks.across * blocks.down;
    if offsets.len() != block_count || counts.len() != block_count {
        return Err(Error::InvalidArgument(
            "mask block table extent differs".into(),
        ));
    }
    for (index, (&offset, &count)) in offsets.iter().zip(counts).enumerate() {
        let stored_height = if blocks.tiled {
            blocks.height
        } else {
            blocks
                .height
                .min(profile.height - index / blocks.across * blocks.height)
        };
        let expected = blocks
            .width
            .div_ceil(8)
            .checked_mul(stored_height)
            .ok_or_else(|| {
                Error::ResourceLimit("resource limit: packed mask block overflows".into())
            })?;
        if count != expected as u64 {
            return Err(Error::InvalidArgument(
                "uncompressed mask block byte count differs".into(),
            ));
        }
        let end = offset.checked_add(count).ok_or_else(|| {
            Error::ResourceLimit("resource limit: mask payload extent overflows".into())
        })?;
        check_variant_offset(variant, end, "mask payload end")?;
    }
    let dimension = |value| {
        u32::try_from(value)
            .map_err(|_| Error::Unsupported("TIFF mask dimension exceeds uint32".into()))
    };
    let mut tags = writer_vec(12)?;
    tags.push(WriteTag::long(TAG_NEW_SUBFILE_TYPE, &[4])?)?;
    tags.push(WriteTag::long(
        TAG_IMAGE_WIDTH,
        &[dimension(profile.width)?],
    )?)?;
    tags.push(WriteTag::long(
        TAG_IMAGE_LENGTH,
        &[dimension(profile.height)?],
    )?)?;
    tags.push(WriteTag::short(TAG_BITS_PER_SAMPLE, &[1])?)?;
    tags.push(WriteTag::short(TAG_COMPRESSION, &[1])?)?;
    tags.push(WriteTag::short(TAG_PHOTOMETRIC, &[4])?)?;
    tags.push(WriteTag::short(TAG_SAMPLES_PER_PIXEL, &[1])?)?;
    tags.push(WriteTag::short(TAG_PLANAR_CONFIGURATION, &[1])?)?;
    if blocks.tiled {
        tags.push(WriteTag::long(TAG_TILE_WIDTH, &[dimension(blocks.width)?])?)?;
        tags.push(WriteTag::long(
            TAG_TILE_LENGTH,
            &[dimension(blocks.height)?],
        )?)?;
        tags.push(offset_tag(variant, TAG_TILE_OFFSETS, offsets)?)?;
        tags.push(offset_tag(variant, TAG_TILE_BYTE_COUNTS, counts)?)?;
    } else {
        tags.push(WriteTag::long(
            TAG_ROWS_PER_STRIP,
            &[dimension(blocks.height)?],
        )?)?;
        tags.push(offset_tag(variant, TAG_STRIP_OFFSETS, offsets)?)?;
        tags.push(offset_tag(variant, TAG_STRIP_BYTE_COUNTS, counts)?)?;
    }
    serialize_ifd(variant, ifd_offset, tags, 0)
}

#[cfg(test)]
mod tests {
    include!("../../tests/writer_masks/native.rs");
    include!("../../tests/writer_masks/source_open.rs");
    include!("../../tests/writer_masks/encoded.rs");
    #[cfg(feature = "cuda")]
    mod gpu {
        use super::*;
        include!("../../tests/writer_masks/gpu.rs");
    }
}

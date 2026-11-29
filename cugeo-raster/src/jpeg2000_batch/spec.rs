// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Packed layout within each request: interleaved BIP or planar BSQ.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Jpeg2000BatchLayout {
    Bip = 1,
    Bsq = 2,
}

#[derive(Clone, Copy, Debug)]
/// Uniform rank-four writable device output with positive byte strides and a
/// checked byte extent. Requests may have padding. Each image uses packed pixels
/// and positive BIP or BSQ row pitch. The caller retains exclusive storage through pending completion.
pub struct Jpeg2000BatchOutputSpec {
    pub(crate) pointer: *mut u8,
    pub(crate) request_count: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) bands: usize,
    pub(crate) dtype: crate::tiff::NativeSampleType,
    pub(crate) batch_stride: usize,
    pub(crate) row_stride: usize,
    pub(crate) pixel_stride: usize,
    pub(crate) band_stride: usize,
    pub(crate) extent: usize,
    required: usize,
    pub(crate) layout: Jpeg2000BatchLayout,
}

impl Jpeg2000BatchOutputSpec {
    /// Validates non-null storage, positive shape, dtype, BIP/BSQ strides,
    /// positive batch stride and overflow-checked extent; performs no CUDA work.
    /// BIP and BSQ outputs have packed pixels and may have padding between rows,
    /// BSQ bands, or requests. The caller keeps the written bytes disjoint from
    /// those of every other in-flight operation.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pointer: *mut u8,
        request_count: usize,
        width: usize,
        height: usize,
        bands: usize,
        dtype: crate::tiff::NativeSampleType,
        batch_stride: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        extent: usize,
        layout: Jpeg2000BatchLayout,
    ) -> Result<Self> {
        if pointer.is_null() {
            return Err(Error::InvalidArgument(
                "JPEG2000 batch destination pointer is null".into(),
            ));
        }
        if request_count == 0 || width == 0 || height == 0 || bands == 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 batch dimensions must be nonzero".into(),
            ));
        }
        let item = dtype.size();
        if pointer as usize % item != 0 || batch_stride == 0 || batch_stride % item != 0 {
            return Err(Error::Buffer(
                "JPEG2000 batch pointer and batch stride must be aligned to the sample type".into(),
            ));
        }
        let pixel = match layout {
            Jpeg2000BatchLayout::Bip => checked_mul(bands, item, "BIP pixel stride")?,
            Jpeg2000BatchLayout::Bsq => item,
        };
        let row = checked_mul(width, pixel, "batch row payload")?;
        let plane = checked_add(
            checked_mul(height - 1, row_stride, "batch row span")?,
            row,
            "batch plane span",
        )?;
        let band_layout = match layout {
            Jpeg2000BatchLayout::Bip => band_stride == item,
            Jpeg2000BatchLayout::Bsq => band_stride >= plane,
        };
        if pixel_stride != pixel || row_stride < row || (bands > 1 && !band_layout) {
            return Err(Error::Unsupported(
                "JPEG2000 batches require packed pixels in BIP or BSQ storage".into(),
            ));
        }
        let image_span = match layout {
            Jpeg2000BatchLayout::Bip => plane,
            Jpeg2000BatchLayout::Bsq => checked_add(
                checked_mul(bands - 1, band_stride, "batch band span")?,
                plane,
                "batch image span",
            )?,
        };
        if batch_stride < image_span {
            return Err(Error::Unsupported(
                "JPEG2000 batches require a complete image span per request".into(),
            ));
        }
        crate::tiff::validate_native_layout(
            pointer as usize,
            extent,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
        )?;
        let required = (request_count - 1)
            .checked_mul(batch_stride)
            .and_then(|v| v.checked_add(image_span))
            .ok_or_else(|| Error::Buffer("JPEG2000 batch extent overflows".into()))?;
        if required > extent {
            return Err(Error::Buffer("JPEG2000 batch storage is too short".into()));
        }
        Ok(Self {
            pointer,
            request_count,
            width,
            height,
            bands,
            dtype,
            batch_stride,
            row_stride,
            pixel_stride,
            band_stride,
            extent,
            required,
            layout,
        })
    }

    fn logical_bytes(self) -> Result<usize> {
        checked_mul(
            self.request_count,
            BandSelection::new(
                self.bands,
                None,
                self.width,
                self.height,
                self.dtype,
                usize::MAX,
            )?
            .output_payload_bytes(),
            "batch output bytes",
        )
    }

    fn channel(self, channel: usize) -> Result<Self> {
        if self.layout != Jpeg2000BatchLayout::Bsq
            || self.dtype != crate::tiff::NativeSampleType::U16
            || self.row_stride != self.width * self.dtype.size()
            || (self.bands > 1 && self.band_stride != self.row_stride * self.height)
        {
            return Err(Error::Unsupported(
                "SAFE batch output must have packed UInt16 planes".into(),
            ));
        }
        if channel >= self.bands {
            return Err(Error::InvalidArgument(
                "SAFE output channel is outside the destination".into(),
            ));
        }
        let offset = self
            .band_stride
            .checked_mul(channel)
            .ok_or_else(|| Error::Buffer("SAFE output channel offset overflows".into()))?;
        let extent = self.extent.checked_sub(offset).ok_or_else(|| {
            Error::Buffer("SAFE output is too short for the selected channel".into())
        })?;
        let address = (self.pointer as usize)
            .checked_add(offset)
            .ok_or_else(|| Error::Buffer("SAFE output channel address overflows".into()))?;
        // The validated complete span covers every one-plane subview.
        let required = self.required - (self.bands - 1) * self.band_stride;
        Ok(Self {
            pointer: self.pointer.with_addr(address),
            bands: 1,
            extent,
            required,
            ..self
        })
    }
}

#[derive(Clone, Copy, Debug)]
/// Operation context, caller-selected stream and finite compressed snapshot
/// bound. Context must match the current pool context. For a public pool, zero
/// native capacity, arena capacity and decoder lanes inherit immutable policy;
/// Unknown scratch limits inherit resource capacities. Conflicting explicit fields
/// return InvalidArgument (code 1). An explicitly supplied pair matching the
/// default permits a per-call arena geometry bound without changing pool policy. Automatic useful lanes grow within eight per bank; two banks
/// share aggregate byte/record limits. Context, stream and output must remain live
/// through host-observed completion; zero compressed capacity is invalid.
pub struct Jpeg2000BatchOptions {
    pub context: usize,
    pub stream: usize,
    pub max_compressed_bytes: usize,
    pub device_scratch: Jpeg2000ScratchLimit,
    pub pinned_scratch: Jpeg2000ScratchLimit,
    pub decoder_lanes: usize,
    pub arena_capacity_bytes: usize,
    pub native_capacity_bytes: usize,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Physical decode reuse selected from checked window and codec geometry.
pub enum Jpeg2000BatchRoute {
    TileReuse = 1,
    IndependentRoi = 2,
    Mixed = 3,
}

#[derive(Clone, Copy, Debug)]
/// Completed operation facts and retained snapshots of shared resources.
/// `requested_bytes` and `output_bytes` count logical destination bytes for
/// this operation.
pub struct Jpeg2000BatchReceipt {
    pub route: Jpeg2000BatchRoute,
    pub request_count: usize,
    pub decode_count: usize,
    pub reused_request_count: Option<usize>,
    pub decoder_lanes: usize,
    pub wave_count: usize,
    pub blocking_wait_count: usize,
    pub arena_bytes: usize,
    pub requested_bytes: usize,
    pub decoded_bytes: Option<usize>,
    pub output_bytes: usize,
    pub device_to_device_bytes: usize,
    pub host_to_device_bytes: usize,
    pub retained_compressed_bytes: usize,
    pub storage_read_bytes: usize,
    pub device_scratch_high_water_bytes: u64,
    pub pinned_scratch_high_water_bytes: u64,
    pub duration_ns: u64,
    pub decoder_reused: bool,
    pub lanes_reused: bool,
    pub device_allocation_calls: u64,
    pub pinned_allocation_calls: u64,
    pub native_capacity_bytes: u64,
    pub native_retained_bytes: u64,
    pub native_peak_bytes: u64,
    pub mapping_bytes: u64,
    pub conversion_bytes: usize,
}

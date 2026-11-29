// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug)]
struct CacheSnapshot {
    capacity_bytes: usize,
    resident_bytes: usize,
    entries: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

#[derive(Clone, Copy)]
struct ReadDestination {
    width: usize,
    height: usize,
    bands: usize,
    sample_type: Option<NativeSampleType>,
    residency: Residency,
    layout: Layout,
    layout_class: LayoutClass,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    legacy_imagery_contract: bool,
}

impl ReadDestination {
    fn from_view(view: &RasterViewMut<'_>) -> Self {
        Self {
            width: view.width(),
            height: view.height(),
            bands: view.bands(),
            sample_type: Some(view.dtype().into()),
            residency: view.residency(),
            layout: view.layout(),
            layout_class: view.layout_class().unwrap_or(LayoutClass::Bip),
            row_stride: view.row_stride_bytes(),
            pixel_stride: view.pixel_stride_bytes(),
            band_stride: view.band_stride_bytes(),
            legacy_imagery_contract: true,
        }
    }

    fn packed_bip(image: &ImageInfo, window: Window) -> Result<Self> {
        let sample_type = image.sample_type;
        let element = sample_type.map_or(1, NativeSampleType::size);
        let pixel_stride = image
            .bands
            .checked_mul(element)
            .ok_or_else(|| Error::Buffer("default TIFF BIP pixel stride overflows".into()))?;
        let row_stride = window
            .width()
            .checked_mul(pixel_stride)
            .ok_or_else(|| Error::Buffer("default TIFF BIP row stride overflows".into()))?;
        Ok(Self {
            width: window.width(),
            height: window.height(),
            bands: image.bands,
            sample_type,
            residency: Residency::Host,
            // This is an allocation policy rather than a stride-derived
            // caller view, so retain its explicit BIP declaration even when
            // a one-band allocation is physically ambiguous.
            layout: Layout::TightlyPackedBip,
            layout_class: LayoutClass::Bip,
            row_stride,
            pixel_stride,
            band_stride: element,
            legacy_imagery_contract: false,
        })
    }

    fn from_native(view: &NativeRasterMut<'_>) -> Result<Self> {
        let (layout, layout_class) = classify_native_destination(view)?;
        Ok(Self {
            width: view.width(),
            height: view.height(),
            bands: view.bands(),
            sample_type: Some(view.sample_type()),
            residency: Residency::Host,
            layout,
            layout_class,
            row_stride: view.row_stride(),
            pixel_stride: view.pixel_stride(),
            band_stride: view.band_stride(),
            legacy_imagery_contract: false,
        })
    }
}

fn classify_native_destination(view: &NativeRasterMut<'_>) -> Result<(Layout, LayoutClass)> {
    let width = view.width();
    let height = view.height();
    let bands = view.bands();
    let row = view.row_stride();
    let pixel = view.pixel_stride();
    let band = view.band_stride();
    let element = view.sample_type().size();
    let packed_row = width
        .checked_mul(element)
        .ok_or_else(|| Error::Buffer("native TIFF packed row overflows".into()))?;
    if bands == 1 && pixel == element && row >= packed_row {
        return Ok((Layout::SingleBandPacked, LayoutClass::Bip));
    }
    let bip_pixel = bands
        .checked_mul(element)
        .ok_or_else(|| Error::Buffer("native TIFF BIP pixel overflows".into()))?;
    let bip_row = width
        .checked_mul(bip_pixel)
        .ok_or_else(|| Error::Buffer("native TIFF BIP row overflows".into()))?;
    if band == element && pixel == bip_pixel && row >= bip_row {
        return Ok((
            if row == bip_row {
                Layout::TightlyPackedBip
            } else {
                Layout::PitchedBip
            },
            LayoutClass::Bip,
        ));
    }
    let bil_row = bands
        .checked_mul(band)
        .ok_or_else(|| Error::Buffer("native TIFF BIL row overflows".into()))?;
    if pixel == element && band >= packed_row && row >= bil_row {
        return Ok((
            if band == packed_row && row == bil_row {
                Layout::TightlyPackedBil
            } else {
                Layout::PitchedBil
            },
            LayoutClass::Bil,
        ));
    }
    let bsq_plane = height
        .checked_mul(row)
        .ok_or_else(|| Error::Buffer("native TIFF BSQ plane overflows".into()))?;
    if pixel == element && row >= packed_row && band >= bsq_plane {
        return Ok((
            if row == packed_row && band == bsq_plane {
                Layout::TightlyPackedBsq
            } else {
                Layout::PitchedBsq
            },
            LayoutClass::Bsq,
        ));
    }
    Ok((Layout::GeneralStrided, LayoutClass::GeneralStrided))
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn validate_image(source: &RasterSource, image_index: usize) -> Result<&ImageInfo> {
    let info = source.dataset_info();
    if info.byte_order() != ByteOrder::Little {
        return Err(Error::Unsupported(
            "nvCOMP Deflate TIFF reads require little-endian TIFF".into(),
        ));
    }
    let image = info.image(image_index).ok_or_else(|| {
        Error::InvalidArgument(format!("TIFF image index {image_index} is unavailable"))
    })?;
    if !matches!(image.role(), ImageRole::Base | ImageRole::Overview) {
        return Err(Error::Unsupported(
            "nvCOMP Deflate TIFF reads support base and overview images only".into(),
        ));
    }
    if image.block_layout() != BlockLayout::Tiles {
        return Err(Error::Unsupported(
            "nvCOMP Deflate TIFF reads require tiled images".into(),
        ));
    }
    if image.sample_type() != SampleType::U16
        || image.bands() != 1
        || image.bits_per_sample() != [16]
        || image.sample_formats() != [SampleFormat::UnsignedInteger]
        || !image.extra_samples().is_empty()
        || image.photometric() != PhotometricInterpretation::BlackIsZero
        || image.planar_configuration() != PlanarConfiguration::Contiguous
    {
        return Err(Error::Unsupported(
            "nvCOMP Deflate TIFF reads support BlackIsZero UInt16 C1 without extra samples".into(),
        ));
    }
    if image.compression() != Compression::Deflate || !matches!(image.predictor(), 1 | 2) {
        return Err(Error::Unsupported(format!(
            "nvCOMP Deflate TIFF reads require Deflate with predictor 1 or 2; found compression={}, predictor={}",
            image.compression().name(),
            image.predictor()
        )));
    }
    if image.orientation() != 1 {
        return Err(Error::Unsupported(
            "nvCOMP Deflate TIFF reads require orientation 1".into(),
        ));
    }
    Ok(image)
}

fn validate_destination(
    destination: &NativeDeviceRaster<'_>,
    window: Window,
    context: usize,
) -> Result<()> {
    if destination.width() != window.width()
        || destination.height() != window.height()
        || destination.bands() != 1
    {
        return Err(Error::InvalidArgument(format!(
            "nvCOMP Deflate destination must be native {}x{}x1",
            window.height(),
            window.width()
        )));
    }
    crate::layout_cuda::validate_device_span(
        destination.as_ptr(),
        destination.extent_bytes(),
        context,
        "nvCOMP Deflate destination",
    )
}

fn plan(requests: &mut [DeflateTiffRequest<'_, '_>], context: usize) -> Result<Plan> {
    if requests.is_empty() {
        return Err(Error::InvalidArgument(
            "nvCOMP Deflate read requires at least one request".into(),
        ));
    }
    if requests.len() > u32::MAX as usize {
        return Err(Error::Unsupported(
            "too many nvCOMP Deflate requests".into(),
        ));
    }
    let mut sources = Vec::new();
    let mut source_ids = Vec::new();
    let mut tiles: Vec<TilePlan> = Vec::new();
    let mut tile_slots: HashMap<(usize, usize, u64), u32> = HashMap::new();
    let mut pieces = Vec::new();
    let mut descriptors = Vec::with_capacity(requests.len());
    let mut output_bytes = 0_u64;
    let mut conversion_bytes = 0_u64;
    for (request_index, request) in requests.iter_mut().enumerate() {
        let image = validate_image(request.source, request.image_index)?;
        let window = request.window;
        if window
            .x()
            .checked_add(window.width())
            .is_none_or(|end| end > image.width())
            || window
                .y()
                .checked_add(window.height())
                .is_none_or(|end| end > image.height())
        {
            return Err(Error::InvalidArgument(format!(
                "request {request_index} window exceeds the {}x{} image",
                image.width(),
                image.height()
            )));
        }
        validate_destination(request.destination.as_view(), window, context)?;
        let bytes = window
            .width()
            .checked_mul(window.height())
            .and_then(|samples| {
                samples.checked_mul(request.destination.as_view().sample_type().size())
            })
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| Error::InvalidArgument("nvCOMP Deflate output size overflows".into()))?;
        output_bytes = output_bytes.checked_add(bytes).ok_or_else(|| {
            Error::InvalidArgument("nvCOMP Deflate output total overflows".into())
        })?;
        if request.destination.as_view().sample_type() != crate::tiff::NativeSampleType::U16 {
            conversion_bytes += bytes;
        }

        let source_index = match source_ids
            .iter()
            .position(|source| ptr::eq(*source, request.source as *const RasterSource))
        {
            Some(index) => index,
            None => {
                source_ids.push(request.source as *const RasterSource);
                sources.push(request.source.batch_file_reader()?);
                sources.len() - 1
            }
        };
        let tile_width = image.tile_width().unwrap_or(0);
        let tile_height = image.tile_height().unwrap_or(0);
        let expected_bytes = tile_width
            .checked_mul(tile_height)
            .and_then(|pixels| pixels.checked_mul(2))
            .filter(|bytes| *bytes != 0 && *bytes <= MAX_TILE_BYTES)
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "nvCOMP Deflate tile {tile_width}x{tile_height} is empty or exceeds {MAX_TILE_BYTES} bytes"
                ))
            })?;
        let tiles_across = image.width().div_ceil(tile_width);
        let first_piece = pieces.len();
        for tile_y in window.y() / tile_height..(window.y() + window.height()).div_ceil(tile_height)
        {
            for tile_x in
                window.x() / tile_width..(window.x() + window.width()).div_ceil(tile_width)
            {
                let image_tile = (tile_y * tiles_across + tile_x) as u64;
                let key = (source_index, request.image_index, image_tile);
                let slot = match tile_slots.get(&key) {
                    Some(slot) => *slot,
                    None => {
                        let (offset, byte_count) =
                            image.chunks().nth(image_tile as usize).ok_or_else(|| {
                                Error::Unsupported("TIFF tile index is out of range".into())
                            })?;
                        if offset == 0 || byte_count == 0 {
                            return Err(Error::Unsupported(format!(
                                "request {request_index} reads sparse tile {image_tile}; sparse TIFF tiles are unsupported"
                            )));
                        }
                        let byte_count = usize::try_from(byte_count)
                            .ok()
                            .filter(|bytes| *bytes <= u32::MAX as usize)
                            .ok_or_else(|| {
                                Error::Unsupported("TIFF tile byte count is too large".into())
                            })?;
                        if tiles.len() >= i32::MAX as usize {
                            return Err(Error::Unsupported("too many nvCOMP Deflate tiles".into()));
                        }
                        tiles.push(TilePlan {
                            source: source_index,
                            offset,
                            byte_count,
                            image_tile,
                            expected_bytes,
                            row_samples: tile_width as u32,
                            rows: tile_height as u32,
                            predictor: u32::from(image.predictor()),
                        });
                        let slot = (tiles.len() - 1) as u32;
                        tile_slots.insert(key, slot);
                        slot
                    }
                };
                let tile_left = tile_x * tile_width;
                let tile_top = tile_y * tile_height;
                let left = window.x().max(tile_left);
                let top = window.y().max(tile_top);
                let right = (window.x() + window.width()).min(tile_left + tile_width);
                let bottom = (window.y() + window.height()).min(tile_top + tile_height);
                pieces.push(PieceDescriptor {
                    tile: slot,
                    request: request_index as u32,
                    source_x: (left - tile_left) as u32,
                    source_y: (top - tile_top) as u32,
                    destination_x: (left - window.x()) as u32,
                    destination_y: (top - window.y()) as u32,
                    width: (right - left) as u32,
                    height: (bottom - top) as u32,
                });
            }
        }
        if pieces.len() > u32::MAX as usize {
            return Err(Error::Unsupported("too many nvCOMP Deflate pieces".into()));
        }
        descriptors.push(RequestDescriptor {
            destination: request.destination.as_view().as_ptr() as u64,
            row_stride_bytes: request.destination.as_view().row_stride() as u64,
            pixel_stride_bytes: request.destination.as_view().pixel_stride() as u64,
            sample_type: match request.destination.as_view().sample_type() {
                crate::tiff::NativeSampleType::U8 => 1,
                crate::tiff::NativeSampleType::U16 => 2,
                crate::tiff::NativeSampleType::I16 => 3,
                crate::tiff::NativeSampleType::I32 => 4,
                crate::tiff::NativeSampleType::F32 => 5,
                crate::tiff::NativeSampleType::F64 => 6,
            },
            reserved: 0,
            first_piece: first_piece as u32,
            piece_count: (pieces.len() - first_piece) as u32,
        });
    }
    let mut order: Vec<usize> = (0..tiles.len()).collect();
    order.sort_unstable_by_key(|index| (tiles[*index].source, tiles[*index].offset));
    let mut remap = vec![0_u32; tiles.len()];
    for (new, old) in order.iter().enumerate() {
        remap[*old] = new as u32;
    }
    let mut slots: Vec<Option<TilePlan>> = tiles.into_iter().map(Some).collect();
    let tiles = order
        .iter()
        .map(|old| slots[*old].take().expect("each tile is moved once"))
        .collect();
    for piece in &mut pieces {
        piece.tile = remap[piece.tile as usize];
    }
    Ok(Plan {
        sources,
        tiles,
        pieces,
        requests: descriptors,
        output_bytes,
        conversion_bytes,
    })
}

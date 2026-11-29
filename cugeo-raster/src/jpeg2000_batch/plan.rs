// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug)]
struct DecodeUnit {
    window: Window,
}

#[derive(Clone, Copy, Debug)]
struct RequestMap {
    unit: usize,
    x: usize,
    y: usize,
}

#[derive(Debug)]
struct BatchPlan {
    route: Jpeg2000BatchRoute,
    units: Vec<DecodeUnit>,
    requests: Vec<RequestMap>,
    slot_width: usize,
    slot_height: usize,
}

fn plan(source: &Jpeg2000Source, windows: &[Window]) -> Result<BatchPlan> {
    if windows.is_empty() {
        return Err(Error::InvalidArgument(
            "JPEG2000 batch requires at least one window".into(),
        ));
    }
    let info = source.info();
    for window in windows {
        if window.x() > info.width
            || window.y() > info.height
            || window.width() > info.width - window.x()
            || window.height() > info.height - window.y()
        {
            return Err(Error::InvalidArgument(
                "JPEG2000 batch window is outside the source image".into(),
            ));
        }
    }

    let tile_reuse_eligible = info.tile_x_origin == 0
        && info.tile_y_origin == 0
        && windows.iter().all(|window| {
            window.x() / info.tile_width == (window.x() + window.width() - 1) / info.tile_width
                && window.y() / info.tile_height
                    == (window.y() + window.height() - 1) / info.tile_height
        });
    if !tile_reuse_eligible {
        return Ok(roi_plan(windows));
    }

    let mut keys = HashMap::<(usize, usize), usize>::new();
    let mut units = Vec::new();
    let mut requests = Vec::with_capacity(windows.len());
    for window in windows {
        let tile_x = window.x() / info.tile_width;
        let tile_y = window.y() / info.tile_height;
        let unit = *keys.entry((tile_x, tile_y)).or_insert_with(|| {
            let x = tile_x * info.tile_width;
            let y = tile_y * info.tile_height;
            let width = info.tile_width.min(info.width - x);
            let height = info.tile_height.min(info.height - y);
            let index = units.len();
            units.push(DecodeUnit {
                window: Window::new(x, y, width, height)
                    .expect("validated source tile geometry is nonempty"),
            });
            index
        });
        let tile = units[unit].window;
        requests.push(RequestMap {
            unit,
            x: window.x() - tile.x(),
            y: window.y() - tile.y(),
        });
    }
    Ok(BatchPlan {
        route: Jpeg2000BatchRoute::TileReuse,
        units,
        requests,
        slot_width: info.tile_width,
        slot_height: info.tile_height,
    })
}

fn roi_plan(windows: &[Window]) -> BatchPlan {
    BatchPlan {
        route: Jpeg2000BatchRoute::IndependentRoi,
        units: windows
            .iter()
            .copied()
            .map(|window| DecodeUnit { window })
            .collect(),
        requests: windows
            .iter()
            .enumerate()
            .map(|(unit, _)| RequestMap { unit, x: 0, y: 0 })
            .collect(),
        slot_width: windows[0].width(),
        slot_height: windows[0].height(),
    }
}

pub(crate) enum BatchSelection<'a> {
    Source(Option<&'a [u32]>),
    Composite(&'a [usize]),
}

struct BoundSource<'a> {
    source: &'a Jpeg2000Source,
    plan: BatchPlan,
    outputs: Vec<Jpeg2000BatchOutputSpec>,
}

struct BoundBatch<'a> {
    sources: Vec<BoundSource<'a>>,
    slot_width: usize,
    slot_height: usize,
    pixel_stride: usize,
    band_selection: Option<BandSelection>,
}

impl<'a> BoundBatch<'a> {
    fn unit_count(&self) -> Result<usize> {
        self.sources.iter().try_fold(0, |count, binding| {
            checked_add(
                count,
                binding.plan.units.len(),
                "JPEG2000 batch decode units",
            )
        })
    }

    fn build(
        sources: &[&'a Jpeg2000Source],
        selection: BatchSelection<'_>,
        windows: &[Window],
        output: Jpeg2000BatchOutputSpec,
    ) -> Result<Self> {
        let channels = match selection {
            BatchSelection::Composite(channels) => Some(channels),
            BatchSelection::Source(_) => None,
        };
        if sources.is_empty() || channels.is_none() && sources.len() != 1 {
            return Err(Error::InvalidArgument(
                "JPEG2000 batch has invalid source bindings".into(),
            ));
        }
        let mut bindings = Vec::new();
        for source in sources {
            let info = source.info();
            if info.x_origin != 0
                || info.y_origin != 0
                || info.tile_x_origin != 0
                || info.tile_y_origin != 0
            {
                return Err(Error::Unsupported(
                    "batch nvJPEG2000 requires zero image and tile origins".into(),
                ));
            }
            if channels.is_some()
                && (info.components != 1
                    || !matches!(info.dtype, crate::DataType::U8 | crate::DataType::U16)
                    || output.dtype != crate::NativeSampleType::U16)
            {
                return Err(Error::Unsupported(
                    "SAFE composite batches require single-component UInt8 or UInt16 sources and UInt16 output".into(),
                ));
            }
            bindings.push(BoundSource {
                source,
                plan: plan(source, windows)?,
                outputs: Vec::new(),
            });
        }
        let band_selection = if let Some(channels) = channels {
            if channels.len() != output.bands {
                return Err(Error::InvalidArgument(
                    "SAFE batch channel count does not match the destination".into(),
                ));
            }
            for (channel, &source) in channels.iter().enumerate() {
                let binding = bindings.get_mut(source).ok_or_else(|| {
                    Error::InvalidArgument("SAFE output channel has no source binding".into())
                })?;
                binding.outputs.push(output.channel(channel)?);
            }
            if bindings.iter().any(|binding| binding.outputs.is_empty()) {
                return Err(Error::InvalidArgument(
                    "SAFE batch has an unselected source binding".into(),
                ));
            }
            None
        } else {
            let BatchSelection::Source(indexes) = selection else {
                unreachable!()
            };
            let bands = BandSelection::new(
                sources[0].info().components,
                indexes,
                output.width,
                output.height,
                output.dtype,
                usize::MAX,
            )?;
            if output.bands != bands.output_bands() {
                return Err(Error::InvalidArgument(
                    "JPEG2000 batch output bands do not match the selection".into(),
                ));
            }
            bindings[0].outputs.push(output);
            Some(bands)
        };
        Ok(Self::from_bindings(bindings, band_selection))
    }

    fn from_bindings(sources: Vec<BoundSource<'a>>, band_selection: Option<BandSelection>) -> Self {
        let slot_width = sources
            .iter()
            .map(|binding| binding.plan.slot_width)
            .max()
            .unwrap();
        let slot_height = sources
            .iter()
            .map(|binding| binding.plan.slot_height)
            .max()
            .unwrap();
        let pixel_stride = sources
            .iter()
            .map(|binding| {
                let info = binding.source.info();
                info.components * info.dtype.size()
            })
            .max()
            .unwrap();
        Self {
            sources,
            slot_width,
            slot_height,
            pixel_stride,
            band_selection,
        }
    }

    fn independent(&self, windows: &[Window]) -> Self {
        Self::from_bindings(
            self.sources
                .iter()
                .map(|binding| BoundSource {
                    source: binding.source,
                    plan: roi_plan(windows),
                    outputs: binding.outputs.clone(),
                })
                .collect(),
            self.band_selection.clone(),
        )
    }
}

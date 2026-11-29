// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic output-tile scheduling under an explicit peak-live-byte budget.

use crate::Error;
use std::collections::BTreeSet;
use std::fmt;

/// A non-empty two-dimensional tile shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileShape {
    pub width: usize,
    pub height: usize,
}

impl TileShape {
    pub fn new(width: usize, height: usize) -> ScheduleResult<Self> {
        if width == 0 || height == 0 {
            return Err(ScheduleError::InvalidArgument(
                "tile shape must be non-empty".into(),
            ));
        }
        Ok(Self { width, height })
    }

    pub fn pixels(self) -> ScheduleResult<usize> {
        self.width
            .checked_mul(self.height)
            .ok_or_else(|| ScheduleError::Overflow("tile pixel count".into()))
    }
}

/// One half-open output tile. Edge tiles may be smaller than the selected
/// schedule shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileRegion {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl TileRegion {
    pub fn shape(self) -> TileShape {
        TileShape {
            width: self.width,
            height: self.height,
        }
    }

    pub fn pixels(self) -> ScheduleResult<usize> {
        self.shape().pixels()
    }
}

/// One simultaneously-live allocation in a tile's memory model.
///
/// `bytes` is the payload size of one buffer. `copies` makes buffering
/// explicit (for example, two decoded candidates for pipeline overlap).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveAllocation {
    pub name: String,
    pub bytes: usize,
    pub alignment: usize,
    pub copies: usize,
}

impl LiveAllocation {
    pub fn new(name: impl Into<String>, bytes: usize, alignment: usize) -> ScheduleResult<Self> {
        Self::with_copies(name, bytes, alignment, 1)
    }

    pub fn with_copies(
        name: impl Into<String>,
        bytes: usize,
        alignment: usize,
        copies: usize,
    ) -> ScheduleResult<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(ScheduleError::InvalidArgument(
                "live allocation name must be non-empty".into(),
            ));
        }
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(ScheduleError::InvalidArgument(format!(
                "live allocation {name:?} alignment must be a nonzero power of two"
            )));
        }
        if copies == 0 {
            return Err(ScheduleError::InvalidArgument(format!(
                "live allocation {name:?} copies must be nonzero"
            )));
        }
        Ok(Self {
            name,
            bytes,
            alignment,
            copies,
        })
    }

    /// Constructs a request from a checked pixel-count multiplication.
    pub fn for_pixels(
        name: impl Into<String>,
        pixels: usize,
        bytes_per_pixel: usize,
        alignment: usize,
    ) -> ScheduleResult<Self> {
        Self::with_copies_for_pixels(name, pixels, bytes_per_pixel, alignment, 1)
    }

    /// Constructs a copied request from checked per-pixel and copy-count
    /// multiplications.
    pub fn with_copies_for_pixels(
        name: impl Into<String>,
        pixels: usize,
        bytes_per_pixel: usize,
        alignment: usize,
        copies: usize,
    ) -> ScheduleResult<Self> {
        let name = name.into();
        let bytes = pixels
            .checked_mul(bytes_per_pixel)
            .ok_or_else(|| ScheduleError::Overflow(format!("{name} per-pixel payload bytes")))?;
        Self::with_copies(name, bytes, alignment, copies)
    }
}

/// Placement and byte contribution of one named live allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocationBreakdown {
    pub name: String,
    pub bytes_per_copy: usize,
    pub copies: usize,
    pub alignment: usize,
    pub first_offset: usize,
    pub payload_bytes: usize,
    pub padding_bytes: usize,
    pub occupied_bytes: usize,
}

/// Complete aligned peak-live-byte accounting for one tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteBreakdown {
    pub allocations: Vec<AllocationBreakdown>,
    pub payload_bytes: usize,
    pub padding_bytes: usize,
    pub peak_live_bytes: usize,
    pub required_base_alignment: usize,
}

impl ByteBreakdown {
    /// Lays out all requests in their declared order. The arena base is
    /// assumed to satisfy `required_base_alignment`; every individual buffer
    /// start is aligned, including each copy.
    pub fn calculate(requests: &[LiveAllocation]) -> ScheduleResult<Self> {
        let mut names = BTreeSet::new();
        let mut allocations = Vec::new();
        allocations
            .try_reserve_exact(requests.len())
            .map_err(|_| ScheduleError::Overflow("memory-breakdown allocation count".into()))?;
        let mut result = Self::layout::<ScheduleError>(
            requests
                .iter()
                .map(|r| (r.name.as_str(), r.bytes, r.alignment, r.copies)),
            |name| {
                if !names.insert(name) {
                    return Err(ScheduleError::InvalidArgument(format!(
                        "duplicate live allocation name {name:?}"
                    )));
                }
                Ok(())
            },
            |name, mut value| {
                value.name = name.to_owned();
                allocations.push(value);
                Ok(())
            },
        )?;
        result.allocations = allocations;
        Ok(result)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn named_peak(requests: &[(&str, usize, usize)]) -> crate::Result<usize> {
        Ok(Self::layout::<Error>(
            requests
                .iter()
                .map(|&(name, bytes, alignment)| (name, bytes, alignment, 1)),
            |_| Ok(()),
            |_, _| Ok(()),
        )?
        .peak_live_bytes)
    }

    pub(crate) fn named_retained(
        requests: &[(&str, usize, usize)],
        leases: &mut Option<crate::MemoryAdmissionLease>,
    ) -> crate::Result<Self> {
        use crate::tiff::writer_session::{writer_text, writer_vec};
        let mut allocations = writer_vec(requests.len())?;
        let mut index = 0;
        let mut result = Self::layout::<Error>(
            requests
                .iter()
                .map(|&(name, bytes, alignment)| (name, bytes, alignment, 1)),
            |name| {
                if requests[..index].iter().any(|r| r.0 == name) {
                    return Err(Error::InvalidArgument(format!(
                        "duplicate live allocation name {name:?}"
                    )));
                }
                index += 1;
                Ok(())
            },
            |name, mut value| {
                let (text, lease) = writer_text(name)?.into_parts();
                crate::io::host_memory::retain(leases, lease)?;
                value.name = text;
                allocations.push(value)
            },
        )?;
        let (values, lease) = allocations.into_parts();
        crate::io::host_memory::retain(leases, lease)?;
        result.allocations = values;
        Ok(result)
    }

    fn layout<'a, E: From<ScheduleError>>(
        requests: impl Iterator<Item = (&'a str, usize, usize, usize)>,
        mut before: impl FnMut(&'a str) -> std::result::Result<(), E>,
        mut emit: impl FnMut(&'a str, AllocationBreakdown) -> std::result::Result<(), E>,
    ) -> std::result::Result<Self, E> {
        let mut cursor = 0usize;
        let mut payload_bytes = 0usize;
        let mut padding_bytes = 0usize;
        let mut required_base_alignment = 1usize;

        for (name, bytes, alignment, copies) in requests {
            validate_parts(name, alignment, copies)?;
            before(name)?;
            required_base_alignment = required_base_alignment.max(alignment);
            let entry_start = cursor;
            let first_offset = align_up(cursor, alignment, name)?;
            let leading_padding = first_offset - cursor;
            let payload = bytes
                .checked_mul(copies)
                .ok_or_else(|| ScheduleError::Overflow(format!("{name} payload bytes")))?;
            let between_copies = if copies > 1 {
                let stride = align_up(bytes, alignment, name)?;
                (stride - bytes)
                    .checked_mul(copies - 1)
                    .ok_or_else(|| ScheduleError::Overflow(format!("{name} inter-copy padding")))?
            } else {
                0
            };
            let entry_padding = leading_padding
                .checked_add(between_copies)
                .ok_or_else(|| ScheduleError::Overflow(format!("{name} padding")))?;
            let occupied_bytes = payload
                .checked_add(entry_padding)
                .ok_or_else(|| ScheduleError::Overflow(format!("{name} occupied bytes")))?;
            cursor = entry_start
                .checked_add(occupied_bytes)
                .ok_or_else(|| ScheduleError::Overflow(format!("{name} end offset")))?;
            payload_bytes = payload_bytes
                .checked_add(payload)
                .ok_or_else(|| ScheduleError::Overflow("total payload bytes".into()))?;
            padding_bytes = padding_bytes
                .checked_add(entry_padding)
                .ok_or_else(|| ScheduleError::Overflow("total alignment padding".into()))?;
            emit(
                name,
                AllocationBreakdown {
                    name: String::new(),
                    bytes_per_copy: bytes,
                    copies,
                    alignment,
                    first_offset,
                    payload_bytes: payload,
                    padding_bytes: entry_padding,
                    occupied_bytes,
                },
            )?;
        }

        Ok(Self {
            allocations: Vec::new(),
            payload_bytes,
            padding_bytes,
            peak_live_bytes: cursor,
            required_base_alignment,
        })
    }
}

/// A tile and the complete allocation model used to admit it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledTile {
    pub region: TileRegion,
    pub bytes: ByteBreakdown,
}

/// A deterministic, row-major schedule whose every tile fits the budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteBoundedSchedule {
    pub output: TileShape,
    pub preferred: TileShape,
    pub minimum: TileShape,
    pub selected: TileShape,
    pub budget_bytes: usize,
    pub peak_live_bytes: usize,
    pub peak_tile_index: Option<usize>,
    pub tiles: Vec<ScheduledTile>,
}

/// Immutable scheduler configuration. The estimator supplied to [`plan`]
/// names every allocation that is live together for a particular tile.
///
/// [`plan`]: ByteBoundedScheduler::plan
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteBoundedScheduler {
    output: TileShape,
    preferred: TileShape,
    minimum: TileShape,
    budget_bytes: usize,
}

impl ByteBoundedScheduler {
    pub fn new(
        output: TileShape,
        preferred: TileShape,
        minimum: TileShape,
        budget_bytes: usize,
    ) -> ScheduleResult<Self> {
        if output.width == 0
            || output.height == 0
            || preferred.width == 0
            || preferred.height == 0
            || minimum.width == 0
            || minimum.height == 0
        {
            return Err(ScheduleError::InvalidArgument(
                "output, preferred, and minimum tile shapes must be non-empty".into(),
            ));
        }
        if budget_bytes == 0 {
            return Err(ScheduleError::InvalidArgument(
                "tile memory budget must be nonzero".into(),
            ));
        }
        if minimum.width > output.width
            || minimum.height > output.height
            || minimum.width > preferred.width
            || minimum.height > preferred.height
        {
            return Err(ScheduleError::InvalidArgument(
                "minimum tile shape must fit both the output and preferred shape".into(),
            ));
        }
        Ok(Self {
            output,
            preferred: TileShape {
                width: preferred.width.min(output.width),
                height: preferred.height.min(output.height),
            },
            minimum,
            budget_bytes,
        })
    }

    /// Plans tiles in deterministic row-major order.
    ///
    /// If the preferred shape is too large, the dimension with the larger
    /// preferred-to-minimum ratio is moved halfway toward its minimum (width
    /// wins exact ties). This deterministic search does not claim to find the
    /// globally largest feasible shape. The estimator should model every byte
    /// live at the same time and should not become cheaper when a tile grows.
    pub fn plan<F>(&self, mut estimate: F) -> ScheduleResult<ByteBoundedSchedule>
    where
        F: FnMut(TileRegion) -> ScheduleResult<Vec<LiveAllocation>>,
    {
        let mut selected = self.preferred;
        loop {
            let schedule = self.schedule_for_shape(selected, &mut estimate)?;
            if schedule.peak_live_bytes <= self.budget_bytes {
                return Ok(schedule);
            }
            if selected == self.minimum {
                let peak_tile_index = schedule.peak_tile_index.ok_or_else(|| {
                    ScheduleError::Overflow("non-empty schedule produced no peak tile".into())
                })?;
                let peak_tile = &schedule.tiles[peak_tile_index];
                return Err(ScheduleError::MinimumTileDoesNotFit {
                    minimum: self.minimum,
                    budget_bytes: self.budget_bytes,
                    tile: peak_tile.region,
                    breakdown: peak_tile.bytes.clone(),
                });
            }
            selected = shrink_shape(selected, self.minimum);
        }
    }

    fn schedule_for_shape<F>(
        &self,
        selected: TileShape,
        estimate: &mut F,
    ) -> ScheduleResult<ByteBoundedSchedule>
    where
        F: FnMut(TileRegion) -> ScheduleResult<Vec<LiveAllocation>>,
    {
        let columns = checked_div_ceil(self.output.width, selected.width, "tile columns")?;
        let rows = checked_div_ceil(self.output.height, selected.height, "tile rows")?;
        let tile_count = columns
            .checked_mul(rows)
            .ok_or_else(|| ScheduleError::Overflow("schedule tile count".into()))?;
        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(tile_count)
            .map_err(|_| ScheduleError::Overflow("schedule tile storage".into()))?;
        let mut peak_live_bytes = 0usize;
        let mut peak_tile_index = None;

        let mut y = 0usize;
        while y < self.output.height {
            let height = selected.height.min(self.output.height - y);
            let mut x = 0usize;
            while x < self.output.width {
                let width = selected.width.min(self.output.width - x);
                let region = TileRegion {
                    x,
                    y,
                    width,
                    height,
                };
                let bytes = ByteBreakdown::calculate(&estimate(region)?)?;
                if bytes.peak_live_bytes > peak_live_bytes || peak_tile_index.is_none() {
                    peak_live_bytes = bytes.peak_live_bytes;
                    peak_tile_index = Some(tiles.len());
                }
                tiles.push(ScheduledTile { region, bytes });
                x = x
                    .checked_add(width)
                    .ok_or_else(|| ScheduleError::Overflow("next tile x origin".into()))?;
            }
            y = y
                .checked_add(height)
                .ok_or_else(|| ScheduleError::Overflow("next tile y origin".into()))?;
        }

        Ok(ByteBoundedSchedule {
            output: self.output,
            preferred: self.preferred,
            minimum: self.minimum,
            selected,
            budget_bytes: self.budget_bytes,
            peak_live_bytes,
            peak_tile_index,
            tiles,
        })
    }
}

pub type ScheduleResult<T> = std::result::Result<T, ScheduleError>;

/// Validation, arithmetic, or capacity failure while constructing a schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    InvalidArgument(String),
    Overflow(String),
    MinimumTileDoesNotFit {
        minimum: TileShape,
        budget_bytes: usize,
        tile: TileRegion,
        breakdown: ByteBreakdown,
    },
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(message) => {
                write!(formatter, "invalid scheduler argument: {message}")
            }
            Self::Overflow(context) => {
                write!(formatter, "scheduler byte arithmetic overflow: {context}")
            }
            Self::MinimumTileDoesNotFit {
                minimum,
                budget_bytes,
                tile,
                breakdown,
            } => {
                write!(
                    formatter,
                    "minimum {}x{} schedule has peak tile [{}, {}, {}, {}] needing {} bytes but budget is {}; breakdown:",
                    minimum.width,
                    minimum.height,
                    tile.x,
                    tile.y,
                    tile.width,
                    tile.height,
                    breakdown.peak_live_bytes,
                    budget_bytes
                )?;
                for allocation in &breakdown.allocations {
                    write!(
                        formatter,
                        " {}={{bytes_per_copy:{},copies:{},alignment:{},payload:{},padding:{},occupied:{}}}",
                        allocation.name,
                        allocation.bytes_per_copy,
                        allocation.copies,
                        allocation.alignment,
                        allocation.payload_bytes,
                        allocation.padding_bytes,
                        allocation.occupied_bytes
                    )?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for ScheduleError {}

impl From<ScheduleError> for Error {
    fn from(error: ScheduleError) -> Self {
        match error {
            ScheduleError::InvalidArgument(message) => Error::InvalidArgument(message),
            other => Error::ResourceLimit(other.to_string()),
        }
    }
}

fn validate_parts(name: &str, alignment: usize, copies: usize) -> ScheduleResult<()> {
    if name.trim().is_empty() {
        return Err(ScheduleError::InvalidArgument(
            "live allocation name must be non-empty".into(),
        ));
    }
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(ScheduleError::InvalidArgument(format!(
            "live allocation {:?} alignment must be a nonzero power of two",
            name
        )));
    }
    if copies == 0 {
        return Err(ScheduleError::InvalidArgument(format!(
            "live allocation {:?} copies must be nonzero",
            name
        )));
    }
    Ok(())
}

fn align_up(value: usize, alignment: usize, name: &str) -> ScheduleResult<usize> {
    debug_assert!(alignment.is_power_of_two());
    value
        .checked_add(alignment - 1)
        .map(|sum| sum & !(alignment - 1))
        .ok_or_else(|| ScheduleError::Overflow(format!("{name} alignment")))
}

fn checked_div_ceil(value: usize, divisor: usize, context: &str) -> ScheduleResult<usize> {
    let quotient = value / divisor;
    let remainder = value % divisor;
    quotient
        .checked_add(usize::from(remainder != 0))
        .ok_or_else(|| ScheduleError::Overflow(context.into()))
}

fn shrink_shape(selected: TileShape, minimum: TileShape) -> TileShape {
    let can_shrink_width = selected.width > minimum.width;
    let can_shrink_height = selected.height > minimum.height;
    let shrink_width = can_shrink_width
        && (!can_shrink_height
            || (selected.width as u128) * (minimum.height as u128)
                >= (selected.height as u128) * (minimum.width as u128));
    if shrink_width {
        TileShape {
            width: minimum.width + (selected.width - minimum.width) / 2,
            height: selected.height,
        }
    } else {
        TileShape {
            width: selected.width,
            height: minimum.height + (selected.height - minimum.height) / 2,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(width: usize, height: usize) -> TileShape {
        TileShape::new(width, height).unwrap()
    }

    #[test]
    fn breakdown_accounts_for_alignment_and_every_copy() {
        let requests = vec![
            LiveAllocation::new("status", 3, 1).unwrap(),
            LiveAllocation::with_copies("candidate", 5, 8, 2).unwrap(),
        ];
        let breakdown = ByteBreakdown::calculate(&requests).unwrap();
        assert_eq!(breakdown.payload_bytes, 13);
        assert_eq!(breakdown.padding_bytes, 8);
        assert_eq!(breakdown.peak_live_bytes, 21);
        assert_eq!(breakdown.required_base_alignment, 8);
        assert_eq!(breakdown.allocations[1].first_offset, 8);
        assert_eq!(breakdown.allocations[1].padding_bytes, 8);
    }

    #[test]
    fn covers_output_in_row_major_order_with_partial_final_tiles() {
        let scheduler =
            ByteBoundedScheduler::new(shape(5, 3), shape(3, 2), shape(1, 1), 1_000).unwrap();
        let schedule = scheduler
            .plan(|tile| {
                Ok(vec![LiveAllocation::for_pixels(
                    "output",
                    tile.pixels()?,
                    4,
                    4,
                )?])
            })
            .unwrap();
        assert_eq!(schedule.selected, shape(3, 2));
        assert_eq!(
            schedule
                .tiles
                .iter()
                .map(|tile| tile.region)
                .collect::<Vec<_>>(),
            vec![
                TileRegion {
                    x: 0,
                    y: 0,
                    width: 3,
                    height: 2
                },
                TileRegion {
                    x: 3,
                    y: 0,
                    width: 2,
                    height: 2
                },
                TileRegion {
                    x: 0,
                    y: 2,
                    width: 3,
                    height: 1
                },
                TileRegion {
                    x: 3,
                    y: 2,
                    width: 2,
                    height: 1
                },
            ]
        );
    }

    #[test]
    fn shrinks_deterministically_until_every_tile_fits() {
        let scheduler =
            ByteBoundedScheduler::new(shape(8, 8), shape(8, 8), shape(1, 1), 100).unwrap();
        let schedule = scheduler
            .plan(|tile| {
                Ok(vec![LiveAllocation::for_pixels(
                    "pixels",
                    tile.pixels()?,
                    10,
                    1,
                )?])
            })
            .unwrap();
        assert_eq!(schedule.selected, shape(2, 4));
        assert!(schedule.peak_live_bytes <= 100);
        assert!(schedule
            .tiles
            .iter()
            .all(|tile| tile.bytes.peak_live_bytes <= 100));
    }

    #[test]
    fn minimum_failure_retains_the_peak_tile_and_full_breakdown() {
        let scheduler =
            ByteBoundedScheduler::new(shape(3, 2), shape(3, 2), shape(1, 1), 15).unwrap();
        let error = scheduler
            .plan(|tile| {
                Ok(vec![
                    LiveAllocation::new("state", 16, 16)?,
                    LiveAllocation::for_pixels("output", tile.pixels()?, 4, 4)?,
                ])
            })
            .unwrap_err();
        match error {
            ScheduleError::MinimumTileDoesNotFit {
                minimum,
                budget_bytes,
                breakdown,
                ..
            } => {
                assert_eq!(minimum, shape(1, 1));
                assert_eq!(budget_bytes, 15);
                assert_eq!(breakdown.peak_live_bytes, 20);
                assert_eq!(breakdown.allocations.len(), 2);
                assert!(breakdown
                    .allocations
                    .iter()
                    .any(|item| item.name == "state"));
                assert!(breakdown
                    .allocations
                    .iter()
                    .any(|item| item.name == "output"));
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn peak_tracks_position_dependent_windows() {
        let scheduler =
            ByteBoundedScheduler::new(shape(4, 2), shape(2, 2), shape(1, 1), 1_000).unwrap();
        let schedule = scheduler
            .plan(|tile| {
                let bytes = if tile.x == 0 { 10 } else { 30 };
                Ok(vec![LiveAllocation::new("source", bytes, 1)?])
            })
            .unwrap();
        assert_eq!(schedule.peak_live_bytes, 30);
        assert_eq!(schedule.peak_tile_index, Some(1));
    }

    #[test]
    fn rejects_bad_alignment_duplicates_and_overflow() {
        assert!(LiveAllocation::new("buffer", 1, 3).is_err());
        assert!(ByteBreakdown::calculate(&[
            LiveAllocation::new("same", 1, 1).unwrap(),
            LiveAllocation::new("same", 2, 1).unwrap(),
        ])
        .is_err());
        assert!(ByteBreakdown::calculate(&[
            LiveAllocation::with_copies("huge", usize::MAX, 1, 2).unwrap()
        ])
        .is_err());
    }
}

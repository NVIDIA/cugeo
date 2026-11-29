// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Error, FileWarpOptions, PixelWindow, RasterExtent, Result};

pub(super) struct Waves {
    extent: RasterExtent,
    preferred: crate::TileShape,
    minimum: crate::TileShape,
    next: (usize, usize),
    pending: Box<[Option<PixelWindow>]>,
    length: usize,
}

impl Waves {
    fn depth(extent: RasterExtent) -> usize {
        extent.width.ilog2() as usize + extent.height.ilog2() as usize + 2
    }

    pub(super) fn required_bytes(extent: RasterExtent) -> Result<usize> {
        Self::depth(extent)
            .checked_mul(std::mem::size_of::<Option<PixelWindow>>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .ok_or_else(|| Error::ResourceLimit("file wave queue extent overflows".into()))
    }

    pub(super) fn new(
        extent: RasterExtent,
        options: FileWarpOptions,
        retained: usize,
    ) -> Result<Self> {
        options.validate()?;
        retained
            .checked_add(Self::required_bytes(extent)?)
            .filter(|n| *n <= options.memory_budget_bytes)
            .ok_or_else(|| Error::ResourceLimit("file wave queue exceeds capacity".into()))?;
        let depth = Self::depth(extent);
        let mut pending = Vec::new();
        pending
            .try_reserve_exact(depth)
            .map_err(|_| Error::ResourceLimit("file wave queue allocation".into()))?;
        pending.resize(depth, None);
        Ok(Self {
            extent,
            preferred: options.preferred_tile,
            minimum: options.minimum_tile,
            next: (0, 0),
            pending: pending.into_boxed_slice(),
            length: 0,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.pending.len() * std::mem::size_of::<Option<PixelWindow>>()
    }

    pub(super) fn next(&mut self) -> Option<PixelWindow> {
        if self.length != 0 {
            self.length -= 1;
            return self.pending[self.length].take();
        }
        let (x, y) = self.next;
        if y == self.extent.height {
            return None;
        }
        let width = self.preferred.width.min(self.extent.width - x);
        let height = self.preferred.height.min(self.extent.height - y);
        self.next = if width == self.extent.width - x {
            (0, y + height)
        } else {
            (x + width, y)
        };
        Some(PixelWindow {
            x,
            y,
            width,
            height,
        })
    }

    pub(super) fn split(&mut self, tile: PixelWindow) -> Result<()> {
        let split_x = tile.width / 2 >= self.minimum.width;
        let split_y = tile.height / 2 >= self.minimum.height;
        let (first, second) = if split_x && (!split_y || tile.width >= tile.height) {
            let half = tile.width / 2;
            (
                PixelWindow {
                    width: half,
                    ..tile
                },
                PixelWindow {
                    x: tile.x + half,
                    width: tile.width - half,
                    ..tile
                },
            )
        } else if split_y {
            let half = tile.height / 2;
            (
                PixelWindow {
                    height: half,
                    ..tile
                },
                PixelWindow {
                    y: tile.y + half,
                    height: tile.height - half,
                    ..tile
                },
            )
        } else {
            return Err(Error::ResourceLimit(
                "minimum complete file wave exceeds capacity".into(),
            ));
        };
        for value in [second, first] {
            let slot = self.pending.get_mut(self.length).ok_or_else(|| {
                Error::Internal("file wave split depth exceeds integer extent bound".into())
            })?;
            *slot = Some(value);
            self.length += 1;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn retry(&mut self, tile: PixelWindow) -> Result<()> {
        let slot = self
            .pending
            .get_mut(self.length)
            .ok_or_else(|| Error::Internal("file wave retry exceeds bounded queue".into()))?;
        *slot = Some(tile);
        self.length += 1;
        Ok(())
    }
}

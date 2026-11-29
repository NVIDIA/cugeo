// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::CudaPlan;
use crate::mapped_file::FileController;
use crate::{FileWarpOptions, Result};
use std::rc::Rc;

/// Registered-grid file composition in the full source pixel-corner frame.
/// Indexes are one-based and preserve order and repetition. Codec, mask, dtype
/// and band admission belongs to the shared file controller.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct FileWarp<'g> {
    pub(super) plan: Rc<CudaPlan<'g>>,
    pub(super) controller: FileController,
}

impl<'g> FileWarp<'g> {
    pub fn new(
        plan: Rc<CudaPlan<'g>>,
        source: crate::FileWarpSource<'_>,
        image_index: usize,
        indexes: Option<&[u32]>,
        options: FileWarpOptions,
    ) -> Result<Self> {
        let [height, width] = plan.geometry.source_shape();
        let controller = FileController::new(
            source,
            image_index,
            indexes,
            (width, height),
            (plan.sampler.dtype, plan.sampler.bands),
            plan.retained_host_bytes()?,
            options,
        )?;
        Ok(Self { plan, controller })
    }
}

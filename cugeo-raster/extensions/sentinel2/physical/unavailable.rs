// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::DirectGrid;
use crate::{Error, Result};
impl DirectGrid {
    pub fn enqueue(&self) -> Result<()> {
        Err(Error::Unsupported(
            "missing-capability: physical CUDA producer is omitted".into(),
        ))
    }
    pub fn query(&self) -> Result<bool> {
        Err(Error::Unsupported(
            "missing-capability: physical CUDA producer is omitted".into(),
        ))
    }
    pub fn wait(&self) -> Result<()> {
        Err(Error::Unsupported(
            "missing-capability: physical CUDA producer is omitted".into(),
        ))
    }
    pub fn close(&self) -> Result<()> {
        Ok(())
    }
}

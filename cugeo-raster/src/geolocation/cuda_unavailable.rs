// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_plan::{CudaExecution, CudaIo, CudaMemory, CudaPrepared, CudaReceipt};
use crate::Result;
use std::rc::Rc;
fn unavailable<T>() -> Result<T> {
    Err(crate::Error::Unsupported(
        "missing capability: geolocation CUDA feature is not built".into(),
    ))
}
impl<'g> CudaPrepared<'g> {
    pub fn memory(&self) -> &CudaMemory {
        &self.memory
    }
    pub fn context(&self) -> usize {
        0
    }
    /// Feature-off entry point. Returns Unsupported without accessing IO.
    ///
    /// # Safety
    /// The buffers satisfy the CUDA-enabled entry point's borrowed lifetime.
    pub unsafe fn enqueue<'a>(
        self: &Rc<Self>,
        io: CudaIo<'a>,
        stream: usize,
        producer_events: &[usize],
    ) -> Result<CudaExecution<'a, 'g>> {
        let _ = (io, stream, producer_events);
        unavailable()
    }
}
impl CudaExecution<'_, '_> {
    pub fn query(&mut self) -> Result<bool> {
        unavailable()
    }
    pub fn wait(&mut self) -> Result<()> {
        unavailable()
    }
    pub fn close(&mut self) -> Result<()> {
        unavailable()
    }
    pub fn receipt(&self) -> Option<CudaReceipt<'_>> {
        None
    }
}

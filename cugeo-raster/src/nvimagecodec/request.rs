// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[allow(dead_code)]
pub(crate) struct NvImageCodecBatchRequest<'a> {
    request_id: u64,
    window: Window,
    destination: RasterViewMut<'a>,
}

#[allow(dead_code)]
impl<'a> NvImageCodecBatchRequest<'a> {
    pub(crate) const fn new(
        request_id: u64,
        window: Window,
        destination: RasterViewMut<'a>,
    ) -> Self {
        Self {
            request_id,
            window,
            destination,
        }
    }

    pub(crate) const fn request_id(&self) -> u64 {
        self.request_id
    }

    pub(crate) const fn window(&self) -> Window {
        self.window
    }

    pub(crate) fn destination(&self) -> &RasterViewMut<'a> {
        &self.destination
    }
}

#[allow(dead_code)]
pub(crate) struct NvImageCodecBatchDecode<'a> {
    // Native child code streams/images/future/event are destroyed before the
    // caller-owned destination borrows and prepared owner can be released.
    handle: *mut c_void,
    context: usize,
    stream: usize,
    requests: Vec<NvImageCodecBatchRequest<'a>>,
    prepared: &'a NvImageCodecPrepared,
    receipt: NvImageCodecBatchReceipt,
    processing_statuses_observed: bool,
    submission_completed_at: Instant,
}

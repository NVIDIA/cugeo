// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod context;
mod launch;
mod memory;
mod runtime;

pub(crate) use context::validate_context;
pub(crate) use launch::{finalize_statuses, launch, merge_statuses, preload, validate_enqueue};
pub(crate) use memory::{create_resource, release_resource, DeviceAllocation, DeviceResource};
pub(crate) use runtime::{
    classify, event_create, event_destroy, event_query, event_record, event_wait, invoke,
    stream_query, stream_wait,
};

pub(crate) fn preload_requested_bytes() -> usize {
    unsafe { launch::cugeo_proj_cuda_preload_bytes() }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::codec_error::check_status;
use crate::cuda::current_context;
use crate::diagnostics::json_escape;
use crate::io::{
    Dataset, DatasetInfo, ImageInfo, ImageRole, PlanarConfiguration, SampleFormat, SampleType,
    Window,
};
use crate::memory::{required_extent_bytes, Layout, RasterViewMut, Residency};
use crate::{DataType, Error, Result};
use std::collections::HashSet;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const NVIMAGECODEC_CLOSE_STATUS_BASE: c_int = 2000;

include!("ffi.rs");
include!("types.rs");
include!("receipt.rs");
include!("request.rs");
include!("info.rs");
include!("decode.rs");
include!("prepared.rs");
include!("batch.rs");
include!("validate.rs");
include!("native.rs");

#[cfg(test)]
mod tests {
    use crate::codec_test_support::{DeviceAllocation, TestStream};

    include!("tests/contract.rs");
    include!("tests/live.rs");
}

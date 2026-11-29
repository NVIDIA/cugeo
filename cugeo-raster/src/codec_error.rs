// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Status translation shared by the nvTIFF and nvImageCodec adapters.

use crate::{Error, Result};
use std::ffi::{c_char, c_int, CStr};

/// `Ok` for adapter status 0; otherwise `Error::Io` carrying the adapter's
/// message from `error`, or `{operation} failed with status {status}` when
/// that message is empty.
///
/// `error` is the adapter's NUL-terminated message buffer.
pub(crate) fn check_status(status: c_int, error: &[c_char], operation: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let detail = unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Err(Error::Io(if detail.is_empty() {
        format!("{operation} failed with status {status}")
    } else {
        detail
    }))
}

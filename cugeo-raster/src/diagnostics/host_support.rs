// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-only timing, alignment and JSON string escaping shared by every
//! feature set.

use crate::{Error, Result};
use std::time::Instant;

/// Nanoseconds elapsed since `started`, saturating at `u64::MAX`.
pub(crate) fn elapsed_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Round `value` up to the next multiple of the nonzero `alignment`.
///
/// A result past `usize::MAX` is `Error::ResourceLimit(overflow)`; each caller names
/// its own region in `overflow`.
pub(crate) fn align_up(value: usize, alignment: usize, overflow: &str) -> Result<usize> {
    let remainder = value % alignment;
    if remainder == 0 {
        return Ok(value);
    }
    value
        .checked_add(alignment - remainder)
        .ok_or_else(|| Error::ResourceLimit(overflow.into()))
}

/// Escape `value` for the inside of a JSON string literal.
///
/// Quote, backslash, newline, carriage return and tab use their short escapes;
/// every other Unicode control character is written as `\uXXXX`.
pub(crate) fn json_escape(value: &str) -> String {
    let mut output = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            value if value.is_control() => output.push_str(&format!("\\u{:04x}", value as u32)),
            value => output.push(value),
        }
    }
    output
}

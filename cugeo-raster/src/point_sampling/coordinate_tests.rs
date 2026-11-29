// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::PointCoordinates;
use crate::Error;
use std::ffi::c_void;

#[test]
fn coordinate_forward_spans_and_empty_admission() {
    let mut xy = PointCoordinates {
        pointer: 0x1000 as *const c_void,
        extent_bytes: 64,
        count: 3,
        row_stride_bytes: 24,
        axis_stride_bytes: 8,
        element_bytes: 8,
    };
    assert_eq!(xy.validate().unwrap(), 64);
    xy.extent_bytes = 63;
    assert!(matches!(xy.validate(), Err(Error::Buffer(_))));
    xy.count = 0;
    xy.pointer = std::ptr::null();
    assert_eq!(xy.validate().unwrap(), 0);
    xy.element_bytes = 2;
    assert!(matches!(xy.validate(), Err(Error::Unsupported(_))));
    xy.element_bytes = 4;
    xy.row_stride_bytes = 0;
    assert!(matches!(xy.validate(), Err(Error::Buffer(_))));
}

#[test]
fn coordinate_spans_reject_overflow_and_alignment() {
    let mut xy = PointCoordinates {
        pointer: 0x1000 as *const c_void,
        extent_bytes: usize::MAX,
        count: usize::MAX,
        row_stride_bytes: 16,
        axis_stride_bytes: 8,
        element_bytes: 8,
    };
    assert!(matches!(xy.validate(), Err(Error::Buffer(_))));
    xy.count = 1;
    xy.pointer = 0x1004 as *const c_void;
    assert!(matches!(xy.validate(), Err(Error::Buffer(_))));
    xy.element_bytes = 4;
    assert_eq!(xy.validate().unwrap(), 12);
}

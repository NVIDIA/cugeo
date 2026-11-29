// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::{
    cell::bounds::Bounds,
    numeric::{Enclosure, Unresolved},
};
use crate::{Error, Result};
use std::mem::{align_of, offset_of, size_of};

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub(super) struct BoundsCell {
    pub nodes: [[f64; 2]; 4],
    pub parameters: [[f64; 2]; 2],
}
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub(super) struct BoundsResult {
    pub bounds: [[f64; 2]; 2],
    pub kind: u32,
    pub reason: u32,
    pub reserved: [u32; 2],
}
#[repr(C, align(16))]
struct Slot {
    terms: [f64; 27],
    len: u32,
    padding: u32,
}
const LAYOUT: [usize; 16] = [
    size_of::<BoundsCell>(),
    align_of::<BoundsCell>(),
    offset_of!(BoundsCell, nodes),
    offset_of!(BoundsCell, parameters),
    size_of::<BoundsResult>(),
    align_of::<BoundsResult>(),
    offset_of!(BoundsResult, bounds),
    offset_of!(BoundsResult, kind),
    offset_of!(BoundsResult, reason),
    offset_of!(BoundsResult, reserved),
    offset_of!(BoundsResult, reserved) + 4,
    size_of::<Slot>(),
    align_of::<Slot>(),
    offset_of!(Slot, terms),
    offset_of!(Slot, len),
    offset_of!(Slot, padding),
];
const _: () = {
    let expected = [
        96, 16, 0, 64, 48, 16, 0, 32, 36, 40, 44, 224, 16, 0, 216, 220,
    ];
    let mut i = 0;
    while i < LAYOUT.len() {
        assert!(LAYOUT[i] == expected[i]);
        i += 1;
    }
};
extern "C" {
    fn cugeo_raster_geolocation_bounds_arena_bytes(workers: usize) -> usize;
    fn cugeo_raster_geolocation_bounds_layout(values: *mut usize);
}
pub(super) fn arena_bytes(workers: usize) -> Result<usize> {
    let expected = workers
        .checked_mul(16 * size_of::<Slot>())
        .filter(|n| *n != 0)
        .ok_or_else(|| {
            Error::ResourceLimit("geolocation arena size overflows or is empty".into())
        })?;
    let actual = unsafe { cugeo_raster_geolocation_bounds_arena_bytes(workers) };
    if actual != expected {
        return Err(Error::Buffer("geolocation arena layout mismatch".into()));
    }
    Ok(actual)
}
pub(super) fn check_wire() {
    let mut native = [usize::MAX; 16];
    unsafe { cugeo_raster_geolocation_bounds_layout(native.as_mut_ptr()) };
    assert_eq!(native, LAYOUT);
}
impl BoundsResult {
    pub(super) fn decode(self) -> Result<Bounds> {
        let invalid = || Error::Buffer("invalid geolocation bounds result wire".into());
        if self.reserved != [0; 2] {
            return Err(invalid());
        }
        match (self.kind, self.reason) {
            (1, 0) => {
                let [x, y] = self.bounds.map(|[lo, hi]| Enclosure::new(lo, hi));
                Ok(Bounds::Finite([
                    x.map_err(|_| invalid())?,
                    y.map_err(|_| invalid())?,
                ]))
            }
            (2, code) if self.bounds.iter().flatten().all(|v| v.to_bits() == 0) => {
                let reason = match code {
                    1 => Unresolved::InvalidPrecondition,
                    2 => Unresolved::NonFinite,
                    3 => Unresolved::Underflow,
                    4 => Unresolved::Overflow,
                    5 => Unresolved::Capacity,
                    6 => Unresolved::Unsupported,
                    7 => Unresolved::Rounding,
                    // WorkLimit cannot originate in this expression graph.
                    _ => return Err(invalid()),
                };
                Ok(Bounds::Unresolved(reason))
            }
            _ => Err(invalid()),
        }
    }
}

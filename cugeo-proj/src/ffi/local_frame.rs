// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::common::{abi, call, CError, Code};
use crate::{Error, RowStatus, Wgs84EnuAnchor, Wgs84EnuFrame};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EnuFrame {
    abi_size: u32,
    reserved: u32,
    value: Wgs84EnuFrame,
}

fn range<T>(pointer: *const T) -> (usize, usize, usize) {
    (
        pointer as usize,
        std::mem::size_of::<T>(),
        std::mem::align_of::<T>(),
    )
}

fn valid_controls(controls: &[(usize, usize, usize)]) -> bool {
    for (i, &(start, size, align)) in controls.iter().enumerate() {
        let Some(end) = start.checked_add(size) else {
            return false;
        };
        if start == 0 || start % align != 0 {
            return false;
        }
        for &(other, width, _) in &controls[..i] {
            if other
                .checked_add(width)
                .is_none_or(|limit| start < limit && other < end)
            {
                return false;
            }
        }
    }
    true
}

fn controls_with_error(controls: &[(usize, usize, usize)], error: *mut CError) -> bool {
    valid_controls(controls)
        && (error.is_null()
            || controls
                .iter()
                .all(|&control| valid_controls(&[control, range(error)])))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_wgs84_enu_frame_prepare(
    anchor: *const Wgs84EnuAnchor,
    out: *mut EnuFrame,
    status: *mut u8,
    error: *mut CError,
) -> u32 {
    if !controls_with_error(&[range(anchor), range(out), range(status)], error) {
        return Code::Invalid as u32;
    }
    call(error, || {
        abi(
            (*out).abi_size,
            std::mem::size_of::<EnuFrame>(),
            "ENU frame",
        )?;
        let anchor = *anchor;
        *out = EnuFrame {
            abi_size: std::mem::size_of::<EnuFrame>() as u32,
            reserved: 0,
            value: Wgs84EnuFrame {
                anchor: Wgs84EnuAnchor {
                    longitude_degrees: f64::NAN,
                    latitude_degrees: f64::NAN,
                    ellipsoidal_height_metres: f64::NAN,
                },
                ecef_origin_metres: [f64::NAN; 3],
                local_axis_ecef_rows: [f64::NAN; 9],
            },
        };
        match Wgs84EnuFrame::prepare(anchor) {
            Ok(value) => {
                (*out).value = value;
                *status = RowStatus::Ok as u8;
            }
            Err(value) => *status = value as u8,
        }
        Ok(())
    })
}

unsafe fn map(
    frame: *const EnuFrame,
    input: *const [f64; 3],
    out: *mut [f64; 3],
    status: *mut u8,
    error: *mut CError,
    transform: fn(&Wgs84EnuFrame, [f64; 3]) -> Result<[f64; 3], RowStatus>,
) -> u32 {
    if !controls_with_error(
        &[range(frame), range(input), range(out), range(status)],
        error,
    ) {
        return Code::Invalid as u32;
    }
    call(error, || {
        abi(
            (*frame).abi_size,
            std::mem::size_of::<EnuFrame>(),
            "ENU frame",
        )?;
        if (*frame).reserved != 0 {
            return Err(Error::InvalidArgument(
                "ENU frame reserved must be zero".into(),
            ));
        }
        *out = [f64::NAN; 3];
        match transform(&(*frame).value, *input) {
            Ok(value) => {
                *out = value;
                *status = RowStatus::Ok as u8;
            }
            Err(value) => *status = value as u8,
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_wgs84_enu_to_local(
    frame: *const EnuFrame,
    ecef: *const [f64; 3],
    out: *mut [f64; 3],
    status: *mut u8,
    error: *mut CError,
) -> u32 {
    map(frame, ecef, out, status, error, Wgs84EnuFrame::to_enu)
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_proj_wgs84_enu_to_ecef(
    frame: *const EnuFrame,
    enu: *const [f64; 3],
    out: *mut [f64; 3],
    status: *mut u8,
    error: *mut CError,
) -> u32 {
    map(frame, enu, out, status, error, Wgs84EnuFrame::to_ecef)
}

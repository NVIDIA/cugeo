// SPDX-FileCopyrightText: Copyright 2002-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::rotation as r;
use super::time::{tt_jd, Date};
use super::{error, ErrorKind, Mat3, Result};
pub const ARCSEC: f64 = std::f64::consts::PI / 648000.0;
#[link(name = "erfa", kind = "static")]
extern "C" {
    fn eraXy06(date1: f64, date2: f64, x: *mut f64, y: *mut f64);
    fn eraS06(date1: f64, date2: f64, x: f64, y: f64) -> f64;
    fn eraC2ixys(x: f64, y: f64, s: f64, rc2i: *mut Mat3);
    fn eraSp00(date1: f64, date2: f64) -> f64;
    fn eraPom00(xp: f64, yp: f64, sp: f64, rpom: *mut Mat3);
    fn eraC2tcio(rc2i: *const Mat3, era: f64, rpom: *const Mat3, rc2t: *mut Mat3);
}
#[derive(Clone, Copy, Debug)]
pub struct EarthOrientation {
    pub ut1_minus_utc: f64,
    pub x_pole: f64,
    pub y_pole: f64,
}
#[derive(Clone, Debug)]
pub struct PoleTable {
    pub jd1: f64,
    pub start: f64,
    pub step: f64,
    pub values: Vec<[f64; 3]>,
}
impl PoleTable {
    pub fn covering(epoch: i64, min_seconds: f64, max_seconds: f64) -> Self {
        let (jd1, min) = tt_jd(epoch, min_seconds);
        let (_, max) = tt_jd(epoch, max_seconds);
        let step = 60.0 / 86400.0;
        let start = min - 1.5 * step;
        let count = ((max - start) / step).ceil() as usize + 3;
        let values = (0..count)
            .map(|i| {
                let jd2 = start + step * i as f64;
                let mut x = 0.0;
                let mut y = 0.0;
                unsafe {
                    eraXy06(jd1, jd2, &mut x, &mut y);
                    [x, y, eraS06(jd1, jd2, x, y)]
                }
            })
            .collect();
        Self {
            jd1,
            start,
            step,
            values,
        }
    }
    pub fn interpolate(&self, tt: (f64, f64)) -> Result<[f64; 3]> {
        let position = (tt.1 - self.start) / self.step;
        let last = self.values.len() - 2;
        if tt.0 != self.jd1 || !position.is_finite() || position < 1.0 || position > last as f64 {
            return Err(error(
                ErrorKind::OutOfTimeRange,
                "dates outside tabulated precession-nutation span",
            ));
        }
        let k = (position.floor() as usize).min(last - 1);
        let u = position - k as f64;
        let w0 = -u * (u - 1.0) * (u - 2.0) / 6.0;
        let w1 = (u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0;
        let w2 = -(u + 1.0) * u * (u - 2.0) / 2.0;
        let w3 = (u + 1.0) * u * (u - 1.0) / 6.0;
        Ok(std::array::from_fn(|i| {
            w0 * self.values[k - 1][i]
                + w1 * self.values[k][i]
                + w2 * self.values[k + 1][i]
                + w3 * self.values[k + 2][i]
        }))
    }
}
pub fn rotation_angle(date: Date, ut1_minus_tai: f64) -> f64 {
    let dt = date.epoch as f64 + date.offset;
    let whole_days = (dt / 86400.0).trunc() * 86400.0;
    let remainder = (dt - whole_days) + ut1_minus_tai;
    let rate = 2.0 * std::f64::consts::PI / 86400.0;
    2.0 * std::f64::consts::PI * 0.7790572732640
        + rate * remainder
        + (rate * 0.00273781191135448) * (whole_days + remainder)
}
pub fn frame_bias() -> Mat3 {
    let qx = r::axis_angle(r::I, -0.0068192 * ARCSEC);
    let qy = r::axis_angle(r::J, -(-0.041775 * ARCSEC) * (84381.448 * ARCSEC).sin());
    let qz = r::axis_angle(r::K, -(-0.0146 * ARCSEC));
    r::matrix(r::compose(qx, r::compose(qy, qz)))
}
pub fn itrf_to_eme2000(
    tt: (f64, f64),
    orientation: EarthOrientation,
    pole: &PoleTable,
    angle: f64,
) -> Result<Mat3> {
    let [x, y, s] = pole.interpolate(tt)?;
    let mut c2i = [[0.0; 3]; 3];
    let mut pom = c2i;
    let mut c2t = c2i;
    unsafe {
        eraC2ixys(x, y, s, &mut c2i);
        eraPom00(
            orientation.x_pole,
            orientation.y_pole,
            eraSp00(tt.0, tt.1),
            &mut pom,
        );
        eraC2tcio(&c2i, angle, &pom, &mut c2t);
    }
    Ok(r::mul(frame_bias(), r::transpose(c2t)))
}

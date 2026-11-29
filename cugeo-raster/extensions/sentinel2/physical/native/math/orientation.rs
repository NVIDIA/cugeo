// SPDX-FileCopyrightText: Copyright 2002-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::rotation as r;
use super::time::{tt_jd, Date};
use super::{error, ErrorKind, Mat3, Result, Vec};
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
        Ok(self.state(tt)?.0)
    }
    fn state(&self, tt: (f64, f64)) -> Result<([f64; 3], [f64; 3])> {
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
        let value = std::array::from_fn(|i| {
            w0 * self.values[k - 1][i]
                + w1 * self.values[k][i]
                + w2 * self.values[k + 1][i]
                + w3 * self.values[k + 2][i]
        });
        let derivative = [
            (-3.0 * u * u + 6.0 * u - 2.0) / 6.0,
            (3.0 * u * u - 4.0 * u - 1.0) / 2.0,
            (-3.0 * u * u + 2.0 * u + 2.0) / 2.0,
            (3.0 * u * u - 1.0) / 6.0,
        ];
        let rate = std::array::from_fn(|i| {
            (derivative[0] * self.values[k - 1][i]
                + derivative[1] * self.values[k][i]
                + derivative[2] * self.values[k + 1][i]
                + derivative[3] * self.values[k + 2][i])
                / (self.step * 86400.0)
        });
        Ok((value, rate))
    }
}
pub fn rotation_angle(date: Date, ut1_minus_tai: f64) -> f64 {
    let whole_days = date.epoch.div_euclid(86400) as f64 * 86400.0;
    let remainder = date.epoch.rem_euclid(86400) as f64 + date.offset + ut1_minus_tai;
    let rate = 2.0 * std::f64::consts::PI / 86400.0;
    2.0 * std::f64::consts::PI * 0.7790572732640
        + rate * remainder
        + (rate * 0.00273781191135448) * (whole_days + remainder)
}

pub(super) fn inertial_velocity(
    terrestrial_velocity: super::Vec3,
    inertial_position: super::Vec3,
    terrestrial_to_inertial: Mat3,
    tt: (f64, f64),
    pole: &PoleTable,
) -> Result<super::Vec3> {
    let ([x, y, s], rate) = pole.state(tt)?;
    let mut c2i = [[0.0; 3]; 3];
    unsafe {
        eraC2ixys(x, y, s, &mut c2i);
    }
    let intermediate_to_inertial = r::mul(frame_bias(), r::transpose(c2i));
    let celestial_derivative = r::mul(
        frame_bias(),
        r::transpose(celestial_derivative([x, y, s], rate)?),
    );
    let intermediate_position = r::mv(r::transpose(intermediate_to_inertial), inertial_position);
    let celestial_motion = r::mv(celestial_derivative, intermediate_position);
    let spin = r::mv(intermediate_to_inertial, [0.0, 0.0, 7.292115146706979e-5]);
    Ok(r::add(
        r::mv(terrestrial_to_inertial, terrestrial_velocity),
        r::add(celestial_motion, r::cross(spin, inertial_position)),
    ))
}

// Differentiate the celestial-pole rotation in Cartesian form, which remains
// regular at X=Y=0. Rates come from the same native X/Y/s interpolation as the
// orientation. Metadata simple-EOP has fixed pole offsets and zero LOD.
fn celestial_derivative([x, y, s]: [f64; 3], [xd, yd, sd]: [f64; 3]) -> Result<Mat3> {
    let z = (1.0 - x * x - y * y).sqrt();
    if !z.is_finite() || z == 0.0 {
        return Err(error(ErrorKind::Arithmetic, "invalid celestial pole"));
    }
    let zd = -(x * xd + y * yd) / z;
    let a = 1.0 / (1.0 + z);
    let ad = -zd * a * a;
    let xy = -a * x * y;
    let xyd = -(ad * x * y + a * xd * y + a * x * yd);
    let pole = [
        [1.0 - a * x * x, xy, -x],
        [xy, 1.0 - a * y * y, -y],
        [x, y, z],
    ];
    let pole_rate = [
        [-ad * x * x - 2.0 * a * x * xd, xyd, -xd],
        [xyd, -ad * y * y - 2.0 * a * y * yd, -yd],
        [xd, yd, zd],
    ];
    let (sin, cos) = s.sin_cos();
    let origin = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
    let origin_rate = [
        [-sin * sd, -cos * sd, 0.0],
        [cos * sd, -sin * sd, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let first = r::mul(origin_rate, pole);
    let second = r::mul(origin, pole_rate);
    Ok(std::array::from_fn(|row| {
        std::array::from_fn(|col| first[row][col] + second[row][col])
    }))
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

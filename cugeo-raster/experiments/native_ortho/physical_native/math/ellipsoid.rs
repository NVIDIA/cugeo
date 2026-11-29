// SPDX-FileCopyrightText: Copyright 2013-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::Vec3;
pub const A: f64 = 6378137.0;
pub const FLATTENING: f64 = 1.0 / 298.257223563;
pub const B: f64 = A * (1.0 - FLATTENING);
pub const E2: f64 = FLATTENING * (2.0 - FLATTENING);
pub const EP2: f64 = (A * A - B * B) / (B * B);
pub fn geodetic_to_ecef(lon: f64, lat: f64, h: f64) -> Vec3 {
    let sin_lat = lat.sin();
    let cos_lat = lat.cos();
    let n = A / (1.0 - E2 * sin_lat * sin_lat).sqrt();
    [
        (n + h) * cos_lat * lon.cos(),
        (n + h) * cos_lat * lon.sin(),
        (n * (1.0 - E2) + h) * sin_lat,
    ]
}
pub fn ecef_to_geodetic([x, y, z]: Vec3) -> Vec3 {
    let p2 = x * x + y * y;
    let p = p2.sqrt();
    let z2 = z * z;
    let f = 54.0 * B * B * z2;
    let g = p2 + (1.0 - E2) * z2 - E2 * (A * A - B * B);
    let c = E2 * E2 * f * p2 / (g * g * g);
    let s = (1.0 + c + (c * c + 2.0 * c).sqrt()).cbrt();
    let k = s + 1.0 + 1.0 / s;
    let big_p = f / (3.0 * k * k * g * g);
    let q = (1.0 + 2.0 * E2 * E2 * big_p).sqrt();
    let r0 = -(big_p * E2 * p) / (1.0 + q)
        + (0.5 * A * A * (1.0 + 1.0 / q)
            - big_p * (1.0 - E2) * z2 / (q * (1.0 + q))
            - 0.5 * big_p * p2)
            .sqrt();
    let t = p - E2 * r0;
    let u = (t * t + z2).sqrt();
    let v = (t * t + (1.0 - E2) * z2).sqrt();
    let z0 = B * B * z / (A * v);
    let h = u * (1.0 - B * B / (A * v));
    [(y).atan2(x), (z + EP2 * z0).atan2(p), h]
}
pub fn offset_ellipsoid_entry([px, py, pz]: Vec3, [lx, ly, lz]: Vec3, height: f64) -> f64 {
    let ia = 1.0 / ((A + height) * (A + height));
    let ib = 1.0 / ((B + height) * (B + height));
    let qa = (lx * lx + ly * ly) * ia + lz * lz * ib;
    let qb = 2.0 * ((px * lx + py * ly) * ia + pz * lz * ib);
    let qc = (px * px + py * py) * ia + pz * pz * ib - 1.0;
    let discriminant = qb * qb - 4.0 * qa * qc;
    let root = if discriminant >= 0.0 {
        discriminant.sqrt()
    } else {
        f64::NAN
    };
    (2.0 * qc) / (-qb + root)
}

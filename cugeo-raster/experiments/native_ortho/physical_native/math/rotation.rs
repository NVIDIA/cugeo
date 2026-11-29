// SPDX-FileCopyrightText: Copyright 2016-2021 The Hipparchus project
// SPDX-FileCopyrightText: Copyright 2001-2016 The Apache Software Foundation
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::{Mat3, Quat, Vec3};
pub const IDENTITY: Quat = [1.0, 0.0, 0.0, 0.0];
pub const I: Vec3 = [1.0, 0.0, 0.0];
pub const J: Vec3 = [0.0, 1.0, 0.0];
pub const K: Vec3 = [0.0, 0.0, 1.0];
pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}
pub fn scale(a: Vec3, s: f64) -> Vec3 {
    a.map(|v| v * s)
}
pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}
pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn unit(a: Vec3) -> Vec3 {
    scale(a, 1.0 / norm(a))
}
pub fn normalize(q: Quat) -> Quat {
    let inverse = 1.0 / ((q[0] * q[0] + q[1] * q[1]) + q[2] * q[2] + q[3] * q[3]).sqrt();
    q.map(|v| v * inverse)
}
pub fn axis_angle(axis: Vec3, angle: f64) -> Quat {
    let half = -0.5 * angle;
    let c = half.sin() / norm(axis);
    [half.cos(), c * axis[0], c * axis[1], c * axis[2]]
}
pub fn revert(q: Quat) -> Quat {
    [-q[0], q[1], q[2], q[3]]
}
pub fn compose(q: Quat, r: Quat) -> Quat {
    let [q0, q1, q2, q3] = q;
    let [r0, r1, r2, r3] = r;
    [
        r0 * q0 - (r1 * q1 + r2 * q2 + r3 * q3),
        r1 * q0 + r0 * q1 + (r2 * q3 - r3 * q2),
        r2 * q0 + r0 * q2 + (r3 * q1 - r1 * q3),
        r3 * q0 + r0 * q3 + (r1 * q2 - r2 * q1),
    ]
}
pub fn apply(q: Quat, u: Vec3) -> Vec3 {
    let [q0, q1, q2, q3] = q;
    let [x, y, z] = u;
    let s = q1 * x + q2 * y + q3 * z;
    [
        2.0 * (q0 * (x * q0 - (q2 * z - q3 * y)) + s * q1) - x,
        2.0 * (q0 * (y * q0 - (q3 * x - q1 * z)) + s * q2) - y,
        2.0 * (q0 * (z * q0 - (q1 * y - q2 * x)) + s * q3) - z,
    ]
}
pub fn matrix(q: Quat) -> Mat3 {
    let [q0, q1, q2, q3] = q;
    [
        [
            2.0 * (q0 * q0 + q1 * q1) - 1.0,
            2.0 * (q1 * q2 + q0 * q3),
            2.0 * (q1 * q3 - q0 * q2),
        ],
        [
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q0 * q0 + q2 * q2) - 1.0,
            2.0 * (q2 * q3 + q0 * q1),
        ],
        [
            2.0 * (q1 * q3 + q0 * q2),
            2.0 * (q2 * q3 - q0 * q1),
            2.0 * (q0 * q0 + q3 * q3) - 1.0,
        ],
    ]
}
pub fn mul(a: Mat3, b: Mat3) -> Mat3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    })
}
pub fn mv(a: Mat3, b: Vec3) -> Vec3 {
    a.map(|r| dot(r, b))
}
pub fn transpose(a: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}
pub fn angle(q: Quat) -> f64 {
    if q[0] < -0.1 || q[0] > 0.1 {
        2.0 * norm([q[1], q[2], q[3]]).min(1.0).asin()
    } else {
        2.0 * q[0].abs().acos()
    }
}
pub fn axis(q: Quat) -> Vec3 {
    let v = [q[1], q[2], q[3]];
    let n = norm(v);
    if n == 0.0 {
        I
    } else {
        scale(v, if q[0] < 0.0 { 1.0 / n } else { -1.0 / n })
    }
}

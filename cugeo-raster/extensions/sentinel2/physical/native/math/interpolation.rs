// SPDX-FileCopyrightText: Copyright 2002-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright 2016-2021 The Hipparchus project
// SPDX-FileCopyrightText: Copyright 2001-2016 The Apache Software Foundation
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::rotation as r;
use super::{error, ErrorKind, Quat, Result, Vec, Vec3};

pub fn derivatives(x: &[f64], y: &[Vec3]) -> [Vec3; 3] {
    let mut c: Vec<_> = y.iter().copied().collect();
    for level in 1..x.len() {
        for k in (level..x.len()).rev() {
            c[k] = std::array::from_fn(|i| (c[k][i] - c[k - 1][i]) / (x[k] - x[k - level]));
        }
    }
    let mut value = c[x.len() - 1];
    let mut first = [0.0; 3];
    let mut second = [0.0; 3];
    for k in (0..x.len() - 1).rev() {
        second = std::array::from_fn(|i| second[i] * (0.0 - x[k]) + 2.0 * first[i]);
        first = std::array::from_fn(|i| first[i] * (0.0 - x[k]) + value[i]);
        value = std::array::from_fn(|i| value[i] * (0.0 - x[k]) + c[k][i]);
    }
    [value, first, second]
}
#[derive(Clone, Copy, Debug)]
pub struct Pv {
    pub position: Vec3,
    pub velocity: Vec3,
    pub acceleration: Vec3,
}
impl Pv {
    pub fn shifted(self, dt: f64) -> Self {
        Self {
            position: std::array::from_fn(|i| {
                self.position[i] + dt * self.velocity[i] + (0.5 * dt * dt) * self.acceleration[i]
            }),
            velocity: std::array::from_fn(|i| self.velocity[i] + dt * self.acceleration[i]),
            acceleration: self.acceleration,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Angular {
    pub rotation: Quat,
    pub rate: Vec3,
    pub acceleration: Vec3,
}
impl Angular {
    pub fn revert(self) -> Self {
        Self {
            rotation: r::revert(self.rotation),
            rate: r::scale(r::apply(r::revert(self.rotation), self.rate), -1.0),
            acceleration: r::scale(r::apply(r::revert(self.rotation), self.acceleration), -1.0),
        }
    }
    pub fn add_offset(self, offset: Self) -> Self {
        let omega = r::apply(self.rotation, offset.rate);
        Self {
            rotation: r::compose(self.rotation, offset.rotation),
            rate: r::add(self.rate, omega),
            acceleration: r::sub(
                r::add(
                    self.acceleration,
                    r::apply(self.rotation, offset.acceleration),
                ),
                r::cross(self.rate, omega),
            ),
        }
    }
    pub fn shifted(self, dt: f64) -> Self {
        fn about(axis: Vec3, angle: f64, norm: f64) -> Quat {
            if norm == 0.0 {
                r::IDENTITY
            } else {
                let half = 0.5 * angle;
                let c = half.sin() / norm;
                [half.cos(), c * axis[0], c * axis[1], c * axis[2]]
            }
        }
        let rate = r::norm(self.rate);
        let linear = Self {
            rotation: r::compose(about(self.rate, rate * dt, rate), self.rotation),
            rate: self.rate,
            acceleration: [0.0; 3],
        };
        let acc = r::norm(self.acceleration);
        if acc == 0.0 {
            linear
        } else {
            Self {
                rotation: about(self.acceleration, 0.5 * acc * dt * dt, acc),
                rate: r::scale(self.acceleration, dt),
                acceleration: self.acceleration,
            }
            .add_offset(linear)
        }
    }
    pub fn from_rodrigues(v: [Vec3; 3]) -> Self {
        let [r0, r1, r2] = v;
        let opq0 = 2.0 / (1.0 + r::dot(r0, r0));
        let q0 = opq0 - 1.0;
        let [q1, q2, q3] = r::scale(r0, opq0);
        let opq02 = opq0 * opq0;
        let q0d = -opq02 * r::dot(r0, r1);
        let q1d = opq0 * r1[0] + r0[0] * q0d;
        let q2d = opq0 * r1[1] + r0[1] * q0d;
        let q3d = opq0 * r1[2] + r0[2] * q0d;
        let ox = 2.0 * (-q1 * q0d + q0 * q1d + q3 * q2d - q2 * q3d);
        let oy = 2.0 * (-q2 * q0d - q3 * q1d + q0 * q2d + q1 * q3d);
        let oz = 2.0 * (-q3 * q0d + q2 * q1d - q1 * q2d + q0 * q3d);
        let q0dd = (1.0 - q0) / opq0 * q0d * q0d
            - opq02 * r::dot(r0, r2)
            - (q1d * q1d + q2d * q2d + q3d * q3d);
        let q1dd = opq0 * r2[0] + 2.0 * r1[0] * q0d + r0[0] * q0dd;
        let q2dd = opq0 * r2[1] + 2.0 * r1[1] * q0d + r0[1] * q0dd;
        let q3dd = opq0 * r2[2] + 2.0 * r1[2] * q0d + r0[2] * q0dd;
        Self {
            rotation: [q0, q1, q2, q3],
            rate: [ox, oy, oz],
            acceleration: [
                2.0 * (-q1 * q0dd + q0 * q1dd + q3 * q2dd - q2 * q3dd),
                2.0 * (-q2 * q0dd - q3 * q1dd + q0 * q2dd + q1 * q3dd),
                2.0 * (-q3 * q0dd + q2 * q1dd - q1 * q2dd + q0 * q3dd),
            ],
        }
    }
}
pub fn estimate_rate(start: Quat, end: Quat, dt: f64) -> Vec3 {
    let evolution = r::compose(start, r::revert(end));
    r::scale(r::axis(evolution), r::angle(evolution) / dt)
}
pub fn attitude(rotations: &[Quat], dt: &[f64]) -> Result<Angular> {
    let size = dt.len();
    if size < 2 || rotations.len() != size {
        return Err(error(
            ErrorKind::InvalidInput,
            "attitude interpolation needs at least two samples",
        ));
    }
    let epsilon = 2.0 * std::f64::consts::PI / size as f64;
    let threshold = (-(1.0 - 1.0e-4_f64)).min(-(epsilon / 4.0).cos());
    let mut mean = [0.0; 3];
    for k in 0..size - 1 {
        mean = r::add(
            mean,
            estimate_rate(rotations[k], rotations[k + 1], dt[k + 1] - dt[k]),
        );
    }
    mean = r::scale(mean, 1.0 / (size - 1) as f64);
    let mut offset = Angular {
        rotation: r::IDENTITY,
        rate: mean,
        acceleration: [0.0; 3],
    };
    for _ in 0..size + 2 {
        let mut previous = r::IDENTITY;
        let mut sign = 1.0;
        let mut restart = false;
        let mut rod = Vec::with_capacity(size);
        for k in 0..size {
            let sample = Angular {
                rotation: rotations[k],
                rate: [0.0; 3],
                acceleration: [0.0; 3],
            };
            let current = sample.add_offset(offset.shifted(dt[k]).revert()).rotation;
            let dot = current[0] * previous[0]
                + current[1] * previous[1]
                + current[2] * previous[2]
                + current[3] * previous[3];
            sign = 1.0_f64.copysign(dot * sign);
            previous = current;
            restart |= current[0] * sign < threshold;
            let q = current.map(|v| v * sign);
            let inv = 1.0 / (1.0 + q[0]);
            rod.push([inv * q[1], inv * q[2], inv * q[3]]);
        }
        if !restart {
            return Ok(Angular::from_rodrigues(derivatives(dt, &rod)).add_offset(offset));
        }
        offset = offset.add_offset(Angular {
            rotation: r::axis_angle(r::I, epsilon),
            rate: [0.0; 3],
            acceleration: [0.0; 3],
        });
    }
    Err(error(
        ErrorKind::Arithmetic,
        "attitude interpolation did not converge",
    ))
}
#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub cartesian: Pv,
    pub angular: Angular,
}
impl Transform {
    pub fn compose(first: Self, second: Self) -> Self {
        let Pv {
            position: p1,
            velocity: v1,
            acceleration: a1,
        } = first.cartesian;
        let Pv {
            position: p2,
            velocity: v2,
            acceleration: a2,
        } = second.cartesian;
        let Angular {
            rotation: r1,
            rate: o1,
            acceleration: o1d,
        } = first.angular;
        let Angular {
            rotation: r2,
            rate: o2,
            acceleration: o2d,
        } = second.angular;
        let inv = r::revert(r1);
        let translation = r::add(p1, r::apply(inv, p2));
        let velocity = r::add(v1, r::apply(inv, r::add(v2, r::cross(o1, p2))));
        let cc = r::cross(o1, r::cross(o1, p2));
        let cv = r::cross(o1, v2);
        let cd = r::cross(o1d, p2);
        let acceleration = r::add(
            a1,
            r::apply(inv, r::add(r::add(r::add(a2, r::scale(cv, 2.0)), cc), cd)),
        );
        let r2o1 = r::apply(r2, o1);
        Self {
            cartesian: Pv {
                position: translation,
                velocity,
                acceleration,
            },
            angular: Angular {
                rotation: r::compose(r2, r1),
                rate: r::add(o2, r2o1),
                acceleration: r::sub(r::add(o2d, r::apply(r2, o1d)), r::cross(o2, r2o1)),
            },
        }
    }
    pub fn shifted(self, dt: f64) -> Self {
        Self {
            cartesian: self.cartesian.shifted(dt),
            angular: self.angular.shifted(dt),
        }
    }
    pub fn position(self) -> Vec3 {
        r::apply(self.angular.rotation, self.cartesian.position)
    }
}
pub fn spacecraft_to_inertial(pv: Pv, attitude: Angular) -> Transform {
    let zeros = [0.0; 3];
    Transform::compose(
        Transform {
            cartesian: Pv {
                position: zeros,
                velocity: zeros,
                acceleration: zeros,
            },
            angular: attitude.revert(),
        },
        Transform {
            cartesian: pv,
            angular: Angular {
                rotation: r::IDENTITY,
                rate: zeros,
                acceleration: zeros,
            },
        },
    )
}

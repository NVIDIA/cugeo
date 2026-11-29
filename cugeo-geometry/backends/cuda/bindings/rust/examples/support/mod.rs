// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_cuda::{GeometryIdentity, HostGeometry};
pub struct Fixture {
    pub points: Vec<f64>,
    pub point_states: Vec<u8>,
    pub point_dimensions: Vec<u8>,
    pub regions: Vec<f64>,
}
impl Fixture {
    pub fn new() -> Self {
        let mut points = Vec::new();
        for (x, y) in [(1., 1.), (0., 0.), (3., 3.), (0., 0.), (0., 0.)] {
            points.extend([x, y, 0., 0.]);
        }
        let mut regions = Vec::new();
        for _ in 0..2 {
            for (x, y) in [(0., 0.), (2., 0.), (2., 2.), (0., 2.), (0., 0.)] {
                regions.extend([x, y, 0., 0.]);
            }
        }
        Self {
            points,
            point_states: vec![2, 2, 2, 0, 1],
            point_dimensions: vec![0; 5],
            regions,
        }
    }
    pub fn points(&self) -> HostGeometry<'_> {
        HostGeometry::Points {
            coordinates: &self.points,
            states: &self.point_states,
            dimensions: &self.point_dimensions,
            identity: identity(1),
        }
    }
    pub fn regions(&self) -> HostGeometry<'_> {
        HostGeometry::Regions {
            coordinates: &self.regions,
            states: &[2, 2],
            dimensions: &[0, 0],
            families: &[3, 3],
            row_parts: &[0, 1, 2],
            part_rings: &[0, 1, 2],
            ring_coordinates: &[0, 5, 10],
            identity: identity(2),
        }
    }
}
pub fn identity(version: u64) -> GeometryIdentity {
    GeometryIdentity {
        hi: 1,
        lo: version,
        assurance_hi: 1,
        assurance_lo: version,
        assurance: 1,
        srid: 0,
        srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
    }
}

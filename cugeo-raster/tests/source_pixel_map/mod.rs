// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub struct Case {
    pub name: &'static str,
    pub dtype: u32,
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    pub origin: (usize, usize),
    pub bilinear: bool,
    pub nodata: Option<f64>,
    pub empty: bool,
    pub mask: &'static [u8],
    pub source: &'static [u8],
    pub x: &'static [u64],
    pub y: &'static [u64],
    pub map_status: &'static [u8],
    pub pixels: &'static [u64],
    pub status: &'static [u8],
    pub bounds: &'static [u64],
}

pub const CASES: &[Case] = include!("../data/source_pixel_map/cases.rs");

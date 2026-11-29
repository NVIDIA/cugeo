// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::memory::{RasterSample, RasterView, RasterViewMut};
use cugeo_raster::{
    DataType, PreparedLayoutCopyHost, PreparedLayoutCopyOptions, PreparedLayoutCopyPolicy,
};
use std::hint::black_box;
use std::time::Instant;

trait ProbeSample: RasterSample + Copy + Default + PartialEq + std::fmt::Debug {
    fn from_index(index: usize) -> Self;
}

impl ProbeSample for u8 {
    fn from_index(index: usize) -> Self {
        index.wrapping_mul(37).wrapping_add(11) as Self
    }
}

impl ProbeSample for u16 {
    fn from_index(index: usize) -> Self {
        index.wrapping_mul(977).wrapping_add(19) as Self
    }
}

impl ProbeSample for f32 {
    fn from_index(index: usize) -> Self {
        (index % 65_521) as Self * 0.25 - 1000.0
    }
}

fn options(policy: PreparedLayoutCopyPolicy, workers: usize) -> PreparedLayoutCopyOptions {
    PreparedLayoutCopyOptions::new(policy, workers, 0, 64 * 1024 * 1024).unwrap()
}

fn views<'a, T: RasterSample>(
    direction: &str,
    source: &'a [T],
    destination: &'a mut [T],
    width: usize,
    height: usize,
    bands: usize,
) -> (RasterView<'a>, RasterViewMut<'a>) {
    match direction {
        "bip-to-bsq" => (
            RasterView::bip(source, width, height, bands).unwrap(),
            RasterViewMut::bsq(destination, width, height, bands).unwrap(),
        ),
        "bsq-to-bip" => (
            RasterView::bsq(source, width, height, bands).unwrap(),
            RasterViewMut::bip(destination, width, height, bands).unwrap(),
        ),
        _ => unreachable!(),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn run_typed<T: ProbeSample>(
    dtype: DataType,
    width: usize,
    bands: usize,
    direction: &str,
    workers: usize,
    repetitions: usize,
) {
    let height = width;
    let source: Vec<T> = (0..width * height * bands).map(T::from_index).collect();
    let mut destination = vec![T::default(); source.len()];
    let policy = if workers == 1 {
        PreparedLayoutCopyPolicy::Serial
    } else {
        PreparedLayoutCopyPolicy::RequireThreaded
    };
    let plan = {
        let (source_view, destination_view) =
            views(direction, &source, &mut destination, width, height, bands);
        PreparedLayoutCopyHost::new(&source_view, &destination_view, options(policy, workers))
            .unwrap()
    };
    for _ in 0..3 {
        let (source_view, destination_view) =
            views(direction, &source, &mut destination, width, height, bands);
        black_box(plan.execute(source_view, destination_view).unwrap());
    }
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let bip = (row * width + column) * bands + band;
                let bsq = band * width * height + row * width + column;
                let (source_index, destination_index) = if direction == "bip-to-bsq" {
                    (bip, bsq)
                } else {
                    (bsq, bip)
                };
                assert_eq!(destination[destination_index], source[source_index]);
            }
        }
    }
    let mut elapsed_ms = Vec::with_capacity(repetitions);
    for _ in 0..repetitions {
        let (source_view, destination_view) =
            views(direction, &source, &mut destination, width, height, bands);
        let started = Instant::now();
        black_box(plan.execute(source_view, destination_view).unwrap());
        elapsed_ms.push(started.elapsed().as_secs_f64() * 1e3);
    }
    let median_ms = median(elapsed_ms);
    let gib = (source.len() * std::mem::size_of::<T>()) as f64 / 2f64.powi(30);
    let memory = plan.memory_info();
    println!(
        "{dtype:?},{width},{bands},{direction},{workers},{median_ms:.6},{:.3},{},{}",
        gib / (median_ms / 1e3),
        memory.total_retained_host_requested_bytes(),
        memory.retained_heap_allocation_count(),
    );
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let bip = (row * width + column) * bands + band;
                let bsq = band * width * height + row * width + column;
                let (source_index, destination_index) = if direction == "bip-to-bsq" {
                    (bip, bsq)
                } else {
                    (bsq, bip)
                };
                assert_eq!(destination[destination_index], source[source_index]);
            }
        }
    }
}

fn run(dtype: DataType, width: usize, bands: usize, direction: &str, workers: usize) {
    match dtype {
        DataType::U8 => run_typed::<u8>(dtype, width, bands, direction, workers, 9),
        DataType::U16 => run_typed::<u16>(dtype, width, bands, direction, workers, 9),
        DataType::F32 => run_typed::<f32>(dtype, width, bands, direction, workers, 9),
    }
}

fn main() {
    println!("dtype,width,bands,direction,workers,median_ms,gib_s,retained_requested_bytes,heap_allocations");
    for width in [2048, 4096] {
        for dtype in [DataType::U8, DataType::U16, DataType::F32] {
            for bands in [3, 4, 5, 8] {
                for direction in ["bip-to-bsq", "bsq-to-bip"] {
                    for workers in [1, 2, 4, 8] {
                        run(dtype, width, bands, direction, workers);
                    }
                }
            }
        }
    }
}

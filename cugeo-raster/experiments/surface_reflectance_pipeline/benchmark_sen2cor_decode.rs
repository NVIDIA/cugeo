// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-demand production Sen2Cor decoder timing over already captured bytes.
//! Link against an exact-source release rlib; file I/O and output checks are
//! outside batch timing. Decode, allocation and destruction are inside it.

use cugeo_raster::extensions::sentinel2::surface_reflectance::{Sen2CorLut, LATTICE_FLOATS};
use std::{env, error::Error, hint::black_box, time::Instant};

fn fingerprint(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf29ce484222325, |hash, value| {
        (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100000001b3)
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 7 {
        return Err("Expected PATH BAND_INDEX RESOLUTION BATCHES ITERATIONS WARMUP".into());
    }
    let raw = std::fs::read(&args[1])?;
    let band: u32 = args[2].parse()?;
    let resolution: u32 = args[3].parse()?;
    let batches: usize = args[4].parse()?;
    let iterations: usize = args[5].parse()?;
    let warmup: usize = args[6].parse()?;
    if batches == 0 || iterations == 0 {
        return Err("Nonempty decoder batches are required".into());
    }
    let check = Sen2CorLut::from_bytes(&raw, band, resolution)?;
    assert_eq!(check.values().len(), LATTICE_FLOATS);
    assert!(check.values().iter().all(|v| v.is_finite()));
    let expected = fingerprint(check.values());
    let endpoints = [check.values()[0], check.values()[LATTICE_FLOATS - 1]];
    drop(check);
    for _ in 0..warmup {
        black_box(Sen2CorLut::from_bytes(black_box(&raw), band, resolution)?);
    }
    let mut timings = Vec::with_capacity(batches);
    let mut observed = 0.0_f64;
    for _ in 0..batches {
        let start = Instant::now();
        for _ in 0..iterations {
            let decoded =
                Sen2CorLut::from_bytes(black_box(&raw), black_box(band), black_box(resolution))?;
            let values = black_box(decoded.values());
            observed += f64::from(values[0]) + f64::from(values[LATTICE_FLOATS - 1]);
            black_box(decoded);
        }
        timings.push(start.elapsed().as_nanos());
    }
    let after = Sen2CorLut::from_bytes(&raw, band, resolution)?;
    assert_eq!(fingerprint(after.values()), expected);
    let expected_sum =
        (f64::from(endpoints[0]) + f64::from(endpoints[1])) * (batches * iterations) as f64;
    assert!((observed - expected_sum).abs() <= expected_sum.abs() * 1e-10 + 1e-10);
    println!(
        "{{\"raw_bytes\":{},\"lattice_floats\":{},\"fingerprint\":\"{:016x}\",\"observed\":{},\"warmup\":{},\"iterations_per_batch\":{},\"batch_ns\":{:?}}}",
        raw.len(), LATTICE_FLOATS, expected, observed, warmup, iterations, timings
    );
    Ok(())
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;
use cugeo_geometry_cuda::{Client, ContextOptions, OperandOrder, PointRegionOperation, Provider};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: direct /installed/lib/libcugeo_geometry_cuda.so")?;
    // SAFETY: this demonstration explicitly loads the caller-selected trusted SDK.
    let client = unsafe { Client::load(path, Provider::CudaCpp) }?;
    let context = client.context(ContextOptions::default())?;
    let fixture = support::Fixture::new();
    let points = context.upload(&fixture.points())?;
    let regions = context.upload(&fixture.regions())?;
    let (index, _) = context.prepare(&regions, &[7, 0], &[1, 0], (1, 1))?;
    let result = context.grouped_predicate_counts(
        &points,
        &index,
        PointRegionOperation::Intersects,
        OperandOrder::PointRegion,
    )?;
    let pairs = context.intersects_pairs(&points, &regions, &[0, 1, 1, 0, 0])?;
    assert_eq!(
        pairs.copy_booleans(1024)?,
        vec![Some(true), Some(true), Some(false), None, Some(false)]
    );
    let mut rows = result.copy_counts(1024)?;
    rows.sort();
    assert_eq!(rows, vec![(None, 2), (Some(7), 2)]);
    println!(
        "Executed installed Rust SDK pair/count assertions; provider={}, qualification={}",
        client.build_info().provider,
        client.build_info().qualification
    );
    Ok(())
}

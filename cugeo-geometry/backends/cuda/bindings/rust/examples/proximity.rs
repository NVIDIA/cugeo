// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;
use cugeo_geometry_cuda::{
    Client, ContextOptions, CursorState, LogicalPairing, OperandOrder, Provider, Radius,
    ScalarRadius,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: proximity /installed/lib/libcugeo_geometry_cuda.so")?;
    // SAFETY: explicitly selected trusted installed C ABI provider.
    let client = unsafe { Client::load(path, Provider::CudaCpp) }?;
    let ctx = client.context(ContextOptions::default())?;
    let fixture = support::Fixture::new();
    let points = ctx.upload(&fixture.points())?;
    let regions = ctx.upload(&fixture.regions())?;
    let job = ctx.dwithin_pairs_submit(
        &points,
        &regions,
        LogicalPairing::Indexed {
            left: &[2, 0, 3],
            right: &[0, 1, 1],
        },
        Radius::PerPair {
            values: &[2., 0., -1.],
            validity: &[1, 1, 1],
        },
    )?;
    let (index, _) = ctx.prepare(&regions, &[7, 0], &[1, 0], (10, 11))?;
    let (mut cursor, _) = ctx.dwithin_pair_cursor(
        &points,
        &index,
        OperandOrder::RegionPoint,
        0..2,
        ScalarRadius::new(Some(-0.)),
    )?;
    drop(points);
    drop(regions);
    drop(index);
    drop(ctx);
    drop(fixture);
    assert!(job.wait(None)?);
    assert_eq!(
        job.result()?.copy_booleans(1024)?,
        vec![Some(true), Some(true), None]
    );
    let mut rows = 0;
    while cursor.state()? != CursorState::Done {
        rows += cursor.next(1)?.copy_pairs(1024)?.left.len();
    }
    assert_eq!(rows, 4);
    println!(
        "Executed installed DWithin pairing/cursor assertions; provider={}, qualification={}",
        client.build_info().provider,
        client.build_info().qualification
    );
    Ok(())
}

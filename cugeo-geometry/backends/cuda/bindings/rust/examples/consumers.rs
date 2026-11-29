// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;
use cugeo_geometry_cuda::{
    Client, Consumer, ContextOptions, CursorState, OperandOrder, PointRegionOperation,
    PreparedQuery, Provider,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: consumers /installed/lib/libcugeo_geometry_cuda.so")?;
    // This example intentionally loads a trusted, explicitly selected candidate.
    let client = unsafe { Client::load(path, Provider::CudaCpp) }?;
    let context = client.context(ContextOptions::default())?;
    let fixture = support::Fixture::new();
    let points = context.upload(&fixture.points())?;
    let regions = context.upload(&fixture.regions())?;
    let (index, _) = context.prepare(&regions, &[7, 7], &[1, 1], (80, 1))?;
    let query = PreparedQuery {
        operation: PointRegionOperation::Intersects,
        operand_order: OperandOrder::PointRegion,
        consumer: Consumer::NotExists,
        left: 0..5,
    };
    let job = context.execute_prepared_submit(&points, &index, &query)?;
    job.wait(None)?;
    let unmatched = job.result()?.copy_selection(1024)?;
    assert_eq!(unmatched, vec![2, 3, 4]);
    let (mut cursor, _) = context.pair_cursor(
        &points,
        &index,
        PointRegionOperation::Intersects,
        OperandOrder::PointRegion,
        0..5,
    )?;
    drop(points);
    drop(regions);
    drop(index);
    drop(context);
    drop(client);
    let mut pairs = Vec::new();
    while cursor.state()? != CursorState::Done {
        let batch = cursor.next(1)?;
        let rows = batch.copy_pairs(1024)?;
        pairs.extend(rows.left.into_iter().zip(rows.right));
        // Empty ACTIVE is continuation. Only state DONE completes the pair bag.
    }
    pairs.sort_unstable();
    assert_eq!(pairs, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
    println!("candidate-only selection={unmatched:?} complete_pairs={pairs:?}");
    Ok(())
}

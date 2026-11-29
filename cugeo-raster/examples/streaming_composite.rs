// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::{
    AccumulationPrecision, CompositeCandidate, CompositeOutputMut, CompositePixelStatus,
    CompositePlan, CompositePolicy, CompositeTile, DataType, GridSchema, OutputPrecision,
    OutputProducts, Provenance, RasterSchema, Reducer,
};

fn main() -> cugeo_raster::Result<()> {
    let reducer = Reducer::mean(
        1,
        DataType::U16,
        0.0,
        AccumulationPrecision::CheckedU64,
        OutputPrecision::F64,
    )?;
    let plan = CompositePlan::new(
        GridSchema::new(2, 1, 1, DataType::U16, [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], None)?,
        RasterSchema::new(1, DataType::U16)?,
        reducer,
        CompositePolicy::default(),
        OutputProducts::default(),
    )?;

    let tile = CompositeTile::new(0, 0, 2, 1);
    let mut session = plan.begin_host(tile)?;
    session.accumulate(&CompositeCandidate::new(
        &[2.0, 4.0],
        Provenance::new(10, 100, 0),
    ))?;
    session.accumulate(&CompositeCandidate::new(
        &[6.0, 8.0],
        Provenance::new(20, 200, 1),
    ))?;

    let mut values = [0.0; 2];
    let mut validity = [0_u8; 1];
    let mut status = [CompositePixelStatus::NoObservations; 2];
    let mut count = [0_u64; 2];
    let mut output = CompositeOutputMut::new_with_composite_status(
        &mut values,
        &mut validity,
        &mut status,
        &mut count,
    );
    let receipt = session.finalize(&mut output)?;

    assert_eq!(values, [4.0, 6.0]);
    assert_eq!(validity[0] & 0b11, 0b11);
    assert_eq!(status, [CompositePixelStatus::Valid; 2]);
    assert_eq!(count, [2, 2]);
    assert_eq!(receipt.output_valid_pixels, 2);
    Ok(())
}

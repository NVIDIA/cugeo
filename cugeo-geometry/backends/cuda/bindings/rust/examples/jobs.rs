// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run with an explicitly selected trusted installed library path.
mod support;
use cugeo_geometry_cuda::{Client, ContextOptions, Provider};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: jobs <trusted-installed-library>")?;
    // SAFETY: this example's caller explicitly selects trusted native code.
    let client = unsafe { Client::load(path, Provider::CudaCpp) }?;
    let context = client.context(ContextOptions::default())?;
    let fixture = support::Fixture::new();
    let points = context.upload(&fixture.points())?;
    let regions = context.upload(&fixture.regions())?;
    let job = context.intersects_pairs_submit(&points, &regions, &[0, 1, 1, u64::MAX, 0])?;
    drop(points);
    drop(regions);
    drop(context);
    drop(client);
    job.wait(None)?;
    let result = job.result()?;
    drop(job);
    assert_eq!(
        result.copy_booleans(1024)?,
        vec![Some(true), Some(true), Some(false), None, Some(false)]
    );
    println!("Owned job and result survive parent release; installed build remains a candidate.");
    Ok(())
}

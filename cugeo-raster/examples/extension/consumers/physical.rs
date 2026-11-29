// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use cugeo_raster::extensions::sentinel2::physical::{GridSpec, PhysicalModel};
use cugeo_raster::Error;
use std::ffi::c_void;
use std::ptr;
#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGet(device: *mut i32, ordinal: i32) -> i32;
    fn cuDevicePrimaryCtxRetain(context: *mut *mut c_void, device: i32) -> i32;
    fn cuCtxSetCurrent(context: *mut c_void) -> i32;
    fn cuDevicePrimaryCtxRelease_v2(device: i32) -> i32;
    fn cuMemcpyDtoH_v2(destination: *mut c_void, source: u64, bytes: usize) -> i32;
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 10);
    let result = PhysicalModel::prepare(&args[1]);
    if args[9] == "missing" {
        assert!(matches!(result, Err(Error::Unsupported(_))));
        std::fs::write(&args[8], "{\"language\":\"rust\",\"unsupported\":true}\n")?;
        return Ok(());
    }
    assert_eq!(args[9], "produce");
    let model = result?;
    let inspection = model.inspect().to_owned();
    assert!(!inspection.is_empty());
    let spec = GridSpec { band: args[2].parse()?, granule: args[3].parse()?, shape: [2, 2],
        offsets: [args[4].parse()?, args[5].parse()?], steps: [args[6].parse()?, args[7].parse()?] };
    let prefix = std::env::var("CUGEO_RASTER_PREFIX")?;
    let maps = std::fs::read_to_string("/proc/self/maps")?;
    let providers: Vec<_> = maps.lines().filter(|s| s.contains("/libcugeo_proj.so")).collect();
    assert!(!providers.is_empty() && providers.iter().all(|s| s.contains(&prefix)));
    let mut device = 0;
    let mut context = ptr::null_mut();
    unsafe {
        assert_eq!(cuInit(0), 0);
        assert_eq!(cuDeviceGet(&mut device, 0), 0);
        assert_eq!(cuDevicePrimaryCtxRetain(&mut context, device), 0);
        assert_eq!(cuCtxSetCurrent(context), 0);
    }
    let invalid = GridSpec { shape: [2, 0], ..spec };
    assert!(matches!(model.prepare_grid_cuda(invalid, context as usize, 0), Err(Error::InvalidArgument(_))));
    let grid = model.prepare_grid_cuda(spec, context as usize, 0)?;
    drop(model);
    grid.enqueue()?; grid.wait()?;
    assert!(grid.query()?);
    assert_eq!(grid.shape(), [2, 2]);
    assert!(grid.source_shape().iter().all(|n| *n > 0));
    let registration = grid.registration()?;
    assert_eq!(registration.offsets(), spec.offsets);
    assert_eq!(registration.steps(), spec.steps);
    let pointers = grid.fields()?;
    let mut values = [[0.0_f64; 4]; 3];
    let mut status = [255_u8; 4];
    unsafe {
        for (row, pointer) in values.iter_mut().zip(pointers) {
            assert_eq!(cuMemcpyDtoH_v2(row.as_mut_ptr().cast(), pointer as u64, 32), 0);
            assert!(row.iter().all(|v| v.is_finite()));
        }
        assert_eq!(cuMemcpyDtoH_v2(status.as_mut_ptr().cast(), grid.status()? as u64, 4), 0);
    }
    grid.close()?; grid.close()?; drop(grid);
    unsafe {
        assert_eq!(cuCtxSetCurrent(ptr::null_mut()), 0);
        assert_eq!(cuDevicePrimaryCtxRelease_v2(device), 0);
    }
    std::fs::write(&args[8], format!("{{\"language\":\"rust\",\"inspection\":{},\"shape\":[2,2],\"values\":{:?},\"status\":{:?},\"model_closed_before_readback\":true,\"invalid_grid_code\":1,\"offsets\":{:?},\"steps\":{:?}}}\n", inspection, values, status, registration.offsets(), registration.steps()))?;
    Ok(())
}

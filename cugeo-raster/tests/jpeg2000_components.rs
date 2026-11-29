// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "nvjpeg2k")]

use cugeo_raster::memory::Residency;
use cugeo_raster::{
    DataType, Error, Jpeg2000BackendPolicy, Jpeg2000PrepareOptions, Jpeg2000RejectionReason,
    Jpeg2000ScratchLimit, Jpeg2000Selection, Jpeg2000Source, RasterViewMut,
};
use std::ffi::{c_int, c_void};

extern "C" {
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaMemsetAsync(
        pointer: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
}

// On demand via tools/test-jpeg2000-direct.sh; exact GDAL samples, no runtime oracle.
#[test]
#[ignore = "requires admitted CUDA/nvJPEG2000 execution"]
fn full_component_population_matches_gdal_in_caller_owned_rows() {
    unsafe {
        assert_eq!(cudaSetDevice(0), 0);
        let mut context = std::ptr::null_mut();
        let mut stream = std::ptr::null_mut();
        assert_eq!(cuCtxGetCurrent(&mut context), 0);
        assert_eq!(cudaStreamCreateWithFlags(&mut stream, 1), 0);
        let old = std::env::var("CUGEO_RASTER_COMPONENTS_OLD_SDK").as_deref() == Ok("1");
        let mut compared = 0;
        let mut multicomponent_compared = 0;
        let mut refused = 0;
        for entry in std::fs::read_dir("tests/data/jpeg2000_components").unwrap() {
            let path = entry.unwrap().path();
            if !matches!(
                path.extension().and_then(|value| value.to_str()),
                Some("jp2" | "j2k")
            ) {
                continue;
            }
            let source = Jpeg2000Source::open(&path).unwrap();
            let info = source.info().clone();
            let expected = std::fs::read(path.with_extension("oracle.bip")).unwrap();
            assert_eq!(expected.len(), info.width * info.height * info.components);
            assert_eq!(info.dtype, DataType::U8);
            if info.precision == 1 {
                assert!(expected.iter().all(|value| *value <= 1));
            }
            let options = Jpeg2000PrepareOptions::new(
                context as usize,
                stream as usize,
                Jpeg2000BackendPolicy::DirectNvJpeg2000,
                1 << 20,
                Jpeg2000ScratchLimit::Unknown,
                Jpeg2000ScratchLimit::Unknown,
            )
            .unwrap();
            let preparation = source.prepare_device(options, None);
            if old && info.components == 9 {
                assert!(matches!(
                    preparation,
                    Err(Error::Jpeg2000Rejected {
                        reason: Jpeg2000RejectionReason::BackendRejected,
                        ..
                    })
                ));
                refused += 1;
                continue;
            }
            let mut prepared = preparation.unwrap();
            drop(source);
            for padding in [0, 13] {
                let row = info.width * info.components + padding;
                let mut output = std::ptr::null_mut();
                assert_eq!(cudaMalloc(&mut output, row * info.height), 0);
                for _ in 0..2 {
                    assert_eq!(cudaMemsetAsync(output, 0xa5, row * info.height, stream), 0);
                    let mut destination = RasterViewMut::from_raw(
                        output.cast(),
                        row * info.height,
                        info.width,
                        info.height,
                        info.components,
                        row,
                        info.components,
                        1,
                        DataType::U8,
                        Residency::CudaDevice,
                    )
                    .unwrap();
                    let selection = Jpeg2000Selection::new(prepared.image(), 0, None).unwrap();
                    let cugeo_raster::Jpeg2000Submission::Submitted(mut execution) = prepared
                        .enqueue(selection, &mut destination, stream as usize)
                        .unwrap()
                    else {
                        panic!("idle pool is busy")
                    };
                    let _ = execution.query().unwrap();
                    execution.wait().unwrap();
                    assert!(!execution.receipt().fallback);
                    execution.close().unwrap();
                    let mut actual = vec![0; row * info.height];
                    assert_eq!(
                        cudaMemcpyAsync(
                            actual.as_mut_ptr().cast(),
                            output,
                            actual.len(),
                            2,
                            stream
                        ),
                        0
                    );
                    assert_eq!(cudaStreamSynchronize(stream), 0);
                    for (y, values) in actual.chunks_exact(row).enumerate() {
                        let width = info.width * info.components;
                        assert_eq!(
                            &values[..width],
                            &expected[y * width..(y + 1) * width],
                            "{path:?} row {y}"
                        );
                        assert!(values[width..].iter().all(|value| *value == 0xa5));
                        compared += width;
                        if info.components > 4 {
                            multicomponent_compared += width;
                        }
                    }
                }
                assert_eq!(cudaFree(output), 0);
            }
            prepared.close().unwrap();
        }
        assert!(compared > 0);
        if old {
            assert!(refused > 0);
        } else {
            assert!(multicomponent_compared > 0);
        }
        assert_eq!(cudaStreamDestroy(stream), 0);
        println!("exact Rust samples={compared}, typed unsupported sources={refused}");
    }
}

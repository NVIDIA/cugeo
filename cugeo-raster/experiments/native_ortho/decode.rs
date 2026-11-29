// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda::test_runtime::{check_runtime, DeviceBuffer, Stream};
use crate::{
    DataType, Jpeg2000BackendPolicy, Jpeg2000DestinationSpec, Jpeg2000PrepareOptions,
    Jpeg2000ScratchLimit, Jpeg2000Selection, Jpeg2000Source, Jpeg2000Submission,
};
use std::{
    ffi::{c_char, c_int, c_void, CString},
    path::Path,
};

#[link(name = "dl")]
extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

pub(super) fn decode(
    path: &Path,
    destination: &DeviceBuffer,
    expected: Option<&[u8]>,
    width: usize,
    height: usize,
    context: usize,
    stream: &Stream,
) {
    let start = std::time::Instant::now();
    let source = Jpeg2000Source::open(path).unwrap();
    let options = Jpeg2000PrepareOptions::new(
        context,
        stream.raw(),
        Jpeg2000BackendPolicy::DirectNvJpeg2000,
        128 * 1024 * 1024,
        Jpeg2000ScratchLimit::Unknown,
        Jpeg2000ScratchLimit::Unknown,
    )
    .unwrap();
    let mut prepared = source.prepare_device(options, None).unwrap();
    assert_eq!(
        (
            prepared.image().width(),
            prepared.image().height(),
            prepared.image().components()
        ),
        (width, height, 1)
    );
    let decoded = DeviceBuffer::new(width * height * 2);
    let selection = Jpeg2000Selection::new(prepared.image(), 0, None).unwrap();
    let specification = Jpeg2000DestinationSpec::new(
        width,
        height,
        1,
        DataType::U16,
        width * 2,
        2,
        2,
        decoded.bytes,
    )
    .unwrap();
    let submitted = unsafe {
        prepared.enqueue_raw(
            selection,
            specification,
            decoded.pointer.cast(),
            stream.raw(),
        )
    }
    .unwrap();
    let Jpeg2000Submission::Submitted(mut execution) = submitted else {
        panic!("fresh decoder unexpectedly busy")
    };
    execution.wait().unwrap();
    eprintln!(
        "NATIVE_DECODE prepare={:?} execution={:?}",
        prepared.receipt(),
        execution.receipt()
    );
    execution.close().unwrap();
    drop(execution);
    prepared.close().unwrap();
    let library = CString::new(std::env::var("CUGEO_FULL_CAST_LIBRARY").unwrap()).unwrap();
    let handle = unsafe { dlopen(library.as_ptr(), 2) };
    assert!(!handle.is_null(), "load local exact cast library");
    let symbol = CString::new("cugeo_local_ortho_cast").unwrap();
    let address = unsafe { dlsym(handle, symbol.as_ptr()) };
    assert!(!address.is_null(), "resolve local exact cast kernel");
    type Cast = unsafe extern "C" fn(*const u16, *mut f32, usize, *mut c_void) -> c_int;
    let cast: Cast = unsafe { std::mem::transmute(address) };
    check_runtime(
        unsafe {
            cast(
                decoded.pointer.cast(),
                destination.pointer.cast(),
                width * height,
                stream.as_ptr(),
            )
        },
        "native DN cast",
    );
    stream.synchronize();
    if let Some(expected) = expected {
        assert_eq!(
            destination.to_bytes(),
            expected,
            "full native JP2 decode/cast agrees with external fixture decode"
        );
    }
    assert_eq!(unsafe { dlclose(handle) }, 0);
    eprintln!(
        "NATIVE_DECODE full_pixels={} verified={} decode_cast_seconds={}",
        width * height,
        expected.is_some(),
        start.elapsed().as_secs_f64()
    );
}

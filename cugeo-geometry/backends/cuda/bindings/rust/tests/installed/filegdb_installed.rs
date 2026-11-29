// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda::Buffers;
use cugeo_geometry_cuda::{raw, Client, ContextOptions, Provider};

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDA_TEST_LIBRARY; run tools/live_tests.py"]
fn installed_filegdb_device_models_and_ownership() {
    let path = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY")
        .expect("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY is required");
    let client = unsafe { Client::load(path, Provider::CudaCpp) }.unwrap();
    let context = client.context(ContextOptions::default()).unwrap();
    let mut buffers = Buffers::new(&context);
    // Unsigned Point grid ordinates are encoded plus one; 4,8 gives 0.3,0.7.
    let data = buffers.upload(&[1u8, 4, 8, 1, 0, 0]);
    let offsets = buffers.upload(&[0u64, u64::MAX, 3]);
    let lengths = buffers.upload(&[3u64, u64::MAX, 3]);
    let validity = buffers.upload(&[5u8]);
    let statuses = buffers.upload(&[255u8; 3]);
    let mut input = raw::CudaFilegdbDesc {
        kind: raw::ANY,
        geometry_type: 1,
        allowed_axes: raw::XYZM,
        rows: 3,
        data: data as *const u8,
        data_bytes: 6,
        offsets: offsets as *const u64,
        lengths: lengths as *const u64,
        span_bytes: 24,
        validity_encoding: raw::COLUMN_VALIDITY_ARROW_BITMAP,
        validity: validity as *const u8,
        validity_bytes: 1,
        row_status: statuses as *mut u8,
        row_status_bytes: 3,
        scale: [10.; 4],
        identity: raw::GeometryIdentity {
            hi: 1,
            lo: 2,
            srid: 4326,
            ..Default::default()
        },
        source_srid: 4326,
        cuda_context: buffers.context,
        device_ordinal: buffers.ordinal,
        producer_stream: buffers.stream,
        ..Default::default()
    };
    let before = context.memory_info().unwrap().owned_device_bytes;
    let (geometry, stats) = unsafe { context.decode_filegdb_device(&input) }.unwrap();
    let info = geometry.info().unwrap();
    assert_eq!((info.kind, info.rows, info.vertices), (raw::POINT, 3, 3));
    assert_eq!(
        (info.family_mask, info.axes_mask),
        (raw::FAMILY_POINT, raw::AXES_MASK_XY)
    );
    assert_eq!(info.identity.srid, 4326);
    assert!(stats.retained_bytes > 0);
    assert_eq!(buffers.download(statuses, 3), [0, 0, 0]);
    drop(geometry);
    assert_eq!(context.memory_info().unwrap().owned_device_bytes, before);
    input.reserved[0] = 1;
    assert!(unsafe { context.decode_filegdb_device(&input) }
        .is_err_and(|e| e.status == raw::BAD_DESCRIPTOR));
    assert_eq!(context.memory_info().unwrap().owned_device_bytes, before);
    input.reserved[0] = 0;
    input.flags = raw::FILEGDB_ADMIT_REJECTED;
    input.rows = 4;
    input.data = buffers.upload(&[1u8, 4, 8, 1, 1, 0, 0]) as *const u8;
    input.data_bytes = 7;
    input.offsets = buffers.upload(&[0u64, 3, u64::MAX, 4]) as *const u64;
    input.lengths = buffers.upload(&[3u64, 1, u64::MAX, 3]) as *const u64;
    input.span_bytes = 32;
    input.validity = buffers.upload(&[0x0bu8]) as *const u8;
    let statuses = buffers.upload(&[255u8; 4]);
    input.row_status = statuses as *mut u8;
    input.row_status_bytes = 4;
    let (geometry, _) = unsafe { context.decode_filegdb_device(&input) }.unwrap();
    assert_eq!(geometry.info().unwrap().rows, 4);
    assert_eq!(
        buffers.download(statuses, 4),
        [0, raw::FILEGDB_ROW_TRUNCATED, 0, 0]
    );
    // SAFETY: the installed image and consumer stream outlive the blocking
    // borrow, retained device reads and successful lease release.
    unsafe {
        let library =
            libloading::Library::new(std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_LIBRARY").unwrap())
                .unwrap();
        let borrow = library
            .get::<unsafe extern "C" fn(
                raw::Handle,
                raw::Handle,
                *mut raw::CudaGeometryDesc,
                *mut raw::Handle,
                *mut raw::Diagnostic,
            ) -> i32>(b"cugeo_geometry_cuda_geometry_borrow_storage_device\0")
            .unwrap();
        let release = library
            .get::<unsafe extern "C" fn(raw::Handle, *mut raw::Diagnostic) -> i32>(
                b"cugeo_geometry_cuda_device_lease_release\0",
            )
            .unwrap();
        let mut view = raw::CudaGeometryDesc::default();
        let mut lease = std::ptr::null_mut();
        let mut diagnostic = raw::Diagnostic::default();
        assert_eq!(
            borrow(
                geometry.as_raw().as_ptr(),
                buffers.stream,
                &mut view,
                &mut lease,
                &mut diagnostic
            ),
            raw::SUCCESS
        );
        drop(geometry);
        buffers.synchronize();
        assert_eq!(
            buffers.download(view.geometry.states as u64, 4),
            [raw::NONEMPTY, raw::NULL, raw::NULL, raw::EMPTY]
        );
        assert_eq!(
            buffers.download(view.geometry.dimensions as u64, 4),
            [raw::XY; 4]
        );
        let bytes = buffers.download(view.geometry.coordinates as u64, 16);
        let xy: Vec<f64> = bytes
            .chunks_exact(8)
            .map(|b| f64::from_ne_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(xy, [0.3, 0.7]);
        assert_eq!(release(lease, &mut diagnostic), raw::SUCCESS);
    }
    assert_eq!(context.memory_info().unwrap().owned_device_bytes, before);
    input.row_status = std::ptr::null_mut();
    input.row_status_bytes = 0;
    assert!(unsafe { context.decode_filegdb_device(&input) }
        .is_err_and(|e| e.status == raw::BAD_DESCRIPTOR));
    println!("EXECUTED installed FileGDB wrapper, row statuses and ownership");
}

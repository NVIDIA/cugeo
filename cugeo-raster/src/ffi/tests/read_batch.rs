// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn phase2_cancellation_handle_allocation_failure_keeps_output_null() {
    let mut output = 1_usize as *mut CReadBatchCancellation;
    let mut error = c_error();
    FAIL_NEXT_PHASE2_HANDLE_ALLOCATION.with(|flag| flag.set(true));
    unsafe {
        assert_eq!(
            cugeo_raster_read_batch_cancellation_create_v1(&mut output, &mut error),
            Code::ResourceLimit as u32
        );
    }
    assert!(output.is_null());
    assert_eq!(error.code, Code::ResourceLimit as u32);
}

#[test]
fn phase2_fault_injections_are_thread_local_and_one_shot() {
    FAIL_NEXT_PHASE2_HANDLE_ALLOCATION.with(|flag| flag.set(true));
    FAIL_NEXT_PHASE2_EXECUTION_ALLOCATION.with(|flag| flag.set(true));
    PANIC_NEXT_PHASE2_EXECUTION_AFTER_REQUEST.with(|flag| flag.set(true));

    let other_thread = std::thread::spawn(|| {
        (
            FAIL_NEXT_PHASE2_HANDLE_ALLOCATION.with(|flag| flag.replace(false)),
            FAIL_NEXT_PHASE2_EXECUTION_ALLOCATION.with(|flag| flag.replace(false)),
            PANIC_NEXT_PHASE2_EXECUTION_AFTER_REQUEST.with(|flag| flag.replace(false)),
        )
    })
    .join()
    .unwrap();
    assert_eq!(other_thread, (false, false, false));

    for flag in [
        &FAIL_NEXT_PHASE2_HANDLE_ALLOCATION,
        &FAIL_NEXT_PHASE2_EXECUTION_ALLOCATION,
        &PANIC_NEXT_PHASE2_EXECUTION_AFTER_REQUEST,
    ] {
        flag.with(|flag| {
            assert!(flag.replace(false));
            assert!(!flag.replace(false));
        });
    }
}

#[test]
fn read_many_marshalling_uses_one_checked_aligned_allocation_at_all_scales() {
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        c_read_many_marshalling_accounting(1).unwrap(),
        (1, 184, 184)
    );
    for count in [0, 1, 64, 65, 1_024] {
        let (layout, request_offset, result_offset) = CReadManyStorage::layout(count).unwrap();
        assert_eq!(request_offset % std::mem::align_of::<ReadRequest<'_>>(), 0);
        assert_eq!(result_offset % std::mem::align_of::<ReadResult>(), 0);
        assert!(request_offset + count * std::mem::size_of::<ReadRequest<'_>>() <= layout.size());
        assert!(result_offset + count * std::mem::size_of::<ReadResult>() <= layout.size());
        let (allocation_count, allocation_bytes, live_bytes) =
            c_read_many_marshalling_accounting(count).unwrap();
        assert_eq!(allocation_count, usize::from(count != 0));
        assert_eq!(allocation_bytes, layout.size());
        assert_eq!(live_bytes, layout.size());
        let storage = CReadManyStorage::try_new(count).unwrap();
        if count == 0 {
            assert!(storage.allocation.is_none());
        } else {
            let (pointer, _) = storage.allocation.unwrap();
            assert_eq!(pointer.as_ptr() as usize % layout.align(), 0);
            assert_eq!(
                storage.rust_requests_pointer() as usize % std::mem::align_of::<ReadRequest<'_>>(),
                0
            );
            assert_eq!(
                storage.rust_results_pointer() as usize % std::mem::align_of::<ReadResult>(),
                0
            );
        }
    }
    assert!(CReadManyStorage::layout(usize::MAX).is_err());
}

#[cfg(not(feature = "gds"))]
#[test]
fn gds_feature_off_stub_initializes_receipt_and_fails_closed() {
    let mut receipt: CGdsReadReceiptV1 = unsafe { std::mem::zeroed() };
    receipt.abi_size = std::mem::size_of::<CGdsReadReceiptV1>() as u32;
    receipt.backend = u32::MAX;
    receipt.storage_read_bytes = u64::MAX;
    let mut error = c_error();
    let status = unsafe {
        cugeo_raster_dataset_read_gds_tile_v1(
            ptr::null(),
            0,
            0,
            0,
            ptr::null(),
            &mut receipt,
            &mut error,
        )
    };
    assert_eq!(status, Code::Unsupported as u32);
    assert_eq!(receipt.backend, 0);
    assert_eq!(receipt.storage_read_bytes, 0);
    let message = unsafe { std::ffi::CStr::from_ptr(error.message.as_ptr()) };
    assert!(message
        .to_string_lossy()
        .contains("require the gds feature"));
}

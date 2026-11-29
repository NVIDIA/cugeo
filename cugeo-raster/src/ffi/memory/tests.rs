// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::test_alloc::counted_allocations;

struct CloseHookReset;

impl Drop for CloseHookReset {
    fn drop(&mut self) {
        C_LEASE_CLOSE_TEST_HOOK.store(ptr::null_mut(), Ordering::Release);
    }
}

fn error() -> CError {
    CError {
        abi_size: std::mem::size_of::<CError>() as u32,
        code: u32::MAX,
        message: [1; ERROR_CAPACITY],
    }
}

fn admission_options(capacity: u64, records: u64) -> CMemoryAdmissionOptionsV1 {
    CMemoryAdmissionOptionsV1 {
        abi_size: std::mem::size_of::<CMemoryAdmissionOptionsV1>() as u32,
        flags: 0,
        capacity_bytes: capacity,
        record_capacity: records,
        reserved: [0; 4],
    }
}

#[test]
fn c_admission_accepts_exact_capacity_and_reports_would_block() {
    unsafe {
        let mut error = error();
        let mut admission = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &admission_options(128, 1),
                &mut admission,
                &mut error,
            ),
            Code::Success as u32
        );
        assert!(!admission.is_null());
        assert_eq!(error.code, 0);

        let mut status = u32::MAX;
        let mut lease = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_try_v1(
                admission,
                128,
                64,
                &mut status,
                &mut lease,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(status, 1);
        assert!(!lease.is_null());

        let mut blocked = 1_usize as *mut CMemoryLease;
        assert_eq!(
            cugeo_raster_memory_admission_try_v1(
                admission,
                1,
                1,
                &mut status,
                &mut blocked,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(status, 2);
        assert!(blocked.is_null());

        let mut info = CMemoryAdmissionInfoV1 {
            abi_size: std::mem::size_of::<CMemoryAdmissionInfoV1>() as u32,
            flags: 0,
            capacity_bytes: 0,
            record_capacity: 0,
            requested_bytes: 0,
            current_bytes: 0,
            peak_bytes: 0,
            requests: 0,
            acquired: 0,
            would_block: 0,
            tracker_failures: 0,
            live_leases: 0,
            requested_byte_accounting_is_exact: 0,
            reserved0: 0,
            reserved: [0; 4],
        };
        assert_eq!(
            cugeo_raster_memory_admission_get_info_v1(admission, &mut info, &mut error),
            Code::Success as u32
        );
        assert_eq!(info.current_bytes, 128);
        assert_eq!(info.requested_bytes, 129);
        assert_eq!(info.peak_bytes, 128);
        assert_eq!(info.requests, 2);
        assert_eq!(info.acquired, 1);
        assert_eq!(info.would_block, 1);
        assert_eq!(info.tracker_failures, 1);
        assert_eq!(info.live_leases, 1);
        assert_eq!(info.requested_byte_accounting_is_exact, 1);

        assert_eq!(
            cugeo_raster_memory_lease_close_v1(&mut lease, &mut error),
            Code::Success as u32
        );
        assert!(lease.is_null());
        cugeo_raster_memory_admission_release(admission);
    }
}

#[test]
fn c_admission_success_close_and_would_block_do_not_allocate() {
    unsafe {
        let mut admission = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &admission_options(4 * 1024, 4),
                &mut admission,
                ptr::null_mut(),
            ),
            Code::Success as u32
        );
        let mut leases = [ptr::null_mut(); 4];
        let ((statuses, blocked_status, blocked), allocations) = counted_allocations(|| {
            let mut statuses = [0_u32; 4];
            for index in 0..4 {
                assert_eq!(
                    cugeo_raster_memory_admission_try_v1(
                        admission,
                        1024,
                        256,
                        &mut statuses[index],
                        &mut leases[index],
                        ptr::null_mut(),
                    ),
                    Code::Success as u32
                );
            }
            let mut blocked_status = 0;
            let mut blocked = ptr::null_mut();
            assert_eq!(
                cugeo_raster_memory_admission_try_v1(
                    admission,
                    1024,
                    256,
                    &mut blocked_status,
                    &mut blocked,
                    ptr::null_mut(),
                ),
                Code::Success as u32
            );
            (statuses, blocked_status, blocked)
        });
        assert_eq!(allocations, 0);
        assert_eq!(statuses, [1; 4]);
        assert_eq!(blocked_status, 2);
        assert!(blocked.is_null());

        let first_slot = leases[0];
        let (_, allocations) = counted_allocations(|| {
            for lease in &mut leases {
                assert_eq!(
                    cugeo_raster_memory_lease_close_v1(lease, ptr::null_mut()),
                    Code::Success as u32
                );
            }
        });
        assert_eq!(allocations, 0);

        let mut status = 0;
        let mut recycled = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_try_v1(
                admission,
                1024,
                256,
                &mut status,
                &mut recycled,
                ptr::null_mut(),
            ),
            Code::Success as u32
        );
        assert_eq!(recycled, first_slot);
        assert_eq!(
            cugeo_raster_memory_lease_close_v1(&mut recycled, ptr::null_mut()),
            Code::Success as u32
        );
        cugeo_raster_memory_admission_release(admission);
    }
}

#[test]
fn c_close_and_acquire_have_no_record_slot_race_or_aba() {
    unsafe {
        const UNIT: usize = 1024;
        let mut admission = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &admission_options((4 * UNIT) as u64, 4),
                &mut admission,
                ptr::null_mut(),
            ),
            Code::Success as u32
        );
        let mut leases = [ptr::null_mut(); 4];
        for lease in &mut leases {
            let mut status = 0;
            assert_eq!(
                cugeo_raster_memory_admission_try_v1(
                    admission,
                    UNIT,
                    256,
                    &mut status,
                    lease,
                    ptr::null_mut(),
                ),
                Code::Success as u32
            );
            assert_eq!(status, 1);
        }

        let target = leases[0] as usize;
        let hook = Arc::new(CLeaseCloseTestHook {
            target,
            slot_published: Barrier::new(2),
            resume: Barrier::new(2),
        });
        let _reset = CloseHookReset;
        C_LEASE_CLOSE_TEST_HOOK.store(Arc::as_ptr(&hook).cast_mut(), Ordering::Release);

        std::thread::scope(|scope| {
            let closer = scope.spawn(|| {
                let mut lease = target as *mut CMemoryLease;
                let code = cugeo_raster_memory_lease_close_v1(&mut lease, ptr::null_mut());
                (code, lease as usize)
            });
            hook.slot_published.wait();

            // The C slot is already visible, but the underlying record is
            // still held under its ledger lock. The competing acquire
            // claims and rolls back that C slot, returning WOULD_BLOCK
            // rather than INTERNAL_ERROR or a ghost lease.
            let mut status = 0;
            let mut blocked = ptr::null_mut();
            let competing_code = cugeo_raster_memory_admission_try_v1(
                admission,
                UNIT,
                256,
                &mut status,
                &mut blocked,
                ptr::null_mut(),
            );

            hook.resume.wait();
            let (code, closed) = closer.join().unwrap();
            assert_eq!(competing_code, Code::Success as u32);
            assert_eq!(status, 2);
            assert!(blocked.is_null());
            assert_eq!(code, Code::Success as u32);
            assert_eq!(closed, 0);
        });
        C_LEASE_CLOSE_TEST_HOOK.store(ptr::null_mut(), Ordering::Release);
        leases[0] = ptr::null_mut();

        let mut replacement_status = 0;
        let mut replacement = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_try_v1(
                admission,
                UNIT,
                256,
                &mut replacement_status,
                &mut replacement,
                ptr::null_mut(),
            ),
            Code::Success as u32
        );
        assert_eq!(replacement_status, 1);
        assert_eq!(replacement as usize, target);

        let mut info = CMemoryAdmissionInfoV1 {
            abi_size: std::mem::size_of::<CMemoryAdmissionInfoV1>() as u32,
            flags: 0,
            capacity_bytes: 0,
            record_capacity: 0,
            requested_bytes: 0,
            current_bytes: 0,
            peak_bytes: 0,
            requests: 0,
            acquired: 0,
            would_block: 0,
            tracker_failures: 0,
            live_leases: 0,
            requested_byte_accounting_is_exact: 0,
            reserved0: 0,
            reserved: [0; 4],
        };
        assert_eq!(
            cugeo_raster_memory_admission_get_info_v1(admission, &mut info, ptr::null_mut()),
            Code::Success as u32
        );
        assert_eq!(info.current_bytes, (4 * UNIT) as u64);
        assert_eq!(info.peak_bytes, (4 * UNIT) as u64);
        assert_eq!(info.requested_bytes, (6 * UNIT) as u64);
        assert_eq!(info.requests, 6);
        assert_eq!(info.acquired, 5);
        assert_eq!(info.would_block, 1);
        assert_eq!(info.tracker_failures, 0);
        assert_eq!(info.live_leases, 4);

        for lease in &mut leases[1..] {
            assert_eq!(
                cugeo_raster_memory_lease_close_v1(lease, ptr::null_mut()),
                Code::Success as u32
            );
        }
        assert_eq!(
            cugeo_raster_memory_lease_close_v1(&mut replacement, ptr::null_mut()),
            Code::Success as u32
        );
        cugeo_raster_memory_admission_release(admission);
    }
}

#[test]
fn c_one_byte_below_rejection_never_returns_a_lease() {
    unsafe {
        let mut error = error();
        let mut admission = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &admission_options(127, 1),
                &mut admission,
                &mut error,
            ),
            Code::Success as u32
        );
        let mut status = u32::MAX;
        let mut lease = 1_usize as *mut CMemoryLease;
        assert_eq!(
            cugeo_raster_memory_admission_try_v1(
                admission,
                128,
                64,
                &mut status,
                &mut lease,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(status, 2);
        assert!(lease.is_null());
        cugeo_raster_memory_admission_release(admission);
    }
}

#[test]
fn c_admission_close_validates_slots_and_is_idempotent() {
    unsafe {
        let mut error = error();
        assert_eq!(
            cugeo_raster_memory_admission_close_v1(ptr::null_mut(), &mut error),
            Code::InvalidArgument as u32
        );
        let alias = (&raw mut error).cast::<*mut CMemoryAdmission>();
        assert_eq!(
            cugeo_raster_memory_admission_close_v1(alias, &mut error),
            Code::InvalidArgument as u32
        );

        let mut admission = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &admission_options(1024, 1),
                &mut admission,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(
            cugeo_raster_memory_admission_close_v1(&mut admission, &mut error),
            Code::Success as u32
        );
        assert!(admission.is_null());
        assert_eq!(
            cugeo_raster_memory_admission_close_v1(&mut admission, &mut error),
            Code::Success as u32
        );
    }
}

#[test]
fn c_lease_retains_its_preallocated_slot_after_admission_release() {
    unsafe {
        let mut error = error();
        let mut admission = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &admission_options(128, 1),
                &mut admission,
                &mut error,
            ),
            Code::Success as u32
        );
        let mut status = 0;
        let mut lease = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_try_v1(
                admission,
                128,
                64,
                &mut status,
                &mut lease,
                &mut error,
            ),
            Code::Success as u32
        );
        assert_eq!(status, 1);
        cugeo_raster_memory_admission_release(admission);

        let mut info = CMemoryLeaseInfoV1 {
            abi_size: std::mem::size_of::<CMemoryLeaseInfoV1>() as u32,
            flags: 0,
            bytes: 0,
            alignment_bytes: 0,
            reserved: [0; 4],
        };
        assert_eq!(
            cugeo_raster_memory_lease_get_info_v1(lease, &mut info, &mut error),
            Code::Success as u32
        );
        assert_eq!(info.bytes, 128);
        assert_eq!(info.alignment_bytes, 64);
        assert_eq!(
            cugeo_raster_memory_lease_close_v1(&mut lease, &mut error),
            Code::Success as u32
        );
        assert!(lease.is_null());
    }
}

#[test]
fn c_lease_close_rejects_error_aliasing_the_preallocated_object() {
    unsafe {
        let mut admission = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &admission_options(128, 1),
                &mut admission,
                ptr::null_mut(),
            ),
            Code::Success as u32
        );
        let mut status = 0;
        let mut lease = ptr::null_mut();
        assert_eq!(
            cugeo_raster_memory_admission_try_v1(
                admission,
                128,
                64,
                &mut status,
                &mut lease,
                ptr::null_mut(),
            ),
            Code::Success as u32
        );
        let original = lease;
        assert_eq!(
            cugeo_raster_memory_lease_close_v1(&mut lease, lease.cast::<CError>()),
            Code::InvalidArgument as u32
        );
        assert_eq!(lease, original);
        assert_eq!(
            cugeo_raster_memory_lease_close_v1(&mut lease, ptr::null_mut()),
            Code::Success as u32
        );
        cugeo_raster_memory_admission_release(admission);
    }
}

#[test]
fn c_admission_aliases_are_rejected_before_outputs_are_modified() {
    unsafe {
        let mut options = admission_options(128, 1);
        let original_abi_size = options.abi_size;
        let original_capacity = options.capacity_bytes;
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &options,
                (&mut options as *mut CMemoryAdmissionOptionsV1).cast::<*mut CMemoryAdmission>(),
                ptr::null_mut(),
            ),
            Code::InvalidArgument as u32
        );
        assert_eq!(options.abi_size, original_abi_size);
        assert_eq!(options.capacity_bytes, original_capacity);

        let options = admission_options(128, 1);
        let sentinel = 1_usize as *mut CMemoryAdmission;
        let mut output = sentinel;
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(
                &options,
                &mut output,
                (&mut output as *mut *mut CMemoryAdmission).cast::<CError>(),
            ),
            Code::InvalidArgument as u32
        );
        assert_eq!(output, sentinel);

        let mut admission = ptr::null_mut();
        let mut error = error();
        assert_eq!(
            cugeo_raster_memory_admission_create_v1(&options, &mut admission, &mut error),
            Code::Success as u32
        );
        let mut aliased = usize::MAX;
        assert_eq!(
            cugeo_raster_memory_admission_try_v1(
                admission,
                1,
                1,
                (&mut aliased as *mut usize).cast::<u32>(),
                (&mut aliased as *mut usize).cast::<*mut CMemoryLease>(),
                &mut error,
            ),
            Code::InvalidArgument as u32
        );
        assert_eq!(aliased, usize::MAX);
        cugeo_raster_memory_admission_release(admission);
    }
}

#[test]
fn c_resource_stub_validates_and_zeroes_output_without_cuda() {
    if cfg!(feature = "cuda") {
        return;
    }
    unsafe {
        let options = CMemoryResourceOptionsV1 {
            abi_size: std::mem::size_of::<CMemoryResourceOptionsV1>() as u32,
            flags: 0,
            kind: 2,
            residency: C_RESIDENCY_CUDA_DEVICE,
            cuda_context: 1,
            device_ordinal: 0,
            reserved0: 0,
            guaranteed_alignment_bytes: 256,
            hard_capacity_bytes: 128,
            record_capacity: 1,
            reserved: [0; 4],
        };
        let mut output = 1_usize as *mut CMemoryResource;
        let mut error = error();
        assert_eq!(
            cugeo_raster_memory_resource_create_cuda_async_pool_v1(
                &options,
                &mut output,
                &mut error,
            ),
            Code::Unsupported as u32
        );
        assert!(output.is_null());
        assert_eq!(error.code, Code::Unsupported as u32);
    }
}

#[test]
fn c_rmm_stub_validates_and_zeroes_output_without_rmm() {
    if cfg!(feature = "rmm") {
        return;
    }
    unsafe {
        let options = CMemoryResourceOptionsV1 {
            abi_size: std::mem::size_of::<CMemoryResourceOptionsV1>() as u32,
            flags: 0,
            kind: 3,
            residency: C_RESIDENCY_CUDA_DEVICE,
            cuda_context: 1,
            device_ordinal: 0,
            reserved0: 0,
            guaranteed_alignment_bytes: 256,
            hard_capacity_bytes: 4096,
            record_capacity: 4,
            reserved: [0; 4],
        };
        let rmm = CRmmResourceOptionsV1 {
            abi_size: std::mem::size_of::<CRmmResourceOptionsV1>() as u32,
            flags: 0,
            initial_pool_size_bytes: 1024,
            reserved: [0; 4],
        };
        let mut output = 1_usize as *mut CMemoryResource;
        let mut error = error();
        assert_eq!(
            cugeo_raster_memory_resource_create_rmm_v1(&options, &rmm, &mut output, &mut error,),
            Code::Unsupported as u32
        );
        assert!(output.is_null());
        assert_eq!(error.code, Code::Unsupported as u32);
    }
}

#[test]
fn c_resource_layouts_match_the_public_lp64_contract() {
    assert_eq!(std::mem::size_of::<CMemoryResourceOptionsV1>(), 88);
    assert_eq!(std::mem::size_of::<CMemoryCallbacksV1>(), 80);
    assert_eq!(std::mem::size_of::<CPreallocatedMemoryV1>(), 88);
    assert_eq!(std::mem::size_of::<CMemoryResourceInfoV1>(), 232);
    assert_eq!(std::mem::size_of::<CRmmResourceOptionsV1>(), 48);
    assert_eq!(std::mem::size_of::<CRmmResourceInfoV1>(), 184);
    assert_eq!(std::mem::size_of::<CMemoryAdmissionOptionsV1>(), 56);
    assert_eq!(std::mem::size_of::<CMemoryAdmissionInfoV1>(), 128);
    assert_eq!(std::mem::size_of::<CMemoryLeaseInfoV1>(), 56);
}

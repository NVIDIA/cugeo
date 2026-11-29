// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_status_values_are_stable() {
        assert_eq!(DeviceReadStatus::Pending as u32, 0);
        assert_eq!(DeviceReadStatus::Submitted as u32, 1);
        assert_eq!(DeviceReadStatus::Completed as u32, 2);
        assert_eq!(DeviceReadStatus::CancelledBeforeSubmit as u32, 3);
        assert_eq!(DeviceReadStatus::Unsupported as u32, 4);
        assert_eq!(DeviceReadStatus::BatchIncompatible as u32, 5);
        assert_eq!(DeviceReadStatus::CapacityExhausted as u32, 6);
        assert_eq!(DeviceReadStatus::WouldBlock as u32, 7);
        assert_eq!(DeviceReadStatus::BackendRejected as u32, 8);
        assert_eq!(DeviceReadStatus::DecodeFailed as u32, 9);
    }

    #[test]
    fn destination_spec_separates_addressed_and_declared_bytes() {
        let spec = DeviceReadDestinationSpec::new(
            3,
            2,
            3,
            DataType::U16,
            Residency::CudaDevice,
            32,
            6,
            2,
            64,
        )
        .unwrap();
        assert_eq!(spec.layout(), Layout::PitchedBip);
        assert_eq!(spec.minimum_extent_bytes(), 50);
        assert_eq!(spec.declared_extent_bytes(), 64);
    }

    #[test]
    fn submission_backpressure_uses_the_error_kind() {
        let error = classify_submission_error(DeviceReadBackendPolicy::NvTiff, Error::WouldBlock);
        assert_eq!(error.status(), DeviceReadStatus::WouldBlock);
        assert_eq!(error.raw_backend_status(), None);
        let error = classify_submission_error(
            DeviceReadBackendPolicy::NvTiff,
            Error::Io("nvTIFF status 14: already has a decode in flight".into()),
        );
        assert_eq!(error.status(), DeviceReadStatus::DecodeFailed);
        assert_eq!(error.raw_backend_status(), None);
    }

    #[cfg(feature = "nvtiff")]
    #[test]
    fn resource_rejection_counter_growth_is_strict() {
        let before = ResourceFailureCounters {
            capacity: 7,
            tracker: 11,
        };
        assert!(!before.rejection_grew_since(before));
        assert!(ResourceFailureCounters {
            capacity: 8,
            tracker: 11,
        }
        .rejection_grew_since(before));
        assert!(ResourceFailureCounters {
            capacity: 7,
            tracker: 12,
        }
        .rejection_grew_since(before));
    }

    #[test]
    fn whole_array_validation_accepts_disjoint_and_rejects_spec_mismatch() {
        let window = Window::new(0, 0, 3, 2).unwrap();
        let destination = DeviceReadDestinationSpec::new(
            3,
            2,
            3,
            DataType::U16,
            Residency::CudaDevice,
            32,
            6,
            2,
            64,
        )
        .unwrap();
        let specifications = [
            DeviceReadRequestSpec::new(1, 0, window, destination),
            DeviceReadRequestSpec::new(2, 0, window, destination),
        ];
        let view = |address| unsafe {
            RasterViewMut::from_raw(
                address,
                64,
                3,
                2,
                3,
                32,
                6,
                2,
                DataType::U16,
                Residency::CudaDevice,
            )
            .unwrap()
        };
        let disjoint = vec![
            DeviceReadRequest::new(1, 0, window, view(0x1000 as *mut u8)),
            DeviceReadRequest::new(2, 0, window, view(0x2000 as *mut u8)),
        ];
        validate_request_array(&disjoint, &specifications).unwrap();
        drop(disjoint);

        let mismatched = vec![
            DeviceReadRequest::new(1, 0, window, view(0x3000 as *mut u8)),
            DeviceReadRequest::new(3, 0, window, view(0x4000 as *mut u8)),
        ];
        assert!(matches!(
            validate_request_array(&mismatched, &specifications),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn decoder_pool_scheduler_is_exact_nonblocking_and_reusable() {
        let scheduler = DeviceReadPoolScheduler::new(3).unwrap();
        let mut first = scheduler.try_acquire().unwrap();
        let second = scheduler.try_acquire().unwrap();
        let third = scheduler.try_acquire().unwrap();
        assert_eq!((first.index, second.index, third.index), (0, 1, 2));
        assert!(scheduler.try_acquire().is_none());
        assert_eq!(scheduler.info(), (0, 3, 3, 4, 3, 1));
        first.release();
        let replacement = scheduler.try_acquire().unwrap();
        assert_eq!(replacement.index, 0);
        drop((replacement, second, third));
        assert_eq!(scheduler.info(), (3, 0, 3, 5, 4, 1));
    }

    #[test]
    fn decoder_pool_scheduler_never_overadmits_under_hostile_concurrency() {
        use std::sync::{Barrier, Mutex};
        use std::thread;

        const SLOTS: usize = 4;
        const THREADS: usize = 64;
        let scheduler = DeviceReadPoolScheduler::new(SLOTS).unwrap();
        let barrier = Arc::new(Barrier::new(THREADS + 1));
        let admitted = Arc::new(Mutex::new(Vec::new()));
        let mut workers = Vec::new();
        for _ in 0..THREADS {
            let scheduler = Arc::clone(&scheduler);
            let barrier = Arc::clone(&barrier);
            let admitted = Arc::clone(&admitted);
            workers.push(thread::spawn(move || {
                let lease = scheduler.try_acquire();
                if let Some(ref lease) = lease {
                    admitted.lock().unwrap().push(lease.index);
                }
                barrier.wait();
                drop(lease);
            }));
        }
        barrier.wait();
        let indices = admitted.lock().unwrap().clone();
        assert_eq!(indices.len(), SLOTS);
        let mut unique = indices;
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), SLOTS);
        for worker in workers {
            worker.join().unwrap();
        }
        let (available, live, high, requests, acquired, would_block) = scheduler.info();
        assert_eq!((available, live, high), (SLOTS, 0, SLOTS));
        assert_eq!(requests, THREADS as u64);
        assert_eq!(acquired, SLOTS as u64);
        assert_eq!(would_block, (THREADS - SLOTS) as u64);
    }

    #[test]
    fn decoder_pool_release_reacquire_handoff_is_ordered_and_exact() {
        use std::sync::Barrier;
        use std::thread;

        let scheduler = DeviceReadPoolScheduler::new(1).unwrap();
        let mut lease = scheduler.try_acquire().unwrap();
        let live_decremented = Arc::new(Barrier::new(2));
        let allow_publish = Arc::new(Barrier::new(2));
        let release_thread = {
            let live_decremented = Arc::clone(&live_decremented);
            let allow_publish = Arc::clone(&allow_publish);
            thread::spawn(move || {
                lease.release_after_live_decrement(|| {
                    live_decremented.wait();
                    allow_publish.wait();
                });
            })
        };

        live_decremented.wait();
        assert_eq!(scheduler.info(), (0, 0, 1, 1, 1, 0));
        assert!(scheduler.try_acquire().is_none());
        allow_publish.wait();
        release_thread.join().unwrap();

        let replacement = scheduler.try_acquire().unwrap();
        assert_eq!(replacement.index, 0);
        drop(replacement);
        let (available, live, high, requests, acquired, would_block) = scheduler.info();
        assert_eq!((available, live, high), (1, 0, 1));
        assert_eq!((requests, acquired, would_block), (3, 2, 1));
    }

    #[test]
    fn repeated_would_block_does_not_change_release_reacquire_order() {
        let scheduler = DeviceReadPoolScheduler::new(2).unwrap();
        let first = scheduler.try_acquire().unwrap();
        let second = scheduler.try_acquire().unwrap();
        assert_eq!((first.index, second.index), (0, 1));
        for _ in 0..7 {
            assert!(scheduler.try_acquire().is_none());
        }
        drop(first);
        let replacement = scheduler.try_acquire().unwrap();
        assert_eq!(replacement.index, 0);
        drop((replacement, second));
        assert_eq!(scheduler.info(), (2, 0, 2, 10, 3, 7));
    }

    #[test]
    fn partial_pool_preparation_drops_every_completed_member() {
        use std::sync::atomic::AtomicUsize;

        struct PreparedSentinel(Arc<AtomicUsize>);
        impl Drop for PreparedSentinel {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let result = prepare_pool_members(0..4, 4, |index| {
            if index == 2 {
                return Err(Error::Buffer("injected third-member failure".into()));
            }
            Ok(PreparedSentinel(Arc::clone(&drops)))
        });
        assert!(matches!(result, Err(Error::Buffer(_))));
        assert_eq!(drops.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn closed_pool_state_masks_scheduler_availability() {
        let scheduler = DeviceReadPoolScheduler::new(2).unwrap();
        let (available, live, high, requests, acquired, would_block) = scheduler.pool_info(true);
        assert_eq!((available, live, high), (2, 0, 0));
        assert_eq!((requests, acquired, would_block), (0, 0, 0));

        let (available, live, high, requests, acquired, would_block) = scheduler.pool_info(false);
        assert_eq!((available, live, high), (0, 0, 0));
        assert_eq!((requests, acquired, would_block), (0, 0, 0));
        assert_eq!(scheduler.available.len(), 2);
    }

    #[test]
    fn decoder_pool_policy_and_limits_are_always_explicit() {
        let admission = MemoryAdmission::try_new(1, 1).unwrap();
        assert!(matches!(
            DeviceReadPoolPrepareOptions::new(
                Vec::new(),
                admission.clone(),
                DeviceReadPoolPolicy::ExplicitRoundRobin,
                1,
            ),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            DeviceReadPoolPrepareOptions::new(
                Vec::new(),
                admission,
                DeviceReadPoolPolicy::ExplicitRoundRobin,
                0,
            ),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(
            DeviceReadPoolPolicy::ExplicitRoundRobin.as_str(),
            "explicit-round-robin"
        );
    }

    #[test]
    fn pool_selection_receipt_discloses_no_default() {
        let receipt = DeviceReadPoolSelectionReceipt {
            policy: DeviceReadPoolPolicy::ExplicitRoundRobin,
            decoder_index: 1,
            decoder_count: 2,
            stream: 99,
            retained_capacity_limit_bytes: 4096,
            retained_capacity_bytes: 3072,
            prepared_retained_bytes: 1024,
        };
        let json = receipt.explain_json();
        assert!(json.contains("\"default_selection\":false"));
        assert!(json.contains("\"decoder_index\":1"));
        assert_eq!(receipt.retained_capacity_bytes(), 3072);
    }
}

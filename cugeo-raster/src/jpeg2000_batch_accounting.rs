// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub(crate) const MAX_AUTO_LANES: usize = 8;

pub(crate) struct Account {
    pub(crate) capacity: u64,
    current: AtomicU64,
    peak: AtomicU64,
}

impl Account {
    pub(crate) fn new(capacity: usize) -> Arc<Self> {
        Arc::new(Self {
            capacity: capacity as u64,
            current: AtomicU64::new(0),
            peak: AtomicU64::new(0),
        })
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn peak_bytes(&self) -> usize {
        usize::try_from(self.peak.load(Ordering::Acquire)).unwrap_or(usize::MAX)
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn current_bytes(&self) -> usize {
        usize::try_from(self.current.load(Ordering::Acquire)).unwrap_or(usize::MAX)
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn reset_peak(&self) {
        self.peak
            .store(self.current.load(Ordering::Acquire), Ordering::Release);
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn native_budget(self: &Arc<Self>) -> crate::memory_resource::NativeBudget {
        unsafe extern "C" fn retain(owner: *const c_void) {
            unsafe { Arc::increment_strong_count(owner.cast::<Account>()) };
        }
        unsafe extern "C" fn release_owner(owner: *const c_void) {
            unsafe { Arc::decrement_strong_count(owner.cast::<Account>()) };
        }
        crate::memory_resource::NativeBudget {
            owner: Arc::as_ptr(self) as *mut c_void,
            reserve,
            release,
            retain_owner: retain,
            release_owner,
        }
    }

    fn reserve(&self, bytes: usize) -> bool {
        let bytes = bytes as u64;
        let mut current = self.current.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(bytes) else {
                return false;
            };
            if self.capacity != 0 && next > self.capacity {
                return false;
            }
            match self.current.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak.fetch_max(next, Ordering::Relaxed);
                    return true;
                }
                Err(observed) => current = observed,
            }
        }
    }

    fn release(&self, bytes: usize) {
        if self.current.fetch_sub(bytes as u64, Ordering::AcqRel) < bytes as u64 {
            std::process::abort();
        }
    }

    pub(crate) fn charge(self: &Arc<Self>, bytes: usize) -> Option<Charge> {
        self.reserve(bytes).then(|| Charge {
            account: Arc::clone(self),
            bytes,
        })
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> (u64, u64) {
        (
            self.current.load(Ordering::Acquire),
            self.peak.load(Ordering::Acquire),
        )
    }

    #[cfg(test)]
    pub(crate) fn fits_replacement(&self, retired: usize, replacement: usize) -> bool {
        self.current
            .load(Ordering::Acquire)
            .checked_sub(retired as u64)
            .and_then(|bytes| bytes.checked_add(replacement as u64))
            .is_some_and(|bytes| self.capacity == 0 || bytes <= self.capacity)
    }

    #[cfg(test)]
    pub(crate) fn grown_geometry(
        &self,
        retained: (usize, usize),
        required: (usize, usize),
        pixel: usize,
        lanes: usize,
        arena_capacity: usize,
        retired_bytes: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        grown_geometry(
            self.snapshot().0,
            self.capacity,
            retained,
            required,
            pixel,
            lanes,
            arena_capacity,
            retired_bytes,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn grown_geometry(
    current: u64,
    capacity: u64,
    retained: (usize, usize),
    required: (usize, usize),
    pixel: usize,
    lanes: usize,
    arena_capacity: usize,
    retired_bytes: usize,
) -> Option<(usize, usize, usize, usize)> {
    [
        (retained.0.max(required.0), retained.1.max(required.1)),
        required,
    ]
    .into_iter()
    .find_map(|(width, height)| {
        let stride = width.checked_mul(height)?.checked_mul(pixel)?;
        let bytes = stride.checked_mul(lanes)?.checked_mul(2)?;
        ((arena_capacity == 0 || bytes <= arena_capacity)
            && current
                .checked_sub(retired_bytes as u64)
                .and_then(|n| n.checked_add(bytes as u64))
                .is_some_and(|n| capacity == 0 || n <= capacity))
        .then_some((width, height, stride, bytes))
    })
}

pub(crate) struct Charge {
    account: Arc<Account>,
    bytes: usize,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.account.release(self.bytes);
    }
}

// The decoder retains the Arc until every codec callback and native close ends.
pub(crate) unsafe extern "C" fn reserve(context: *mut c_void, bytes: usize) -> c_int {
    c_int::from(unsafe { &*context.cast::<Account>() }.reserve(bytes))
}

pub(crate) unsafe extern "C" fn release(context: *mut c_void, bytes: usize) {
    unsafe { &*context.cast::<Account>() }.release(bytes);
}

#[cfg(test)]
pub(crate) fn fixed_bytes(slot: usize, lanes: usize, requests: usize) -> Option<usize> {
    slot.checked_mul(lanes)?
        .checked_mul(2)?
        .checked_add(requests.checked_mul(16)?.checked_mul(2)?)
}

pub(crate) fn useful_lanes(requested: usize, units: usize) -> usize {
    (if requested == 0 {
        MAX_AUTO_LANES
    } else {
        requested
    })
    .min(units)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Merge tier via tools/test-native.sh. The allocation-list model follows the batch native-cap contract
    // in include/cugeo/raster/raster.h; it allocates only accounting tokens.
    #[test]
    fn exact_fit_and_one_byte_short_include_both_banks_and_mappings() {
        for (slot, lanes, requests) in [(723_362_400, 1, 128), (512, 8, 31)] {
            let allocations = [slot * lanes, slot * lanes, requests * 16, requests * 16];
            let expected: usize = allocations.iter().sum();
            assert_eq!(fixed_bytes(slot, lanes, requests), Some(expected));
            for cap in [expected - 1, expected] {
                let account = Account::new(cap);
                let mut live = Vec::new();
                for bytes in allocations {
                    if let Some(charge) = account.charge(bytes) {
                        live.push(charge);
                    }
                }
                assert_eq!(live.len() == allocations.len(), cap == expected);
                assert!(account.snapshot().1 <= cap as u64);
                drop(live);
                assert_eq!(account.snapshot().0, 0);
            }
        }
    }

    #[test]
    fn warm_geometry_and_replacements_charge_retained_bytes_until_release() {
        let allocations = [1024, 1024, 16 * 20, 16 * 30, 4096, 2048];
        let baseline: usize = allocations.iter().sum();
        let replacement = 16 * 40;
        let account = Account::new(baseline + replacement - 1);
        let mut live: Vec<_> = allocations
            .into_iter()
            .map(|n| account.charge(n).unwrap())
            .collect();
        assert_eq!(account.snapshot().0, baseline as u64);
        assert!(account.charge(replacement).is_none());
        assert!(!account.fits_replacement(0, replacement));
        assert!(account.fits_replacement(allocations[2], replacement));
        drop(live.remove(2));
        live.push(account.charge(replacement).unwrap());
        assert_eq!(
            account.snapshot().0,
            (baseline - allocations[2] + replacement) as u64
        );
        drop(live);
        assert_eq!(account.snapshot().0, 0);
    }

    #[test]
    fn codec_callbacks_share_the_arena_and_mapping_account() {
        let account = Account::new(100);
        let arena_and_mappings = account.charge(80).unwrap();
        let context = Arc::as_ptr(&account) as *mut c_void;
        assert_eq!(unsafe { reserve(context, 20) }, 1);
        assert_eq!(unsafe { reserve(context, 1) }, 0);
        unsafe { release(context, 20) };
        drop(arena_and_mappings);
        assert_eq!(account.snapshot(), (0, 100));
    }

    #[test]
    fn retained_owner_keeps_replacement_overlap_charged() {
        let account = Account::new(100);
        let mut cache = Some(Arc::new(account.charge(60).unwrap()));
        let retained = Arc::clone(cache.as_ref().unwrap());
        drop(cache.take());
        assert_eq!(account.snapshot().0, 60);
        assert!(account.charge(60).is_none());
        drop(retained);
        let replacement = account.charge(60).unwrap();
        assert_eq!(account.snapshot().0, 60);
        drop(replacement);
        assert_eq!(account.snapshot().0, 0);
    }

    #[test]
    fn union_geometry_uses_retained_bytes_and_can_retire_before_replacement() {
        let old_arena = 2 * 64 * 48 * 4;
        let other = [320, 480, 4096, 2048];
        let retained: usize = other.iter().sum();
        let union = 2 * 100 * 48 * 4;
        for capacity in [retained + union, retained + union - 1] {
            let account = Account::new(capacity);
            let mut live: Vec<_> = other
                .into_iter()
                .chain([old_arena])
                .map(|bytes| account.charge(bytes).unwrap())
                .collect();
            let expected = if capacity == retained + union {
                (100, 48, union / 2, union)
            } else {
                (100, 3, 100 * 3 * 4, 2 * 100 * 3 * 4)
            };
            assert_eq!(
                account.grown_geometry((64, 48), (100, 3), 4, 1, 0, old_arena),
                Some(expected)
            );
            assert!(account.charge(union).is_none());
            drop(live.pop());
            live.push(account.charge(expected.3).unwrap());
            assert_eq!(account.snapshot().0, (retained + expected.3) as u64);
            drop(live);
            assert_eq!(account.snapshot().0, 0);
        }
    }

    #[test]
    fn retained_geometry_can_refuse_while_fresh_same_geometry_fits() {
        let capacity = 8 << 20;
        let old_arena = 128;
        let retained = [old_arena, 2_080_000, 2_080_000, 4 << 20];
        let required = (100, 48);
        let fresh = [2 * required.0 * required.1 * 4, 16, 16, 4 << 20];
        let account = Account::new(capacity);
        let live: Vec<_> = retained
            .into_iter()
            .map(|bytes| account.charge(bytes).unwrap())
            .collect();
        assert!(account
            .grown_geometry((4, 4), required, 4, 1, 0, old_arena)
            .is_none());
        assert!(account.charge(fresh.iter().sum()).is_none());
        drop(live);
        let replacement: Vec<_> = fresh
            .into_iter()
            .map(|bytes| account.charge(bytes).unwrap())
            .collect();
        assert_eq!(account.snapshot().0, fresh.iter().sum::<usize>() as u64);
        assert!(account.snapshot().1 <= capacity as u64);
        drop(replacement);
        assert_eq!(account.snapshot().0, 0);
    }

    #[test]
    fn simultaneous_callback_reservations_cannot_overcommit() {
        let account = Account::new(90);
        let barrier = std::sync::Barrier::new(2);
        let admitted = std::thread::scope(|scope| {
            let attempts: Vec<_> = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        let charge = account.charge(50);
                        barrier.wait();
                        charge.is_some()
                    })
                })
                .collect();
            attempts
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .filter(|admitted| *admitted)
                .count()
        });
        assert_eq!(admitted, 1);
        assert_eq!(account.snapshot(), (0, 50));
    }

    #[test]
    fn overflow_and_useful_work_are_bounded_without_device_allocations() {
        assert_eq!(fixed_bytes(usize::MAX, 1, 1), None);
        assert_eq!(fixed_bytes(1, 1, usize::MAX), None);
        let account = Account::new(0);
        let full = account.charge(usize::MAX).unwrap();
        assert!(account.charge(1).is_none());
        drop(full);
        for units in [1, 2, 7, 8, 1000] {
            assert_eq!(useful_lanes(0, units), units.min(8));
            assert_eq!(useful_lanes(3, units), units.min(3));
        }
    }
}

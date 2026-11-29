// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::scheduler::ByteBoundedSchedule;
use crate::{Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, TryLockError};

use super::resource::validate_request;
use super::MemoryAdmissionResult;

#[derive(Debug)]
pub(super) struct AdmissionState {
    records: Box<[Option<AdmissionRecord>]>,
    current_bytes: usize,
    reserved_bytes: usize,
    peak_bytes: usize,
    acquired: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AdmissionRecord {
    bytes: usize,
    reserved: bool,
}

#[derive(Debug)]
pub(super) struct AdmissionInner {
    capacity_bytes: usize,
    requests: AtomicU64,
    requested_bytes: AtomicU64,
    would_block: AtomicU64,
    tracker_failures: AtomicU64,
    pub(super) state: Mutex<AdmissionState>,
    changed: Condvar,
    generation: AtomicU64,
}

/// Dependency-light, fixed-record, nonblocking admission gate for planned
/// work.  It never allocates after construction.
#[derive(Clone, Debug)]
pub struct MemoryAdmission {
    pub(super) inner: Arc<AdmissionInner>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryAdmissionInfo {
    pub capacity_bytes: usize,
    pub record_capacity: usize,
    /// Sum of bytes in all contract-valid admission attempts, including
    /// attempts that returned [`MemoryAdmissionResult::WouldBlock`].
    pub requested_bytes: u64,
    pub current_bytes: usize,
    pub peak_bytes: usize,
    pub requests: u64,
    pub acquired: u64,
    pub would_block: u64,
    pub tracker_failures: u64,
    pub live_leases: usize,
}

impl MemoryAdmission {
    #[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
    pub(crate) fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    fn changed(&self) {
        self.inner.generation.fetch_add(1, Ordering::Release);
        self.inner.changed.notify_all();
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn wake_waiters(&self) -> Result<()> {
        let _state = self
            .inner
            .state
            .lock()
            .map_err(|_| Error::Internal("memory-admission lock poisoned".into()))?;
        self.changed();
        Ok(())
    }

    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn availability(&self, bytes: usize) -> Result<AdmissionAvailability> {
        if bytes > self.inner.capacity_bytes {
            return Err(Error::ResourceLimit(
                "resource limit: native capacity exceeds configured admission".into(),
            ));
        }
        Ok(AdmissionAvailability {
            admission: self.clone(),
            bytes,
            generation: self.inner.generation.load(Ordering::Acquire),
        })
    }

    pub fn try_new(capacity_bytes: usize, record_capacity: usize) -> Result<Self> {
        if capacity_bytes == 0 || record_capacity == 0 {
            return Err(Error::InvalidArgument(
                "memory admission capacity and record capacity must be nonzero".into(),
            ));
        }
        let mut records = Vec::new();
        records
            .try_reserve_exact(record_capacity)
            .map_err(|_| Error::ResourceLimit("reserve memory-admission record table".into()))?;
        records.resize(record_capacity, None);
        Ok(Self {
            inner: Arc::new(AdmissionInner {
                capacity_bytes,
                requests: AtomicU64::new(0),
                requested_bytes: AtomicU64::new(0),
                would_block: AtomicU64::new(0),
                tracker_failures: AtomicU64::new(0),
                changed: Condvar::new(),
                generation: AtomicU64::new(0),
                state: Mutex::new(AdmissionState {
                    records: records.into_boxed_slice(),
                    current_bytes: 0,
                    reserved_bytes: 0,
                    peak_bytes: 0,
                    acquired: 0,
                }),
            }),
        })
    }

    pub fn try_admit(&self, bytes: usize, alignment: usize) -> Result<MemoryAdmissionResult> {
        self.try_admit_request(bytes, alignment, false)
    }

    pub(crate) fn try_reserve(
        &self,
        bytes: usize,
        alignment: usize,
    ) -> Result<MemoryAdmissionResult> {
        self.try_admit_request(bytes, alignment, true)
    }

    fn try_admit_request(
        &self,
        bytes: usize,
        alignment: usize,
        reserved: bool,
    ) -> Result<MemoryAdmissionResult> {
        validate_request(bytes, alignment)?;
        let requested = u64::try_from(bytes).map_err(|_| {
            Error::ResourceLimit("memory-admission request does not fit its counter".into())
        })?;
        atomic_checked_add(&self.inner.requests, 1, "memory-admission request counter")?;
        atomic_checked_add(
            &self.inner.requested_bytes,
            requested,
            "memory-admission requested-byte counter",
        )?;
        let mut state = match self.inner.state.try_lock() {
            Ok(state) => state,
            Err(TryLockError::WouldBlock) => {
                atomic_checked_add(
                    &self.inner.would_block,
                    1,
                    "memory-admission would-block counter",
                )?;
                return Ok(MemoryAdmissionResult::WouldBlock);
            }
            Err(TryLockError::Poisoned(_)) => {
                return Err(Error::Internal("memory-admission lock poisoned".into()))
            }
        };
        let fits = bytes <= self.inner.capacity_bytes
            && state.current_bytes + state.reserved_bytes <= self.inner.capacity_bytes - bytes;
        let slot = state.records.iter().position(Option::is_none);
        if !fits || slot.is_none() {
            atomic_checked_add(
                &self.inner.would_block,
                1,
                "memory-admission would-block counter",
            )?;
            if slot.is_none() {
                atomic_checked_add(
                    &self.inner.tracker_failures,
                    1,
                    "memory-admission tracker-failure counter",
                )?;
            }
            return Ok(MemoryAdmissionResult::WouldBlock);
        }
        let slot = slot.expect("checked above");
        state.records[slot] = Some(AdmissionRecord { bytes, reserved });
        if reserved {
            state.reserved_bytes += bytes;
        } else {
            state.current_bytes += bytes;
        }
        state.peak_bytes = state.peak_bytes.max(state.current_bytes);
        state.acquired = state.acquired.saturating_add(1);
        self.changed();
        Ok(MemoryAdmissionResult::Acquired(MemoryAdmissionLease {
            backend: LeaseBackend::Host {
                admission: self.clone(),
                slot,
            },
            bytes,
            alignment,
            released: false,
            preparation_base: state.current_bytes,
        }))
    }

    pub fn try_admit_schedule(
        &self,
        schedule: &ByteBoundedSchedule,
    ) -> Result<MemoryAdmissionResult> {
        let alignment = schedule
            .tiles
            .iter()
            .map(|tile| tile.bytes.required_base_alignment)
            .max()
            .unwrap_or(1);
        self.try_admit(schedule.peak_live_bytes, alignment)
    }

    /// Records a bounded adapter-level miss without attempting to acquire an
    /// underlying record. This is used when a fixed foreign-handle table is
    /// already full and must remain allocation-free.
    pub(crate) fn note_tracker_would_block(&self, bytes: usize, alignment: usize) -> Result<()> {
        validate_request(bytes, alignment)?;
        let requested = u64::try_from(bytes).map_err(|_| {
            Error::ResourceLimit("memory-admission request does not fit its counter".into())
        })?;
        atomic_checked_add(&self.inner.requests, 1, "memory-admission request counter")?;
        atomic_checked_add(
            &self.inner.requested_bytes,
            requested,
            "memory-admission requested-byte counter",
        )?;
        atomic_checked_add(
            &self.inner.would_block,
            1,
            "memory-admission would-block counter",
        )?;
        atomic_checked_add(
            &self.inner.tracker_failures,
            1,
            "memory-admission tracker-failure counter",
        )
    }

    /// Known shared control storage outside the working-byte capacity. The
    /// standard library's private Arc allocation header is excluded.
    pub(crate) fn control_bytes(&self) -> Result<usize> {
        let state = self
            .inner
            .state
            .lock()
            .map_err(|_| Error::Internal("memory-admission lock poisoned".into()))?;
        Self::required_control_bytes(state.records.len())
    }

    pub(crate) fn required_control_bytes(records: usize) -> Result<usize> {
        records
            .checked_mul(std::mem::size_of::<Option<AdmissionRecord>>())
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<AdmissionInner>()))
            .ok_or_else(|| Error::ResourceLimit("memory-admission control extent overflows".into()))
    }

    pub fn info(&self) -> Result<MemoryAdmissionInfo> {
        let state = self
            .inner
            .state
            .lock()
            .map_err(|_| Error::Internal("memory-admission lock poisoned".into()))?;
        Ok(MemoryAdmissionInfo {
            capacity_bytes: self.inner.capacity_bytes,
            record_capacity: state.records.len(),
            requested_bytes: self.inner.requested_bytes.load(Ordering::Relaxed),
            current_bytes: state.current_bytes,
            peak_bytes: state.peak_bytes,
            requests: self.inner.requests.load(Ordering::Relaxed),
            acquired: state.acquired,
            would_block: self.inner.would_block.load(Ordering::Relaxed),
            tracker_failures: self.inner.tracker_failures.load(Ordering::Relaxed),
            live_leases: state.records.iter().filter(|slot| slot.is_some()).count(),
        })
    }

    /// Runs `before_release` only after every fallible check and while the
    /// ledger remains locked, then makes the underlying record available with
    /// no subsequent failure point.
    fn release_before<F>(&self, slot: usize, bytes: usize, before_release: F) -> Result<()>
    where
        F: FnOnce(),
    {
        let mut state = self
            .inner
            .state
            .lock()
            .map_err(|_| Error::Internal("memory-admission lock poisoned".into()))?;
        let record = state
            .records
            .get(slot)
            .ok_or_else(|| Error::Internal("memory-admission lease slot is invalid".into()))?;
        let record = record
            .filter(|record| record.bytes == bytes)
            .ok_or_else(|| {
                Error::Internal("memory-admission lease record does not match".into())
            })?;
        let reserved = record.reserved;
        let current_bytes = if reserved {
            state.reserved_bytes
        } else {
            state.current_bytes
        }
        .checked_sub(bytes)
        .ok_or_else(|| Error::Internal("memory-admission bytes underflow".into()))?;
        // All fallible checks are complete. The foreign handle slot becomes
        // available while this ledger lock still prevents the record from
        // being observed as available.
        before_release();
        state.records[slot] = None;
        if reserved {
            state.reserved_bytes = current_bytes;
        } else {
            state.current_bytes = current_bytes;
        }
        self.changed();
        Ok(())
    }
}

fn atomic_checked_add(counter: &AtomicU64, value: u64, name: &str) -> Result<()> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(value)
        })
        .map(|_| ())
        .map_err(|_| Error::ResourceLimit(format!("{name} exhausted")))
}

#[derive(Debug)]
enum LeaseBackend {
    Host {
        admission: MemoryAdmission,
        slot: usize,
    },
}

/// RAII admission token retained until its exact planned work completes.
#[derive(Debug)]
pub struct MemoryAdmissionLease {
    backend: LeaseBackend,
    bytes: usize,
    alignment: usize,
    released: bool,
    preparation_base: usize,
}

impl MemoryAdmissionLease {
    /// Combine live host payload records without changing admitted bytes or
    /// allocating tracker storage. Both requests must have the same owner.
    pub(crate) fn absorb(&mut self, mut other: Self) -> Result<()> {
        let (
            LeaseBackend::Host { admission, slot },
            LeaseBackend::Host {
                admission: owner,
                slot: incoming,
            },
        ) = (&self.backend, &other.backend);
        if self.released
            || other.released
            || !Arc::ptr_eq(&admission.inner, &owner.inner)
            || slot == incoming
        {
            return Err(Error::Internal(
                "cannot combine unrelated admission leases".into(),
            ));
        }
        let bytes = self
            .bytes
            .checked_add(other.bytes)
            .ok_or_else(|| Error::ResourceLimit("retained admission extent overflows".into()))?;
        let mut state = admission
            .inner
            .state
            .lock()
            .map_err(|_| Error::Internal("memory-admission lock poisoned".into()))?;
        for (slot, bytes) in [(*slot, self.bytes), (*incoming, other.bytes)] {
            if state.records.get(slot)
                != Some(&Some(AdmissionRecord {
                    bytes,
                    reserved: false,
                }))
            {
                return Err(Error::Internal(
                    "retained admission lease does not match".into(),
                ));
            }
        }
        state.records[*slot] = Some(AdmissionRecord {
            bytes,
            reserved: false,
        });
        state.records[*incoming] = None;
        self.bytes = bytes;
        self.alignment = self.alignment.max(other.alignment);
        other.released = true;
        admission.changed();
        Ok(())
    }

    /// Commit delegated preparation's known retained storage and peak within a
    /// prior capacity reservation, without an uncharged interval.
    pub(crate) fn finish_preparation(&mut self, bytes: usize, peak: usize) -> Result<()> {
        if self.released || bytes > peak || peak > self.bytes {
            return Err(Error::InvalidArgument(
                "invalid admission reservation reduction".into(),
            ));
        }
        let LeaseBackend::Host { admission, slot } = &self.backend;
        let mut state = admission
            .inner
            .state
            .lock()
            .map_err(|_| Error::Internal("memory-admission lock poisoned".into()))?;
        if state.records.get(*slot)
            != Some(&Some(AdmissionRecord {
                bytes: self.bytes,
                reserved: true,
            }))
        {
            return Err(Error::Internal(
                "memory-admission lease record does not match".into(),
            ));
        }
        state.reserved_bytes -= self.bytes;
        state.peak_bytes = state.peak_bytes.max(self.preparation_base + peak);
        state.current_bytes += bytes;
        state.records[*slot] = (bytes != 0).then_some(AdmissionRecord {
            bytes,
            reserved: false,
        });
        self.released = bytes == 0;
        self.bytes = bytes;
        admission.changed();
        Ok(())
    }

    pub const fn bytes(&self) -> usize {
        self.bytes
    }
    pub const fn alignment(&self) -> usize {
        self.alignment
    }
    pub fn close(&mut self) -> Result<()> {
        self.close_before_release(|| {})
    }

    /// The callback is guaranteed to run before the underlying record becomes
    /// visible and only after all fallible release validation has completed.
    pub(crate) fn close_before_release<F>(&mut self, before_release: F) -> Result<()>
    where
        F: FnOnce(),
    {
        if self.released {
            before_release();
            return Ok(());
        }
        match &self.backend {
            LeaseBackend::Host { admission, slot } => {
                admission.release_before(*slot, self.bytes, before_release)?
            }
        }
        self.released = true;
        Ok(())
    }
}

impl Drop for MemoryAdmissionLease {
    fn drop(&mut self) {
        if !self.released && self.close().is_err() {
            std::process::abort();
        }
    }
}

#[cfg(feature = "nvjpeg2k")]
pub(crate) struct AdmissionAvailability {
    admission: MemoryAdmission,
    bytes: usize,
    generation: u64,
}

#[cfg(feature = "nvjpeg2k")]
impl AdmissionAvailability {
    pub(crate) fn wait(&self) -> Result<()> {
        self.wait_with(|| {})
    }

    fn wait_with(&self, before_wait: impl FnOnce()) -> Result<()> {
        let inner = &self.admission.inner;
        let state = inner
            .state
            .lock()
            .map_err(|_| Error::Internal("memory-admission lock poisoned".into()))?;
        before_wait();
        drop(
            inner
                .changed
                .wait_while(state, |state| {
                    inner.generation.load(Ordering::Acquire) == self.generation
                        && (state.current_bytes + state.reserved_bytes
                            > inner.capacity_bytes - self.bytes
                            || state.records.iter().all(Option::is_some))
                })
                .map_err(|_| Error::Internal("memory-admission lock poisoned".into()))?,
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "nvjpeg2k"))]
mod availability_tests {
    use super::*;

    // Merge tier: no CUDA. Transient try-lock contention is not capacity exhaustion.
    #[test]
    fn available_capacity_does_not_sleep_after_a_transient_lock_miss() {
        let admission = MemoryAdmission::try_new(16, 1).unwrap();
        let availability = admission.availability(16).unwrap();
        let guard = admission.inner.state.lock().unwrap();
        assert!(matches!(
            admission.try_admit(16, 4).unwrap(),
            MemoryAdmissionResult::WouldBlock
        ));
        drop(guard);
        availability.wait().unwrap();
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }

    #[test]
    fn blocked_wait_wakes_after_independent_release() {
        let admission = MemoryAdmission::try_new(16, 1).unwrap();
        let MemoryAdmissionResult::Acquired(mut lease) = admission.try_admit(16, 4).unwrap() else {
            panic!()
        };
        let availability = admission.availability(16).unwrap();
        let (observed, entered) = std::sync::mpsc::channel();
        let waiter =
            std::thread::spawn(move || availability.wait_with(|| observed.send(()).unwrap()));
        entered.recv().unwrap();
        lease.close().unwrap();
        waiter.join().unwrap().unwrap();
        assert_eq!(admission.info().unwrap().current_bytes, 0);
    }

    #[test]
    fn acquisition_notifies_even_when_capacity_is_full_again() {
        let admission = MemoryAdmission::try_new(16, 1).unwrap();
        let availability = admission.availability(16).unwrap();
        let MemoryAdmissionResult::Acquired(_lease) = admission.try_admit(16, 4).unwrap() else {
            panic!()
        };
        availability.wait().unwrap();
        assert_eq!(admission.info().unwrap().current_bytes, 16);
    }
}

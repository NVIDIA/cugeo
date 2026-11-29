// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda::ContextIdentity;
use crate::device_read::{DeviceReadPoolScheduler, DeviceReadPoolSlotLease};
use crate::memory_resource::{MemoryAdmission, MemoryAdmissionLease, MemoryAdmissionResult};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Mutex, Weak};

#[derive(Clone)]
struct SlotPolicy {
    capacities: Option<(usize, usize, usize)>,
    resources: Option<(MemoryResource, MemoryResource)>,
}

/// Shared nvTIFF slots and allocator policy. Clones share admission and
/// shutdown. The borrowed context must outlive every clone and execution.
#[derive(Clone)]
pub struct NvTiffPool(Arc<PoolOwner>);

struct PoolOwner {
    identity: ContextIdentity,
    admission: Mutex<Weak<PoolAdmission>>,
    scheduler: Arc<DeviceReadPoolScheduler>,
    policies: Vec<SlotPolicy>,
    slots: Mutex<Option<Vec<Option<NvTiffSlot>>>>,
    handles: Vec<AtomicUsize>,
}

struct PoolAdmission(MemoryAdmission);

struct BindingLease(Arc<crate::cuda::OneInFlight>);
impl Drop for BindingLease {
    fn drop(&mut self) {
        self.0.release();
    }
}

struct PoolLease {
    _binding: BindingLease,
    reused: bool,
    pool: NvTiffPool,
    slot: Option<NvTiffSlot>,
    claim: DeviceReadPoolSlotLease,
    _admission: Option<MemoryAdmissionLease>,
    _admission_owner: Option<Arc<PoolAdmission>>,
}

// Exclusive scheduler claims serialize SDK state; every use validates its context.
unsafe impl Send for NvTiffSlot {}

static POOL_PID: AtomicU32 = AtomicU32::new(0);
type ResourceKey = ((u32, u64), (usize, usize));
fn resource_key((device, pinned): &(MemoryResource, MemoryResource)) -> (usize, usize) {
    (
        device.native_handle() as usize,
        pinned.native_handle() as usize,
    )
}
static RESOURCE_POOLS: Mutex<Vec<(ResourceKey, Weak<PoolOwner>)>> = Mutex::new(Vec::new());
static DEFAULT_POOLS: Mutex<Vec<((u32, u64), Option<NvTiffPool>)>> = Mutex::new(Vec::new());

fn lock_pool<T>(mutex: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>> {
    mutex
        .lock()
        .map_err(|_| Error::Internal("nvTIFF pool mutex poisoned".into()))
}

fn pool_process() -> Result<()> {
    let pid = std::process::id();
    let owner = POOL_PID
        .compare_exchange(0, pid, AtomicOrdering::AcqRel, AtomicOrdering::Acquire)
        .unwrap_or_else(|p| p);
    crate::process_affinity::require_creator_process(
        if owner == 0 { pid } else { owner },
        "nvTIFF registry",
    )
}

impl NvTiffPool {
    fn create(policies: Vec<SlotPolicy>) -> Result<Self> {
        let count = policies.len();
        if count == 0 {
            return Err(Error::InvalidArgument("nvTIFF pool requires slots".into()));
        }
        pool_process()?;
        let identity = ContextIdentity::capture()?;
        Ok(Self(Arc::new(PoolOwner {
            identity,
            admission: Mutex::new(Weak::new()),
            scheduler: DeviceReadPoolScheduler::new(count)?,
            policies,
            slots: Mutex::new(Some((0..count).map(|_| None).collect())),
            handles: (0..count).map(|_| AtomicUsize::new(0)).collect(),
        })))
    }

    fn bounded(capacities: (usize, usize, usize)) -> Result<Self> {
        Self::create(vec![SlotPolicy {
            capacities: Some(capacities),
            resources: None,
        }])
    }

    /// Creates reusable slots sharing the supplied finite resource ledgers.
    /// Resources must match the current CUDA context/device. No SDK state or
    /// backing allocation is constructed before an execution acquires a slot.
    pub fn new(device: MemoryResource, pinned: MemoryResource, slots: usize) -> Result<Self> {
        let mut resources = Vec::new();
        resources.try_reserve_exact(slots).map_err(|_| {
            Error::ResourceLimit("nvTIFF slot configuration exceeds host capacity".into())
        })?;
        resources.resize(slots, (device, pinned));
        Self::members(resources, false)
    }

    pub(crate) fn members(
        resources: Vec<(MemoryResource, MemoryResource)>,
        require_empty: bool,
    ) -> Result<Self> {
        pool_process()?;
        let mut empty = true;
        for (device, pinned) in &resources {
            let (device, pinned) = validate_external_resources(device, pinned)?;
            empty &= [device, pinned].iter().all(|info| {
                info.current_bytes == 0
                    && info.pending_free_count == 0
                    && info.live_allocation_count == 0
            });
        }
        let pool = Self::create(
            resources
                .iter()
                .cloned()
                .map(|resources| SlotPolicy {
                    capacities: None,
                    resources: Some(resources),
                })
                .collect(),
        )?;
        let mut registry = lock_pool(&RESOURCE_POOLS)?;
        registry.retain(|(_, pool)| pool.strong_count() != 0);
        let key = pool.0.identity.key();
        if let Some(existing) = resources.iter().find_map(|pair| {
            registry.iter().find_map(|(k, v)| {
                (*k == (key, resource_key(pair)))
                    .then(|| v.upgrade())
                    .flatten()
            })
        }) {
            drop(registry);
            if existing.policies.len() != resources.len()
                || existing
                    .policies
                    .iter()
                    .zip(&resources)
                    .any(|(policy, pair)| {
                        policy.resources.as_ref().map(resource_key) != Some(resource_key(pair))
                    })
            {
                return Err(Error::InvalidArgument(
                    "nvTIFF resource pair conflicts with pool configuration".into(),
                ));
            }
            return Ok(Self(existing));
        }
        if require_empty && !empty {
            drop(registry);
            return Err(Error::InvalidArgument(
                "new device-read pool resources must be quiescent and empty".into(),
            ));
        }
        for pair in resources {
            registry.push(((key, resource_key(&pair)), Arc::downgrade(&pool.0)));
        }
        Ok(pool)
    }

    fn resources(resources: (MemoryResource, MemoryResource)) -> Result<Self> {
        pool_process()?;
        validate_external_resources(&resources.0, &resources.1)?;
        let key = (ContextIdentity::capture()?.key(), resource_key(&resources));
        let registry = lock_pool(&RESOURCE_POOLS)?;
        let found = registry
            .iter()
            .find_map(|(k, p)| (*k == key).then(|| p.upgrade()).flatten());
        drop(registry);
        match found {
            Some(pool) => Ok(Self(pool)),
            None => Self::new(resources.0, resources.1, 1),
        }
    }

    fn default_pool() -> Result<Self> {
        pool_process()?;
        let key = ContextIdentity::capture()?.key();
        let mut defaults = lock_pool(&DEFAULT_POOLS)?;
        if let Some((_, pool)) = defaults.iter().find(|(k, _)| *k == key) {
            return pool
                .clone()
                .ok_or_else(|| Error::InvalidArgument("nvTIFF default is shut down".into()));
        }
        let pool = Self::create(vec![
            SlotPolicy {
                capacities: None,
                resources: None
            };
            8
        ])?;
        defaults.push((key, Some(pool.clone())));
        Ok(pool)
    }

    /// Publishes this owner as the current context default before first use.
    /// An existing default or terminal shutdown rejects replacement.
    pub fn configure_default(&self) -> Result<()> {
        self.require_current()?;
        pool_process()?;
        let key = self.0.identity.key();
        let mut defaults = lock_pool(&DEFAULT_POOLS)?;
        if !self.accepting()? || defaults.iter().any(|(k, _)| *k == key) {
            return Err(Error::InvalidArgument(
                "nvTIFF default configuration is closed".into(),
            ));
        }
        defaults.push((key, Some(self.clone())));
        Ok(())
    }

    fn require_process(&self) -> Result<()> {
        crate::process_affinity::require_creator_process(self.0.identity.key().0, "nvTIFF pool")
    }

    fn require_current(&self) -> Result<()> {
        self.0.identity.validate()
    }

    pub(crate) fn accepting(&self) -> Result<bool> {
        self.require_process()?;
        Ok(lock_pool(&self.0.slots)?.is_some())
    }

    fn require_accepting(&self) -> Result<()> {
        if self.accepting()? {
            Ok(())
        } else {
            Err(Error::InvalidArgument("nvTIFF pool is shut down".into()))
        }
    }

    pub(crate) fn scheduler(&self) -> Arc<DeviceReadPoolScheduler> {
        Arc::clone(&self.0.scheduler)
    }

    fn attach_admission(&self, admission: &MemoryAdmission) -> Result<Arc<PoolAdmission>> {
        self.require_current()?;
        self.require_accepting()?;
        let mut configured = lock_pool(&self.0.admission)?;
        if let Some(owner) = configured.upgrade() {
            if !owner.0.same_owner(admission) {
                return Err(Error::InvalidArgument(
                    "nvTIFF pool admission conflicts".into(),
                ));
            }
            Ok(owner)
        } else {
            if self.0.scheduler.info().1 != 0 {
                return Err(Error::WouldBlock);
            }
            let owner = Arc::new(PoolAdmission(admission.clone()));
            *configured = Arc::downgrade(&owner);
            Ok(owner)
        }
    }

    /// Retires idle SDK storage without changing policy. Pending claims reject
    /// trim. Destruction and CUDA drain happen outside acquisition locks.
    pub fn trim(&self) -> Result<()> {
        self.require_current()?;
        let retired = {
            let mut slots = lock_pool(&self.0.slots)?;
            if self.0.scheduler.info().1 != 0 {
                return Err(Error::InvalidArgument(
                    "nvTIFF pool has pending executions".into(),
                ));
            }
            let slots = slots
                .as_mut()
                .ok_or_else(|| Error::InvalidArgument("nvTIFF pool is shut down".into()))?;
            slots
                .iter_mut()
                .filter_map(Option::take)
                .collect::<Vec<_>>()
        };
        for handle in &self.0.handles {
            handle.store(0, AtomicOrdering::Release);
        }
        drop(retired);
        Ok(())
    }

    /// Stops acquisitions through every alias. Pending executions remain valid.
    pub fn shutdown(&self) -> Result<()> {
        self.require_current()?;
        let retired = lock_pool(&self.0.slots)?.take();
        drop(retired);
        Ok(())
    }

    /// Retires idle slots of the current context default.
    pub fn trim_default() -> Result<()> {
        Self::default_pool()?.trim()
    }

    /// Removes the current default after shutting it down; its identity cannot reopen.
    pub fn shutdown_default() -> Result<()> {
        pool_process()?;
        let key = ContextIdentity::capture()?.key();
        let pool = {
            let mut defaults = lock_pool(&DEFAULT_POOLS)?;
            match defaults.iter().find(|(k, _)| *k == key) {
                Some((_, pool)) => pool.clone(),
                None => {
                    defaults.push((key, None));
                    None
                }
            }
        };
        if let Some(pool) = pool {
            pool.shutdown()?;
            let retired = lock_pool(&DEFAULT_POOLS)?
                .iter_mut()
                .find(|(k, _)| *k == key)
                .unwrap()
                .1
                .take();
            drop(retired);
        }
        Ok(())
    }

    unsafe fn acquire(
        &self,
        binding: &NvTiffPrepared,
        claim: Option<DeviceReadPoolSlotLease>,
        output_bytes: usize,
        stream: usize,
        raw_status: &mut c_int,
    ) -> Result<PoolLease> {
        self.require_current()?;
        crate::cuda::require_stream(binding.context, stream)?;
        self.require_accepting()?;
        binding
            .in_flight
            .try_acquire("nvTIFF prepared decoder already has a decode in flight")
            .map_err(|_| Error::WouldBlock)?;
        let binding_claim = BindingLease(Arc::clone(&binding.in_flight));
        let eligible = |index: usize| {
            binding.resource_key.map_or(true, |key| {
                self.0.policies[index]
                    .resources
                    .as_ref()
                    .is_some_and(|pair| key == resource_key(pair))
            })
        };
        let claim = claim
            .or_else(|| self.0.scheduler.try_acquire_matching(eligible))
            .ok_or(Error::WouldBlock)?;
        if !claim.belongs_to(&self.0.scheduler) || !eligible(claim.index) {
            return Err(Error::InvalidArgument(
                "nvTIFF slot/resource ownership conflicts".into(),
            ));
        }
        let index = claim.index;
        let slot = lock_pool(&self.0.slots)?
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("nvTIFF pool is shut down".into()))?[index]
            .take();
        let mut lease = PoolLease {
            _binding: binding_claim,
            reused: slot.is_some(),
            pool: self.clone(),
            slot,
            claim,
            _admission: None,
            _admission_owner: None,
        };
        let admission = lock_pool(&self.0.admission)?.upgrade();
        if let Some(admission) = admission {
            let policy = &self.0.policies[index];
            let (device, pinned, alignment) = if let Some((d, p)) = &policy.resources {
                let d = d.info()?;
                let p = p.info()?;
                (
                    d.hard_capacity_bytes as usize,
                    p.hard_capacity_bytes as usize,
                    d.guaranteed_alignment_bytes
                        .max(p.guaranteed_alignment_bytes) as usize,
                )
            } else {
                let (d, p, _) = policy.capacities.unwrap();
                (d, p, 256)
            };
            let bytes = output_bytes
                .checked_add(device)
                .and_then(|v| v.checked_add(pinned))
                .ok_or_else(|| Error::ResourceLimit("nvTIFF admission size overflows".into()))?;
            lease._admission = Some(match admission.0.try_admit(bytes, alignment)? {
                MemoryAdmissionResult::Acquired(lease) => lease,
                MemoryAdmissionResult::WouldBlock => return Err(Error::WouldBlock),
            });
            lease._admission_owner = Some(admission);
        }
        if let Some(slot) = lease.slot.as_mut() {
            slot.rebind(binding, stream, raw_status)?;
        } else {
            let policy = &self.0.policies[index];
            lease.slot = Some(with_resource_failures(policy.resources.as_ref(), || {
                NvTiffSlot::create(binding, policy, stream, raw_status)
            })?);
        }
        self.0.handles[index].store(
            lease.slot.as_ref().unwrap().handle as usize,
            AtomicOrdering::Release,
        );
        Ok(lease)
    }
}

impl Drop for PoolLease {
    fn drop(&mut self) {
        if self.pool.require_current().is_err() {
            std::process::abort();
        }
        if let Some(slot) = self.slot.as_mut() {
            unsafe { cugeo_raster_nvtiff_clear_caller_impl(slot.handle) };
            slot.stream = 0;
        }
        let retired = {
            let mut slots = self
                .pool
                .0
                .slots
                .lock()
                .unwrap_or_else(|_| std::process::abort());
            match slots.as_mut() {
                Some(slots) => {
                    slots[self.claim.index] = self.slot.take();
                    None
                }
                None => self.slot.take(),
            }
        };
        drop(retired);
    }
}

impl Drop for PoolOwner {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.identity.key().0);
    }
}

impl NvTiffSlot {
    unsafe fn rebind(
        &mut self,
        binding: &NvTiffPrepared,
        stream: usize,
        raw_status: &mut c_int,
    ) -> Result<()> {
        let base = binding.source.info()?;
        let formats = native_sample_formats(base)?;
        let path = binding.source.storage()?.nvtiff_file_path()?;
        let mut error = [0 as c_char; 512];
        let status = cugeo_raster_nvtiff_rebind_impl(
            self.handle,
            path.as_ptr().cast(),
            stream,
            binding.source.ifd_offset()?,
            base.width(),
            base.height(),
            base.bands(),
            base.bits_per_sample().as_ptr(),
            formats.as_ptr(),
            u32::from(base.raw_planar_configuration()),
            u32::from(base.raw_compression()),
            u32::from(base.raw_photometric()),
            error.as_mut_ptr(),
            error.len(),
            raw_status,
        );
        check_nvtiff_status(status, &error, "rebind nvTIFF source")?;
        self.source = binding.source.clone();
        self.stream = stream;
        if self.allocator_at_prepare.is_some() {
            self.allocator_at_prepare = Some(prepared_allocator_stats(self.handle)?);
        }
        Ok(())
    }
}

#[cfg(test)]
impl NvTiffPrepared {
    fn test_handle(&self) -> Result<*mut c_void> {
        let pool = self.pool.as_ref().unwrap();
        pool.require_current()?;
        let mut handle = pool.0.handles[0].load(AtomicOrdering::Acquire);
        if pool.0.scheduler.info().1 == 0 {
            let lease = unsafe { pool.acquire(self, None, 0, self.stream, &mut 0)? };
            handle = lease.slot.as_ref().unwrap().handle as usize;
        }
        Ok(handle as *mut c_void)
    }
}

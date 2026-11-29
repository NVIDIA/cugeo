// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub(crate) struct DeviceReadPoolScheduler {
    available: Box<[AtomicBool]>,
    next: AtomicUsize,
    requests: AtomicU64,
    acquired: AtomicU64,
    would_block: AtomicU64,
    live: AtomicUsize,
    live_high_water: AtomicUsize,
}

impl DeviceReadPoolScheduler {
    pub(crate) fn new(count: usize) -> Result<Arc<Self>> {
        let mut available = Vec::new();
        available
            .try_reserve_exact(count)
            .map_err(|_| Error::ResourceLimit("reserve device-read decoder slots".into()))?;
        available.resize_with(count, || AtomicBool::new(true));
        Ok(Arc::new(Self {
            available: available.into_boxed_slice(),
            next: AtomicUsize::new(0),
            requests: AtomicU64::new(0),
            acquired: AtomicU64::new(0),
            would_block: AtomicU64::new(0),
            live: AtomicUsize::new(0),
            live_high_water: AtomicUsize::new(0),
        }))
    }

    fn saturating_increment(counter: &AtomicU64) {
        let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            Some(value.saturating_add(1))
        });
    }

    pub(crate) fn try_acquire(self: &Arc<Self>) -> Option<DeviceReadPoolSlotLease> {
        self.try_acquire_matching(|_| true)
    }

    pub(crate) fn try_acquire_matching(
        self: &Arc<Self>,
        eligible: impl Fn(usize) -> bool,
    ) -> Option<DeviceReadPoolSlotLease> {
        Self::saturating_increment(&self.requests);
        let count = self.available.len();
        let start = self.next.fetch_add(1, Ordering::Relaxed) % count;
        for offset in 0..count {
            let index = (start + offset) % count;
            if eligible(index)
                && self.available[index]
                    .compare_exchange(true, false, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                self.next.store((index + 1) % count, Ordering::Relaxed);
                Self::saturating_increment(&self.acquired);
                let live = self.live.fetch_add(1, Ordering::AcqRel) + 1;
                let _ = self.live_high_water.fetch_update(
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                    |high| Some(high.max(live)),
                );
                return Some(DeviceReadPoolSlotLease {
                    scheduler: Arc::clone(self),
                    index,
                    released: false,
                });
            }
        }
        Self::saturating_increment(&self.would_block);
        None
    }

    pub(crate) fn info(&self) -> (usize, usize, usize, u64, u64, u64) {
        let available = self
            .available
            .iter()
            .filter(|slot| slot.load(Ordering::Acquire))
            .count();
        (
            available,
            self.live.load(Ordering::Acquire),
            self.live_high_water.load(Ordering::Acquire),
            self.requests.load(Ordering::Relaxed),
            self.acquired.load(Ordering::Relaxed),
            self.would_block.load(Ordering::Relaxed),
        )
    }

    fn pool_info(&self, open: bool) -> (usize, usize, usize, u64, u64, u64) {
        let mut facts = self.info();
        if !open {
            facts.0 = 0;
        }
        facts
    }
}

pub(crate) struct DeviceReadPoolSlotLease {
    scheduler: Arc<DeviceReadPoolScheduler>,
    pub(crate) index: usize,
    released: bool,
}

fn prepare_pool_members<T, I, F>(members: I, count: usize, mut prepare: F) -> Result<Vec<T>>
where
    I: IntoIterator,
    F: FnMut(I::Item) -> Result<T>,
{
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(count)
        .map_err(|_| Error::ResourceLimit("reserve prepared decoder pool".into()))?;
    for member in members {
        prepared.push(prepare(member)?);
    }
    Ok(prepared)
}

impl DeviceReadPoolSlotLease {
    pub(crate) fn belongs_to(&self, scheduler: &Arc<DeviceReadPoolScheduler>) -> bool {
        Arc::ptr_eq(&self.scheduler, scheduler)
    }

    pub(crate) fn release(&mut self) {
        self.release_after_live_decrement(|| {});
    }

    fn release_after_live_decrement(&mut self, before_publish: impl FnOnce()) {
        if self.released {
            return;
        }
        self.released = true;
        let previous_live = self.scheduler.live.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous_live > 0);
        before_publish();
        self.scheduler.available[self.index].store(true, Ordering::Release);
    }
}

impl Drop for DeviceReadPoolSlotLease {
    fn drop(&mut self) {
        self.release();
    }
}

/// Bounded pool of prepared decoders used by the generic device-read path.
pub struct DeviceReadPreparedPool {
    #[cfg(feature = "nvtiff")]
    owner: Option<crate::nvtiff::NvTiffPool>,
    plan: Arc<DeviceReadPlan>,
    prepared: Option<Vec<DeviceReadPrepared>>,
    scheduler: Arc<DeviceReadPoolScheduler>,
    admission: MemoryAdmission,
    policy: DeviceReadPoolPolicy,
    context: usize,
    device_ordinal: i32,
    retained_capacity_limit_bytes: usize,
    retained_capacity_bytes: usize,
    prepared_retained_bytes: usize,
    preparation_time_ns: u64,
}

impl DeviceReadPreparedPool {
    /// Installs this pool's slots, resource pairs and admission as the current
    /// context's nvTIFF default before its first default binding. Scalar,
    /// prepared and affine reads then borrow the same slots as this facade.
    /// Closing this facade leaves installed slots and pending executions valid.
    /// Admission remains associated while any binding or admitted execution
    /// retains it; a different live association is rejected as invalid.
    pub fn configure_default(&self) -> Result<()> {
        #[cfg(feature = "nvtiff")]
        {
            self.owner
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("device-read pool is closed".into()))?
                .configure_default()
        }
        #[cfg(not(feature = "nvtiff"))]
        {
            Err(Error::Unsupported(
                "device-read pools require nvtiff".into(),
            ))
        }
    }

    unsafe fn new(
        plan: Arc<DeviceReadPlan>,
        options: DeviceReadPoolPrepareOptions,
    ) -> Result<Self> {
        let started = Instant::now();
        let mut current = std::ptr::null_mut();
        if unsafe { crate::cuda::current_context_raw(&mut current) } != 0 || current.is_null() {
            return Err(Error::CudaUnavailable(
                "device-read decoder pool requires a current CUDA context".into(),
            ));
        }
        let context = current as usize;
        let mut device_ordinal = None;
        let mut streams = std::collections::HashSet::new();
        streams
            .try_reserve(options.members.len())
            .map_err(|_| Error::ResourceLimit("reserve decoder-pool stream identities".into()))?;
        let mut resources = std::collections::HashSet::new();
        let resource_count =
            options.members.len().checked_mul(2).ok_or_else(|| {
                Error::ResourceLimit("decoder-pool resource count overflows".into())
            })?;
        resources
            .try_reserve(resource_count)
            .map_err(|_| Error::ResourceLimit("reserve decoder-pool resource identities".into()))?;
        let mut retained_capacity_bytes = 0usize;
        for (index, member) in options.members.iter().enumerate() {
            if !streams.insert(if member.stream == 0 { 1 } else { member.stream }) {
                return Err(Error::InvalidArgument(format!(
                    "device-read decoder-pool member {index} requires a unique stream"
                )));
            }
            for resource in [&member.device_resource, &member.pinned_resource] {
                if !resources.insert(resource.native_handle() as usize) {
                    return Err(Error::InvalidArgument(format!(
                        "device-read decoder-pool member {index} requires distinct memory-resource owners"
                    )));
                }
            }
            let (device, pinned) = MemoryResource::require_pair_binding(
                &format!("device-read decoder-pool member {index}"),
                &member.device_resource,
                &member.pinned_resource,
                context,
            )?;
            if device_ordinal.is_some_and(|value| value != device.device_ordinal) {
                return Err(Error::InvalidArgument(
                    "all device-read decoder-pool resources must share one CUDA device".into(),
                ));
            }
            device_ordinal = Some(device.device_ordinal);
            let device_capacity = usize::try_from(device.hard_capacity_bytes).map_err(|_| {
                Error::ResourceLimit("device resource capacity does not fit usize".into())
            })?;
            let pinned_capacity = usize::try_from(pinned.hard_capacity_bytes).map_err(|_| {
                Error::ResourceLimit("pinned resource capacity does not fit usize".into())
            })?;
            retained_capacity_bytes = retained_capacity_bytes
                .checked_add(device_capacity)
                .and_then(|value| value.checked_add(pinned_capacity))
                .ok_or_else(|| {
                    Error::ResourceLimit("decoder-pool retained capacity overflows".into())
                })?;
        }
        if retained_capacity_bytes > options.retained_capacity_limit_bytes {
            return Err(Error::ResourceLimit(format!(
                "device-read decoder pool requires {retained_capacity_bytes} retained-capacity bytes but limit is {}",
                options.retained_capacity_limit_bytes
            )));
        }
        crate::cuda::require_context(context)?;
        #[cfg(feature = "nvtiff")]
        let owner = crate::nvtiff::NvTiffPool::members(
            options
                .members
                .iter()
                .map(|m| (m.device_resource.clone(), m.pinned_resource.clone()))
                .collect(),
            true,
        )?;
        #[cfg(feature = "nvtiff")]
        let scheduler = owner.scheduler();
        #[cfg(not(feature = "nvtiff"))]
        let scheduler = DeviceReadPoolScheduler::new(options.members.len())?;
        let member_count = options.members.len();
        let prepared = prepare_pool_members(options.members, member_count, |member| {
            plan.prepare(
                member.stream,
                DeviceReadPrepareOptions::new(
                    member.device_resource,
                    member.pinned_resource,
                    options.admission.clone(),
                ),
            )
        })?;
        let mut prepared_retained_bytes = 0usize;
        for member in &prepared {
            let (device, pinned) = member.memory_resource_info()?;
            let device_current = usize::try_from(device.current_bytes).map_err(|_| {
                Error::ResourceLimit("device retained bytes do not fit usize".into())
            })?;
            let pinned_current = usize::try_from(pinned.current_bytes).map_err(|_| {
                Error::ResourceLimit("pinned retained bytes do not fit usize".into())
            })?;
            prepared_retained_bytes = prepared_retained_bytes
                .checked_add(device_current)
                .and_then(|value| value.checked_add(pinned_current))
                .ok_or_else(|| {
                    Error::ResourceLimit("decoder-pool prepared retained bytes overflow".into())
                })?;
        }
        if prepared_retained_bytes > retained_capacity_bytes {
            return Err(Error::Internal(
                "decoder-pool prepared retained bytes exceed exact resource capacities".into(),
            ));
        }
        Ok(Self {
            plan,
            prepared: Some(prepared),
            #[cfg(feature = "nvtiff")]
            owner: Some(owner),
            scheduler,
            admission: options.admission,
            policy: options.policy,
            context,
            device_ordinal: device_ordinal.expect("nonempty members validated"),
            retained_capacity_limit_bytes: options.retained_capacity_limit_bytes,
            retained_capacity_bytes,
            prepared_retained_bytes,
            preparation_time_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
        })
    }

    pub fn plan(&self) -> &DeviceReadPlan {
        self.plan.as_ref()
    }
    pub const fn context(&self) -> usize {
        self.context
    }
    pub const fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }
    /// Configured decoder count, retained as a historical fact after close.
    pub fn decoder_count(&self) -> usize {
        self.scheduler.available.len()
    }

    pub fn info(&self) -> Result<DeviceReadPoolInfo> {
        #[cfg(feature = "nvtiff")]
        let open = self
            .owner
            .as_ref()
            .map_or(Ok(false), |owner| owner.accepting())?;
        #[cfg(not(feature = "nvtiff"))]
        let open = !self.is_closed();
        let (available, live, high, requests, acquired, would_block) =
            self.scheduler.pool_info(open);
        Ok(DeviceReadPoolInfo {
            policy: self.policy,
            context: self.context,
            device_ordinal: self.device_ordinal,
            decoder_count: self.scheduler.available.len(),
            retained_capacity_limit_bytes: self.retained_capacity_limit_bytes,
            retained_capacity_bytes: self.retained_capacity_bytes,
            prepared_retained_bytes: self.prepared_retained_bytes,
            preparation_time_ns: self.preparation_time_ns,
            available_decoders: available,
            live_executions: live,
            live_executions_high_water: high,
            submission_requests: requests,
            acquired_submissions: acquired,
            would_block_submissions: would_block,
            admission: self.admission.info()?,
        })
    }

    pub fn explain_json(&self) -> Result<String> {
        Ok(self.info()?.explain_json())
    }

    /// Nonblockingly select one explicit decoder and submit the whole plan.
    ///
    /// # Safety
    /// Destination allocations must satisfy the plan and remain valid until
    /// the returned execution is successfully closed.
    pub unsafe fn enqueue<'a>(
        &self,
        requests: Vec<DeviceReadRequest<'a>>,
    ) -> std::result::Result<DeviceReadExecution<'a>, DeviceReadSubmissionError> {
        if let Err(error) = validate_request_array(&requests, self.plan.specifications()) {
            return Err(classify_submission_error(self.plan.backend_policy, error));
        }
        let prepared = self
            .prepared
            .as_ref()
            .ok_or_else(|| DeviceReadSubmissionError {
                status: DeviceReadStatus::BackendRejected,
                raw_backend_status: None,
                source: Error::InvalidArgument(
                    "prepared device-read decoder pool is closed".into(),
                ),
            })?;
        let lease = self
            .scheduler
            .try_acquire()
            .ok_or_else(|| DeviceReadSubmissionError {
                status: DeviceReadStatus::WouldBlock,
                raw_backend_status: None,
                source: Error::WouldBlock,
            })?;
        let index = lease.index;
        match prepared[index].enqueue_reserved(requests, Some(lease)) {
            Ok(mut execution) => {
                execution.pool_selection = Some(DeviceReadPoolSelectionReceipt {
                    policy: self.policy,
                    decoder_index: index,
                    decoder_count: prepared.len(),
                    stream: prepared[index].stream(),
                    retained_capacity_limit_bytes: self.retained_capacity_limit_bytes,
                    retained_capacity_bytes: self.retained_capacity_bytes,
                    prepared_retained_bytes: self.prepared_retained_bytes,
                });
                Ok(execution)
            }
            Err(error) => Err(error),
        }
    }

    /// Close every prepared decoder under the captured current context.
    /// Active executions retain their native decoder/resource/stream owners.
    pub fn close(&mut self) -> Result<()> {
        let Some(prepared) = self.prepared.as_mut() else {
            return Ok(());
        };
        crate::cuda::require_context(self.context)?;
        for member in prepared.iter_mut() {
            member.close()?;
        }
        self.prepared = None;
        #[cfg(feature = "nvtiff")]
        {
            self.owner = None;
        }
        Ok(())
    }

    pub const fn is_closed(&self) -> bool {
        self.prepared.is_none()
    }
}

impl Drop for DeviceReadPreparedPool {
    fn drop(&mut self) {
        if self.prepared.is_none() {
            return;
        }
        let Ok(guard) = crate::cuda::activate_context(self.context) else {
            std::process::abort();
        };
        if self.close().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
    }
}

#[cfg(feature = "nvtiff")]
#[derive(Clone, Copy)]
pub(crate) struct ResourceFailureCounters {
    capacity: u64,
    tracker: u64,
}

#[cfg(feature = "nvtiff")]
impl ResourceFailureCounters {
    pub(crate) const fn rejection_grew_since(self, before: Self) -> bool {
        self.capacity > before.capacity || self.tracker > before.tracker
    }
}

#[cfg(feature = "nvtiff")]
pub(crate) fn resource_failure_counters(
    device: &MemoryResource,
    pinned: &MemoryResource,
) -> Result<ResourceFailureCounters> {
    let device = device.info()?;
    let pinned = pinned.info()?;
    Ok(ResourceFailureCounters {
        capacity: device
            .capacity_failures
            .saturating_add(pinned.capacity_failures),
        tracker: device
            .tracker_failures
            .saturating_add(pinned.tracker_failures),
    })
}

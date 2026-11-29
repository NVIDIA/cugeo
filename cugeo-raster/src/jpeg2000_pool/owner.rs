// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::PoolConfig;
use crate::jpeg2000_batch::{
    self, BatchSubmission, Jpeg2000BatchOptions, Jpeg2000BatchOutputSpec, Jpeg2000BatchReceipt,
    Jpeg2000LanePool,
};
use crate::memory_resource::{MemoryAdmission, MemoryAdmissionResult, MemoryResourceInfo};
use crate::{Error, Jpeg2000Source, Result, Window};
use std::sync::{Arc, Mutex};

/// Dropping a reference releases only that reference. Shutdown is explicit and shared.
#[derive(Clone)]
pub struct Pool {
    inner: Option<PoolHandle>,
}

#[derive(Clone)]
struct PoolHandle {
    shared: Arc<Mutex<Jpeg2000LanePool>>,
    acquisition: Arc<Mutex<()>>,
    config: PoolConfig,
}

/// Successful factory control result. WouldBlock reserves nothing and submits no
/// work; retry after admission becomes available. Acquired clones share one lease.
pub enum PoolAcquisition {
    Acquired(Pool),
    WouldBlock,
}

/// Resource-wide requested-byte/record accounting and shared acquisition state.
/// Lane counts are per bank; two banks share aggregate resources and admission.
pub struct PoolInfo {
    pub device: MemoryResourceInfo,
    pub pinned: MemoryResourceInfo,
    pub decoder_lanes: usize,
    /// Maximum lane capacity per bank; both banks share the configured resources.
    pub lane_ceiling: usize,
    /// Committed reusable capacity per bank, not the aggregate native slot count.
    pub warmed_lanes: usize,
    pub state_capacity: usize,
    pub warmed_states: usize,
    pub leased_states: usize,
    pub admission_capacity_bytes: Option<usize>,
    pub pending_banks: usize,
    pub shutdown: bool,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pool")
            .field(
                "context",
                &self.inner.as_ref().map(|handle| handle.config.context()),
            )
            .finish_non_exhaustive()
    }
}

impl Pool {
    /// Reserves the device capacity once before any decoder/storage work.
    pub fn create(config: &PoolConfig) -> Result<PoolAcquisition> {
        config.require_current()?;
        let lease = match config.admission() {
            Some(admission) => match admission.try_admit(config.device_bytes(), 4)? {
                MemoryAdmissionResult::Acquired(lease) => Some(lease),
                MemoryAdmissionResult::WouldBlock => return Ok(PoolAcquisition::WouldBlock),
            },
            None => None,
        };
        let owner = Jpeg2000LanePool::from_config(config.clone(), lease)?;
        let shared = Arc::new(Mutex::new(owner));
        Ok(PoolAcquisition::Acquired(Self {
            inner: Some(PoolHandle {
                acquisition: Arc::new(Mutex::new(())),
                shared,
                config: config.clone(),
            }),
        }))
    }

    fn handle(&self) -> Result<&PoolHandle> {
        self.inner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 pool handle is closed".into()))
    }

    /// Borrows immutable policy while this handle is open; closed handles return code 1.
    pub fn config(&self) -> Result<&PoolConfig> {
        Ok(&self.handle()?.config)
    }

    pub(crate) fn shared(&self) -> Result<Arc<Mutex<Jpeg2000LanePool>>> {
        self.require_process()?;
        Ok(Arc::clone(&self.handle()?.shared))
    }

    pub(crate) fn resolve(pool: Option<&Self>, context: usize) -> Result<Self> {
        loop {
            match Self::try_resolve(pool, context)? {
                Ok(pool) => return Ok(pool),
                Err(availability) => availability.wait()?,
            }
        }
    }

    pub(crate) fn try_resolve(
        pool: Option<&Self>,
        context: usize,
    ) -> Result<std::result::Result<Self, crate::jpeg2000_batch::BatchAvailability>> {
        if let Some(pool) = pool {
            pool.require_process()?;
        }
        PoolConfig::require_context(context)?;
        let pool = match pool {
            Some(pool) => pool.clone(),
            None => match super::defaults::lookup_control()? {
                Ok(pool) => pool,
                Err(availability) => return Ok(Err(availability)),
            },
        };
        pool.require_current()?;
        if pool.config()?.context() != context {
            return Err(Error::InvalidArgument(
                "JPEG2000 operation context conflicts with pool".into(),
            ));
        }
        Ok(Ok(pool))
    }

    pub(crate) fn require_resources(
        &self,
        resources: Option<&(
            crate::memory_resource::MemoryResource,
            crate::memory_resource::MemoryResource,
        )>,
    ) -> Result<()> {
        self.require_current()?;
        let config = self.config()?;
        if resources.is_some_and(|pair| {
            pair.0.native_handle() != config.resources().0.native_handle()
                || pair.1.native_handle() != config.resources().1.native_handle()
        }) {
            return Err(Error::InvalidArgument(
                "JPEG2000 resources conflict with pool".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn inherit_scalar(
        &self,
        options: &crate::Jpeg2000PrepareOptions,
    ) -> Result<crate::Jpeg2000PrepareOptions> {
        let effective = self.config()?.inherit(Jpeg2000BatchOptions {
            context: options.context(),
            stream: options.stream(),
            max_compressed_bytes: options.max_compressed_bytes(),
            device_scratch: options.device_scratch(),
            pinned_scratch: options.pinned_scratch(),
            decoder_lanes: 0,
            arena_capacity_bytes: 0,
            native_capacity_bytes: 0,
        })?;
        Ok(options
            .clone()
            .inherit_scratch(effective.device_scratch, effective.pinned_scratch))
    }

    /// Resolves an iterator's output gate without another native reservation.
    /// A configured admission is retained for the pool lifetime; numeric omission
    /// inherits it. Otherwise the budget defaults to 1 GiB and deducts the
    /// finite native capacity. The unbounded default makes no deduction.
    /// `output_records` sizes a local gate from the caller's bounded live-backing schedule.
    /// A requested owner must be the actual configured owner, by Arc identity.
    pub fn resolve_output_admission(
        &self,
        budget_bytes: Option<usize>,
        requested_owner: Option<&MemoryAdmission>,
        output_records: usize,
    ) -> Result<MemoryAdmission> {
        self.require_current()?;
        resolve_output_admission(
            self.config()?.device_bytes(),
            self.config()?.admission(),
            budget_bytes,
            requested_owner,
            output_records,
        )
    }

    pub(crate) fn require_current(&self) -> Result<()> {
        self.config()?.require_current()
    }

    pub fn info(&self) -> Result<PoolInfo> {
        self.require_current()?;
        self.handle()?
            .shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?
            .info()
    }

    /// Releases this reference in its current captured context. Validation errors
    /// preserve the handle for retry; repeated successful close is harmless.
    /// Inherited explicit close returns InvalidArgument before locks/CUDA. Dropping
    /// an inherited live handle or failing final cleanup aborts the process.
    pub fn close(&mut self) -> Result<()> {
        if self.inner.is_none() {
            return Ok(());
        }
        self.require_current()?;
        self.inner = None;
        Ok(())
    }

    pub(crate) fn require_process(&self) -> Result<()> {
        self.config()?.require_process()
    }

    /// Stops acquisitions across all shared references without cancelling retained work.
    pub fn shutdown(&self) -> Result<()> {
        self.begin_shutdown()
    }

    /// Rejects future submissions and wakes waiters; retained work completes normally.
    pub(crate) fn begin_shutdown(&self) -> Result<()> {
        self.require_current()?;
        self.handle()?
            .shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?
            .begin_shutdown()
    }

    /// Retires idle storage while retaining policy, resource owners and admission.
    /// Pending work through any alias returns InvalidArgument (code 1).
    pub fn trim(&self) -> Result<()> {
        self.require_current()?;
        let _acquisition = self
            .handle()?
            .acquisition
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 acquisition mutex poisoned".into()))?;
        self.handle()?
            .shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?
            .trim()
    }

    /// Waits on the owned availability generation without retaining acquisition locks.
    /// Indexes are one-based, preserve order and repeats, and match output bands.
    /// `None` selects all source bands. An invalid index or count returns InvalidArgument.
    ///
    /// # Safety
    /// The output must describe writable device storage in the configured context.
    /// Keep its written bytes exclusive to this operation. The storage, context and caller
    /// stream must remain valid throughout the call.
    pub unsafe fn read_many(
        &self,
        source: &Jpeg2000Source,
        windows: &[Window],
        output: Jpeg2000BatchOutputSpec,
        options: Jpeg2000BatchOptions,
        indexes: Option<&[u32]>,
    ) -> Result<Jpeg2000BatchReceipt> {
        loop {
            match unsafe { self.submit(source, windows, output, options, indexes)? } {
                BatchSubmission::Submitted(mut pending) => return pending.complete(),
                BatchSubmission::Busy(availability) => availability.wait()?,
            }
        }
    }

    /// Submits through the shared bounded executor, or returns owned availability.
    /// Indexes are one-based, preserve order and repeats, and match output bands.
    /// `None` selects all source bands. An invalid index or count returns InvalidArgument.
    ///
    /// # Safety
    /// The output must describe writable device storage in the configured context.
    /// Keep its written bytes exclusive to this operation. The storage, context and caller
    /// stream must remain valid until the pending owner completes or closes
    /// successfully, including after a completion error.
    pub unsafe fn submit(
        &self,
        source: &Jpeg2000Source,
        windows: &[Window],
        output: Jpeg2000BatchOutputSpec,
        options: Jpeg2000BatchOptions,
        indexes: Option<&[u32]>,
    ) -> Result<BatchSubmission> {
        let options = self.config()?.inherit(options)?;
        self.submit_inherited(source, windows, output, options, indexes)
    }

    pub(crate) unsafe fn submit_source(
        &self,
        source: &Jpeg2000Source,
        windows: &[Window],
        output: Jpeg2000BatchOutputSpec,
        options: Jpeg2000BatchOptions,
        resources: Option<&(crate::MemoryResource, crate::MemoryResource)>,
        indexes: Option<&[u32]>,
    ) -> Result<BatchSubmission> {
        self.require_resources(resources)?;
        let options = if resources.is_some() {
            self.config()?.inherit_source_pair(options)?
        } else {
            self.config()?.inherit(options)?
        };
        self.submit_inherited(source, windows, output, options, indexes)
    }

    unsafe fn submit_inherited(
        &self,
        source: &Jpeg2000Source,
        windows: &[Window],
        output: Jpeg2000BatchOutputSpec,
        options: Jpeg2000BatchOptions,
        indexes: Option<&[u32]>,
    ) -> Result<BatchSubmission> {
        self.submit_bindings(
            &[source],
            jpeg2000_batch::BatchSelection::Source(indexes),
            windows,
            output,
            options,
        )
    }

    pub(crate) unsafe fn submit_bindings(
        &self,
        sources: &[&Jpeg2000Source],
        selection: jpeg2000_batch::BatchSelection<'_>,
        windows: &[Window],
        output: Jpeg2000BatchOutputSpec,
        options: Jpeg2000BatchOptions,
    ) -> Result<BatchSubmission> {
        jpeg2000_batch::submit_shared(
            sources,
            selection,
            windows,
            output,
            options,
            &self.handle()?.shared,
            &self.handle()?.acquisition,
        )
    }
}

fn resolve_output_admission(
    native_bytes: usize,
    configured: Option<&MemoryAdmission>,
    budget_bytes: Option<usize>,
    requested_owner: Option<&MemoryAdmission>,
    output_records: usize,
) -> Result<MemoryAdmission> {
    if output_records == 0 || budget_bytes == Some(0) {
        return Err(Error::InvalidArgument(
            "output budget and record bound must be positive".into(),
        ));
    }
    if requested_owner.is_some_and(|owner| !configured.is_some_and(|c| c.same_owner(owner))) {
        return Err(Error::InvalidArgument(
            "output admission conflicts with pool owner".into(),
        ));
    }
    if let Some(owner) = configured {
        let capacity = owner.info()?.capacity_bytes;
        if budget_bytes.is_some_and(|bytes| bytes != capacity) {
            return Err(Error::InvalidArgument(
                "output budget conflicts with pool admission".into(),
            ));
        }
        if capacity <= native_bytes {
            return Err(Error::ResourceLimit(
                "resource limit: no JPEG2000 output envelope remains".into(),
            ));
        }
        return Ok(owner.clone());
    }
    let reserved_bytes = if native_bytes == usize::MAX {
        0
    } else {
        native_bytes
    };
    let capacity = budget_bytes
        .unwrap_or(1 << 30)
        .checked_sub(reserved_bytes)
        .filter(|capacity| *capacity > 0)
        .ok_or_else(|| {
            Error::ResourceLimit("resource limit: no JPEG2000 output envelope remains".into())
        })?;
    MemoryAdmission::try_new(capacity, output_records)
}

#[cfg(test)]
mod output_admission_tests {
    use super::*;

    // Merge tier: budgets are local envelopes; only an actual configured owner is shared.
    #[test]
    fn configured_identity_and_omitted_equal_conflicting_budgets() {
        let owner = MemoryAdmission::try_new(1024, 4).unwrap();
        let impostor = MemoryAdmission::try_new(1024, 4).unwrap();
        let MemoryAdmissionResult::Acquired(_native) = owner.try_admit(512, 4).unwrap() else {
            panic!()
        };
        for budget in [None, Some(1024)] {
            let output =
                resolve_output_admission(512, Some(&owner), budget, Some(&owner.clone()), 3)
                    .unwrap();
            assert!(output.same_owner(&owner));
            assert_eq!(output.info().unwrap().current_bytes, 512);
            assert_eq!(output.info().unwrap().acquired, 1);
        }
        assert!(matches!(
            resolve_output_admission(512, Some(&owner), Some(1023), None, 3),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            resolve_output_admission(512, Some(&owner), None, Some(&impostor), 3),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            resolve_output_admission(512, None, None, Some(&owner), 3),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn numeric_envelopes_exclude_native_and_remain_independent() {
        let first = resolve_output_admission(512, None, Some(1024), None, 3).unwrap();
        let second = resolve_output_admission(512, None, Some(1024), None, 3).unwrap();
        assert!(!first.same_owner(&second));
        let MemoryAdmissionResult::Acquired(_output) = first.try_admit(512, 4).unwrap() else {
            panic!()
        };
        assert_eq!(first.info().unwrap().current_bytes, 512);
        assert_eq!(second.info().unwrap().current_bytes, 0);
        assert_eq!(second.info().unwrap().record_capacity, 3);
        assert_eq!(
            resolve_output_admission(512, None, None, None, 3)
                .unwrap()
                .info()
                .unwrap()
                .capacity_bytes,
            (1 << 30) - 512
        );
        for (budget, expected) in [(None, 1 << 30), (Some(1024), 1024)] {
            let gate = resolve_output_admission(usize::MAX, None, budget, None, 3).unwrap();
            assert_eq!(gate.info().unwrap().capacity_bytes, expected);
        }
        for budget in [1, 511, 512] {
            assert!(matches!(
                resolve_output_admission(512, None, Some(budget), None, 3),
                Err(Error::ResourceLimit(_))
            ));
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One pool per process and live CUDA context. Borrowed contexts must
//! outlive every retained pool, pending execution, availability token and resource.
//! Call shutdown before destroying a context; static registry state performs no
//! implicit CUDA cleanup at process exit. Inherited registry state is unusable.

use super::{Pool, PoolAcquisition, PoolConfig};
use crate::cuda::ContextIdentity;
use crate::jpeg2000_batch::BatchAvailability;
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

enum Entry {
    Configured(PoolConfig),
    Published(Pool),
    Shutdown(Option<Pool>),
}

struct Registry {
    pid: AtomicU32,
    entries: Mutex<BTreeMap<(u32, u64), Entry>>,
}

static REGISTRY: Registry = Registry::new();

impl Registry {
    const fn new() -> Self {
        Self {
            pid: AtomicU32::new(0),
            entries: Mutex::new(BTreeMap::new()),
        }
    }

    fn require_process(&self) -> Result<()> {
        let pid = std::process::id();
        let owner = self
            .pid
            .compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire)
            .unwrap_or_else(|owner| owner);
        if owner != 0 && owner != pid {
            return Err(Error::InvalidArgument(
                "JPEG2000 default registry belongs to another process".into(),
            ));
        }
        Ok(())
    }

    fn identity(&self) -> Result<ContextIdentity> {
        self.require_process()?;
        let identity = ContextIdentity::capture()?;
        identity.validate()?;
        Ok(identity)
    }

    fn configure(&self, config: &PoolConfig) -> Result<()> {
        self.require_process()?;
        config.require_current()?;
        let identity = self.identity()?;
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 default registry mutex poisoned".into()))?;
        if matches!(
            entries.get(&identity.key()),
            Some(Entry::Published(_) | Entry::Shutdown(_))
        ) {
            return Err(closed_configuration());
        }
        let replaced = entries.insert(identity.key(), Entry::Configured(config.clone()));
        if let Some(Entry::Configured(config)) = &replaced {
            if let Some(admission) = config.admission() {
                admission.wake_waiters()?;
            }
        }
        drop(entries);
        drop(replaced);
        Ok(())
    }

    fn lookup(&self) -> Result<PoolAcquisition> {
        self.lookup_control(false).map(|result| result.0)
    }

    fn lookup_control(&self, reader: bool) -> Result<(PoolAcquisition, Option<BatchAvailability>)> {
        let identity = self.identity()?;
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 default registry mutex poisoned".into()))?;
        let entry = match entries.entry(identity.key()) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let config = PoolConfig::automatic(identity.context())?;
                return match Pool::create(&config)? {
                    PoolAcquisition::WouldBlock => Ok((PoolAcquisition::WouldBlock, None)),
                    PoolAcquisition::Acquired(pool) => {
                        entry.insert(Entry::Published(pool.clone()));
                        Ok((PoolAcquisition::Acquired(pool), None))
                    }
                };
            }
        };
        match entry {
            Entry::Published(pool) => Ok((PoolAcquisition::Acquired(pool.clone()), None)),
            Entry::Shutdown(_) => Err(closed_configuration()),
            Entry::Configured(config) => {
                let availability = if reader {
                    BatchAvailability::initialization(config.clone())?
                } else {
                    None
                };
                match Pool::create(config)? {
                    PoolAcquisition::WouldBlock => Ok((PoolAcquisition::WouldBlock, availability)),
                    PoolAcquisition::Acquired(pool) => {
                        *entry = Entry::Published(pool.clone());
                        Ok((PoolAcquisition::Acquired(pool), None))
                    }
                }
            }
        }
    }

    fn shutdown(&self) -> Result<()> {
        let identity = self.identity()?;
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 default registry mutex poisoned".into()))?;
        let entry = entries
            .entry(identity.key())
            .or_insert(Entry::Shutdown(None));
        let replaced = match entry {
            Entry::Shutdown(_) => None,
            _ => Some(std::mem::replace(entry, Entry::Shutdown(None))),
        };
        let retired_config = match replaced {
            Some(Entry::Published(pool)) => {
                *entry = Entry::Shutdown(Some(pool));
                None
            }
            other => other,
        };
        if let Some(Entry::Configured(config)) = &retired_config {
            if let Some(admission) = config.admission() {
                admission.wake_waiters()?;
            }
        }
        let retired_pool = match entry {
            Entry::Shutdown(pool) => {
                if let Some(pool) = pool.as_ref() {
                    pool.begin_shutdown()?;
                }
                pool.take()
            }
            _ => unreachable!(),
        };
        drop(entries);
        drop(retired_config);
        drop(retired_pool);
        Ok(())
    }
}

fn closed_configuration() -> Error {
    Error::InvalidArgument("JPEG2000 default pool configuration is closed".into())
}

/// Retain explicit finite resource owners without constructing a pool. Configuration
/// may be replaced until first successful publication; publication/shutdown forbids it.
pub(crate) fn configure(config: &PoolConfig) -> Result<()> {
    REGISTRY.configure(config)
}

/// Clone the current context's pool, creating it once from explicit or default resources.
/// Admission misses and factory errors publish nothing and permit retry. Missing
/// identity capability is Unsupported; shutdown is invalid.
pub(crate) fn lookup() -> Result<PoolAcquisition> {
    REGISTRY.lookup()
}

pub(crate) fn lookup_control() -> Result<std::result::Result<Pool, BatchAvailability>> {
    let (acquisition, availability) = REGISTRY.lookup_control(true)?;
    match acquisition {
        PoolAcquisition::Acquired(pool) => Ok(Ok(pool)),
        PoolAcquisition::WouldBlock => Ok(Err(availability.ok_or_else(|| {
            Error::Internal("missing JPEG2000 initialization availability".into())
        })?)),
    }
}

pub(crate) fn lookup_wait() -> Result<Pool> {
    loop {
        match lookup_control()? {
            Ok(pool) => return Ok(pool),
            Err(availability) => availability.wait()?,
        }
    }
}

/// Stop acquisitions permanently for this context identity. Retained users remain
/// valid. A failed shutdown retains its owner for retry; no same-identity reopen exists.
pub(crate) fn shutdown() -> Result<()> {
    REGISTRY.shutdown()
}

#[cfg(test)]
mod tests {
    include!("defaults_tests.rs");
}

#[cfg(test)]
mod initialization_tests {
    include!("initialization_tests.rs");
}

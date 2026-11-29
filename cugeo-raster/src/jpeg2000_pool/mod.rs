// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared bounded JPEG2000 execution ownership. Sources and streams belong to operations.

mod config;
pub(crate) mod defaults;
mod owner;

pub use config::PoolConfig;
pub use owner::{Pool, PoolAcquisition, PoolInfo};

/// Retains explicit resource configuration for the current context before first lookup.
#[cfg(feature = "nvjpeg2k")]
pub fn configure_default(config: &PoolConfig) -> crate::Result<()> {
    defaults::configure(config)
}

/// Clones the current context pool, constructing it atomically on first lookup.
/// Automatic resources have no device byte ceiling, with 256 device records
/// and 64 MiB/128 pinned records. Record/event metadata is eager; backing and SDK
/// states grow on demand. The ceiling is per bank: two banks can cache sixteen
/// SDK slots within the same aggregate limits. Configure before publication to override.
/// Missing context-lifetime identity capability is Unsupported; shutdown is terminal.
#[cfg(feature = "nvjpeg2k")]
pub fn lookup_default() -> crate::Result<PoolAcquisition> {
    defaults::lookup()
}

/// Waits for the configured native reservation without retaining registry locks.
/// Uses normal default lookup; shutdown is terminal and impossible capacity is resource 3.
#[cfg(feature = "nvjpeg2k")]
pub fn lookup_default_wait() -> crate::Result<Pool> {
    defaults::lookup_wait()
}

/// Stops default acquisitions permanently for the current process/context lifetime.
#[cfg(feature = "nvjpeg2k")]
pub fn shutdown_default() -> crate::Result<()> {
    defaults::shutdown()
}

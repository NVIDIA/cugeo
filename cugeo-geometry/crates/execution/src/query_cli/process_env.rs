// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The I/O staging defaults a process that owns its environment (the
//! `cugeo-geometry-query` binary) sets for KvikIO before it is loaded, and the size of
//! libcudf's pinned pool such a process asks the backend for.
//!
//! Library entry points never change the embedding process environment.

use std::ffi::OsString;

/// Initial bytes of libcudf's default pinned-host pool for a query process,
/// which [`NativeGroupedRuntimeConfig::set_process_owner`](crate::native_grouped_request::NativeGroupedRuntimeConfig::set_process_owner)
/// asks the backend for (`cugeo_geometry_cudf_pinned_host_pool_size_set`). libcudf's own
/// default is 0.5% of device memory, capped at 64 MiB, pinned up front: about
/// 13 ms of a sub-second query, and SF1 queries use well under 1 MiB of it.
/// The pool still grows on demand to 16 times this, and past that libcudf pins
/// each further allocation directly. It is not set through
/// `LIBCUDF_PINNED_POOL_SIZE`: that variable overrides the size the backend
/// configures, so the backend could not create libcudf's default resource
/// without a pool when the pool's initial reservation fails.
pub const QUERY_PINNED_POOL_BYTES: u64 = 4 << 20;

/// KvikIO's default task size, which bounds the bytes one bounce buffer ever
/// carries per read task.
const KVIKIO_DEFAULT_TASK_BYTES: u64 = 4 << 20;

/// The environment defaults [`apply_query_process_defaults`] sets, given the
/// current value of each variable; variables the user already set are kept.
///
/// - `KVIKIO_BOUNCE_BUFFER_SIZE`: KvikIO's task size (`KVIKIO_TASK_SIZE`, or
///   its 4 MiB default). A device read copies at most one task through each
///   pinned bounce buffer, and the default 16 MiB buffers are pinned on first
///   use by every reader thread, so a buffer larger than a task only costs
///   pinning time.
pub fn query_process_defaults(
    current: impl Fn(&str) -> Option<OsString>,
) -> Vec<(&'static str, String)> {
    let mut defaults = Vec::new();
    if current("KVIKIO_BOUNCE_BUFFER_SIZE").is_none() {
        let task = current("KVIKIO_TASK_SIZE")
            .and_then(|value| value.to_str()?.trim().parse::<u64>().ok())
            .filter(|bytes| *bytes > 0)
            .unwrap_or(KVIKIO_DEFAULT_TASK_BYTES);
        defaults.push(("KVIKIO_BOUNCE_BUFFER_SIZE", task.to_string()));
    }
    defaults
}

/// Sets [`query_process_defaults`] in this process's environment. Call it
/// first thing in `main`, before any thread starts and before the native
/// image is loaded: libcudf and KvikIO read these variables once, when they
/// first need them, and setting the environment races with any other thread
/// that reads it.
pub fn apply_query_process_defaults() {
    for (name, value) in query_process_defaults(|name| std::env::var_os(name)) {
        std::env::set_var(name, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults(set: &[(&str, &str)]) -> Vec<(&'static str, String)> {
        query_process_defaults(|name| {
            set.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| OsString::from(value))
        })
    }

    #[test]
    fn unset_variables_get_the_query_defaults() {
        assert_eq!(
            defaults(&[]),
            [("KVIKIO_BOUNCE_BUFFER_SIZE", "4194304".to_owned())]
        );
    }

    #[test]
    fn user_settings_are_kept_and_the_bounce_buffer_follows_the_task_size() {
        assert!(defaults(&[("KVIKIO_BOUNCE_BUFFER_SIZE", "1")]).is_empty());
        // Set but empty is still the user's setting.
        assert!(defaults(&[("KVIKIO_BOUNCE_BUFFER_SIZE", "")]).is_empty());
        // libcudf's pool size is the backend's to configure, never set here.
        assert_eq!(
            defaults(&[("KVIKIO_TASK_SIZE", "8388608")]),
            [("KVIKIO_BOUNCE_BUFFER_SIZE", "8388608".to_owned())]
        );
        // A task size KvikIO itself would reject leaves KvikIO's default.
        for invalid in ["0", "-1", "lots"] {
            assert_eq!(
                defaults(&[("KVIKIO_TASK_SIZE", invalid)]),
                [("KVIKIO_BOUNCE_BUFFER_SIZE", "4194304".to_owned())]
            );
        }
    }
}

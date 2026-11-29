// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a caller of `cugeo_geometry_cudf_result_to_host` may do with its destination storage after the
//! call returns.

use super::*;

/// The destination `storage` of a `cugeo_geometry_cudf_result_to_host` call that returned `status`: `Some` on
/// `CUGEO_GEOMETRY_CUDF_SUCCESS`; otherwise `None`, the storage dropped, except after `CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE`,
/// when it is leaked. After that status a device-to-host copy may still write the spans until
/// the device's primary CUDA context is reset or the process exits (api.h,
/// `cugeo_geometry_cudf_mutable_host_table_desc`), and no status or query tells that case from another
/// internal failure, so the spans are never freed or reused.
pub fn host_export_storage<T>(status: i32, storage: T) -> Option<T> {
    match status {
        CUGEO_GEOMETRY_CUDF_SUCCESS => Some(storage),
        CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE => {
            std::mem::forget(storage);
            None
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static DROPS: AtomicUsize = AtomicUsize::new(0);

    struct Counted;

    impl Drop for Counted {
        fn drop(&mut self) {
            DROPS.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn storage_after_an_internal_failure_is_never_freed() {
        let before = DROPS.load(Ordering::SeqCst);
        assert!(host_export_storage(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, Counted).is_none());
        assert_eq!(DROPS.load(Ordering::SeqCst), before);
        assert!(host_export_storage(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, Counted).is_none());
        assert_eq!(DROPS.load(Ordering::SeqCst), before + 1);
        let kept = host_export_storage(CUGEO_GEOMETRY_CUDF_SUCCESS, Counted);
        assert!(kept.is_some());
        drop(kept);
        assert_eq!(DROPS.load(Ordering::SeqCst), before + 2);
    }
}

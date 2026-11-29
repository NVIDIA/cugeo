// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::Error;
use std::ffi::{c_char, c_int, CStr};

const NATIVE_BUSY: c_int = 2001;
// Adapter host-control allocation failure. This is intentionally distinct
// from both nvJPEG2000's allocator status and an explicit scratch ceiling.
const NATIVE_INTERNAL_ALLOCATION: c_int = 2003;
// Adapter-owned status emitted only when an explicit device/pinned scratch
// ceiling rejects a callback allocation. nvJPEG2000 status 5 by itself is
// ambiguous with ordinary CUDA allocation failure and is never classified as
// a caller scratch-bound rejection.
const NATIVE_SCRATCH_CAPACITY: c_int = 2004;
const NATIVE_CAPACITY: c_int = 2005;
const JPEG_NOT_SUPPORTED: c_int = 4;
const NATIVE_RESOURCE_CONFIGURATION: c_int = 2006;
const RESOURCE_STATUS_BASE: c_int = 10000;

fn native_message(status: c_int, operation: &str, error: &[c_char]) -> String {
    let detail = if error.is_empty() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(error.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    };
    if detail.is_empty() {
        format!("{operation} failed with status {status}")
    } else {
        detail
    }
}

pub(crate) fn native_error(status: c_int, operation: &str, error: &[c_char]) -> Error {
    let message = native_message(status, operation, error);
    if status >= RESOURCE_STATUS_BASE || status <= -RESOURCE_STATUS_BASE {
        #[cfg(feature = "cuda")]
        {
            let code = if status < 0 {
                status + RESOURCE_STATUS_BASE
            } else {
                status - RESOURCE_STATUS_BASE
            };
            return crate::memory_resource::native_check(code, operation)
                .err()
                .unwrap_or(Error::Cuda(message));
        }
        #[cfg(not(feature = "cuda"))]
        return Error::Cuda(message);
    }
    if status == NATIVE_RESOURCE_CONFIGURATION {
        Error::InvalidArgument(
            "JPEG2000 scratch resources do not match immutable configuration".into(),
        )
    } else if status == NATIVE_BUSY {
        Error::InvalidArgument("direct nvJPEG2000 prepared owner is busy".into())
    } else if status == NATIVE_INTERNAL_ALLOCATION {
        Error::Io(format!(
            "{operation} failed: internal host-control allocation failed"
        ))
    } else if (1000..2000).contains(&status) {
        #[cfg(feature = "cuda")]
        return crate::cuda::check_raw(status - 1000, operation)
            .err()
            .unwrap_or(Error::Cuda(message));
        #[cfg(not(feature = "cuda"))]
        Error::Cuda(message)
    } else if status >= 2000 {
        Error::Cuda(message)
    } else {
        Error::Io(message)
    }
}

pub(crate) fn prepare_native_error(status: c_int, error: &[c_char]) -> Error {
    if status == JPEG_NOT_SUPPORTED {
        Error::Jpeg2000Rejected {
            reason: crate::Jpeg2000RejectionReason::BackendRejected,
            message: native_message(status, "prepare direct nvJPEG2000", error),
        }
    } else if status == NATIVE_CAPACITY {
        Error::ResourceLimit("direct nvJPEG2000 resource capacity exhausted".into())
    } else if status == NATIVE_SCRATCH_CAPACITY {
        Error::Jpeg2000Rejected {
            reason: crate::Jpeg2000RejectionReason::ScratchBoundUnavailable,
            message: native_message(status, "prepare direct nvJPEG2000", error),
        }
    } else {
        native_error(status, "prepare direct nvJPEG2000", error)
    }
}

pub(crate) fn execution_native_error(status: c_int, error: &[c_char]) -> Error {
    if matches!(status, NATIVE_CAPACITY | NATIVE_SCRATCH_CAPACITY) {
        Error::ResourceLimit(native_message(status, "enqueue direct nvJPEG2000", error))
    } else {
        native_error(status, "enqueue direct nvJPEG2000", error)
    }
}

pub(crate) fn batch_prepare_native_error(status: c_int, error: &[c_char]) -> Error {
    if status == JPEG_NOT_SUPPORTED {
        prepare_native_error(status, error)
    } else {
        batch_native_error(status, error)
    }
}

pub(crate) fn batch_native_error(status: c_int, error: &[c_char]) -> Error {
    if matches!(status, NATIVE_CAPACITY | NATIVE_SCRATCH_CAPACITY) {
        Error::ResourceLimit(native_message(status, "batch nvJPEG2000 capacity", error))
    } else {
        native_error(status, "batch nvJPEG2000", error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_capability_refusal_is_distinct_from_bad_jpeg_and_execution_failure() {
        for classify in [prepare_native_error, batch_prepare_native_error] {
            assert!(matches!(
                classify(JPEG_NOT_SUPPORTED, &[]),
                Error::Jpeg2000Rejected {
                    reason: crate::Jpeg2000RejectionReason::BackendRejected,
                    ..
                }
            ));
            for status in [2, 3, 5, 6] {
                assert!(matches!(classify(status, &[]), Error::Io(_)));
            }
        }
        assert!(matches!(
            batch_native_error(JPEG_NOT_SUPPORTED, &[]),
            Error::Io(_)
        ));
    }

    // Merge tier via tools/test-native.sh; scalar and batch errors have distinct contracts.
    #[cfg(feature = "cuda")]
    #[test]
    fn resource_status_namespace_preserves_binding_and_observation_failures() {
        for classify in [
            prepare_native_error,
            batch_prepare_native_error,
            execution_native_error,
            batch_native_error,
        ] {
            assert!(matches!(
                classify(NATIVE_RESOURCE_CONFIGURATION, &[]),
                Error::InvalidArgument(_)
            ));
            assert!(matches!(
                classify(RESOURCE_STATUS_BASE + 3, &[]),
                Error::CudaUnavailable(_)
            ));
            for code in [2, 5, 1002] {
                assert!(matches!(
                    classify(RESOURCE_STATUS_BASE + code, &[]),
                    Error::ResourceLimit(_)
                ));
            }
            assert!(matches!(
                classify(RESOURCE_STATUS_BASE + 4, &[]),
                Error::Internal(_)
            ));
            for status in [RESOURCE_STATUS_BASE + 1001, -RESOURCE_STATUS_BASE - 1001] {
                assert!(matches!(classify(status, &[]), Error::Cuda(_)));
            }
        }
    }

    #[test]
    fn only_adapter_proven_scratch_capacity_failure_is_typed_as_bound_rejection() {
        for status in [5, 6] {
            assert!(matches!(prepare_native_error(status, &[]), Error::Io(_)));
        }
        let internal = prepare_native_error(NATIVE_INTERNAL_ALLOCATION, &[]);
        assert!(!matches!(internal, Error::Jpeg2000Rejected { .. }));
        assert!(internal
            .to_string()
            .contains("internal host-control allocation"));
        assert!(matches!(
            prepare_native_error(NATIVE_SCRATCH_CAPACITY, &[]),
            Error::Jpeg2000Rejected {
                reason: crate::Jpeg2000RejectionReason::ScratchBoundUnavailable,
                ..
            }
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn raw_cuda_allocation_errors_keep_scalar_and_batch_resource_classification() {
        for classify in [
            prepare_native_error,
            batch_prepare_native_error,
            execution_native_error,
            batch_native_error,
        ] {
            assert!(matches!(classify(1002, &[]), Error::ResourceLimit(_)));
            for status in [1000, 1001, 1999, 2000, 2002] {
                assert!(matches!(classify(status, &[]), Error::Cuda(_)));
            }
            assert!(matches!(
                classify(NATIVE_BUSY, &[]),
                Error::InvalidArgument(_)
            ));
        }
    }

    #[test]
    fn scalar_slot_capacity_preserves_native_and_scratch_namespaces() {
        assert!(matches!(
            prepare_native_error(NATIVE_CAPACITY, &[]),
            Error::ResourceLimit(_)
        ));
        assert!(matches!(
            execution_native_error(NATIVE_CAPACITY, &[]),
            Error::ResourceLimit(_)
        ));
        assert!(matches!(
            execution_native_error(NATIVE_SCRATCH_CAPACITY, &[]),
            Error::ResourceLimit(_)
        ));
        assert!(matches!(
            execution_native_error(NATIVE_BUSY, &[]),
            Error::InvalidArgument(_)
        ));
        for status in [5, 6, NATIVE_INTERNAL_ALLOCATION] {
            assert!(matches!(execution_native_error(status, &[]), Error::Io(_)));
        }
    }

    #[test]
    fn batch_capacity_failures_use_resource_errors_without_reclassifying_codec_failures() {
        for status in [NATIVE_SCRATCH_CAPACITY, NATIVE_CAPACITY] {
            assert!(matches!(
                batch_prepare_native_error(status, &[]),
                Error::ResourceLimit(_)
            ));
            assert!(matches!(
                batch_native_error(status, &[]),
                Error::ResourceLimit(_)
            ));
        }
        for status in [5, 6, NATIVE_INTERNAL_ALLOCATION] {
            assert!(matches!(
                batch_prepare_native_error(status, &[]),
                Error::Io(_)
            ));
            assert!(matches!(batch_native_error(status, &[]), Error::Io(_)));
        }
    }
}

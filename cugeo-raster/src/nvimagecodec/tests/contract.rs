// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sentinel2_bgr_10m_1001x1001.tif")
}

fn status_receipt() -> NvImageCodecBatchReceipt {
    NvImageCodecBatchReceipt {
        native_image_index: 0,
        native_ifd_offset: 8,
        native_metadata_authoritative: true,
        storage: "nvimagecodec-file-io",
        container_parser: "native-tiff-metadata+nvimagecodec-validation",
        backend: "nvimagecodec-nvtiff-multi-roi",
        output_residency: Residency::CudaDevice,
        output_layout_detail: "pitched-bip",
        has_fallback: false,
        context: 1,
        stream: 2,
        request_count: 1,
        support_probe_calls: 1,
        decode_calls: 1,
        subbatch_count: 1,
        logical_output_bytes: 36,
        addressed_output_bytes: 82,
        caller_output_capacity_bytes: 96,
        cugeo_raster_output_allocation_calls: 0,
        conversion_bytes: 0,
        plan_construction_time_ns: 2,
        backend_prepare_time_ns: 3,
        host_submission_time_ns: 1,
        host_submission_boundary: concat!(
            "host-entry-through-preflight-support-decode-future-host-completion-",
            "event-record-and-execution-construction"
        ),
        support_probe_time_known: false,
        support_probe_time_ns: 0,
        device_execution_time_known: false,
        device_execution_time_ns: 0,
        enqueue_to_wait_time_known: true,
        enqueue_to_wait_time_ns: 4,
        h2d_known: false,
        h2d_bytes: 0,
        d2h_known: false,
        d2h_bytes: 0,
        d2d_known: false,
        d2d_bytes: 0,
        storage_read_bytes_known: false,
        storage_read_bytes: 0,
        device_complete: true,
        processing_status_observation: NvImageCodecProcessingStatusObservation::Pending,
        explicit_extension_module: "libnvtiff_ext.so.0.9.0",
        nvimagecodec_runtime_version: 900,
        extension_id: "nvtiff_extension",
        extension_version: 900,
        extension_api_version: 900,
        extension_canonical_path: "/opt/nvidia/\"exact\"/libnvtiff_ext.so.0.9.0".into(),
        extension_sha256: "00".repeat(32),
        automatic_extension_discovery: false,
        allocator: "nvimagecodec-default",
        bounded_allocator_reused: false,
        bounded_allocator_reuse_reason: "codec-internal-stream-not-exposed",
        foreign_device_bytes_known: false,
        foreign_device_bytes: 0,
        foreign_pinned_bytes_known: false,
        foreign_pinned_bytes: 0,
        allocator_bypass_count_known: false,
        allocator_bypass_count: 0,
        results: vec![NvImageCodecBatchResult {
            request_id: 7,
            request_index: 0,
            window: Window::new(10, 20, 3, 2).unwrap(),
            status: NvImageCodecBatchRequestStatus::Submitted,
            support_status: 1,
            processing_status: None,
            output_bytes: 36,
        }],
    }
}

#[test]
fn status_observation_failure_preserves_proven_device_completion() {
    let mut receipt = status_receipt();
    receipt.mark_processing_status_unavailable();
    assert!(receipt.device_complete);
    assert_eq!(
        receipt.processing_status_observation,
        NvImageCodecProcessingStatusObservation::Unavailable
    );
    assert_eq!(
        receipt.results[0].status,
        NvImageCodecBatchRequestStatus::Submitted
    );
    assert_eq!(receipt.results[0].processing_status, None);
    let json = receipt.explain_json();
    assert!(json.contains("\"device_complete\":true"));
    assert!(json.contains("\"processing_status_observation\":\"unavailable\""));
    assert!(json.contains("\"status\":\"submitted\""));
    assert!(json.contains("\"addressed_output_bytes\":82"));
    assert!(json.contains("\"caller_output_capacity_bytes\":96"));
    assert!(json.contains("\"cugeo_raster_output_allocation_calls\":0"));
    assert!(json.contains("\"h2d_known\":false,\"h2d_bytes\":0"));
    assert!(json.contains("\"foreign_device_bytes_known\":false"));
    assert!(json.contains(concat!(
        "\"host_submission_boundary\":",
        "\"host-entry-through-preflight-support-decode-future-host-completion-",
        "event-record-and-execution-construction\""
    )));
    assert!(json.contains("/opt/nvidia/\\\"exact\\\"/libnvtiff_ext.so.0.9.0"));

    receipt.mark_device_completion_failed();
    assert!(!receipt.device_complete);
    assert_eq!(
        receipt.results[0].status,
        NvImageCodecBatchRequestStatus::DecodeFailed
    );
}

#[test]
fn batch_status_vocabulary_matches_generic_device_reads() {
    let statuses = [
        (NvImageCodecBatchRequestStatus::Pending, 0, "pending"),
        (NvImageCodecBatchRequestStatus::Submitted, 1, "submitted"),
        (NvImageCodecBatchRequestStatus::Completed, 2, "completed"),
        (
            NvImageCodecBatchRequestStatus::CancelledBeforeSubmit,
            3,
            "cancelled-before-submit",
        ),
        (
            NvImageCodecBatchRequestStatus::Unsupported,
            4,
            "unsupported",
        ),
        (
            NvImageCodecBatchRequestStatus::BatchIncompatible,
            5,
            "batch-incompatible",
        ),
        (
            NvImageCodecBatchRequestStatus::CapacityExhausted,
            6,
            "capacity-exhausted",
        ),
        (NvImageCodecBatchRequestStatus::WouldBlock, 7, "would-block"),
        (
            NvImageCodecBatchRequestStatus::BackendRejected,
            8,
            "backend-rejected",
        ),
        (
            NvImageCodecBatchRequestStatus::DecodeFailed,
            9,
            "decode-failed",
        ),
    ];
    for (status, discriminant, name) in statuses {
        assert_eq!(status as u32, discriminant);
        assert_eq!(status.as_str(), name);
    }
}

#[test]
fn support_rejection_retains_every_ordered_native_status() {
    let mut first = status_receipt().results.remove(0);
    first.request_id = 41;
    first.request_index = 0;
    let mut second = first.clone();
    second.request_id = 42;
    second.request_index = 1;
    let mut results = vec![first, second];
    apply_support_statuses(&mut results, &[1, 0x400], true).unwrap();
    let error = NvImageCodecBatchSubmissionError {
        source: Error::Io("overall support rejection".into()),
        results,
    };
    assert_eq!(
        error
            .results()
            .iter()
            .map(|result| (result.request_id, result.support_status, result.status))
            .collect::<Vec<_>>(),
        vec![
            (41, 1, NvImageCodecBatchRequestStatus::CancelledBeforeSubmit),
            (42, 0x400, NvImageCodecBatchRequestStatus::Unsupported),
        ]
    );
    assert!(error
        .to_string()
        .contains("2 ordered support results retained"));
    assert!(error
        .source_error()
        .to_string()
        .contains("overall support rejection"));
}

#[test]
fn native_missing_source_clears_outputs_on_default_streams() {
    let path = CString::new("does-not-exist.tif").unwrap();
    let extension = CString::new("does-not-exist").unwrap();
    let mut destination = [0xa5_u8; 6];
    for stream in 0..=2 {
        let mut output = 1usize as *mut c_void;
        let mut processing_status = u32::MAX;
        let mut error = [0 as c_char; 256];
        let status = unsafe {
            cugeo_raster_nvimagecodec_decode_impl(
                path.as_ptr(),
                ptr::null(),
                0,
                0,
                0,
                0,
                destination.as_mut_ptr().cast(),
                destination.len(),
                1,
                1,
                3,
                6,
                6,
                2,
                DataType::U16 as u32,
                stream,
                &mut output,
                &mut processing_status,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_ne!(status, 0);
        assert!(output.is_null());
        assert_eq!(destination, [0xa5; 6]);
        assert!(!unsafe { CStr::from_ptr(error.as_ptr()) }
            .to_bytes()
            .is_empty());

        output = 1usize as *mut c_void;
        let mut identity: NativeModuleIdentity = unsafe { std::mem::zeroed() };
        let status = unsafe {
            cugeo_raster_nvimagecodec_prepare_impl(
                path.as_ptr(),
                extension.as_ptr(),
                stream,
                1,
                1,
                3,
                &mut output,
                &mut identity,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_ne!(status, 0);
        assert!(output.is_null());
    }
}

#[test]
fn missing_source_fails_scalar_and_private_batch_default_stream_admission() {
    let mut destination = [0xa5_u8; 6];
    let destination_before = destination;
    for stream in 0..=2 {
        let decode = unsafe {
            NvImageCodecDecode::enqueue(
                "unused.tif",
                None,
                None,
                destination.as_mut_ptr().cast(),
                destination.len(),
                1,
                1,
                3,
                6,
                6,
                2,
                DataType::U16 as u32,
                stream,
            )
        }
        .err()
        .expect("missing source must reject scalar decode");
        assert!(
            matches!(decode, Error::Io(_) | Error::CudaUnavailable(_)),
            "{decode:?}"
        );

        let batch = unsafe { NvImageCodecPrepared::new("unused.tif", stream) }
            .err()
            .expect("missing source must reject batch preparation");
        assert!(matches!(batch, Error::Io(_)), "{batch:?}");
        assert_eq!(destination, destination_before);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn fake_device_view(
    address: usize,
    extent: usize,
    width: usize,
    height: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: DataType,
) -> RasterViewMut<'static> {
    RasterViewMut::from_raw(
        address as *mut u8,
        extent,
        width,
        height,
        3,
        row_stride,
        pixel_stride,
        band_stride,
        dtype,
        Residency::CudaDevice,
    )
    .unwrap()
}

#[test]
fn batch_schema_is_exact_native_pitched_u16_c3() {
    assert_eq!(std::mem::size_of::<NativeBatchRequest>(), 104);
    let dataset = Dataset::open(fixture()).unwrap();
    let base = dataset.image_info(0).unwrap();
    validate_batch_base(base).unwrap();
    let window = Window::new(10, 20, 3, 2).unwrap();
    let mut valid = NvImageCodecBatchRequest::new(7, window, unsafe {
        fake_device_view(0x1000, 82, 3, 2, 64, 6, 2, DataType::U16)
    });
    let native = validate_batch_request(base, &mut valid, 0).unwrap();
    assert_eq!(native.source_x, 10);
    assert_eq!(native.source_y, 20);
    assert_eq!(native.row_stride, 64);

    let mut planar = NvImageCodecBatchRequest::new(8, window, unsafe {
        fake_device_view(0x2000, 36, 3, 2, 6, 2, 12, DataType::U16)
    });
    assert!(matches!(
        validate_batch_request(base, &mut planar, 1),
        Err(Error::Unsupported(_))
    ));

    let mut host_storage = [0_u16; 18];
    let host = RasterViewMut::bip(&mut host_storage, 3, 2, 3).unwrap();
    let mut host_request = NvImageCodecBatchRequest::new(9, window, host);
    assert!(matches!(
        validate_batch_request(base, &mut host_request, 2),
        Err(Error::Buffer(_))
    ));

    let outside = Window::new(1000, 1000, 2, 1).unwrap();
    let mut outside_request = NvImageCodecBatchRequest::new(10, outside, unsafe {
        fake_device_view(0x3000, 12, 2, 1, 12, 6, 2, DataType::U16)
    });
    assert!(matches!(
        validate_batch_request(base, &mut outside_request, 3),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn scalar_storage_refusals_are_distinct_from_invalid_descriptors() {
    let mut storage = [0_u16; 12];
    for (extent, row, pixel, band, capability) in [
        (24, 4, 2, 8, true),
        (23, 12, 6, 2, false),
        (24, 12, 5, 2, false),
    ] {
        let error = unsafe {
            NvImageCodecDecode::enqueue(
                "unused.tif",
                None,
                None,
                storage.as_mut_ptr().cast(),
                extent,
                2,
                2,
                3,
                row,
                pixel,
                band,
                DataType::U16 as u32,
                0,
            )
        }
        .err()
        .expect("packing and extent admission precedes device access");
        assert!(if capability {
            matches!(error, Error::Unsupported(_))
        } else {
            matches!(error, Error::Buffer(_))
        });
        assert_eq!(storage, [0; 12]);
    }
}

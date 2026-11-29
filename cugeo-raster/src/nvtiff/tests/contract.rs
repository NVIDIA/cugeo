// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::device_read::DeviceReadDestinationSpec;
use crate::memory_resource::{MemoryResourceKind, MemoryResourceOptions};
use std::cell::RefCell;
use std::path::PathBuf;
use std::process::Command;

const GENEROUS_DEVICE_CAPACITY: usize = 512 * 1024 * 1024;
const GENEROUS_PINNED_CAPACITY: usize = 512 * 1024 * 1024;
const ALLOCATION_RECORD_CAPACITY: usize = 256;
use std::ptr;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TestBufferLedger {
    allocation_calls: u64,
    allocation_bytes: u64,
    free_calls: u64,
    free_bytes: u64,
    current_bytes: u64,
    peak_bytes: u64,
}

thread_local! {
    static TEST_BUFFER_LEDGER: RefCell<TestBufferLedger> = RefCell::default();
}

fn reset_test_buffer_ledger() {
    TEST_BUFFER_LEDGER.with(|ledger| {
        assert_eq!(ledger.borrow().current_bytes, 0);
        *ledger.borrow_mut() = TestBufferLedger::default();
    });
}

fn test_buffer_ledger() -> TestBufferLedger {
    TEST_BUFFER_LEDGER.with(|ledger| *ledger.borrow())
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sentinel2_bgr_10m_1001x1001.tif")
}

fn portable_fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/portable_tiff")
        .join(name)
}

fn c1_fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/nvtiff_c1")
        .join(name)
}

#[test]
fn native_prepare_rejects_reserved_streams_before_cuda() {
    let path = CString::new("does-not-exist.tif").unwrap();
    let bits = [16_u16; 3];
    let formats = [1_u32; 3];
    for stream in 0..=2 {
        let mut output = 1usize as *mut c_void;
        let mut error = [0 as c_char; 256];
        let mut raw_status = -1;
        let status = unsafe {
            cugeo_raster_nvtiff_prepare_bounded_impl(
                path.as_ptr(),
                stream,
                0,
                1,
                1,
                3,
                bits.as_ptr(),
                formats.as_ptr(),
                1,
                1,
                1,
                1024,
                1024,
                8,
                &mut output,
                error.as_mut_ptr(),
                error.len(),
                &mut raw_status,
            )
        };
        assert_ne!(status, 0);
        assert_eq!(raw_status, 0);
        assert!(output.is_null());
    }
}

#[test]
fn missing_source_is_rejected_before_destination_mutation_on_default_streams() {
    let mut destination = [0xa5_u8; 6];
    let before = destination;
    for stream in 0..=2 {
        let decode = unsafe {
            NvTiffDecode::enqueue(
                "unused.tif",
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
        assert!(matches!(decode, Error::Io(_)));
        let prepared = unsafe { NvTiffPrepared::new("unused.tif", stream) }
            .err()
            .expect("missing source must reject preparation");
        assert!(matches!(prepared, Error::Io(_)));
        assert_eq!(destination, before);
    }
}

fn fake_resource_info(residency: Residency, allocation_requests: u64) -> MemoryResourceInfo {
    MemoryResourceInfo {
        kind: MemoryResourceKind::CudaAsyncPool,
        residency,
        cuda_context: 17,
        device_ordinal: 0,
        creator_pid: u64::from(std::process::id()),
        guaranteed_alignment_bytes: 256,
        hard_capacity_bytes: 4096,
        record_capacity: 16,
        allocation_requests,
        successful_allocations: allocation_requests,
        allocation_failures: 0,
        requested_bytes: allocation_requests * 64,
        current_bytes: 0,
        peak_bytes: 64,
        largest_request_bytes: 64,
        free_requests: allocation_requests,
        successful_frees: allocation_requests,
        free_failures: 0,
        freed_bytes: allocation_requests * 64,
        capacity_failures: 0,
        tracker_failures: 0,
        invalid_free_count: 0,
        pending_free_count: 0,
        live_allocation_count: 0,
        closed: false,
    }
}

#[test]
fn external_resource_snapshot_freezes_the_first_successful_observation() {
    let first = (
        fake_resource_info(Residency::CudaDevice, 2),
        fake_resource_info(Residency::PinnedHost, 3),
    );
    let successor = (
        fake_resource_info(Residency::CudaDevice, 101),
        fake_resource_info(Residency::PinnedHost, 103),
    );
    let mut snapshot = ExternalResourceSnapshot::default();
    assert_eq!(snapshot.get(), None);
    snapshot.freeze(first);
    assert_eq!(snapshot.get(), Some(first));
    snapshot.freeze(successor);
    assert_eq!(snapshot.get(), Some(first));
}

unsafe fn bounded_prepared(path: &str, stream: usize) -> NvTiffPrepared {
    NvTiffPrepared::new_bounded(
        path,
        stream,
        GENEROUS_DEVICE_CAPACITY,
        GENEROUS_PINNED_CAPACITY,
        ALLOCATION_RECORD_CAPACITY,
    )
    .unwrap()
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
fn batch_schema_accepts_pitched_u16_c3_and_rejects_other_contracts() {
    assert_eq!(std::mem::size_of::<NativeBatchRequest>(), 104);
    assert_eq!(
        std::mem::size_of::<NativeAllocatorResourceStats>(),
        32 * std::mem::size_of::<u64>()
    );
    assert_eq!(std::mem::size_of::<NativeAllocatorStats>(), 568);
    let dataset = Dataset::open(fixture()).unwrap();
    let base = dataset.image_info(0).unwrap();
    validate_batch_base(base).unwrap();

    let window = Window::new(10, 20, 3, 2).unwrap();
    let mut valid = NvTiffBatchRequest::new(7, 0, window, unsafe {
        fake_device_view(0x1000, 82, 3, 2, 64, 6, 2, DataType::U16)
    });
    let native = validate_batch_request(base, &mut valid, 0).unwrap();
    assert_eq!(native.source_x, 10);
    assert_eq!(native.source_y, 20);
    assert_eq!(native.row_stride, 64);

    let mut planar = NvTiffBatchRequest::new(8, 0, window, unsafe {
        fake_device_view(0x2000, 36, 3, 2, 6, 2, 12, DataType::U16)
    });
    assert!(matches!(
        validate_batch_request(base, &mut planar, 1),
        Err(Error::Unsupported(_))
    ));

    let mut wrong_dtype = NvTiffBatchRequest::new(9, 0, window, unsafe {
        fake_device_view(0x3000, 18, 3, 2, 9, 3, 1, DataType::U8)
    });
    assert!(matches!(
        validate_batch_request(base, &mut wrong_dtype, 2),
        Err(Error::InvalidArgument(_))
    ));

    let four_band_view = unsafe {
        RasterViewMut::from_raw(
            0x3800 as *mut u8,
            48,
            3,
            2,
            4,
            24,
            8,
            2,
            DataType::U16,
            Residency::CudaDevice,
        )
    }
    .unwrap();
    let mut wrong_bands = NvTiffBatchRequest::new(12, 0, window, four_band_view);
    assert!(matches!(
        validate_batch_request(base, &mut wrong_bands, 3),
        Err(Error::InvalidArgument(_))
    ));

    assert!(matches!(
        unsafe {
            RasterViewMut::from_raw(
                0x3c00 as *mut u8,
                81,
                3,
                2,
                3,
                64,
                6,
                2,
                DataType::U16,
                Residency::CudaDevice,
            )
        },
        Err(Error::Buffer(_))
    ));

    let mut host_storage = [0_u16; 18];
    let host = RasterViewMut::bip(&mut host_storage, 3, 2, 3).unwrap();
    let mut wrong_residency = NvTiffBatchRequest::new(10, 0, window, host);
    assert!(matches!(
        validate_batch_request(base, &mut wrong_residency, 4),
        Err(Error::Buffer(_))
    ));

    let outside = Window::new(1000, 1000, 2, 1).unwrap();
    let mut outside_request = NvTiffBatchRequest::new(11, 0, outside, unsafe {
        fake_device_view(0x4000, 12, 2, 1, 12, 6, 2, DataType::U16)
    });
    assert!(matches!(
        validate_batch_request(base, &mut outside_request, 5),
        Err(Error::InvalidArgument(_))
    ));

    let excessive_origin = Window::new(i32::MAX as usize + 1, 0, 1, 1).unwrap();
    let mut origin_request = NvTiffBatchRequest::new(13, 0, excessive_origin, unsafe {
        fake_device_view(0x5000, 6, 1, 1, 6, 6, 2, DataType::U16)
    });
    let origin_error = validate_batch_request(base, &mut origin_request, 6).unwrap_err();
    assert!(origin_error.to_string().contains("origin exceeds int32_t"));

    let excessive_width = Window::new(0, 0, u32::MAX as usize + 1, 1).unwrap();
    let mut width_request = NvTiffBatchRequest::new(14, 0, excessive_width, unsafe {
        fake_device_view(0x6000, 6, 1, 1, 6, 6, 2, DataType::U16)
    });
    let width_error = validate_batch_request(base, &mut width_request, 7).unwrap_err();
    assert!(width_error
        .to_string()
        .contains("dimensions exceed uint32_t"));
}

#[test]
fn qualified_cell_rejects_unobserved_compression_and_storage_axes_at_plan_time() {
    let lzw_tiled = Dataset::open(portable_fixture("lzw_tile_little_p2.tif")).unwrap();
    let error = validate_qualified_nvtiff_dataset(lzw_tiled.info()).unwrap_err();
    assert!(matches!(error, Error::Unsupported(_)));
    assert!(error.to_string().contains("BlackIsZero UInt16 C1"));

    let deflate_striped = Dataset::open(portable_fixture("deflate_strip_little_p1.tif")).unwrap();
    let error = validate_qualified_nvtiff_dataset(deflate_striped.info()).unwrap_err();
    assert!(matches!(error, Error::Unsupported(_)));
    assert!(error
        .to_string()
        .contains("compression=deflate, predictor=1"));

    let deflate_big_endian = Dataset::open(portable_fixture("deflate_strip_big_p2.tif")).unwrap();
    let error = validate_qualified_nvtiff_dataset(deflate_big_endian.info()).unwrap_err();
    assert!(matches!(error, Error::Unsupported(_)));
    assert!(error.to_string().contains("little-endian"));
}

#[test]
fn tiled_c1_deflate_predictor2_cell_is_admitted_only_for_its_exact_axes() {
    for name in [
        "deflate_tile16_p2.tif",
        "deflate_tile256_p2.tif",
        "deflate32946_tile16_p2.tif",
    ] {
        let dataset = Dataset::open(c1_fixture(name)).unwrap();
        validate_tiled_c1_deflate_predictor2_base(dataset.info().image(0).unwrap())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        validate_qualified_nvtiff_dataset(dataset.info())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
    }
    for (name, expected) in [
        ("deflate_tile16_p1.tif", "compression=deflate, predictor=1"),
        ("lzw_tile16_p2.tif", "compression=lzw, predictor=2"),
        ("deflate_tile16_p2_miniswhite.tif", "BlackIsZero UInt16 C1"),
    ] {
        let dataset = Dataset::open(c1_fixture(name)).unwrap();
        let error = validate_qualified_nvtiff_dataset(dataset.info()).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{name}");
        assert!(error.to_string().contains(expected), "{name}: {error}");
    }
    for (name, expected) in [
        ("deflate_tile_little_p2.tif", "BlackIsZero UInt16 C1"),
        ("deflate_tile_big_p1.tif", "little-endian"),
    ] {
        let dataset = Dataset::open(portable_fixture(name)).unwrap();
        let error = validate_qualified_nvtiff_dataset(dataset.info()).unwrap_err();
        assert!(error.to_string().contains(expected), "{name}: {error}");
    }
}

#[test]
fn tiled_c1_cell_is_rejected_by_batch_and_pool_planning() {
    let dataset = Arc::new(Dataset::open(c1_fixture("deflate_tile16_p2.tif")).unwrap());
    let destination = DeviceReadDestinationSpec::new(
        8,
        8,
        1,
        DataType::U16,
        Residency::CudaDevice,
        16,
        2,
        2,
        128,
    )
    .unwrap();
    let specification =
        DeviceReadRequestSpec::new(1, 0, Window::new(0, 0, 8, 8).unwrap(), destination);
    let error = NvTiffBatchPlan::from_dataset(dataset, vec![specification])
        .err()
        .unwrap();
    assert!(matches!(error, Error::Unsupported(_)));
    assert!(error.to_string().contains("batch and pool"), "{error}");
}

#[test]
fn scalar_and_prepared_reject_unqualified_c1_before_a_cuda_context() {
    let path = c1_fixture("deflate_tile16_p1.tif");
    let path = path.to_str().unwrap();
    let mut destination = [0xA5u8; 64];
    let error = match unsafe {
        NvTiffDecode::enqueue(
            path,
            Some([0, 0, 4, 4]),
            destination.as_mut_ptr().cast(),
            destination.len(),
            4,
            4,
            1,
            8,
            2,
            2,
            2,
            3,
        )
    } {
        Ok(_) => panic!("unqualified C1 fixture unexpectedly reached nvTIFF"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("predictor=1"), "{error}");
    assert!(destination.iter().all(|value| *value == 0xA5));
    let error = match unsafe { NvTiffPrepared::new(path, 3) } {
        Ok(_) => panic!("unqualified C1 fixture unexpectedly reached nvTIFF preparation"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("predictor=1"), "{error}");
}

#[test]
fn public_prepared_rejects_unqualified_fixture_without_a_cuda_context() {
    let path = portable_fixture("deflate_strip_little_p1.tif");
    let error = match unsafe { NvTiffPrepared::new(path.to_str().unwrap(), 3) } {
        Ok(_) => panic!("unqualified fixture unexpectedly reached nvTIFF preparation"),
        Err(error) => error,
    };
    assert!(matches!(error, Error::Unsupported(_)));
    assert!(error
        .to_string()
        .contains("compression=deflate, predictor=1"));
}

#[test]
fn public_batch_plan_is_pointer_free_ordered_and_strict() {
    let dataset = Arc::new(Dataset::open(fixture()).unwrap());
    let window = Window::new(10, 20, 3, 2).unwrap();
    let pitched =
        DeviceReadDestinationSpec::new(3, 2, 3, DataType::U16, Residency::CudaDevice, 64, 6, 2, 82)
            .unwrap();
    let specifications = vec![
        DeviceReadRequestSpec::new(42, 0, window, pitched),
        DeviceReadRequestSpec::new(7, 0, window, pitched),
    ];
    let plan = NvTiffBatchPlan::from_dataset(Arc::clone(&dataset), specifications).unwrap();
    assert_eq!(plan.specifications().len(), 2);
    assert_eq!(plan.specifications()[0].request_id(), 42);
    assert_eq!(plan.specifications()[1].request_id(), 7);
    assert_eq!(plan.logical_output_bytes(), 72);
    assert_eq!(plan.addressed_output_bytes(), 164);
    assert!(Arc::ptr_eq(&plan.native_dataset, &dataset));
    assert!(plan.explain_json().contains("\"allow_subbatches\":false"));

    let duplicate = vec![
        DeviceReadRequestSpec::new(1, 0, window, pitched),
        DeviceReadRequestSpec::new(1, 0, window, pitched),
    ];
    let error = NvTiffBatchPlan::from_dataset(Arc::clone(&dataset), duplicate)
        .err()
        .unwrap();
    assert!(error.to_string().contains("duplicates request id 1"));

    let host =
        DeviceReadDestinationSpec::new(3, 2, 3, DataType::U16, Residency::Host, 36, 6, 2, 54)
            .unwrap();
    let error = NvTiffBatchPlan::from_dataset(
        Arc::clone(&dataset),
        vec![DeviceReadRequestSpec::new(2, 0, window, host)],
    )
    .err()
    .unwrap();
    assert!(matches!(error, Error::Buffer(_)));

    let error = NvTiffBatchPlan::from_dataset(
        dataset,
        vec![DeviceReadRequestSpec::new(3, 1, window, pitched)],
    )
    .err()
    .unwrap();
    assert!(matches!(error, Error::Unsupported(_)));
}

#[test]
fn typed_batch_receipt_is_the_layered_diagnostic_source() {
    let mut prepared_stats = NativeAllocatorStats {
        bounded: 1,
        context: 17,
        stream: 23,
        ..NativeAllocatorStats::default()
    };
    prepared_stats.device.hard_capacity_bytes = 4096;
    prepared_stats.device.configured_pool_max_size_bytes = 4096;
    prepared_stats.device.record_capacity = 16;
    prepared_stats.device.location_kind = 1;
    prepared_stats.pinned.hard_capacity_bytes = 2048;
    prepared_stats.pinned.configured_pool_max_size_bytes = 2048;
    prepared_stats.pinned.record_capacity = 16;
    prepared_stats.pinned.location_kind = 2;
    let mut current_stats = prepared_stats;
    current_stats.generation = 1;
    current_stats.active_generation = 1;
    current_stats.device.allocation_calls = 2;
    current_stats.device.successful_allocations = 2;
    current_stats.device.requested_bytes = 1024;
    current_stats.device.peak_bytes = 1024;
    current_stats.device.epoch_peak_bytes = 1024;
    let receipt = NvTiffBatchReceipt {
        native_image_index: 0,
        native_ifd_offset: 8,
        native_metadata_authoritative: true,
        storage: "nvtiff-file-io",
        container_parser: "native-tiff-metadata+nvtiff-validation",
        codec_backend: "nvtiff-multi-region",
        output_residency: Residency::CudaDevice,
        output_layout_detail: "pitched-bip",
        conversion_bytes: 0,
        fallback: None,
        context: 17,
        stream: 23,
        support_probe_calls: 1,
        decode_calls: 1,
        subbatch_count: 1,
        decoded_output_bytes: 36,
        addressed_output_bytes: 36,
        caller_output_capacity_bytes: 48,
        caller_output_allocation_calls: 0,
        plan_construction_time_ns: 37,
        backend_prepare_time_ns: 39,
        support_probe_time_ns: None,
        device_execution_time_ns: None,
        enqueue_to_wait_time_ns: None,
        h2d_bytes: None,
        d2h_bytes: None,
        d2d_bytes: None,
        storage_read_bytes: None,
        host_submission_time_ns: 41,
        device_complete: false,
        allocator: NvTiffAllocatorReceipt::from_snapshots(prepared_stats, current_stats),
        results: vec![NvTiffBatchResult {
            request_id: 5,
            request_index: 0,
            window: Window::new(1, 2, 3, 2).unwrap(),
            status: NvTiffBatchRequestStatus::Submitted,
            output_bytes: 36,
            raw_backend_status: None,
        }],
    };
    let json = receipt.explain_json();
    assert!(json.contains("\"native_metadata_authoritative\":true"));
    assert!(json.contains("\"support_probe_calls\":1"));
    assert!(json.contains("\"decode_calls\":1"));
    assert!(json.contains("\"conversion_bytes\":0"));
    assert!(json.contains("\"fallback\":null"));
    assert!(json.contains("\"hard_capacity_bytes\":4096"));
    assert!(json.contains("\"allocation_calls\":2"));
    assert!(json.contains("\"unknown_foreign_device_bytes\":null"));
    assert!(json.contains("\"request_id\":5"));
    assert!(json.contains("\"status\":\"submitted\""));
}

#[test]
fn byte_batch_plan_and_scalar_extent_follow_source_type() {
    use crate::{
        ColorInterpretation, NativeRaster, NativeSampleType, RasterWriteDriver, RasterWritePlan,
        RasterWriteProfile, WriteBandMetadata,
    };
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "target/nvtiff-byte-contract-{}.tif",
        std::process::id()
    ));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let pixels = [17_u8; 18];
    let source = unsafe {
        NativeRaster::from_raw(
            pixels.as_ptr().cast(),
            18,
            3,
            2,
            3,
            9,
            3,
            1,
            NativeSampleType::U8,
        )
    }
    .unwrap();
    let bands = [
        ColorInterpretation::Red,
        ColorInterpretation::Green,
        ColorInterpretation::Blue,
    ]
    .into_iter()
    .map(WriteBandMetadata::new)
    .collect();
    let profile = RasterWriteProfile::new(
        RasterWriteDriver::GeoTiff,
        3,
        2,
        NativeSampleType::U8,
        bands,
    )
    .unwrap();
    RasterWritePlan::new(profile, &source)
        .unwrap()
        .write(&path, &source, 18)
        .unwrap();
    let dataset = Arc::new(Dataset::open(&path).unwrap());
    let base = dataset.image_info(0).unwrap();
    let destination =
        DeviceReadDestinationSpec::new(3, 2, 3, DataType::U8, Residency::CudaDevice, 16, 3, 1, 25)
            .unwrap();
    let spec = DeviceReadRequestSpec::new(7, 0, Window::new(0, 0, 3, 2).unwrap(), destination);
    let plan = NvTiffBatchPlan::from_dataset(Arc::clone(&dataset), vec![spec]).unwrap();
    assert_eq!(plan.logical_output_bytes(), 18);
    assert_eq!(plan.addressed_output_bytes(), 25);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&plan.explain_json()).unwrap()["sample_type"],
        "uint8"
    );
    let validate = |extent, dtype, sample_bytes| {
        validate_scalar_request(
            base,
            None,
            0x1000usize as *mut c_void,
            extent,
            3,
            2,
            3,
            16 * sample_bytes,
            3 * sample_bytes,
            sample_bytes,
            dtype as u32,
        )
    };
    validate(25, DataType::U8, 1).unwrap();
    assert!(matches!(
        validate(24, DataType::U8, 1),
        Err(Error::InvalidArgument(_) | Error::Buffer(_))
    ));
    assert!(matches!(
        validate(50, DataType::U16, 2),
        Err(Error::InvalidArgument(_))
    ));
    std::fs::remove_file(path).unwrap();
}

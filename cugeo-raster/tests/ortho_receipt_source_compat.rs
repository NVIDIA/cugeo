// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "orthorect")]

use cugeo_raster::{
    ByteBreakdown, OrthorectifyAllocatorPolicy, OrthorectifyDeviceFileReceipt,
    OrthorectifyDeviceFileReceiptV2, OrthorectifyDeviceFileTileReceipt,
    OrthorectifyDevicePrepareReceipt, OrthorectifyFailureCounts, OrthorectifyFileCompletion,
    OrthorectifyReceipt, OrthorectifyTile, OrthorectifyTileTimings, TileShape,
};

#[cfg(feature = "cuda")]
#[allow(dead_code)]
fn legacy_execute_signature_compiles(
    executor: &mut cugeo_raster::OrthorectifyPreparedFileExecutor,
    output: cugeo_raster::OrthorectifyCudaFileOutput<'_>,
    destination_validity: Option<&mut [u8]>,
    status: &mut [cugeo_raster::PixelStatus],
    cancellation: Option<&cugeo_raster::OrthorectifyCancellation>,
    arena: &mut cugeo_raster::OrthorectifyCudaFileArena<'_>,
) -> cugeo_raster::OrthorectifyDeviceFileResult<OrthorectifyDeviceFileReceipt> {
    executor.execute(output, destination_validity, status, cancellation, arena)
}

#[test]
fn device_receipts_preserve_fields_and_creation_facts() {
    let tile = OrthorectifyTile::new(0, 0, 1, 1).unwrap();
    let tile_receipt = OrthorectifyDeviceFileTileReceipt {
        diagnostic_retained_bytes: 17,
        tile,
        dem_read: None,
        image_read: None,
        geometry: "legacy-geometry",
        sampler: "legacy-sampler",
        bytes: ByteBreakdown {
            allocations: Vec::new(),
            payload_bytes: 0,
            padding_bytes: 0,
            peak_live_bytes: 0,
            required_base_alignment: 1,
        },
        host_to_device_bytes: 0,
        device_to_host_bytes: 0,
        synchronization: "legacy-sync",
        fallback: None,
        result: OrthorectifyReceipt {
            tile,
            source_window: None,
            source_origin: None,
            valid_pixels: 0,
            failures: OrthorectifyFailureCounts::default(),
        },
        timings: OrthorectifyTileTimings::default(),
    };
    let OrthorectifyDeviceFileTileReceipt {
        diagnostic_retained_bytes,
        tile,
        dem_read,
        image_read,
        geometry,
        sampler,
        bytes,
        host_to_device_bytes,
        device_to_host_bytes,
        synchronization,
        fallback,
        result,
        timings,
    } = tile_receipt;
    assert_eq!(tile.width, 1);
    assert_eq!(diagnostic_retained_bytes, 17);
    assert!(dem_read.is_none() && image_read.is_none() && fallback.is_none());
    assert_eq!(
        (geometry, sampler, synchronization),
        ("legacy-geometry", "legacy-sampler", "legacy-sync")
    );
    assert_eq!(bytes.peak_live_bytes, 0);
    assert_eq!((host_to_device_bytes, device_to_host_bytes), (0, 0));
    assert_eq!(result.tile, tile);
    assert_eq!(timings, OrthorectifyTileTimings::default());

    let receipt = OrthorectifyDeviceFileReceipt {
        incomplete_dem_read: None,
        completion: OrthorectifyFileCompletion::Complete,
        budget_bytes: 1,
        preferred_tile: TileShape::new(1, 1).unwrap(),
        minimum_tile: TileShape::new(1, 1).unwrap(),
        prepare: OrthorectifyDevicePrepareReceipt {
            context: 0,
            stream: 0,
            maximum_pixels: 1,
            coordinate_workspace_bytes_upper_bound: 0,
            image_decoder: "legacy-decoder",
            decoder_internal_bytes: None,
            allocator: OrthorectifyAllocatorPolicy::CallerOwnedDevice,
            elapsed_ns: 0,
        },
        tiles: Vec::new(),
        planning_probes: Vec::new(),
        completed_pixels: 0,
        controller_creation: Some(Default::default()),
        source_creation: Some([Default::default(); 2]),
        diagnostics: Some(Default::default()),
        peak_live_bytes: 0,
        host_to_device_bytes: 0,
        device_to_host_bytes: 0,
        fallback: None,
    };
    let OrthorectifyDeviceFileReceipt {
        incomplete_dem_read,
        completion,
        budget_bytes,
        preferred_tile,
        minimum_tile,
        prepare,
        tiles,
        planning_probes,
        completed_pixels,
        controller_creation,
        source_creation,
        diagnostics,
        peak_live_bytes,
        host_to_device_bytes,
        device_to_host_bytes,
        fallback,
    } = receipt;
    assert_eq!(completion, OrthorectifyFileCompletion::Complete);
    assert_eq!(budget_bytes, 1);
    assert_eq!(preferred_tile, minimum_tile);
    assert_eq!(prepare.image_decoder, "legacy-decoder");
    assert!(tiles.is_empty() && planning_probes.is_empty() && fallback.is_none());
    assert_eq!(controller_creation, Some(Default::default()));
    assert_eq!(
        (
            completed_pixels,
            peak_live_bytes,
            host_to_device_bytes,
            device_to_host_bytes,
        ),
        (0, 0, 0, 0)
    );
    let detailed = OrthorectifyDeviceFileReceiptV2 {
        incomplete_dem_read,
        completion,
        budget_bytes,
        preferred_tile,
        minimum_tile,
        prepare,
        tiles: Vec::new(),
        planning_probes,
        completed_pixels,
        controller_creation,
        source_creation,
        diagnostics,
        peak_live_bytes,
        host_to_device_bytes,
        device_to_host_bytes,
        sampler_layout_conversion_bytes: 0,
        sampler_copy_bytes: 0,
        sampler_device_to_device_transfer_bytes: 0,
        fallback,
    };
    let basic: OrthorectifyDeviceFileReceipt = detailed.into();
    assert_eq!(basic.controller_creation, controller_creation);
    assert_eq!(basic.source_creation, source_creation);
    assert_eq!(basic.diagnostics, diagnostics);
    assert_eq!(basic.peak_live_bytes, peak_live_bytes);
}

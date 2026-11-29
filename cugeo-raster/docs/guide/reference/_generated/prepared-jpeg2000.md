<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
<!-- Generated from cugeo-raster/config/jpeg2000-prepared-contract-v1.json. -->

## Generated prepared JPEG 2000 lookup

Source contract SHA-256: `37183ab738cd47785a661c2764a3d5b47af3486a29accc9e46ad90e5e9792b0d`.

This table applies to the prepared lifecycle. Its contract status is `direct-nvjpeg2000-product-path`.

### Selection, output, and backend policy

| Category | Field | Value |
| --- | --- | --- |
| backend policy | `automatic_available` | `false` |
| backend policy | `fallback_allowed` | `false` |
| backend policy | `values` | `[{"name": "nvimagecodec", "value": 1}, {"name": "direct-nvjpeg2000", "value": 2}]` |
| backend policy | `first_rejection_required` | `true` |
| selection | `resolution_parameter` | `discard_levels` |
| selection | `full_resolution_value` | `0` |
| selection | `reference_grid_fields` | `Xsiz-Ysiz-XOsiz-YOsiz` |
| selection | `reduced_bounds_rule` | `ceil-coordinate-divide-by-2^discard` |
| selection | `dimension_rule` | `reduced-limit-minus-reduced-origin` |
| selection | `window_coordinates` | `selected-resolution-local-half-open-pixels` |
| selection | `full_window_sentinel` | `has_window-zero` |
| selection | `resolution_count_authority` | `prepared-snapshot-native-codestream-parser` |
| selection | `nonuniform_tile_or_component_levels` | `reject` |
| output | `residency` | `cuda-device` |
| output | `layout` | `pitched-bip-or-bsq` |
| output | `component_order` | `one-based-selection-or-native-order` |
| output | `conversion` | `layout-and-band-selection` |
| output | `dtype_rule` | `precision-1-8-to-uint8-precision-9-16-to-uint16` |
| output | `components` | `nonzero-source-bounds-and-representable-selection` |
| output | `component_stride` | `sample-bytes-bip-or-at-least-plane-span-bsq` |
| output | `pixel_stride` | `selected-components-times-sample-bytes-bip-or-sample-bytes-bsq` |
| output | `row_stride` | `at-least-row-payload` |
| output | `capacity` | `caller-declared-addressed-extent` |

### Rejection reason codes

| Reason | Code |
| --- | --- |
| `none` | `0` |
| `backend-unavailable` | `1` |
| `resolution-unsupported` | `10` |
| `window-out-of-bounds` | `11` |
| `destination-mismatch` | `12` |
| `layout-unsupported` | `13` |
| `compressed-file-too-large` | `14` |
| `scratch-bound-unavailable` | `15` |
| `backend-rejected` | `16` |

### Receipt fields

| Field | Type | Phase |
| --- | --- | --- |
| `schema_version` | `u32` | `prepare` |
| `parser` | `enum:native-jpeg2000` | `prepare` |
| `container` | `enum:jp2\|j2k` | `prepare` |
| `metadata_authority` | `enum:gmljp2\|geojp2\|none` | `prepare` |
| `codec` | `enum:jpeg2000` | `prepare` |
| `backend_policy` | `enum:jpeg2000-backend-policy` | `prepare` |
| `first_rejection` | `enum:jpeg2000-rejection-reason` | `prepare` |
| `fallback` | `bool` | `prepare` |
| `context` | `uintptr` | `prepare` |
| `stream` | `uintptr` | `prepare` |
| `source_x_origin` | `u64` | `prepare` |
| `source_y_origin` | `u64` | `prepare` |
| `source_x_limit` | `u64` | `prepare` |
| `source_y_limit` | `u64` | `prepare` |
| `source_width` | `u64` | `prepare` |
| `source_height` | `u64` | `prepare` |
| `source_components` | `u32` | `prepare` |
| `source_precision` | `u32` | `prepare` |
| `source_dtype` | `enum:uint8\|uint16` | `prepare` |
| `resolution_levels` | `u32` | `prepare` |
| `requested_device_scratch_kind` | `enum:unknown\|explicit-capacity` | `prepare` |
| `requested_device_scratch_capacity_bytes` | `optional-u64` | `prepare` |
| `requested_pinned_scratch_kind` | `enum:unknown\|explicit-capacity` | `prepare` |
| `requested_pinned_scratch_capacity_bytes` | `optional-u64` | `prepare` |
| `source_file_bytes` | `u64` | `prepare` |
| `storage_read_bytes` | `known-u64` | `prepare` |
| `retained_compressed_bytes` | `u64` | `prepare` |
| `compressed_host_allocation_calls` | `u64` | `prepare` |
| `cugeo_raster_retained_host_bytes` | `u64` | `prepare` |
| `preparation_duration_ns` | `u64` | `prepare` |
| `discard_levels` | `u32` | `enqueue` |
| `resolution_bounds` | `u64-quad` | `enqueue` |
| `resolution_dimensions` | `u64-pair` | `enqueue` |
| `source_window` | `u64-quad` | `enqueue` |
| `output_residency` | `enum:cuda-device` | `enqueue` |
| `output_layout` | `enum:bip\|bsq` | `enqueue` |
| `logical_output_bytes` | `u64` | `enqueue` |
| `addressed_output_bytes` | `u64` | `enqueue` |
| `caller_output_capacity_bytes` | `u64` | `enqueue` |
| `cugeo_raster_output_allocation_calls` | `u64` | `enqueue` |
| `intermediate_bytes` | `u64` | `enqueue` |
| `band_map_upload_bytes` | `u64` | `enqueue` |
| `host_submission` | `duration` | `enqueue` |
| `device_scratch` | `memory-measurement` | `completion` |
| `device_scratch_allocation_calls` | `u64` | `completion` |
| `pinned_host_scratch` | `memory-measurement` | `completion` |
| `pinned_scratch_allocation_calls` | `u64` | `completion` |
| `foreign_device_memory` | `memory-measurement` | `completion` |
| `foreign_pinned_memory` | `memory-measurement` | `completion` |
| `compressed_h2d_bytes` | `known-u64` | `completion` |
| `d2h_bytes` | `known-u64` | `completion` |
| `d2d_bytes` | `known-u64` | `completion` |
| `conversion_bytes` | `u64` | `completion` |
| `host_controller_wait` | `known-duration` | `completion` |
| `device_completion` | `enum:pending\|complete\|failed` | `completion` |
| `raw_processing_status` | `optional-u32` | `completion` |

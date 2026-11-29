// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end queries through the native runtime; most tests are live tests.

#[cfg(feature = "cudf-request")]
#[path = "../support/buffer_comparison.rs"]
mod buffer_comparison;
#[cfg(feature = "cudf-request")]
#[path = "../support/caller_device_pool.rs"]
mod caller_device_pool;
#[cfg(feature = "cudf-request")]
#[path = "../support/distance_band.rs"]
mod distance_band;
#[cfg(feature = "cudf-request")]
#[path = "../support/failure_codes.rs"]
mod failure_codes;
#[cfg(feature = "cudf-request")]
#[path = "../support/overlay_cells.rs"]
mod overlay_cells;
#[cfg(feature = "cudf-request")]
#[allow(dead_code)] // The live overlays compare only vertices.
#[path = "../support/overlay_tolerance.rs"]
mod overlay_tolerance;
#[cfg(feature = "postgis")]
#[path = "../support/postgis_capture.rs"]
mod postgis_capture_fixture;
#[cfg(feature = "cudf-request")]
#[path = "../support/postgres_datetime.rs"]
mod postgres_datetime;
#[cfg(feature = "cudf-request")]
#[path = "../support/postgres_errors.rs"]
mod postgres_errors;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q10_result.rs"]
mod spatialbench_q10_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q1_result.rs"]
mod spatialbench_q1_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q5_result.rs"]
mod spatialbench_q5_result;
#[cfg(feature = "cudf-request")]
#[path = "../support/spatialbench_q8_fixture.rs"]
mod spatialbench_q8_data;

mod boolean_vocabulary_live;
mod bounded_filtered_read_live;
mod bytea_extrema_live;
mod bytea_geometry_cast_live;
mod collect_families_live;
mod collect_geometry_live;
mod collect_members_live;
mod column_families_live;
mod constant_topology_collection_live;
mod csv_large_offsets_live;
mod csv_query_live;
mod device_export_live;
mod device_reserve_live;
mod distance_sphere_live;
mod empty_member_operators_live;
mod equi_join_keys_live;
mod file_wkb_policy_live;
mod flatgeobuf_query_live;
mod geography_arc_gaps_live;
mod geography_distance_live;
mod geography_dwithin_live;
mod geography_family_live;
mod geojson_discovery_live;
mod geometry_equals_live;
mod geometry_functions_live;
mod geometry_order_keys_live;
mod geometry_text_live;
mod geoparquet_bbox_dataset_live;
mod geoparquet_bbox_prune_live;
mod geoparquet_write_live;
mod large_offsets_live;
mod lateral_knn_live;
mod limit_zero_output_live;
mod local_file_query_cli_live;
mod local_file_zero_row_inputs_live;
mod make_line_live;
mod makevalid_live;
mod materialized_joins_live;
mod native_geoparquet_live;
mod native_grouped_request_live;
mod native_projection_request_live;
mod never_null_outputs_live;
mod observed_join_sides_live;
mod odd_columns_live;
mod ordinary_columns_live;
mod partition_fallback_live;
mod pinned_host_fallback_live;
mod point_distance_plans_live;
#[cfg(feature = "postgis")]
mod postgis_capture_live;
mod prepared_geometry_streamed_live;
mod projection_demand_live;
mod qual_order_live;
mod query_output_text_live;
mod query_session_live;
mod region_contains_live;
mod region_distance_live;
mod region_join_live;
mod region_overlay_live;
mod region_pair_families_live;
mod region_touches_live;
mod registered_ranges_live;
mod repeated_reads_live;
mod result_stream_live;
mod same_column_topology_live;
mod schema_discovery_live;
mod shapefile_query_live;
mod sort_input_targets_live;
mod spatial_error_parity_live;
mod streamed_edges_live;
mod streamed_resident_side_live;
mod streamed_scan_live;
mod streamed_top_k_live;
mod subquery_joins_live;
mod temporal_types_live;
mod text_functions_live;
mod three_input_files_live;
mod union_aggregate_device_cap_live;
mod unit_relations_live;
mod validity_live;
mod wide_decimal_live;
mod window_functions_live;
mod wkb_decode_domain_live;
mod wkb_decode_live;
mod wkb_emptiness_live;
mod wkb_empty_members_live;
mod wkb_output_live;
mod wkb_row_srid_live;

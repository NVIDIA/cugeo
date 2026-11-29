// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runtime_bridge.hpp"

#include "api_boundary.hpp"

namespace cugeo::geometry::cudf::detail {

char const* runtime_spatial_contract_digest() noexcept { return nullptr; }

namespace {

cugeo_geometry_cudf_status defer(cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return finish(diagnostic, CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
                "not operational in descriptor-validation mode");
}

}

cugeo_geometry_cudf_status runtime_pinned_host_staging_get(
    cugeo_geometry_cudf_pinned_host_staging_info*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_pinned_host_pool_size_set(
    std::uint64_t, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_device_reserve_policy_set(
    std::uint32_t, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_device_reserve_release(
    std::int32_t, std::uint64_t*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_io_pinned_cache_trim(
    std::int32_t, std::uint64_t*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_device_free_get(
    std::int32_t, std::uint64_t*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_device_reserve_get(
    std::int32_t, std::uint64_t*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_device_reserve_grow(cugeo_geometry_cudf_context*, std::uint64_t,
                                         cugeo_geometry_cudf_device_reservation*,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_context_create(cugeo_geometry_cudf_context_desc const*, cugeo_geometry_cudf_context**,
                                    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

void runtime_context_retain(cugeo_geometry_cudf_context*) noexcept {}
void runtime_context_release(cugeo_geometry_cudf_context*) noexcept {}

cugeo_geometry_cudf_status runtime_context_get_info(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_context_info*,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_context_order_cudf_producer(
    cugeo_geometry_cudf_context*, std::uint64_t, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_context_bind_input_stream(
    cugeo_geometry_cudf_context*, std::uint32_t, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_context_get_device_memory(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_device_memory_info*,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_context_get_host_memory(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_host_memory_info*,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_scan_wkb_dimensions(cugeo_geometry_cudf_table*, std::uint64_t, std::uint32_t*,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_context_borrow_cugeo_geometry_cuda(
    cugeo_geometry_cudf_context*, cugeo_geometry_cuda_context**, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_context_decode_wkb_device(
    cugeo_geometry_cudf_context*, void const*, cugeo_geometry_cudf_decode_options,
    cugeo_geometry_cudf_decode_rejections*, void**, void*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_context_import_geoarrow_device(
    cugeo_geometry_cudf_context*, void const*, void**, void*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

void runtime_spatial_geometry_release(void*) noexcept {}

cugeo_geometry_cudf_status runtime_geoparquet_write(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_geoparquet_write_desc const*,
                                      cugeo_geometry_cudf_geoparquet_write_info*,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_program_compile(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_program_desc const*,
                                     cugeo_geometry_cudf_program**, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

void runtime_program_retain(cugeo_geometry_cudf_program*) noexcept {}
void runtime_program_release(cugeo_geometry_cudf_program*) noexcept {}

cugeo_geometry_cudf_status runtime_program_get_info(cugeo_geometry_cudf_program*, cugeo_geometry_cudf_program_info*,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_import(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_table_desc const*,
                                  cugeo_geometry_cudf_table**,
                                  cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_import_arrow(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_arrow_table_import_desc const*,
                                        cugeo_geometry_cudf_table**,
                                        cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_import_arrow_begin(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_arrow_import_begin_desc const*,
                                              cugeo_geometry_cudf_arrow_import**,
                                              cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_import_arrow_append(cugeo_geometry_cudf_arrow_import*, void const*,
                                               cugeo_geometry_cudf_cuda_access const*,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_import_arrow_finish(cugeo_geometry_cudf_arrow_import*, cugeo_geometry_cudf_table**,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

void runtime_arrow_import_release(cugeo_geometry_cudf_arrow_import*) noexcept {}

cugeo_geometry_cudf_status runtime_table_select_source_columns(cugeo_geometry_cudf_table*, std::uint64_t const*,
                                                 std::uint64_t, cugeo_geometry_cudf_parquet_row_range const*,
                                                 cugeo_geometry_cudf_table**,
                                                 cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_factorize_geometry(cugeo_geometry_cudf_table*, std::uint64_t const*,
                                              std::uint64_t, cugeo_geometry_cudf_table**,
                                              cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_geometry_source(cugeo_geometry_cudf_table*, std::uint64_t const*, std::uint64_t,
    cugeo_geometry_cudf_table**, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}
cugeo_geometry_cudf_status runtime_table_export_geometry_arrow(cugeo_geometry_cudf_table*, std::uint64_t, void*, void*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}
cugeo_geometry_cudf_status runtime_table_validate_geometry_occurrences(
    cugeo_geometry_cudf_table*, cugeo_geometry_cudf_table_info const*, std::uint64_t, void const*, void const*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}
cugeo_geometry_cudf_status runtime_table_gather_geometry(cugeo_geometry_cudf_table*, cugeo_geometry_cudf_table_info const*,
                                            void const*, void const*, cugeo_geometry_cudf_table**,
                                            cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_select_source_columns_zero_rows(cugeo_geometry_cudf_table*, std::uint64_t const*,
                                                           std::uint64_t, cugeo_geometry_cudf_table**,
                                                           cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_get_source_column_info(cugeo_geometry_cudf_table*, std::uint64_t,
                                                  cugeo_geometry_cudf_parquet_column_info*,
                                                  cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_get_source_geometry(cugeo_geometry_cudf_table*, std::uint64_t,
                                               cugeo_geometry_cudf_source_geometry_info*, void**, void*, void*,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_table_import_provider_spatial(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_provider_spatial_table_desc const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_parquet_source_open(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_parquet_source_desc const*, cugeo_geometry_cudf_parquet_source**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_parquet_source_retain(cugeo_geometry_cudf_parquet_source*) noexcept {}
void runtime_parquet_source_release(cugeo_geometry_cudf_parquet_source*) noexcept {}
cugeo_geometry_cudf_status runtime_parquet_source_get_info(
    cugeo_geometry_cudf_parquet_source*, cugeo_geometry_cudf_parquet_source_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_parquet_source_get_column_info(
    cugeo_geometry_cudf_parquet_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_parquet_source_get_metadata(
    cugeo_geometry_cudf_parquet_source*, std::uint64_t, cugeo_geometry_cudf_table_metadata_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_parquet_source_get_file_stamp(
    cugeo_geometry_cudf_parquet_source*, std::uint64_t, cugeo_geometry_cudf_file_stamp*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_prepared_geometry_create(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_prepared_geometry_desc const*,
    cugeo_geometry_cudf_prepared_geometry**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_prepared_geometry_retain(cugeo_geometry_cudf_prepared_geometry*) noexcept {}
void runtime_prepared_geometry_release(cugeo_geometry_cudf_prepared_geometry*) noexcept {}
cugeo_geometry_cudf_status runtime_prepared_geometry_get_info(
    cugeo_geometry_cudf_prepared_geometry*, cugeo_geometry_cudf_prepared_geometry_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_prepared_geometry_check_source(
    cugeo_geometry_cudf_prepared_geometry*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_prepared_geometry_evict_index(
    cugeo_geometry_cudf_prepared_geometry*, std::uint64_t*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_parquet_source_read(
    cugeo_geometry_cudf_parquet_source*, cugeo_geometry_cudf_parquet_projection const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_parquet_source_read_filtered(
    cugeo_geometry_cudf_parquet_source*, cugeo_geometry_cudf_parquet_projection const*,
    cugeo_geometry_cudf_parquet_row_filter const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_parquet_filtered_read_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_parquet_source_read_rows(
    cugeo_geometry_cudf_parquet_source*, cugeo_geometry_cudf_parquet_projection const*,
    cugeo_geometry_cudf_parquet_row_range const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_parquet_range_read_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_parquet_source_plan_scan(
    cugeo_geometry_cudf_parquet_source*, cugeo_geometry_cudf_parquet_projection const*,
    cugeo_geometry_cudf_parquet_scan_request const*, cugeo_geometry_cudf_parquet_row_range*,
    std::uint64_t, cugeo_geometry_cudf_parquet_scan_plan_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_shapefile_source_open(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_shapefile_source_desc const*,
    cugeo_geometry_cudf_shapefile_source**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_shapefile_source_retain(cugeo_geometry_cudf_shapefile_source*) noexcept {}
void runtime_shapefile_source_release(cugeo_geometry_cudf_shapefile_source*) noexcept {}
cugeo_geometry_cudf_status runtime_shapefile_source_get_info(
    cugeo_geometry_cudf_shapefile_source*, cugeo_geometry_cudf_shapefile_source_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_shapefile_source_get_column_info(
    cugeo_geometry_cudf_shapefile_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_shapefile_source_read(
    cugeo_geometry_cudf_shapefile_source*, cugeo_geometry_cudf_parquet_projection const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_shapefile_source_decode_geometry(
    cugeo_geometry_cudf_shapefile_source*, std::uint32_t, void const*, cugeo_geometry_cudf_decode_options,
    cugeo_geometry_cudf_decode_rejections*, void**, void*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_osm_pbf_source_open(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_osm_pbf_source_desc const*, cugeo_geometry_cudf_osm_pbf_source**, cugeo_geometry_cudf_diagnostic* d) noexcept { return defer(d); }
void runtime_osm_pbf_source_retain(cugeo_geometry_cudf_osm_pbf_source*) noexcept {}
void runtime_osm_pbf_source_release(cugeo_geometry_cudf_osm_pbf_source*) noexcept {}
cugeo_geometry_cudf_status runtime_osm_pbf_source_get_info(cugeo_geometry_cudf_osm_pbf_source*, cugeo_geometry_cudf_osm_pbf_source_info*, cugeo_geometry_cudf_diagnostic* d) noexcept { return defer(d); }
cugeo_geometry_cudf_status runtime_osm_pbf_source_get_column_info(cugeo_geometry_cudf_osm_pbf_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*, cugeo_geometry_cudf_diagnostic* d) noexcept { return defer(d); }
cugeo_geometry_cudf_status runtime_osm_pbf_source_read(cugeo_geometry_cudf_osm_pbf_source*, cugeo_geometry_cudf_parquet_projection const*, cugeo_geometry_cudf_parquet_row_range const*, std::uint32_t, void const*, cugeo_geometry_cudf_decode_options, cugeo_geometry_cudf_decode_rejections*, cugeo_geometry_cudf_table**, void**, void*, cugeo_geometry_cudf_diagnostic* d) noexcept { return defer(d); }

cugeo_geometry_cudf_status runtime_filegdb_source_open(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_filegdb_source_desc const*,
    cugeo_geometry_cudf_filegdb_source**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_filegdb_source_retain(cugeo_geometry_cudf_filegdb_source*) noexcept {}
void runtime_filegdb_source_release(cugeo_geometry_cudf_filegdb_source*) noexcept {}
cugeo_geometry_cudf_status runtime_filegdb_source_get_info(
    cugeo_geometry_cudf_filegdb_source*, cugeo_geometry_cudf_filegdb_source_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_filegdb_source_get_column_info(
    cugeo_geometry_cudf_filegdb_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_filegdb_source_read(
    cugeo_geometry_cudf_filegdb_source*, cugeo_geometry_cudf_parquet_projection const*,
    cugeo_geometry_cudf_filegdb_selection const*, std::uint32_t, void const*,
    cugeo_geometry_cudf_decode_options, cugeo_geometry_cudf_decode_rejections*, cugeo_geometry_cudf_table**,
    void**, void*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_kml_source_open(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_kml_source_desc const*,
    cugeo_geometry_cudf_kml_source**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_kml_source_retain(cugeo_geometry_cudf_kml_source*) noexcept {}
void runtime_kml_source_release(cugeo_geometry_cudf_kml_source*) noexcept {}
cugeo_geometry_cudf_status runtime_kml_source_get_info(
    cugeo_geometry_cudf_kml_source*, cugeo_geometry_cudf_kml_source_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_kml_source_get_column_info(
    cugeo_geometry_cudf_kml_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_kml_source_read(
    cugeo_geometry_cudf_kml_source*, cugeo_geometry_cudf_parquet_projection const*,
    cugeo_geometry_cudf_parquet_row_range const*, std::uint32_t, void const*,
    cugeo_geometry_cudf_decode_options, cugeo_geometry_cudf_decode_rejections*, cugeo_geometry_cudf_table**,
    void**, void*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_geopackage_source_open(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_geopackage_source_desc const*,
    cugeo_geometry_cudf_geopackage_source**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_geopackage_source_retain(cugeo_geometry_cudf_geopackage_source*) noexcept {}
void runtime_geopackage_source_release(cugeo_geometry_cudf_geopackage_source*) noexcept {}
cugeo_geometry_cudf_status runtime_geopackage_source_get_info(
    cugeo_geometry_cudf_geopackage_source*, cugeo_geometry_cudf_geopackage_source_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_geopackage_source_get_column_info(
    cugeo_geometry_cudf_geopackage_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_geopackage_source_read(
    cugeo_geometry_cudf_geopackage_source*, cugeo_geometry_cudf_parquet_projection const*,
    cugeo_geometry_cudf_parquet_row_range const*, std::uint32_t, void const*,
    cugeo_geometry_cudf_decode_options, cugeo_geometry_cudf_decode_rejections*, cugeo_geometry_cudf_table**,
    void**, void*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_flatgeobuf_source_open(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_flatgeobuf_source_desc const*,
    cugeo_geometry_cudf_flatgeobuf_source**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_flatgeobuf_source_retain(cugeo_geometry_cudf_flatgeobuf_source*) noexcept {}
void runtime_flatgeobuf_source_release(cugeo_geometry_cudf_flatgeobuf_source*) noexcept {}
cugeo_geometry_cudf_status runtime_flatgeobuf_source_get_info(
    cugeo_geometry_cudf_flatgeobuf_source*, cugeo_geometry_cudf_flatgeobuf_source_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_flatgeobuf_source_get_column_info(
    cugeo_geometry_cudf_flatgeobuf_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_flatgeobuf_source_read(
    cugeo_geometry_cudf_flatgeobuf_source*, cugeo_geometry_cudf_parquet_projection const*,
    cugeo_geometry_cudf_flatgeobuf_selection const*, std::uint32_t, cugeo_geometry_cudf_source_geometry_decode_flags, void const*,
    cugeo_geometry_cudf_decode_options, cugeo_geometry_cudf_decode_rejections*, cugeo_geometry_cudf_table**, void**, void*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_csv_source_open(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_csv_source_desc const*, cugeo_geometry_cudf_csv_source**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_csv_source_retain(cugeo_geometry_cudf_csv_source*) noexcept {}
void runtime_csv_source_release(cugeo_geometry_cudf_csv_source*) noexcept {}
cugeo_geometry_cudf_status runtime_csv_source_get_info(
    cugeo_geometry_cudf_csv_source*, cugeo_geometry_cudf_csv_source_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_csv_source_get_column_info(
    cugeo_geometry_cudf_csv_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_csv_source_read(
    cugeo_geometry_cudf_csv_source*, cugeo_geometry_cudf_parquet_projection const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_csv_source_decode_geometry(
    cugeo_geometry_cudf_csv_source*, std::uint32_t, cugeo_geometry_cudf_source_geometry_decode_flags, void const*, cugeo_geometry_cudf_decode_options,
    cugeo_geometry_cudf_decode_rejections*, void**, void*, cugeo_geometry_cudf_csv_geometry_report*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_geojson_source_open(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_geojson_source_desc const*, cugeo_geometry_cudf_geojson_source**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
void runtime_geojson_source_retain(cugeo_geometry_cudf_geojson_source*) noexcept {}
void runtime_geojson_source_release(cugeo_geometry_cudf_geojson_source*) noexcept {}
cugeo_geometry_cudf_status runtime_geojson_source_get_info(
    cugeo_geometry_cudf_geojson_source*, cugeo_geometry_cudf_geojson_source_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_geojson_source_get_column_info(
    cugeo_geometry_cudf_geojson_source*, std::uint64_t, cugeo_geometry_cudf_parquet_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_geojson_source_read(
    cugeo_geometry_cudf_geojson_source*, cugeo_geometry_cudf_parquet_projection const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_geojson_source_decode_geometry(
    cugeo_geometry_cudf_geojson_source*, std::uint32_t, void const*, cugeo_geometry_cudf_decode_options,
    cugeo_geometry_cudf_decode_rejections*, void**, void*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_table_copy_source_rows_host(
    cugeo_geometry_cudf_table*, std::uint64_t*, std::uint64_t, std::uint64_t*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_table_get_info(
    cugeo_geometry_cudf_table*, cugeo_geometry_cudf_table_info*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}
cugeo_geometry_cudf_status runtime_table_get_column_info(
    cugeo_geometry_cudf_table*, std::uint64_t, cugeo_geometry_cudf_table_column_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_table_get_metadata(
    cugeo_geometry_cudf_table*, std::uint64_t, cugeo_geometry_cudf_table_metadata_info*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_table_borrow_column_cuda(
    cugeo_geometry_cudf_table*, std::uint64_t, std::uint32_t, cugeo_geometry_cudf_table_cuda_column_view*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept { return defer(diagnostic); }
cugeo_geometry_cudf_status runtime_table_release_column_storage(
    cugeo_geometry_cudf_table*, std::uint64_t, std::uint64_t* released_bytes,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (released_bytes) *released_bytes = 0;
  return defer(diagnostic);
}

void runtime_table_retain(cugeo_geometry_cudf_table*) noexcept {}
void runtime_table_release(cugeo_geometry_cudf_table*) noexcept {}

cugeo_geometry_cudf_status runtime_execute(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_program*,
                             cugeo_geometry_cudf_execute_desc const*, cugeo_geometry_cudf_result**,
                             cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_execute_streamed(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_program*,
                                      cugeo_geometry_cudf_execute_desc const*,
                                      cugeo_geometry_cudf_table_chunk_stream const*,
                                      cugeo_geometry_cudf_table_partition_stream const*, std::uint64_t,
                                      cugeo_geometry_cudf_result**,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_execute_result_stream(cugeo_geometry_cudf_context*, cugeo_geometry_cudf_program*,
                                           cugeo_geometry_cudf_execute_desc const*, std::uint64_t,
                                           cugeo_geometry_cudf_result_stream**,
                                           cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

void runtime_result_stream_retain(cugeo_geometry_cudf_result_stream*) noexcept {}
void runtime_result_stream_release(cugeo_geometry_cudf_result_stream*) noexcept {}

cugeo_geometry_cudf_status runtime_result_stream_next(cugeo_geometry_cudf_result_stream*, cugeo_geometry_cudf_result**,
                                        cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_stream_close(cugeo_geometry_cudf_result_stream*,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_stream_get_info(cugeo_geometry_cudf_result_stream*, cugeo_geometry_cudf_result_stream_info*,
                                            cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_stream_export_arrow_schema(cugeo_geometry_cudf_result_stream*,
                                                       cugeo_geometry_cudf_arrow_decimal_width, ArrowSchema*,
                                                       cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

void runtime_result_retain(cugeo_geometry_cudf_result*) noexcept {}
void runtime_result_release(cugeo_geometry_cudf_result*) noexcept {}

cugeo_geometry_cudf_status runtime_result_get_info(cugeo_geometry_cudf_result*, cugeo_geometry_cudf_result_info*,
                                     cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_get_host_layout(
    cugeo_geometry_cudf_result*, cugeo_geometry_cudf_host_table_layout*,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_borrow_cuda(cugeo_geometry_cudf_result*,
                                        cugeo_geometry_cudf_cuda_consumer const*,
                                        cugeo_geometry_cudf_table_view*, cugeo_geometry_cudf_result_lease**,
                                        cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_lease_release(cugeo_geometry_cudf_result_lease*,
                                          cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_to_host(cugeo_geometry_cudf_result*,
                                    cugeo_geometry_cudf_mutable_host_table_desc*,
                                    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_export_arrow_device(
  cugeo_geometry_cudf_result*, cugeo_geometry_cudf_cuda_consumer const*, cugeo_geometry_cudf_arrow_decimal_width, ArrowSchema*,
  ArrowDeviceArray*, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

cugeo_geometry_cudf_status runtime_result_export_arrow_schema(
  cugeo_geometry_cudf_result*, cugeo_geometry_cudf_arrow_decimal_width, ArrowSchema*,
  cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return defer(diagnostic);
}

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"

#include "api_boundary.hpp"
#include "handles.hpp"
#include "identity.hpp"
#include "runtime_bridge.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory_resource>

namespace {

using cugeo::geometry::cudf::detail::finish;
using cugeo::geometry::cudf::detail::prepare_diagnostic;

template <class Array>
bool arrow_outputs_overlap(ArrowSchema const* schema,
                           Array const* array) noexcept {
  auto const a = reinterpret_cast<std::uintptr_t>(schema);
  auto const b = reinterpret_cast<std::uintptr_t>(array);
  if (a > std::numeric_limits<std::uintptr_t>::max() - sizeof(*schema) ||
      b > std::numeric_limits<std::uintptr_t>::max() - sizeof(*array)) return true;
  return a < b + sizeof(*array) && b < a + sizeof(*schema);
}

// The Decimal width `options` select (NULL: the default), or the status that
// refuses them (api.h).
cugeo_geometry_cudf_status arrow_decimal_width(cugeo_geometry_cudf_arrow_export_options const* options,
                                 cugeo_geometry_cudf_arrow_decimal_width* width) noexcept {
  *width = CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION;
  if (options == nullptr) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (options->struct_size != sizeof(*options)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (options->reserved0 != 0 ||
      std::any_of(std::begin(options->reserved), std::end(options->reserved),
                  [](std::uint64_t value) { return value != 0; })) {
    return CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO;
  }
  if (options->decimal_width != CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION &&
      options->decimal_width != CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  *width = options->decimal_width;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

template <class T, class Function>
cugeo_geometry_cudf_status clear_handle_then(T** output, cugeo_geometry_cudf_diagnostic* diagnostic,
                               Function&& function) noexcept {
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null output handle");
  }
  *output = nullptr;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return function();
}

template <class T, class Function>
cugeo_geometry_cudf_status clear_info_then(T* output, cugeo_geometry_cudf_diagnostic* diagnostic,
                             Function&& function) noexcept {
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null output info");
  }
  cugeo::geometry::cudf::detail::clear_payload_preserve_header(output);
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (output->struct_size != sizeof(T)) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "output info ABI");
  }
  return function();
}

}

extern "C" {

const char* cugeo_geometry_cudf_spatial_contract_digest(void) {
  return cugeo::geometry::cudf::detail::runtime_spatial_contract_digest();
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_get_build_identity(uint8_t const* expected, uint64_t expected_size,
                                      cugeo_geometry_cudf_build_identity_info* output,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (expected == nullptr || expected_size != 64) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (std::memcmp(expected, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64) != 0) return CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null build identity output");
  }
  cugeo::geometry::cudf::detail::clear_payload_preserve_header(output);
  return cugeo::geometry::cudf::detail::boundary(diagnostic, [&] {
    cugeo::geometry::cudf::detail::require_output_header(*output, "build identity output ABI");
    auto view = cugeo::geometry::cudf::detail::build_identity_view();
    if (!view.valid ||
        (view.component_count != cugeo::geometry::cudf::detail::kBuildInputComponentCount &&
         view.component_count != CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS) ||
        view.components == nullptr || view.complete_backend_digest == nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                                               "compiled build identity mismatch");
    }
    std::memcpy(output->contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64);
    output->component_count = view.component_count;
    output->components = view.components;
    output->complete_backend_digest = *view.complete_backend_digest;
  });
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_pinned_host_staging_get(cugeo_geometry_cudf_pinned_host_staging_info* output,
                                           cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_pinned_host_staging_get(output, diagnostic);
  });
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_pinned_host_pool_size_set(std::uint64_t initial_bytes,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_pinned_host_pool_size_set(initial_bytes,
                                                                diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_policy_set(std::uint32_t policy,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_device_reserve_policy_set(policy, diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_release(std::int32_t device_ordinal,
                                          std::uint64_t* released_bytes,
                                          cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (released_bytes != nullptr) *released_bytes = 0;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_device_reserve_release(device_ordinal, released_bytes,
                                                              diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_grow(cugeo_geometry_cudf_context* context, std::uint64_t requested_bytes,
                                       cugeo_geometry_cudf_device_reservation* output,
                                       cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (context == nullptr || output == nullptr || requested_bytes == 0 ||
      output->struct_size != sizeof(*output)) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                  "device reserve grow: null context or output, zero bytes or output ABI");
  }
  cugeo::geometry::cudf::detail::clear_payload_preserve_header(output);
  return cugeo::geometry::cudf::detail::runtime_device_reserve_grow(context, requested_bytes, output,
                                                           diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_io_pinned_cache_trim(std::int32_t device_ordinal,
                                       std::uint64_t* released_bytes,
                                       cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (released_bytes != nullptr) *released_bytes = 0;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_io_pinned_cache_trim(device_ordinal, released_bytes,
                                                          diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_device_free_get(std::int32_t device_ordinal, std::uint64_t* free_bytes,
                                   cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (free_bytes != nullptr) *free_bytes = 0;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_device_free_get(device_ordinal, free_bytes, diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_device_reserve_get(std::int32_t device_ordinal, std::uint64_t* reserve_bytes,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (reserve_bytes != nullptr) *reserve_bytes = 0;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_device_reserve_get(device_ordinal, reserve_bytes,
                                                          diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_context_create(cugeo_geometry_cudf_context_desc const* descriptor, cugeo_geometry_cudf_context** output,
                                  cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_context_create(descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_context_retain(cugeo_geometry_cudf_context* context) {
  cugeo::geometry::cudf::detail::runtime_context_retain(context);
}
void cugeo_geometry_cudf_context_release(cugeo_geometry_cudf_context* context) {
  cugeo::geometry::cudf::detail::runtime_context_release(context);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_get_info(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_context_info* output,
                                    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_context_get_info(context, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_order_cudf_producer(cugeo_geometry_cudf_context* context,
                                                std::uint64_t producer_stream,
                                                cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_context_order_cudf_producer(
      context, producer_stream, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_bind_input_stream(
    cugeo_geometry_cudf_context* context, std::uint32_t bound,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_context_bind_input_stream(context, bound,
                                                                          diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_get_device_memory(cugeo_geometry_cudf_context* context,
                                             cugeo_geometry_cudf_device_memory_info* output,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_context_get_device_memory(context, output,
                                                                   diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_get_host_memory(cugeo_geometry_cudf_context* context,
                                           cugeo_geometry_cudf_host_memory_info* output,
                                           cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_context_get_host_memory(context, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(cugeo_geometry_cudf_context* context,
                                               cugeo_geometry_cuda_context** output,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_context_borrow_cugeo_geometry_cuda(
        context, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_decode_wkb_device(
    cugeo_geometry_cudf_context* context, void const* descriptor,
    cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
    void** geometry, void* info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(geometry, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_context_decode_wkb_device(
        context, descriptor, options, rejections, geometry, info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_context_import_geoarrow_device(
    cugeo_geometry_cudf_context* context, void const* descriptor, void** geometry,
    void* info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(geometry, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_context_import_geoarrow_device(
        context, descriptor, geometry, info, diagnostic);
  });
}
void cugeo_geometry_cudf_spatial_geometry_release(void* geometry) {
  cugeo::geometry::cudf::detail::runtime_spatial_geometry_release(geometry);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geoparquet_write(cugeo_geometry_cudf_context* context,
                                    cugeo_geometry_cudf_geoparquet_write_desc const* descriptor,
                                    cugeo_geometry_cudf_geoparquet_write_info* info,
                                    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return cugeo::geometry::cudf::detail::runtime_geoparquet_write(context, descriptor, info,
                                                        diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_scan_wkb_dimensions(cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
                                             std::uint32_t* dimension_mask,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) {
  return cugeo::geometry::cudf::detail::runtime_table_scan_wkb_dimensions(table, ordinal, dimension_mask,
                                                                 diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_program_compile_records(cugeo_geometry_cudf_context* context,
                                           cugeo_geometry_cudf_program_desc const* descriptor,
                                           cugeo_geometry_cudf_program** output,
                                           cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_program_compile(context, descriptor, output,
                                                          diagnostic);
  });
}
void cugeo_geometry_cudf_program_retain(cugeo_geometry_cudf_program* program) {
  cugeo::geometry::cudf::detail::runtime_program_retain(program);
}
void cugeo_geometry_cudf_program_release(cugeo_geometry_cudf_program* program) {
  cugeo::geometry::cudf::detail::runtime_program_release(program);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_program_get_info(cugeo_geometry_cudf_program* program, cugeo_geometry_cudf_program_info* output,
                                    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_program_get_info(program, output, diagnostic);
  });
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_external_owner_create(cugeo_geometry_cudf_external_owner_desc const* descriptor,
                                         cugeo_geometry_cudf_external_owner** output,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null external owner output");
  }
  *output = nullptr;
  return cugeo::geometry::cudf::detail::boundary(diagnostic, [&] {
    if (descriptor == nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                                               "null external owner descriptor");
    }
    auto* temporary = cugeo::geometry::cudf::detail::create_external_owner(
        *descriptor, std::pmr::get_default_resource());
    *output = temporary;
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_create_alias_owner(
    cugeo_geometry_cudf_table* table, cugeo_geometry_cudf_external_owner** output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (output == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                  "null table alias owner output");
  }
  *output = nullptr;
  return cugeo::geometry::cudf::detail::boundary(diagnostic, [&] {
    *output = cugeo::geometry::cudf::detail::create_table_alias_owner(
        table, std::pmr::get_default_resource());
  });
}
void cugeo_geometry_cudf_external_owner_retain(cugeo_geometry_cudf_external_owner* owner) {
  cugeo::geometry::cudf::detail::retain_external_owner(owner);
}
void cugeo_geometry_cudf_external_owner_release(cugeo_geometry_cudf_external_owner* owner) {
  cugeo::geometry::cudf::detail::release_external_owner(owner);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_table_desc const* descriptor,
                                cugeo_geometry_cudf_table** output,
                                cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_import(context, descriptor, output,
                                                       diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_provider_spatial(
    cugeo_geometry_cudf_context* context,
    cugeo_geometry_cudf_provider_spatial_table_desc const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_import_provider_spatial(
        context, descriptor, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow(cugeo_geometry_cudf_context* context,
                                      cugeo_geometry_cudf_arrow_table_import_desc const* descriptor,
                                      cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_import_arrow(context, descriptor, output,
                                                             diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_begin(cugeo_geometry_cudf_context* context,
                                            cugeo_geometry_cudf_arrow_import_begin_desc const* descriptor,
                                            cugeo_geometry_cudf_arrow_import** output,
                                            cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_import_arrow_begin(context, descriptor, output,
                                                                   diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_append(cugeo_geometry_cudf_arrow_import* import, void const* batch,
                                             cugeo_geometry_cudf_cuda_access const* access,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) {
  return cugeo::geometry::cudf::detail::runtime_table_import_arrow_append(import, batch, access,
                                                                  diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_import_arrow_finish(cugeo_geometry_cudf_arrow_import* import, cugeo_geometry_cudf_table** output,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_import_arrow_finish(import, output, diagnostic);
  });
}
void cugeo_geometry_cudf_arrow_import_release(cugeo_geometry_cudf_arrow_import* import) {
  cugeo::geometry::cudf::detail::runtime_arrow_import_release(import);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_select_source_columns(cugeo_geometry_cudf_table* table, uint64_t const* ordinals,
                                               uint64_t count, cugeo_geometry_cudf_parquet_row_range const* rows,
                                               cugeo_geometry_cudf_table** output,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_select_source_columns(table, ordinals, count, rows,
                                                                      output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_select_source_columns_zero_rows(cugeo_geometry_cudf_table* table,
                                                         uint64_t const* ordinals, uint64_t count,
                                                         cugeo_geometry_cudf_table** output,
                                                         cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_select_source_columns_zero_rows(
        table, ordinals, count, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_parquet_source_desc const* descriptor,
    cugeo_geometry_cudf_parquet_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_parquet_source_open(
        context, descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_parquet_source_retain(cugeo_geometry_cudf_parquet_source* source) {
  cugeo::geometry::cudf::detail::runtime_parquet_source_retain(source);
}
void cugeo_geometry_cudf_parquet_source_release(cugeo_geometry_cudf_parquet_source* source) {
  cugeo::geometry::cudf::detail::runtime_parquet_source_release(source);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_info(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_parquet_source_get_info(
        source, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_column_info(
    cugeo_geometry_cudf_parquet_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_parquet_source_get_column_info(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_metadata(
    cugeo_geometry_cudf_parquet_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_table_metadata_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_parquet_source_get_metadata(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_get_file_stamp(
    cugeo_geometry_cudf_parquet_source* source, uint64_t file_index, cugeo_geometry_cudf_file_stamp* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_parquet_source_get_file_stamp(
        source, file_index, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_create(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_prepared_geometry_desc const* descriptor,
    cugeo_geometry_cudf_prepared_geometry** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_prepared_geometry_create(
        context, descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_prepared_geometry_retain(cugeo_geometry_cudf_prepared_geometry* object) {
  cugeo::geometry::cudf::detail::runtime_prepared_geometry_retain(object);
}
void cugeo_geometry_cudf_prepared_geometry_release(cugeo_geometry_cudf_prepared_geometry* object) {
  cugeo::geometry::cudf::detail::runtime_prepared_geometry_release(object);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_get_info(
    cugeo_geometry_cudf_prepared_geometry* object, cugeo_geometry_cudf_prepared_geometry_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_prepared_geometry_get_info(
        object, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_check_source(
    cugeo_geometry_cudf_prepared_geometry* object, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_prepared_geometry_check_source(
      object, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_prepared_geometry_evict_index(
    cugeo_geometry_cudf_prepared_geometry* object, uint64_t* evicted_bytes,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (evicted_bytes != nullptr) *evicted_bytes = 0;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_prepared_geometry_evict_index(
      object, evicted_bytes, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_parquet_source_read(
        source, descriptor, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read_filtered(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_parquet_row_filter const* filter, cugeo_geometry_cudf_table** output,
    cugeo_geometry_cudf_parquet_filtered_read_info* info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    if (info == nullptr) {
      return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null filtered read info");
    }
    cugeo::geometry::cudf::detail::clear_payload_preserve_header(info);
    if (info->struct_size != sizeof(*info)) {
      return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "filtered read info ABI");
    }
    return cugeo::geometry::cudf::detail::runtime_parquet_source_read_filtered(
        source, descriptor, filter, output, info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_read_rows(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_parquet_row_range const* range, cugeo_geometry_cudf_table** output,
    cugeo_geometry_cudf_parquet_range_read_info* info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    if (info == nullptr) {
      return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null range read info");
    }
    cugeo::geometry::cudf::detail::clear_payload_preserve_header(info);
    if (info->struct_size != sizeof(*info)) {
      return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "range read info ABI");
    }
    return cugeo::geometry::cudf::detail::runtime_parquet_source_read_rows(
        source, descriptor, range, output, info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_parquet_source_plan_scan(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_parquet_scan_request const* request, cugeo_geometry_cudf_parquet_row_range* ranges,
    uint64_t capacity, cugeo_geometry_cudf_parquet_scan_plan_info* info,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (info == nullptr || (ranges == nullptr && capacity != 0)) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "scan plan output span");
  }
  cugeo::geometry::cudf::detail::clear_payload_preserve_header(info);
  if (info->struct_size != sizeof(*info)) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "scan plan info ABI");
  }
  return cugeo::geometry::cudf::detail::runtime_parquet_source_plan_scan(
      source, descriptor, request, ranges, capacity, info, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_shapefile_source_desc const* descriptor,
    cugeo_geometry_cudf_shapefile_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_shapefile_source_open(
        context, descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_shapefile_source_retain(cugeo_geometry_cudf_shapefile_source* source) {
  cugeo::geometry::cudf::detail::runtime_shapefile_source_retain(source);
}
void cugeo_geometry_cudf_shapefile_source_release(cugeo_geometry_cudf_shapefile_source* source) {
  cugeo::geometry::cudf::detail::runtime_shapefile_source_release(source);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_get_info(
    cugeo_geometry_cudf_shapefile_source* source, cugeo_geometry_cudf_shapefile_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_shapefile_source_get_info(
        source, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_get_column_info(
    cugeo_geometry_cudf_shapefile_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_shapefile_source_get_column_info(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_read(
    cugeo_geometry_cudf_shapefile_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_shapefile_source_read(
        source, descriptor, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_shapefile_source_decode_geometry(
    cugeo_geometry_cudf_shapefile_source* source, uint32_t kind, void const* identity,
    cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
    void** geometry, void* info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(geometry, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_shapefile_source_decode_geometry(
        source, kind, identity, options, rejections, geometry, info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_open(cugeo_geometry_cudf_context* c, cugeo_geometry_cudf_osm_pbf_source_desc const* d, cugeo_geometry_cudf_osm_pbf_source** out, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(out, diagnostic, [&] { return cugeo::geometry::cudf::detail::runtime_osm_pbf_source_open(c,d,out,diagnostic); });
}
void cugeo_geometry_cudf_osm_pbf_source_retain(cugeo_geometry_cudf_osm_pbf_source* s) { cugeo::geometry::cudf::detail::runtime_osm_pbf_source_retain(s); }
void cugeo_geometry_cudf_osm_pbf_source_release(cugeo_geometry_cudf_osm_pbf_source* s) { cugeo::geometry::cudf::detail::runtime_osm_pbf_source_release(s); }
cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_get_info(cugeo_geometry_cudf_osm_pbf_source* s, cugeo_geometry_cudf_osm_pbf_source_info* out, cugeo_geometry_cudf_diagnostic* d) {
  return clear_info_then(out,d,[&] { return cugeo::geometry::cudf::detail::runtime_osm_pbf_source_get_info(s,out,d); });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_get_column_info(cugeo_geometry_cudf_osm_pbf_source* s, uint64_t ordinal, cugeo_geometry_cudf_parquet_column_info* out, cugeo_geometry_cudf_diagnostic* d) {
  return clear_info_then(out,d,[&] { return cugeo::geometry::cudf::detail::runtime_osm_pbf_source_get_column_info(s,ordinal,out,d); });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_osm_pbf_source_read(cugeo_geometry_cudf_osm_pbf_source* s, cugeo_geometry_cudf_parquet_projection const* p, cugeo_geometry_cudf_parquet_row_range const* r, uint32_t kind,
    void const* identity, cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
    cugeo_geometry_cudf_table** out, void** geometry, void* info, cugeo_geometry_cudf_diagnostic* d) {
  if(geometry) *geometry=nullptr;
  return clear_handle_then(out,d,[&] { return cugeo::geometry::cudf::detail::runtime_osm_pbf_source_read(s,p,r,kind,identity,options,rejections,out,geometry,info,d); });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_filegdb_source_desc const* descriptor,
    cugeo_geometry_cudf_filegdb_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_filegdb_source_open(
        context, descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_filegdb_source_retain(cugeo_geometry_cudf_filegdb_source* source) {
  cugeo::geometry::cudf::detail::runtime_filegdb_source_retain(source);
}
void cugeo_geometry_cudf_filegdb_source_release(cugeo_geometry_cudf_filegdb_source* source) {
  cugeo::geometry::cudf::detail::runtime_filegdb_source_release(source);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_get_info(
    cugeo_geometry_cudf_filegdb_source* source, cugeo_geometry_cudf_filegdb_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_filegdb_source_get_info(
        source, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_get_column_info(
    cugeo_geometry_cudf_filegdb_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_filegdb_source_get_column_info(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_filegdb_source_read(
    cugeo_geometry_cudf_filegdb_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_filegdb_selection const* selection, uint32_t geometry_kind,
    void const* geometry_identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections* geometry_rejections, cugeo_geometry_cudf_table** output, void** geometry,
    void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (geometry != nullptr) *geometry = nullptr;
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_filegdb_source_read(
        source, descriptor, selection, geometry_kind, geometry_identity,
        geometry_options, geometry_rejections, output,
        geometry, geometry_info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_kml_source_desc const* descriptor,
    cugeo_geometry_cudf_kml_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_kml_source_open(
        context, descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_kml_source_retain(cugeo_geometry_cudf_kml_source* source) {
  cugeo::geometry::cudf::detail::runtime_kml_source_retain(source);
}
void cugeo_geometry_cudf_kml_source_release(cugeo_geometry_cudf_kml_source* source) {
  cugeo::geometry::cudf::detail::runtime_kml_source_release(source);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_get_info(
    cugeo_geometry_cudf_kml_source* source, cugeo_geometry_cudf_kml_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_kml_source_get_info(
        source, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_get_column_info(
    cugeo_geometry_cudf_kml_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_kml_source_get_column_info(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_kml_source_read(
    cugeo_geometry_cudf_kml_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_parquet_row_range const* selection, uint32_t geometry_kind,
    void const* geometry_identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections* geometry_rejections, cugeo_geometry_cudf_table** output, void** geometry,
    void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (geometry != nullptr) *geometry = nullptr;
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_kml_source_read(
        source, descriptor, selection, geometry_kind, geometry_identity,
        geometry_options, geometry_rejections, output,
        geometry, geometry_info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_geopackage_source_desc const* descriptor,
    cugeo_geometry_cudf_geopackage_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geopackage_source_open(
        context, descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_geopackage_source_retain(cugeo_geometry_cudf_geopackage_source* source) {
  cugeo::geometry::cudf::detail::runtime_geopackage_source_retain(source);
}
void cugeo_geometry_cudf_geopackage_source_release(cugeo_geometry_cudf_geopackage_source* source) {
  cugeo::geometry::cudf::detail::runtime_geopackage_source_release(source);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_get_info(
    cugeo_geometry_cudf_geopackage_source* source, cugeo_geometry_cudf_geopackage_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geopackage_source_get_info(
        source, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_get_column_info(
    cugeo_geometry_cudf_geopackage_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geopackage_source_get_column_info(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geopackage_source_read(
    cugeo_geometry_cudf_geopackage_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_parquet_row_range const* selection, uint32_t geometry_kind,
    void const* geometry_identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections* geometry_rejections, cugeo_geometry_cudf_table** output, void** geometry,
    void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (geometry != nullptr) *geometry = nullptr;
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geopackage_source_read(
        source, descriptor, selection, geometry_kind, geometry_identity,
        geometry_options, geometry_rejections, output,
        geometry, geometry_info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_flatgeobuf_source_desc const* descriptor,
    cugeo_geometry_cudf_flatgeobuf_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_flatgeobuf_source_open(
        context, descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_flatgeobuf_source_retain(cugeo_geometry_cudf_flatgeobuf_source* source) {
  cugeo::geometry::cudf::detail::runtime_flatgeobuf_source_retain(source);
}
void cugeo_geometry_cudf_flatgeobuf_source_release(cugeo_geometry_cudf_flatgeobuf_source* source) {
  cugeo::geometry::cudf::detail::runtime_flatgeobuf_source_release(source);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_get_info(
    cugeo_geometry_cudf_flatgeobuf_source* source, cugeo_geometry_cudf_flatgeobuf_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_flatgeobuf_source_get_info(
        source, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_get_column_info(
    cugeo_geometry_cudf_flatgeobuf_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_flatgeobuf_source_get_column_info(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_flatgeobuf_source_read(
    cugeo_geometry_cudf_flatgeobuf_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_flatgeobuf_selection const* selection, uint32_t geometry_kind, cugeo_geometry_cudf_source_geometry_decode_flags decode_flags,
    void const* geometry_identity, cugeo_geometry_cudf_decode_options geometry_options,
    cugeo_geometry_cudf_decode_rejections* geometry_rejections, cugeo_geometry_cudf_table** output, void** geometry,
    void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (geometry != nullptr) *geometry = nullptr;
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_flatgeobuf_source_read(
        source, descriptor, selection, geometry_kind, decode_flags, geometry_identity, geometry_options,
        geometry_rejections, output, geometry, geometry_info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_open(cugeo_geometry_cudf_context* context,
                                   cugeo_geometry_cudf_csv_source_desc const* descriptor,
                                   cugeo_geometry_cudf_csv_source** output,
                                   cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_csv_source_open(context, descriptor,
                                                         output, diagnostic);
  });
}
void cugeo_geometry_cudf_csv_source_retain(cugeo_geometry_cudf_csv_source* source) {
  cugeo::geometry::cudf::detail::runtime_csv_source_retain(source);
}
void cugeo_geometry_cudf_csv_source_release(cugeo_geometry_cudf_csv_source* source) {
  cugeo::geometry::cudf::detail::runtime_csv_source_release(source);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_get_info(cugeo_geometry_cudf_csv_source* source,
                                       cugeo_geometry_cudf_csv_source_info* output,
                                       cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_csv_source_get_info(source, output,
                                                             diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_get_column_info(
    cugeo_geometry_cudf_csv_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_csv_source_get_column_info(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_read(cugeo_geometry_cudf_csv_source* source,
                                   cugeo_geometry_cudf_parquet_projection const* descriptor,
                                   cugeo_geometry_cudf_table** output,
                                   cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_csv_source_read(source, descriptor,
                                                         output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_csv_source_decode_geometry(
    cugeo_geometry_cudf_csv_source* source, uint32_t kind, cugeo_geometry_cudf_source_geometry_decode_flags decode_flags, void const* identity,
    cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
    void** geometry, void* info, cugeo_geometry_cudf_csv_geometry_report* report,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(geometry, diagnostic, [&] {
    if (report != nullptr) {
      cugeo::geometry::cudf::detail::clear_payload_preserve_header(report);
      if (report->struct_size != sizeof(*report))
        return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV geometry report ABI");
    }
    return cugeo::geometry::cudf::detail::runtime_csv_source_decode_geometry(
        source, kind, decode_flags, identity, options, rejections, geometry, info, report, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_geojson_source_desc const* descriptor,
    cugeo_geometry_cudf_geojson_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geojson_source_open(
        context, descriptor, output, diagnostic);
  });
}
void cugeo_geometry_cudf_geojson_source_retain(cugeo_geometry_cudf_geojson_source* source) {
  cugeo::geometry::cudf::detail::runtime_geojson_source_retain(source);
}
void cugeo_geometry_cudf_geojson_source_release(cugeo_geometry_cudf_geojson_source* source) {
  cugeo::geometry::cudf::detail::runtime_geojson_source_release(source);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_get_info(
    cugeo_geometry_cudf_geojson_source* source, cugeo_geometry_cudf_geojson_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geojson_source_get_info(
        source, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_get_column_info(
    cugeo_geometry_cudf_geojson_source* source, uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geojson_source_get_column_info(
        source, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_read(
    cugeo_geometry_cudf_geojson_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geojson_source_read(
        source, descriptor, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_geojson_source_decode_geometry(
    cugeo_geometry_cudf_geojson_source* source, uint32_t kind, void const* identity,
    cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
    void** geometry, void* info, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(geometry, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_geojson_source_decode_geometry(
        source, kind, identity, options, rejections, geometry, info, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_copy_source_rows_host(
    cugeo_geometry_cudf_table* table, uint64_t* rows, uint64_t capacity, uint64_t* count,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (count == nullptr || (rows == nullptr && capacity != 0)) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "source row output span");
  }
  *count = 0;
  return cugeo::geometry::cudf::detail::runtime_table_copy_source_rows_host(
      table, rows, capacity, count, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_info(
    cugeo_geometry_cudf_table* table, cugeo_geometry_cudf_table_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_get_info(table, output,
                                                         diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_column_info(
    cugeo_geometry_cudf_table* table, uint64_t ordinal, cugeo_geometry_cudf_table_column_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_get_column_info(
        table, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_source_column_info(
    cugeo_geometry_cudf_table* table, uint64_t ordinal, cugeo_geometry_cudf_parquet_column_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_get_source_column_info(
        table, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_factorize_geometry(
    cugeo_geometry_cudf_table* table, uint64_t const* ordinals, uint64_t count,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (output != nullptr) *output = nullptr;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_table_factorize_geometry(
      table, ordinals, count, output, diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_table_geometry_source(cugeo_geometry_cudf_table* table, uint64_t const* ordinals,
    uint64_t count, cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (output != nullptr) *output = nullptr;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_table_geometry_source(table, ordinals, count, output, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_export_geometry_arrow(cugeo_geometry_cudf_table* table, uint64_t ordinal,
    void* schema, void* array, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (schema != nullptr) static_cast<ArrowSchema*>(schema)->release = nullptr;
  if (array != nullptr) static_cast<ArrowArray*>(array)->release = nullptr;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (schema != nullptr && array != nullptr &&
      arrow_outputs_overlap(static_cast<ArrowSchema*>(schema), static_cast<ArrowArray*>(array)))
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "overlapping source Arrow outputs");
  return cugeo::geometry::cudf::detail::runtime_table_export_geometry_arrow(table, ordinal, schema, array, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_gather_geometry(
    cugeo_geometry_cudf_table* table, cugeo_geometry_cudf_table_info const* expected, void const* schema,
    void const* array, cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (output != nullptr) *output = nullptr;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_table_gather_geometry(
      table, expected, schema, array, output, diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_table_validate_geometry_occurrences(
    cugeo_geometry_cudf_table* table, cugeo_geometry_cudf_table_info const* expected, uint64_t ordinal,
    void const* schema, void const* array, cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_table_validate_geometry_occurrences(
      table, expected, ordinal, schema, array, diagnostic);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_source_geometry(
    cugeo_geometry_cudf_table* table, uint64_t ordinal, cugeo_geometry_cudf_source_geometry_info* output, void** geometry,
    void* geometry_info, void* decode_report, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_get_source_geometry(
        table, ordinal, output, geometry, geometry_info, decode_report, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_get_metadata(
    cugeo_geometry_cudf_table* table, uint64_t ordinal, cugeo_geometry_cudf_table_metadata_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_table_get_metadata(
        table, ordinal, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_borrow_column_cuda(
    cugeo_geometry_cudf_table* table, uint64_t ordinal,
    cugeo_geometry_cudf_table_cuda_column_view* output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  // view_flags is the record's only input; it is read before the payload is
  // cleared and echoed back once the view is published.
  auto const flags = output == nullptr ? 0U : output->view_flags;
  return clear_info_then(output, diagnostic, [&] {
    if ((flags & ~static_cast<uint32_t>(CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS)) != 0) {
      return finish(diagnostic, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
                    "unknown CUDA column view flags");
    }
    return cugeo::geometry::cudf::detail::runtime_table_borrow_column_cuda(
        table, ordinal, flags, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_table_release_column_storage(
    cugeo_geometry_cudf_table* table, uint64_t ordinal, uint64_t* released_bytes,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (released_bytes) *released_bytes = 0;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_table_release_column_storage(
      table, ordinal, released_bytes, diagnostic);
}
void cugeo_geometry_cudf_table_retain(cugeo_geometry_cudf_table* table) {
  cugeo::geometry::cudf::detail::runtime_table_retain(table);
}
void cugeo_geometry_cudf_table_release(cugeo_geometry_cudf_table* table) {
  cugeo::geometry::cudf::detail::runtime_table_release(table);
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_execute(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                           cugeo_geometry_cudf_execute_desc const* descriptor,
                           cugeo_geometry_cudf_result** output, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_execute(context, program, descriptor,
                                                  output, diagnostic);
  });
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_execute_streamed(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                                    cugeo_geometry_cudf_execute_desc const* descriptor,
                                    cugeo_geometry_cudf_table_chunk_stream const* stream,
                                    cugeo_geometry_cudf_table_partition_stream const* partitions,
                                    std::uint64_t partition_count,
                                    cugeo_geometry_cudf_result** output,
                                    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_execute_streamed(
        context, program, descriptor, stream, partitions, partition_count, output, diagnostic);
  });
}

cugeo_geometry_cudf_status cugeo_geometry_cudf_execute_result_stream(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                                         cugeo_geometry_cudf_execute_desc const* descriptor,
                                         std::uint64_t chunk_read_limit,
                                         cugeo_geometry_cudf_result_stream** output,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_execute_result_stream(
        context, program, descriptor, chunk_read_limit, output, diagnostic);
  });
}
void cugeo_geometry_cudf_result_stream_retain(cugeo_geometry_cudf_result_stream* stream) {
  cugeo::geometry::cudf::detail::runtime_result_stream_retain(stream);
}
void cugeo_geometry_cudf_result_stream_release(cugeo_geometry_cudf_result_stream* stream) {
  cugeo::geometry::cudf::detail::runtime_result_stream_release(stream);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_next(cugeo_geometry_cudf_result_stream* stream, cugeo_geometry_cudf_result** batch,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_handle_then(batch, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_result_stream_next(stream, batch, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_close(cugeo_geometry_cudf_result_stream* stream,
                                       cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cugeo::geometry::cudf::detail::runtime_result_stream_close(stream, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_get_info(cugeo_geometry_cudf_result_stream* stream,
                                          cugeo_geometry_cudf_result_stream_info* output,
                                          cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_result_stream_get_info(stream, output, diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_stream_export_arrow_schema(cugeo_geometry_cudf_result_stream* stream,
                                                     cugeo_geometry_cudf_arrow_export_options const* options,
                                                     ArrowSchema* schema,
                                                     cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (schema != nullptr) schema->release = nullptr;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (schema == nullptr) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null Arrow schema output");
  }
  cugeo_geometry_cudf_arrow_decimal_width width{};
  if (auto const status = arrow_decimal_width(options, &width); status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    return finish(diagnostic, status, "Arrow export options");
  }
  return cugeo::geometry::cudf::detail::runtime_result_stream_export_arrow_schema(stream, width, schema,
                                                                         diagnostic);
}

void cugeo_geometry_cudf_result_retain(cugeo_geometry_cudf_result* result) {
  cugeo::geometry::cudf::detail::runtime_result_retain(result);
}
void cugeo_geometry_cudf_result_release(cugeo_geometry_cudf_result* result) {
  cugeo::geometry::cudf::detail::runtime_result_release(result);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_get_info(cugeo_geometry_cudf_result* result,
                                   cugeo_geometry_cudf_result_info* output,
                                   cugeo_geometry_cudf_diagnostic* diagnostic) {
  return clear_info_then(output, diagnostic, [&] {
    return cugeo::geometry::cudf::detail::runtime_result_get_info(result, output,
                                                          diagnostic);
  });
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_get_host_layout(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_host_table_layout* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (output == nullptr) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                  "null host layout output");
  }
  if (output->struct_size != sizeof(cugeo_geometry_cudf_host_table_layout)) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                  "host layout output ABI");
  }
  return cugeo::geometry::cudf::detail::runtime_result_get_host_layout(
      result, output, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_borrow_cuda(cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_cuda_consumer const* consumer,
                                      cugeo_geometry_cudf_table_view* view, cugeo_geometry_cudf_result_lease** lease,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (lease != nullptr) *lease = nullptr;
  auto const view_abi_valid = view != nullptr &&
    view->struct_size == sizeof(cugeo_geometry_cudf_table_view);
  if (view != nullptr) cugeo::geometry::cudf::detail::clear_payload_preserve_header(view);
  if (lease == nullptr || view == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null CUDA borrow output");
  }
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (!view_abi_valid) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table view ABI");
  }
  return cugeo::geometry::cudf::detail::runtime_result_borrow_cuda(
    result, consumer, view, lease, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_lease_release(cugeo_geometry_cudf_result_lease* lease, cugeo_geometry_cudf_diagnostic* diagnostic) {
  return cugeo::geometry::cudf::detail::runtime_result_lease_release(lease, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_to_host(cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
                                  cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (output == nullptr) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null host table output");
  }
  if (output->struct_size != sizeof(cugeo_geometry_cudf_mutable_host_table_desc)) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "host table output ABI");
  }
  return cugeo::geometry::cudf::detail::runtime_result_to_host(result, output, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_export_arrow_schema(cugeo_geometry_cudf_result* result,
                                              cugeo_geometry_cudf_arrow_export_options const* options,
                                              ArrowSchema* schema,
                                              cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (schema != nullptr) schema->release = nullptr;
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (schema == nullptr) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null Arrow schema output");
  }
  cugeo_geometry_cudf_arrow_decimal_width width{};
  if (auto const status = arrow_decimal_width(options, &width); status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    return finish(diagnostic, status, "Arrow export options");
  }
  return cugeo::geometry::cudf::detail::runtime_result_export_arrow_schema(
    result, width, schema, diagnostic);
}
cugeo_geometry_cudf_status cugeo_geometry_cudf_result_export_arrow_device(cugeo_geometry_cudf_result* result,
                                              cugeo_geometry_cudf_cuda_consumer const* consumer,
                                              cugeo_geometry_cudf_arrow_export_options const* options,
                                              ArrowSchema* schema,
                                              ArrowDeviceArray* array,
                                              cugeo_geometry_cudf_diagnostic* diagnostic) {
  if (schema != nullptr) schema->release = nullptr;
  if (array != nullptr) array->array.release = nullptr;
  if (schema == nullptr || array == nullptr) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null Arrow output");
  }
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (arrow_outputs_overlap(schema, array)) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                  "overlapping Arrow outputs");
  }
  cugeo_geometry_cudf_arrow_decimal_width width{};
  if (auto const status = arrow_decimal_width(options, &width); status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    return finish(diagnostic, status, "Arrow export options");
  }
  return cugeo::geometry::cudf::detail::runtime_result_export_arrow_device(
    result, consumer, width, schema, array, diagnostic);
}

}  // extern "C"

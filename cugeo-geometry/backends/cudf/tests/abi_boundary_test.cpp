// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
#include <cuda_runtime_api.h>
#endif

namespace {

cugeo_geometry_cudf_diagnostic diagnostic() {
  cugeo_geometry_cudf_diagnostic value{};
  std::memset(&value, 0xa5, sizeof(value));
  value.struct_size = sizeof(value);

  return value;
}

template <class T>
T filled_output() {
  T value{};
  std::memset(&value, 0xa5, sizeof(value));
  value.struct_size = sizeof(value);

  return value;
}

}

int main() {
  auto const page_size = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  auto* inaccessible = mmap(nullptr, page_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  assert(inaccessible != MAP_FAILED);
  auto* foreign_output = static_cast<cugeo_geometry_cudf_build_identity_info*>(inaccessible);
  auto* foreign_diagnostic = static_cast<cugeo_geometry_cudf_diagnostic*>(inaccessible);
  auto mismatch = [&](std::array<uint8_t, 64> const& digest) {
    auto output = filled_output<cugeo_geometry_cudf_build_identity_info>();
    auto diag = diagnostic();
    auto const before = output;
    auto const before_diag = diag;
    assert(cugeo_geometry_cudf_get_build_identity(digest.data(), 64, &output, &diag) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
    assert(std::memcmp(&output, &before, sizeof(before)) == 0);
    assert(std::memcmp(&diag, &before_diag, sizeof(before_diag)) == 0);
    assert(cugeo_geometry_cudf_get_build_identity(digest.data(), 64, foreign_output, foreign_diagnostic) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  };
  std::array<uint8_t, 64> wrong{};
  std::memcpy(wrong.data(), CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, wrong.size());
  for (std::size_t index = 0; index < wrong.size(); ++index) {
    wrong[index] ^= 1;
    mismatch(wrong);
    wrong[index] ^= 1;
  }
  wrong.fill(0);
  mismatch(wrong);
  assert(cugeo_geometry_cudf_get_build_identity(nullptr, 64, foreign_output, foreign_diagnostic) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  for (auto length : {0ULL, 63ULL, 65ULL, ~0ULL}) {
    assert(cugeo_geometry_cudf_get_build_identity(wrong.data(), length, foreign_output, foreign_diagnostic) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  auto discovery = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
  auto discovery_diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo_geometry_cudf_get_build_identity(reinterpret_cast<uint8_t const*>(CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST), 64,
      &discovery, &discovery_diagnostic) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(std::memcmp(discovery.contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64) == 0);
  assert(munmap(inaccessible, page_size) == 0);
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cudaFree(nullptr) == cudaSuccess);
#endif

  static_assert(CUGEO_GEOMETRY_CUDF_RECORD_COLLECT_GEOMETRY == 18);
  static_assert(CUGEO_GEOMETRY_CUDF_AGGREGATE_COLLECT_GEOMETRY == 4);
  auto diag = diagnostic();
  cugeo_geometry_cudf_context* context = reinterpret_cast<cugeo_geometry_cudf_context*>(1);
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_context_create(nullptr, &context, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(context == nullptr && diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_context_create(nullptr, &context, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(context == nullptr && diag.status == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(diag.message[CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES - 1] == '\0');

  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_context_order_cudf_producer(nullptr, 0, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_context_order_cudf_producer(nullptr, 0, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  auto invalid_order_diag = diagnostic();
  invalid_order_diag.struct_size += 1;
  assert(cugeo_geometry_cudf_context_order_cudf_producer(nullptr, 0, &invalid_order_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_context_bind_input_stream(nullptr, 1, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_context_bind_input_stream(nullptr, 1, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  auto context_info = filled_output<cugeo_geometry_cudf_context_info>();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_context_get_info(nullptr, &context_info, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_context_get_info(nullptr, &context_info, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(context_info.device_ordinal == 0 && context_info.cuda_context == 0);
  assert(context_info.struct_size == sizeof(context_info));

  struct cugeo_geometry_cuda_context* spatial = reinterpret_cast<struct cugeo_geometry_cuda_context*>(1);
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(nullptr, &spatial, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(nullptr, &spatial, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(spatial == nullptr);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(nullptr, nullptr, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  cugeo_geometry_cudf_program* program = reinterpret_cast<cugeo_geometry_cudf_program*>(1);
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_program_compile_records(nullptr, nullptr, &program, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_program_compile_records(nullptr, nullptr, &program, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(program == nullptr);
  diag = diagnostic();
  auto program_info = filled_output<cugeo_geometry_cudf_program_info>();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_program_get_info(nullptr, &program_info, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_program_get_info(nullptr, &program_info, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(program_info.operation_count == 0 && program_info.program_identity.hi == 0);

  diag = diagnostic();
  auto result_info = filled_output<cugeo_geometry_cudf_result_info>();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_result_get_info(nullptr, &result_info, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_result_get_info(nullptr, &result_info, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(result_info.row_count == 0 && result_info.column_count == 0);

  cugeo_geometry_cudf_external_owner* owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(1);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_external_owner_create(nullptr, &owner, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(owner == nullptr);

  cugeo_geometry_cudf_table* table = reinterpret_cast<cugeo_geometry_cudf_table*>(1);
  diag = diagnostic();
#ifdef CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API
  assert(cugeo_geometry_cudf_table_import(nullptr, nullptr, &table, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_table_import(nullptr, nullptr, &table, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(table == nullptr);

  cugeo_geometry_cudf_parquet_source* source = reinterpret_cast<cugeo_geometry_cudf_parquet_source*>(1);
  diag = diagnostic();
#ifdef CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API
  assert(cugeo_geometry_cudf_parquet_source_open(nullptr, nullptr, &source, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_parquet_source_open(nullptr, nullptr, &source, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(source == nullptr);
  auto source_info = filled_output<cugeo_geometry_cudf_parquet_source_info>();
  diag = diagnostic();
#ifdef CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API
  assert(cugeo_geometry_cudf_parquet_source_get_info(nullptr, &source_info, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_parquet_source_get_info(nullptr, &source_info, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(source_info.row_count == 0 && source_info.path.data == nullptr);
  table = reinterpret_cast<cugeo_geometry_cudf_table*>(1);
  diag = diagnostic();
#ifdef CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API
  assert(cugeo_geometry_cudf_parquet_source_read(nullptr, nullptr, &table, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_parquet_source_read(nullptr, nullptr, &table, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(table == nullptr);
  table = reinterpret_cast<cugeo_geometry_cudf_table*>(1);
  auto invalid_table_diag = diagnostic();
  ++invalid_table_diag.struct_size;
  auto const invalid_table_diag_before = invalid_table_diag;
  assert(cugeo_geometry_cudf_table_import(nullptr, nullptr, &table, &invalid_table_diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(table == nullptr);
  assert(std::memcmp(&invalid_table_diag, &invalid_table_diag_before,
                     sizeof(invalid_table_diag)) == 0);
  table = reinterpret_cast<cugeo_geometry_cudf_table*>(1);
  diag = diagnostic();
#ifdef CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API
  assert(cugeo_geometry_cudf_table_import_provider_spatial(nullptr, nullptr, &table, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_table_import_provider_spatial(nullptr, nullptr, &table, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(table == nullptr);

  cugeo_geometry_cudf_result* result = reinterpret_cast<cugeo_geometry_cudf_result*>(1);
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_execute(nullptr, nullptr, nullptr, &result, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_execute(nullptr, nullptr, nullptr, &result, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(result == nullptr);

  diag = diagnostic();
  auto view = filled_output<cugeo_geometry_cudf_table_view>();
  cugeo_geometry_cudf_result_lease* lease = reinterpret_cast<cugeo_geometry_cudf_result_lease*>(1);
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_result_borrow_cuda(nullptr, nullptr, &view, &lease, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_result_borrow_cuda(nullptr, nullptr, &view, &lease, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(lease == nullptr && view.columns == nullptr && view.row_count == 0);
  diag = diagnostic();
  lease = reinterpret_cast<cugeo_geometry_cudf_result_lease*>(1);
  assert(cugeo_geometry_cudf_result_borrow_cuda(nullptr, nullptr, nullptr, &lease, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(lease == nullptr && diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  view = filled_output<cugeo_geometry_cudf_table_view>();
  assert(cugeo_geometry_cudf_result_borrow_cuda(nullptr, nullptr, &view, nullptr, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(view.columns == nullptr && view.row_count == 0);

  cugeo_geometry_cudf_mutable_host_table_desc host = filled_output<cugeo_geometry_cudf_mutable_host_table_desc>();
  auto original_host = host;
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_result_to_host(nullptr, &host, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_result_to_host(nullptr, &host, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(std::memcmp(&host, &original_host, sizeof(host)) == 0);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_result_to_host(nullptr, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  host = filled_output<cugeo_geometry_cudf_mutable_host_table_desc>();
  host.struct_size += 1;
  original_host = host;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_result_to_host(nullptr, &host, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::memcmp(&host, &original_host, sizeof(host)) == 0);

  ArrowSchema schema{};
  ArrowDeviceArray device{};
  schema.release = reinterpret_cast<void (*)(ArrowSchema*)>(1);
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_result_export_arrow_schema(nullptr, nullptr, &schema, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_result_export_arrow_schema(nullptr, nullptr, &schema, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(schema.release == nullptr);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_result_export_arrow_schema(nullptr, nullptr, nullptr, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  schema.release = reinterpret_cast<void (*)(ArrowSchema*)>(1);
  device.array.release = reinterpret_cast<void (*)(ArrowArray*)>(1);
  device.device_id = 27;
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_result_export_arrow_device(nullptr, nullptr, nullptr, &schema, &device, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_result_export_arrow_device(nullptr, nullptr, nullptr, &schema, &device, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif
  assert(schema.release == nullptr && device.array.release == nullptr && device.device_id == 27);
  device.array.release = reinterpret_cast<void (*)(ArrowArray*)>(1);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_result_export_arrow_device(nullptr, nullptr, nullptr, nullptr, &device, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(device.array.release == nullptr);
  schema.release = reinterpret_cast<void (*)(ArrowSchema*)>(1);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_result_export_arrow_device(nullptr, nullptr, nullptr, &schema, nullptr, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(schema.release == nullptr);

  // Export options refuse before any work, in every build.
  auto const options_status = [&](cugeo_geometry_cudf_arrow_export_options const& options) {
    cugeo_geometry_cudf_status statuses[3]{};
    diag = diagnostic();
    statuses[0] = cugeo_geometry_cudf_result_export_arrow_schema(nullptr, &options, &schema, &diag);
    diag = diagnostic();
    statuses[1] = cugeo_geometry_cudf_result_stream_export_arrow_schema(nullptr, &options, &schema, &diag);
    diag = diagnostic();
    statuses[2] =
      cugeo_geometry_cudf_result_export_arrow_device(nullptr, nullptr, &options, &schema, &device, &diag);
    assert(statuses[0] == statuses[1] && statuses[1] == statuses[2]);
    return statuses[0];
  };
  auto options = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_export_options);
  options.decimal_width = CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128 + 1;
  assert(options_status(options) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  options = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_export_options);
  options.struct_size += 1;
  assert(options_status(options) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  options = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_export_options);
  options.struct_size -= 1;
  assert(options_status(options) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  options = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_export_options);
  options.reserved0 = 1;
  assert(options_status(options) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  options = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_export_options);
  options.reserved[3] = 1;
  assert(options_status(options) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  diag = diagnostic();
  auto const defaults = cugeo_geometry_cudf_result_export_arrow_schema(nullptr, nullptr, &schema, &diag);
  options = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_export_options);
  options.decimal_width = CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128;
  assert(options_status(options) == defaults);

  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  assert(cugeo_geometry_cudf_result_lease_release(nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
#else
  assert(cugeo_geometry_cudf_result_lease_release(nullptr, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif

  cugeo_geometry_cudf_context_retain(nullptr);
  cugeo_geometry_cudf_context_release(nullptr);
  cugeo_geometry_cudf_program_retain(nullptr);
  cugeo_geometry_cudf_program_release(nullptr);
  cugeo_geometry_cudf_external_owner_retain(nullptr);
  cugeo_geometry_cudf_external_owner_release(nullptr);
  cugeo_geometry_cudf_table_retain(nullptr);
  cugeo_geometry_cudf_table_release(nullptr);
  cugeo_geometry_cudf_result_retain(nullptr);
  cugeo_geometry_cudf_result_release(nullptr);

  auto invalid_diag = diagnostic();
  invalid_diag.struct_size += 1;
  auto invalid_before = invalid_diag;
  context = reinterpret_cast<cugeo_geometry_cudf_context*>(1);
  assert(cugeo_geometry_cudf_context_create(nullptr, &context, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(context == nullptr && std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);

  auto staging = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_pinned_host_staging_info);
  invalid_diag = diagnostic();
  invalid_diag.struct_size += 1;
  invalid_before = invalid_diag;
  staging.wrapped = 7;
  assert(cugeo_geometry_cudf_pinned_host_staging_get(&staging, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  assert(staging.wrapped == 0 && staging.struct_size == sizeof(staging));
  diag = diagnostic();
  assert(cugeo_geometry_cudf_pinned_host_staging_get(nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  staging.struct_size += 1;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_pinned_host_staging_get(&staging, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  staging = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_pinned_host_staging_info);
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  // Sampling never wraps libcudf's resource: no context exists here.
  assert(cugeo_geometry_cudf_pinned_host_staging_get(&staging, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(staging.wrapped == 0 && staging.pinned_allocations == 0 &&
         staging.host_allocation_failures == 0);
#else
  assert(cugeo_geometry_cudf_pinned_host_staging_get(&staging, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(diag.message[CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES - 1] == '\0');
#endif

  constexpr std::uint32_t invalid_size = 1;
  invalid_diag = diagnostic();
  invalid_diag.struct_size = invalid_size;
  invalid_before = invalid_diag;
  staging = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_pinned_host_staging_info);
  assert(cugeo_geometry_cudf_pinned_host_staging_get(&staging, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  auto previous_identity = filled_output<cugeo_geometry_cudf_build_identity_info>();
  assert(cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &previous_identity, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  staging = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_pinned_host_staging_info);
  staging.struct_size = invalid_size;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_pinned_host_staging_get(&staging, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  previous_identity = filled_output<cugeo_geometry_cudf_build_identity_info>();
  previous_identity.struct_size = invalid_size;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &previous_identity, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  // The pinned pool size request validates the diagnostic first.
  invalid_diag = diagnostic();
  invalid_diag.struct_size += 1;
  invalid_before = invalid_diag;
  assert(cugeo_geometry_cudf_pinned_host_pool_size_set(4u << 20, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  diag = diagnostic();
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  // Recorded for the next context creation; none happens here. Sizes whose
  // 16-fold pool maximum, rounded up to 256 bytes, overflows size_t are refused.
  constexpr std::uint64_t largest_pool = (SIZE_MAX - 255u) / 16u;
  assert(cugeo_geometry_cudf_pinned_host_pool_size_set(largest_pool + 1u, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_pinned_host_pool_size_set(std::uint64_t{1} << 60, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_pinned_host_pool_size_set(largest_pool, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_pinned_host_pool_size_set(4u << 20, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
#else
  assert(cugeo_geometry_cudf_pinned_host_pool_size_set(4u << 20, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif

  // The device memory calls validate the diagnostic first and clear their
  // byte counts before anything else.
  invalid_diag = diagnostic();
  invalid_diag.struct_size += 1;
  invalid_before = invalid_diag;
  assert(cugeo_geometry_cudf_device_reserve_policy_set(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN, &invalid_diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  std::uint64_t released = 99;
  assert(cugeo_geometry_cudf_io_pinned_cache_trim(0, &released, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(released == 0 && std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  assert(cugeo_geometry_cudf_io_pinned_cache_trim(0, nullptr, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(cugeo_geometry_cudf_device_reserve_release(0, &released, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(released == 0 && std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  std::uint64_t reserve = 99;
  assert(cugeo_geometry_cudf_device_reserve_get(0, &reserve, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(reserve == 0 && std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  std::uint64_t free_bytes = 99;
  assert(cugeo_geometry_cudf_device_free_get(0, &free_bytes, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(free_bytes == 0 &&
         std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  diag = diagnostic();
  released = 99;
  assert(cugeo_geometry_cudf_io_pinned_cache_trim(-1, &released, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(released == 0 && diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(cugeo_geometry_cudf_io_pinned_cache_trim(0, nullptr, nullptr) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(cugeo_geometry_cudf_device_reserve_policy_set(2, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_release(-1, &released, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_release(0, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_get(-1, &reserve, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_get(0, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_free_get(-1, &free_bytes, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_free_get(0, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  // Valid policies apply; the release policy is the default and is restored.
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_policy_set(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_policy_set(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
#else
  diag = diagnostic();
  released = 99;
  assert(cugeo_geometry_cudf_io_pinned_cache_trim(0, &released, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(released == 0 && diag.status == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(cugeo_geometry_cudf_io_pinned_cache_trim(0, nullptr, nullptr) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(cugeo_geometry_cudf_device_reserve_policy_set(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN, &diag) ==
         CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  diag = diagnostic();
  released = 99;
  assert(cugeo_geometry_cudf_device_reserve_release(0, &released, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(released == 0 && diag.status == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  diag = diagnostic();
  reserve = 99;
  assert(cugeo_geometry_cudf_device_reserve_get(0, &reserve, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(reserve == 0 && diag.status == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  diag = diagnostic();
  free_bytes = 99;
  assert(cugeo_geometry_cudf_device_free_get(0, &free_bytes, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(free_bytes == 0 && diag.status == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif

  // A refused reservation call leaves its output as it was. The context is
  // never read.
  auto* const reserving = reinterpret_cast<cugeo_geometry_cudf_context*>(1);
  auto reservation = filled_output<cugeo_geometry_cudf_device_reservation>();
  auto const reservation_before = reservation;
  auto const unchanged = [&] {
    return std::memcmp(&reservation, &reservation_before, sizeof(reservation)) == 0;
  };
  invalid_diag = diagnostic();
  invalid_diag.struct_size += 1;
  invalid_before = invalid_diag;
  assert(cugeo_geometry_cudf_device_reserve_grow(reserving, 1, &reservation, &invalid_diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(unchanged() && std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_grow(nullptr, 1, &reservation, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(unchanged() && diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_grow(reserving, 0, &reservation, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(unchanged());
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_grow(reserving, 1, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  auto wrong_size = reservation;
  wrong_size.struct_size -= 8;
  auto const wrong_size_before = wrong_size;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_grow(reserving, 1, &wrong_size, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::memcmp(&wrong_size, &wrong_size_before, sizeof(wrong_size)) == 0);
  auto oversized_reservation = reservation;
  oversized_reservation.struct_size += 1;
  auto const oversized_reservation_before = oversized_reservation;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_grow(reserving, 1, &oversized_reservation, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(std::memcmp(&oversized_reservation, &oversized_reservation_before, sizeof(oversized_reservation)) == 0);
#if !defined(CUGEO_GEOMETRY_CUDF_NATIVE_CONTEXT_API)
  diag = diagnostic();
  assert(cugeo_geometry_cudf_device_reserve_grow(reserving, 1, &reservation, &diag) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(reservation.struct_size == sizeof(reservation) && reservation.requested_bytes == 0 &&
         reservation.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NONE &&
         diag.status == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
#endif

  auto identity = filled_output<cugeo_geometry_cudf_build_identity_info>();
  invalid_diag = diagnostic();
  invalid_diag.struct_size -= 1;
  invalid_before = invalid_diag;
  assert(cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &identity, &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(identity.component_count == 0 && identity.components == nullptr);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);

  auto invalid_info = filled_output<cugeo_geometry_cudf_program_info>();
  invalid_diag = diagnostic();
  invalid_diag.struct_size += 1;
  invalid_before = invalid_diag;
  assert(cugeo_geometry_cudf_program_get_info(nullptr, &invalid_info, &invalid_diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(invalid_info.operation_count == 0);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);

  auto invalid_view = filled_output<cugeo_geometry_cudf_table_view>();
  lease = reinterpret_cast<cugeo_geometry_cudf_result_lease*>(1);
  invalid_diag = diagnostic();
  invalid_diag.struct_size += 1;
  invalid_before = invalid_diag;
  assert(cugeo_geometry_cudf_result_borrow_cuda(nullptr, nullptr, &invalid_view, &lease,
                                  &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(lease == nullptr && invalid_view.columns == nullptr);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);

  context_info = filled_output<cugeo_geometry_cudf_context_info>();
  context_info.struct_size -= 1;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_context_get_info(nullptr, &context_info, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(context_info.device_ordinal == 0 && context_info.struct_size != sizeof(context_info));
  assert(diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  identity = filled_output<cugeo_geometry_cudf_build_identity_info>();
  identity.struct_size += 1;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &identity, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(identity.component_count == 0 && identity.components == nullptr);

  result_info = filled_output<cugeo_geometry_cudf_result_info>();
  result_info.struct_size -= 1;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_result_get_info(nullptr, &result_info, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(result_info.row_count == 0 && result_info.struct_size != sizeof(result_info));

  schema.release = reinterpret_cast<void (*)(ArrowSchema*)>(1);
  invalid_diag = diagnostic();
  invalid_diag.struct_size += 1;
  invalid_before = invalid_diag;
  assert(cugeo_geometry_cudf_result_export_arrow_schema(nullptr, nullptr, &schema, &invalid_diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(schema.release == nullptr);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);
  schema.release = reinterpret_cast<void (*)(ArrowSchema*)>(1);
  assert(cugeo_geometry_cudf_result_export_arrow_device(nullptr, nullptr, nullptr, &schema, &device,
                                          &invalid_diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(schema.release == nullptr && device.array.release == nullptr);
  assert(std::memcmp(&invalid_diag, &invalid_before, sizeof(invalid_diag)) == 0);

  alignas(ArrowDeviceArray) std::array<unsigned char, 512> arrow_storage{};
  auto* overlapping_schema =
    reinterpret_cast<ArrowSchema*>(arrow_storage.data());
  auto* overlapping_device =
    reinterpret_cast<ArrowDeviceArray*>(arrow_storage.data() + 8);
  overlapping_schema->release = reinterpret_cast<void (*)(ArrowSchema*)>(1);
  overlapping_device->array.release = reinterpret_cast<void (*)(ArrowArray*)>(1);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_result_export_arrow_device(nullptr, nullptr, nullptr, overlapping_schema,
                                          overlapping_device, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(overlapping_schema->release == nullptr &&
         overlapping_device->array.release == nullptr);

  diag = diagnostic();
  assert(cugeo_geometry_cudf_context_create(nullptr, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  diag = diagnostic();
  assert(cugeo_geometry_cudf_program_compile_records(nullptr, nullptr, nullptr, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_external_owner_create(nullptr, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_table_import(nullptr, nullptr, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_execute(nullptr, nullptr, nullptr, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_context_get_info(nullptr, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_program_get_info(nullptr, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  diag = diagnostic();
  assert(cugeo_geometry_cudf_result_get_info(nullptr, nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
}

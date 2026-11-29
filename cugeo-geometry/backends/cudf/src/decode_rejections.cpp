// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "decode_rejections.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "handles.hpp"
#include "native_context_state.hpp"
#include "table_validity_kernels.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <string>

namespace cugeo::geometry::cudf::detail {
static_assert(CUGEO_GEOMETRY_CUDF_IO_ERROR > 0 && CUGEO_GEOMETRY_CUDF_IO_ERROR <= UINT8_MAX &&
              CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH > 0 && CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH <= UINT8_MAX);
namespace {

// A decode's rejection mask and the context whose resource allocated it; the
// mask's external owner frees it.
struct RejectionMask final {
  cugeo_geometry_cudf_context* context{};
  std::unique_ptr<rmm::device_buffer> bytes;
};

void release_rejection_mask(void* state) {
  std::unique_ptr<RejectionMask> mask{static_cast<RejectionMask*>(state)};
  auto* context = mask->context;
  try {
    auto scope = static_cast<NativeContextState*>(context->native_state())->primary_scope();
    mask->bytes.reset();
    scope.finish();
  } catch (...) {
    // A device deallocation without the retained primary context is unsafe;
    // the bytes stay allocated.
    (void)mask->bytes.release();
  }
  context->release();
}

}

bool admit_rejected(cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
                    std::string_view subject) {
  std::string const name{subject};
  if ((options & ~cugeo_geometry_cudf_decode_options{CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED}) != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, (name + " options").c_str());
  auto const admit = (options & CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED) != 0;
  if (admit != (rejections != nullptr))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      (name + " rejections without CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED").c_str());
  if (!admit) return false;
  require_output_header(*rejections, "decode rejections ABI");
  if (!reserved_zero(rejections->reserved, 4))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "decode rejections reserved fields");
  *rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  return true;
}

std::unique_ptr<rmm::device_buffer> enqueue_rejected_rows(NativeContextState& native, rmm::device_buffer& statuses,
                               std::uint64_t rows, std::uint8_t first_failure,
                               bool keep_status, std::uint64_t refusal_statuses,
                               ::cuda::stream_ref stream) {
  if (rows == 0) return {};
  if (statuses.size() < rows)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "decode rejection statuses");
  auto summary = std::make_unique<rmm::device_buffer>(sizeof(DeviceFlagSummary), stream, native.input_resource());
  auto* device = static_cast<DeviceFlagSummary*>(summary->data());
  require_cuda(cudaMemsetAsync(&device->rows, 0, sizeof(device->rows), stream.get()),
               "decode rejection summary");
  require_cuda(cudaMemsetAsync(&device->first, 0xff, sizeof(device->first), stream.get()),
               "decode rejection summary");
  require_cuda(cudaMemsetAsync(&device->refusal, 0xff, sizeof(device->refusal), stream.get()),
               "decode rejection summary");
  if (auto const flagged =
          launch_status_flags_kernel(static_cast<std::uint8_t*>(statuses.data()), rows,
                                     first_failure, keep_status, refusal_statuses, device, stream);
      flagged != CUGEO_GEOMETRY_CUDF_SUCCESS)
    throw StatusError(flagged, "decode rejection mask");
  return summary;
}

FlaggedRows complete_rejected_rows(rmm::device_buffer const* summary, ::cuda::stream_ref stream,
                                   bool retire_empty) {
  if (!summary && !retire_empty) return {};
  DeviceFlagSummary host{};
  if (summary) require_cuda(cudaMemcpyAsync(&host, summary->data(), sizeof(host), cudaMemcpyDeviceToHost,
                               stream.get()),
               "decode rejection summary");
  require_cuda(cudaStreamSynchronize(stream.get()), "decode rejection summary");
  if (host.rows == 0) return {};
  auto const refused = host.refusal != UINT64_MAX;
  return {host.rows, host.first >> 8, static_cast<std::uint8_t>(host.first & 0xff),
          refused ? host.refusal >> 8 : 0,
          refused ? static_cast<std::uint8_t>(host.refusal & 0xff) : std::uint8_t{0}};
}

PendingRejections::PendingRejections() noexcept
    : record_(CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections)) {}

PendingRejections::~PendingRejections() {
  if (record_.rejected_owner != nullptr) release_external_owner(record_.rejected_owner);
}

void PendingRejections::hold(cugeo_geometry_cudf_context& context, std::unique_ptr<rmm::device_buffer> mask_bytes,
                             std::uint64_t rows, FlaggedRows const& flagged, cugeo_geometry_cudf_status status,
                             std::string_view message, cugeo_geometry_cudf_rejection_encoding encoding) {
  if (!mask_bytes || mask_bytes->size() < rows || flagged.rows == 0 ||
      record_.rejected_owner != nullptr)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "decode rejection mask");
  auto mask = std::make_unique<RejectionMask>();
  mask->bytes = std::move(mask_bytes);
  auto owner_desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
  owner_desc.state = mask.get();
  owner_desc.release = release_rejection_mask;
  record_.rejected_owner = create_external_owner(owner_desc, context.memory_resource());
  context.retain();
  mask->context = &context;
  record_.rejected = static_cast<std::uint8_t const*>(mask->bytes->data());
  (void)mask.release();
  record_.rejected_rows = flagged.rows;
  record_.first_rejected_row = flagged.first_row;
  record_.rejected_bytes = rows;
  record_.status = status;
  record_.encoding = encoding;
  auto const size = std::min(message.size(), sizeof(record_.message) - 1);
  std::memcpy(record_.message, message.data(), size);
  record_.message[size] = '\0';
}

void PendingRejections::publish(cugeo_geometry_cudf_decode_rejections& output) noexcept {
  output = record_;
  record_ = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
}

}

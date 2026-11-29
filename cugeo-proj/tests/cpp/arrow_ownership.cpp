// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/arrow.hpp>

#include <cassert>
#include <cstddef>
#include <utility>

extern "C" uint32_t cugeo_proj_abi_version(void) {
  return CUGEO_PROJ_ABI_VERSION;
}

namespace {
std::size_t binding_releases = 0;
std::size_t execution_releases = 0;
}

extern "C" cugeo_proj_error_code cugeo_proj_arrow_binding_create(
    ArrowSchema*, ArrowDeviceArray*, ArrowSchema*, ArrowDeviceArray*,
    ArrowSchema*, ArrowDeviceArray*, cugeo_proj_arrow_binding** output,
    cugeo_proj_error*) {
  *output = reinterpret_cast<cugeo_proj_arrow_binding*>(0x1);
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_arrow_enqueue(
    cugeo_proj_arrow_binding*, const cugeo_proj_prepared*, cugeo_proj_workspace*,
    uintptr_t, cugeo_proj_execution** output, cugeo_proj_error*) {
  *output = reinterpret_cast<cugeo_proj_execution*>(0x4);
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_arrow_binding_release(cugeo_proj_arrow_binding*) {
  ++binding_releases;
}

extern "C" cugeo_proj_error_code cugeo_proj_execution_wait(cugeo_proj_execution*,
                                                       cugeo_proj_error*) {
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_execution_release(cugeo_proj_execution*) {
  ++execution_releases;
}

int main() {
  ArrowSchema input_schema{};
  ArrowSchema output_schema{};
  ArrowSchema status_schema{};
  ArrowDeviceArray input{};
  ArrowDeviceArray output{};
  ArrowDeviceArray status{};

  auto execution = [&] {
    auto binding = cugeo::proj::arrow_binding::consume(
        &input_schema, &input, &output_schema, &output, &status_schema, &status);
    auto moved = std::move(binding);
    return moved.enqueue(
        cugeo::proj::prepared_transform_ref(
            reinterpret_cast<const cugeo_proj_prepared*>(0x2)),
        cugeo::proj::workspace_ref(reinterpret_cast<cugeo_proj_workspace*>(0x3)),
        cugeo::proj::cuda_stream_ref(5));
  }();
  assert(binding_releases == 0);
  execution.wait();
  assert(binding_releases == 1);
  assert(execution_releases == 1);
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/runtime/resource.h>
#include <cstring>
#include <stdexcept>

namespace {
char const* loaded;
}
extern "C" const char* cugeo_geometry_cuda_contract_digest(void) { return loaded; }

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  bool const matching = std::strcmp(argv[1], "matching") == 0;
  if (!matching && std::strcmp(argv[1], "null") != 0 && std::strcmp(argv[1], "wrong") != 0)
    return 2;
  loaded = matching ? CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST : std::strcmp(argv[1], "null") == 0 ? nullptr : "wrong";
  cugeo::geometry::cudf_interop::session_options const options{.profile = cugeo::geometry::cudf_interop::postgis};
  try {
    auto session = cugeo::geometry::velox::openSession(options);
    return 3;
  } catch (std::logic_error const&) {
    return matching ? 0 : 4;
  } catch (std::exception const& error) {
    return !matching && cugeo::geometry::velox::refusalClass(error) ==
        cugeo::geometry::velox::RefusalClass::MissingCapability ? 0 : 5;
  }
}

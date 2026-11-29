// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "api_boundary.hpp"

#include <exception>

namespace cugeo::geometry::cudf::detail {

class DriverFailureLatch final {
 public:
  enum class Use : bool { kRelease, kProgress };

  // Progress on a failed driver throws CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE naming `subject`.
  DriverFailureLatch(bool& failed, Use use, char const* subject)
      : failed_(failed), uncaught_(std::uncaught_exceptions()) {
    if (failed_ && use == Use::kProgress) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
    }
  }
  DriverFailureLatch(DriverFailureLatch const&) = delete;
  DriverFailureLatch& operator=(DriverFailureLatch const&) = delete;
  ~DriverFailureLatch() {
    if (std::uncaught_exceptions() > uncaught_) failed_ = true;
  }

 private:
  bool& failed_;
  int uncaught_;
};

}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Expected statuses derive from captured SQLSTATE and cugeo/geometry/cudf/api.h,
// independently of the status table.
#pragma once

#include "../../../tests/fixtures/srid_mismatch_oracle/srid_mismatch_oracle.inc"
#include "cugeo/geometry/cudf/api.h"

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace srid_mismatch_expectations {

enum class SridSource { Declaration, EncodedRow };

inline cugeo_geometry_cudf_status expected_status(srid_mismatch_oracle::Case const& entry,
                                    SridSource source = SridSource::Declaration) {
  if (entry.sqlstate == nullptr) {
    if (entry.srid == entry.declared_srid) return CUGEO_GEOMETRY_CUDF_SUCCESS;
    if (entry.declared_srid == 0)
      return source == SridSource::EncodedRow ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : CUGEO_GEOMETRY_CUDF_DATA_CONTRACT;
    std::fprintf(stderr, "%s: PostGIS answered SRID %d under declared SRID %d\n", entry.name,
                 static_cast<int>(entry.srid), static_cast<int>(entry.declared_srid));
    std::abort();
  }
  if (std::string_view{entry.sqlstate} == "22023") return CUGEO_GEOMETRY_CUDF_SRID_MISMATCH;
  std::fprintf(stderr, "%s: PostGIS SQLSTATE %s has no expected status\n", entry.name,
               entry.sqlstate);
  std::abort();
}

}

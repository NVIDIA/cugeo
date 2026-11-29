// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "stage_program_builder.hpp"

namespace cugeo::geometry::cudf::test::scalar_qualification {

namespace sb = stage_builder;
inline constexpr char kInput[] = "rows";
inline constexpr char kDomain[] = "row_domain";
inline constexpr char kScalarInput[] = "scalar";
inline constexpr char kScalarDomain[] = "scalar_domain";
inline constexpr std::uint32_t kId = 1500;
inline constexpr std::uint32_t kValue = 1501;
inline constexpr std::uint32_t kPayload = 1502;
inline constexpr std::uint32_t kThreshold = 1503;
inline constexpr std::uint32_t kScalar = 1504;

inline std::vector<sb::FieldSpec> fields() {
  return {{kId, "id", sb::int64(false)}, {kValue, "value", sb::float64(true)},
          {kPayload, "payload", sb::int64(true)}};
}

inline std::uint64_t build(sb::StageProgramBuilder& b) {
  auto const rows = b.read(kInput, kDomain, fields());
  auto const provider = b.read(kScalarInput, kScalarDomain,
                              {{kThreshold, "threshold", sb::float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  auto const limited = b.limit(provider, 1);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  auto const scalar = b.scalarize(limited, {kScalar, "scalar", sb::float64(true)});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const joined = b.constant_join(rows, scalar);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const product = b.call("core:multiply", "float64",
      {b.field_in(joined, kScalar), b.literal(sb::float64(false), true, sb::float_bits(1.25))},
      sb::float64(true));
  auto const filtered = b.filter(joined, sb::compare(b, "core:less_than", "float64",
                                                   {b.field_in(joined, kValue), product}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(filtered,
      {b.field_in(filtered, kId), b.field_in(filtered, kValue), b.field_in(filtered, kPayload)},
      fields()));
  return rows;
}

}

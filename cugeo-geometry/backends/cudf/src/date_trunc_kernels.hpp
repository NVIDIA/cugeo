// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "date_trunc.hpp"

#include <cuda.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

// Device-column operation. Null rows produce deterministic zero payloads and
// record no fault. The input validity mask is also the output validity
// contract and remains caller-owned. `faults` must point to a caller-zeroed
// device word; each valid row whose truncated instant has no signed 64-bit
// Unix microseconds ORs in its date_trunc_calendar::TimestampFault. With
// `row_errors` (one device byte per row, or nullptr), a row outside
// PostgreSQL's timestamp range sets its byte to 1 instead of its fault.
cugeo_geometry_cudf_status launch_date_trunc(DateTruncOperation operation,
                               std::int64_t const* input,
                               std::uint8_t const* input_validity,
                               std::uint64_t rows, std::int64_t* output,
                               std::uint32_t* faults, std::uint8_t* row_errors,
                               CUstream stream) noexcept;

}

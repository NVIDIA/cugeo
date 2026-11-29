// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// Accepts the descriptor's catalog when it is absent (null with count 0) or
// count records in strictly ascending srid order, each with reserved0 zero,
// an SRID below 999000 and a definition whose data is non-null when its size
// is nonzero. Throws StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO) for a nonzero
// reserved0 and StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) for any other violation.
void validate_crs_definitions(cugeo_geometry_cudf_context_desc const& descriptor);

// A prepared operation between two CRS definitions on one CUDA context.
struct CoordinateOperation final {
  std::shared_ptr<void const> handle;
};

// The device memory of a context's operations: every allocation they and
// their transform workspaces make comes from `resource` on `stream`, an
// explicit stream of `context` on which the context's stages run.
struct CoordinateMemory final {
  CUcontext context{};
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref resource;
};

class CoordinateTransforms final {
 public:
  CoordinateTransforms();
  CoordinateTransforms(CoordinateTransforms const&) = delete;
  CoordinateTransforms& operator=(CoordinateTransforms const&) = delete;
  ~CoordinateTransforms();

  // Copies the descriptor's validated catalog and keeps `memory`, which must
  // outlive release_operations().
  void initialize(cugeo_geometry_cudf_context_desc const& descriptor, CoordinateMemory memory);

  // Whether TRANSFORM executes: the image was built with cugeo-proj and the
  // context has a catalog.
  [[nodiscard]] bool available() const noexcept;

  // The definition of a stored SRID below 999000 (empty when it is stored
  // without one); nullopt when the catalog does not hold it.
  [[nodiscard]] std::optional<std::string_view> definition(std::int32_t srid) const;

  // The operation from `source` to `target` on the memory's context, which
  // must be current, prepared from the memory on first use (synchronizing its
  // stream) and shared afterwards. Throws StatusError: CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH
  // when the loaded cugeo-proj library's ABI is not the built one, before any
  // operation is looked up or prepared; CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
  // when this image has no cugeo-proj or cugeo-proj does not execute the pair
  // (unsupported, invalid CRS for the runtime PROJ, missing grid, newer PROJ
  // required, three ordinates); CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED when host preparation
  // exceeds its explicit cap; CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED when the memory is
  // exhausted; otherwise CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE.
  [[nodiscard]] CoordinateOperation prepare(std::string_view source,
                                            std::string_view target) const;

  // Transforms `rows` rows of x and y read at base + x_offset/y_offset + i *
  // stride (all inside [base, base + extent)) into `output` (x, y per row,
  // 16 bytes), one cugeo_proj_row_status byte per row into `status` and its
  // cugeo_proj_row_failure byte into `cause`; a row
  // whose bit of `validity` (LSB-first, null: all set) is clear is skipped
  // with status NULL_INPUT. Device memory of the operation's context; the
  // workspace comes from the context's memory; `stream` is its stream; waits
  // for the work before returning. Throws StatusError as prepare() does.
  void transform(CoordinateOperation const& operation, void const* base, std::size_t extent,
                 std::size_t x_offset, std::size_t y_offset, std::size_t stride,
                 std::size_t rows, double* output, std::uint8_t* status, std::uint8_t* cause,
                 std::uint8_t const* validity, ::cuda::stream_ref stream) const;

  // Operations prepared on the context and held.
  [[nodiscard]] std::size_t prepared_operations() const;
  // Releases the prepared operations; the context's CUDA context must be
  // current. Context retirement calls it before its device memory goes.
  void release_operations() noexcept;

 private:
  struct Entry final {
    std::int32_t srid{};
    std::string definition;
  };
  struct Operations;
  std::vector<Entry> catalog_;
  bool has_catalog_{};
  std::optional<CoordinateMemory> memory_;
  std::unique_ptr<Operations> operations_;
};

// cugeo_proj_row_status values the stage runtime reads from transform().
inline constexpr std::uint8_t kProjRowOk = 0;
inline constexpr std::uint8_t kProjRowNullInput = 1;
inline constexpr std::uint8_t kProjRowInvalidInput = 2;
inline constexpr std::uint8_t kProjRowOutOfDomain = 3;
inline constexpr std::uint8_t kProjRowNumericalFailure = 4;

// cugeo_proj_row_failure values the stage runtime reads from transform().
inline constexpr std::uint8_t kProjFailureNone = 0;
inline constexpr std::uint8_t kProjFailureInvalidInput = 1;
inline constexpr std::uint8_t kProjFailureOperationDomain = 2;
inline constexpr std::uint8_t kProjFailureOutsideGrid = 3;
inline constexpr std::uint8_t kProjFailureGridNodata = 4;
inline constexpr std::uint8_t kProjFailureNumerical = 5;
inline constexpr std::uint8_t kProjFailureImplementationLimits = 6;

}  // namespace cugeo::geometry::cudf::detail

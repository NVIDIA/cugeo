// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDF_SRC_SHA256_HPP
#define CUGEO_GEOMETRY_CUDF_SRC_SHA256_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "cugeo/geometry/cudf/api.h"

namespace cugeo::geometry::cudf::detail {

using Sha256Digest = std::array<std::uint8_t, 32>;

class Sha256 final {
 public:
  Sha256() noexcept;

  void reset() noexcept;
  void update(const void* bytes, std::size_t size) noexcept;
  void update(std::span<const std::byte> bytes) noexcept;
  void update(std::string_view bytes) noexcept;

  [[nodiscard]] Sha256Digest digest() const noexcept;
  [[nodiscard]] cugeo_geometry_cudf_digest256 finish() const noexcept;
  [[nodiscard]] static Sha256Digest hash(
      std::span<const std::byte> bytes) noexcept;
  [[nodiscard]] static Sha256Digest hash(std::string_view bytes) noexcept;

 private:
  void transform(const std::uint8_t block[64]) noexcept;
  [[nodiscard]] Sha256Digest finalize_in_place() noexcept;

  std::array<std::uint32_t, 8> state_{};
  std::array<std::uint8_t, 64> buffer_{};
  std::uint64_t total_bytes_{0};
  std::size_t buffered_bytes_{0};
};

}

#endif

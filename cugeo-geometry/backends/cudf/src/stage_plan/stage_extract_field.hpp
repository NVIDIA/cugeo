// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "program_records.hpp"

#include <cstdint>
#include <optional>
#include <string_view>

namespace cugeo::geometry::cudf::detail::stage {

// Values are part of no ABI; they only select a code path.
enum class ExtractField : std::uint8_t {
  kMicrosecond,
  kMillisecond,
  kSecond,
  kMinute,
  kHour,
  kDay,
  kDow,
  kIsoDow,
  kDoy,
  kWeek,
  kMonth,
  kQuarter,
  kYear,
  kIsoYear,
  kDecade,
  kCentury,
  kMillennium,
  kEpoch,
  kJulian,
};

inline std::optional<ExtractField> extract_field(cugeo_geometry_cudf_bytes name) noexcept {
  struct Entry final {
    std::string_view name;
    ExtractField field;
  };
  static constexpr Entry kFields[] = {
      {"microsecond", ExtractField::kMicrosecond}, {"millisecond", ExtractField::kMillisecond},
      {"second", ExtractField::kSecond},           {"minute", ExtractField::kMinute},
      {"hour", ExtractField::kHour},               {"day", ExtractField::kDay},
      {"dow", ExtractField::kDow},                 {"isodow", ExtractField::kIsoDow},
      {"doy", ExtractField::kDoy},                 {"week", ExtractField::kWeek},
      {"month", ExtractField::kMonth},             {"quarter", ExtractField::kQuarter},
      {"year", ExtractField::kYear},               {"isoyear", ExtractField::kIsoYear},
      {"decade", ExtractField::kDecade},           {"century", ExtractField::kCentury},
      {"millennium", ExtractField::kMillennium},   {"epoch", ExtractField::kEpoch},
      {"julian", ExtractField::kJulian},
  };
  auto const text = std::string_view{reinterpret_cast<char const*>(name.data),
                                     static_cast<std::size_t>(name.size)};
  for (auto const& entry : kFields) {
    if (entry.name == text) return entry.field;
  }
  return std::nullopt;
}

// The display scale of extract's NUMERIC result for `field`, julian aside:
// julian's depends on the row, and stage_extract.cu writes its text.
inline constexpr std::int32_t extract_scale(ExtractField field) noexcept {
  switch (field) {
    case ExtractField::kSecond:
    case ExtractField::kEpoch:
      return 6;
    case ExtractField::kMillisecond:
      return 3;
    default:
      return 0;
  }
}

}

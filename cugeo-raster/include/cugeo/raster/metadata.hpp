// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/raster/detail/core.hpp>
#include <optional>
#include <vector>

namespace cugeo::raster {

struct metadata_text {
  cugeo_raster_metadata_value_status status;
  std::optional<std::string> value;
};

struct metadata_item {
  std::optional<std::string> key;
  std::string value;
  std::string raw;
};

struct metadata_domain {
  std::int64_t band_index;
  std::string name;
  cugeo_raster_metadata_domain_kind kind;
  cugeo_raster_metadata_origin origin;
  cugeo_raster_metadata_value_status availability;
  bool listed;
  std::vector<metadata_item> items;
};

// Detached strings and containers remain valid after the source closes.
struct metadata_catalog {
  cugeo_raster_metadata_value_status discovery;
  std::vector<metadata_domain> domains;
  std::vector<metadata_text> descriptions;
  std::vector<metadata_text> units;
};

namespace detail {

inline metadata_catalog copy_metadata(cugeo_raster_metadata *raw) {
  unique_handle<cugeo_raster_metadata, cugeo_raster_metadata_release_v1> owned(raw);
  std::size_t domain_count = 0, band_count = 0;
  std::uint32_t discovery = CUGEO_RASTER_METADATA_UNAVAILABLE;
  auto error = error_record();
  check(cugeo_raster_metadata_get_counts_v1(raw, &domain_count, &band_count,
                                           &discovery, &error), error,
        "querying metadata counts failed");
  metadata_catalog result{static_cast<cugeo_raster_metadata_value_status>(discovery), {}, {}, {}};
  for (std::size_t index = 0; index < domain_count; ++index) {
    cugeo_raster_metadata_domain_v1 info{};
    info.abi_size = sizeof(info);
    check(cugeo_raster_metadata_get_domain_v1(raw, index, &info, &error), error,
          "querying metadata domain failed");
    auto name = copy_native_optional_string([&](char *buffer, std::size_t capacity,
                                    std::size_t *required, cugeo_raster_error *err) {
      return cugeo_raster_metadata_get_domain_name_v1(raw, index, buffer, capacity, required, err);
    }, "copying metadata domain name failed");
    metadata_domain domain{info.band_index, name.value(),
      static_cast<cugeo_raster_metadata_domain_kind>(info.kind),
      static_cast<cugeo_raster_metadata_origin>(info.origin),
      static_cast<cugeo_raster_metadata_value_status>(info.availability), info.listed != 0, {}};
    if (info.availability == CUGEO_RASTER_METADATA_PRESENT) {
      for (std::size_t item = 0; item < info.item_count; ++item) {
        auto get = [&](std::uint32_t field) {
          return copy_native_optional_string([&](char *buffer, std::size_t capacity,
                                     std::size_t *required, cugeo_raster_error *err) {
            return cugeo_raster_metadata_get_item_v1(raw, index, item, field, buffer, capacity, required, err);
          }, "copying metadata item failed");
        };
        domain.items.push_back({get(CUGEO_RASTER_METADATA_ITEM_KEY),
          get(CUGEO_RASTER_METADATA_ITEM_VALUE).value(), get(CUGEO_RASTER_METADATA_ITEM_RAW).value()});
      }
    }
    result.domains.push_back(std::move(domain));
  }
  for (std::uint32_t field : {CUGEO_RASTER_METADATA_DESCRIPTION, CUGEO_RASTER_METADATA_UNIT}) {
    auto &values = field == CUGEO_RASTER_METADATA_DESCRIPTION ? result.descriptions : result.units;
    for (std::size_t band = 0; band < band_count; ++band) {
      std::uint32_t status = CUGEO_RASTER_METADATA_UNAVAILABLE;
      auto text = copy_native_optional_string([&](char *buffer, std::size_t capacity,
                                      std::size_t *required, cugeo_raster_error *err) {
        return cugeo_raster_metadata_get_band_text_v1(raw, band, field, &status, buffer, capacity, required, err);
      }, "copying band text failed");
      values.push_back({static_cast<cugeo_raster_metadata_value_status>(status), std::move(text)});
    }
  }
  return result;
}

}  // namespace detail
}  // namespace cugeo::raster

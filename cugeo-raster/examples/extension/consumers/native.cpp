// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "analytic.h"
#include <cugeo/raster/example.hpp>

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  analytic_case value;
  initialize(&value);
  const auto source = cugeo::raster::raster_view<const std::uint16_t>::strided(
      value.source + 1, sizeof(literal_source), 3, 2, 2, 12, 4, 2);
  const auto scratch = cugeo::raster::raster_view<std::uint16_t>::strided(
      value.scratch + 1, sizeof(value.scratch) - 2, 3, 2, 2, 8, 2, 20);
  const auto destination = cugeo::raster::raster_view<std::uint16_t>::strided(
      value.destination + 1, sizeof(value.destination) - 2, 3, 2, 2, 8, 2, 20);
  try {
    cugeo::raster::example::copy_shift_host(source, scratch, destination,
                                            {value.status + 1, 6});
  } catch (const cugeo::raster::error &failure) {
    fprintf(stderr, "%s\n", failure.what());
    return 1;
  }
  return write_report(argv[1], "cpp", compare_case(&value));
}

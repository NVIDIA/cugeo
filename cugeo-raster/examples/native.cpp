// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: cugeo-raster-cpp-example input.tif\n";
    return 2;
  }

  try {
    cugeo::raster::dataset input = cugeo::raster::dataset::open(argv[1]);
    const cugeo::raster::image_info image = input.image(0);
    if (image.sample_type != CUGEO_RASTER_SAMPLE_UINT16 || image.bands != 3) {
      std::cerr << "example expects the three-band UInt16 test image\n";
      return 2;
    }

    const cugeo::raster::window region(10, 20, 3, 2);
    std::array<std::uint16_t, 18> source{};
    const auto source_output =
        cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
            source.data(), source.size(), 3, 2, 3);
    const cugeo::raster::read_plan plan = input.plan_read(0, region, source_output);
    if (plan.executable == 0) {
      std::cerr << "native read plan is not executable\n";
      return 3;
    }
    input.read_into(0, region, source_output);

    std::array<std::uint16_t, 18> batch_copy{};
    const auto batch_output =
        cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
            batch_copy.data(), batch_copy.size(), 3, 2, 3);
    const std::vector<cugeo::raster::read_request_spec> specifications = {
        cugeo::raster::make_read_request_spec(1, 0, region, source_output),
        cugeo::raster::make_read_request_spec(2, 0, region, batch_output),
    };
    cugeo::raster::io::read_policy read_policy;
    read_policy.select_backend(cugeo::raster::io::backend_policy::native_tiff);
    auto batch = input.plan_reads(specifications, read_policy);
    const std::vector<cugeo::raster::read_request> requests = {
        cugeo::raster::make_read_request(1, 0, region, source_output),
        cugeo::raster::make_read_request(2, 0, region, batch_output),
    };
    const cugeo::raster::read_batch_outcome batch_result = batch.read_many(requests);
    if (batch_result.receipt.completion != CUGEO_RASTER_READ_BATCH_COMPLETE) {
      std::cerr << "native read-many did not complete\n";
      return 3;
    }

    std::array<std::uint16_t, 18> output{};
    std::array<std::uint8_t, 6> status{};
    const auto source_input =
        cugeo::raster::raster_view<const std::uint16_t>::packed_bip(
            source.data(), source.size(), 3, 2, 3);
    const auto destination =
        cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
            output.data(), output.size(), 3, 2, 3);
    auto warp = cugeo::raster::affine_warp::create<std::uint16_t>(
        3, 2, 3, 2, 3, {0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    warp.execute(source_input, destination, {}, {},
                 {status.data(), status.size()});
    const std::uint32_t epsg = input.georeference_info().epsg;
    warp.close();
    batch.close();
    input.close();
    std::cout << "read, batch-read, and warped " << output.size()
              << " caller-owned samples from EPSG:" << epsg << '\n';
  } catch (const cugeo::raster::error &caught) {
    std::cerr << "cugeo-raster error " << static_cast<std::uint32_t>(caught.code())
              << ": " << caught.what() << '\n';
    return 1;
  }
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.hpp>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
  assert(argc == 2);
  using namespace cugeo::raster;
  auto rpc = rpc_transformer::create(R"([
    ["LINE_NUM_COEFF","0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"],
    ["SAMP_NUM_COEFF","0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"],
    ["LINE_DEN_COEFF","1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"],
    ["SAMP_DEN_COEFF","1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"]])", CUGEO_RASTER_RPC_BOUNDED);
  cugeo_raster_grid grid{};
  grid.abi_size = sizeof(grid); grid.width = 4; grid.height = 3;
  grid.transform[0] = -0.5; grid.transform[1] = 1;
  grid.transform[3] = -0.5; grid.transform[5] = 1;
  auto plan = reproject_plan::from_rpc(rpc,128,128,1,CUGEO_RASTER_UINT16,grid,"EPSG:4326");
  rpc.close();
  std::vector<std::uint16_t> input(128*128);
  for (std::size_t y=0;y<128;++y)
    for (std::size_t x=0;x<128;++x)
      input[y*128+x] = static_cast<std::uint16_t>((97*x+139*y)%65500);
  std::array<std::uint16_t,12> output{};
  std::array<std::uint8_t,12> status{};
  std::array<std::uint8_t,2> bits{0,0xf0};
  cugeo_raster_warp_io io{}; io.abi_size=sizeof(io);
  io.source = {sizeof(io.source),CUGEO_RASTER_UINT16,input.data(),input.size()*2,128,128,1,256,2,2};
  io.destination = {sizeof(io.destination),CUGEO_RASTER_UINT16,output.data(),output.size()*2,4,3,1,8,2,2};
  io.status = status.data(); io.status_bytes = status.size();
  io.destination_validity = bits.data(); io.destination_validity_bytes = bits.size();
  const auto verify = [&] {
    for (std::size_t i=0;i<output.size();++i) {
      assert(output[i] == 97*(i%4)+139*(i/4));
      assert(status[i] == 0);
    }
    assert(bits[0] == 0xff && bits[1] == 0xff);
  };
  plan.host(io); verify();
  auto source = dataset::open(argv[1]);
  cugeo_raster_file_warp_options options{};
  options.abi_size=sizeof(options); options.flags=1;
  options.memory_budget_bytes=1024*1024;
  options.preferred_width=3; options.preferred_height=2;
  options.minimum_width=1; options.minimum_height=1;
  auto file = file_warp::create(plan,source,options);
  source.close(); plan.close(); io.source={};
  output.fill(99); status.fill(99); bits={0,0xf0};
  auto execution = file.host(io,output.size()*2+status.size()+bits.size());
  file.close(); execution.wait(); assert(execution.query()); verify();
  assert(execution.compute_receipt().output_bytes == 24);
  assert(execution.receipt().find("\"completed_pixels\":12") != std::string::npos);
  execution.close(); execution.close();
  std::cout << "RPC C++: 24 pixels, 24 statuses, retained source/plan, partial waves and bitmap tail passed\n";
}

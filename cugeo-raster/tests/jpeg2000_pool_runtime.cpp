// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand public ownership/pixel coverage in tools/test-jpeg2000-direct.sh.
#include <cugeo/raster/jpeg2000.hpp>
#include <cuda.h>
#include <cuda_runtime.h>
#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace jp2 = cugeo::raster::io::jpeg2000;

static void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}

int main() {
  try {
    require(cudaSetDevice(0) == cudaSuccess, "select device");
    CUcontext context = nullptr;
    require(cuCtxGetCurrent(&context) == CUDA_SUCCESS, "current context");
    std::array<cudaStream_t, 2> streams{};
    std::array<void *, 3> outputs{};
    for (auto &stream : streams)
      require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "create stream");
    for (auto &output : outputs)
      require(cudaMalloc(&output, 64) == cudaSuccess, "allocate caller output");
    {
      auto first = jp2::pool::lookup_default();
      auto second = jp2::pool::lookup_default();
      require(first.has_value() && second.has_value(), "acquire defaults");
      // The public contract fixes aggregate capacities and lazy decoder growth.
      const auto lazy = first->info();
      require(lazy.device_resource.hard_capacity_bytes == std::numeric_limits<std::size_t>::max() &&
              lazy.device_resource.record_capacity == 256 &&
              lazy.pinned_resource.hard_capacity_bytes == (64ULL << 20) &&
              lazy.pinned_resource.record_capacity == 128 && lazy.warmed_lanes == 0,
              "default aggregate configuration");
      auto source = jp2::source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k");
      const std::array<cugeo_raster_window, 1> windows{{{sizeof(cugeo_raster_window), 0, 0, 0, 4, 4}}};
      cugeo_raster_jpeg2000_batch_output_v1 output{};
      output.abi_size = sizeof(output);
      output.dtype = CUGEO_RASTER_SAMPLE_UINT8;
      output.layout = CUGEO_RASTER_LAYOUT_BIP;
      output.request_count = 1;
      output.width = output.height = output.bands = 4;
      output.batch_stride_bytes = output.extent_bytes = 64;
      output.row_stride_bytes = 16;
      output.pixel_stride_bytes = 4;
      output.band_stride_bytes = 1;
      cugeo_raster_jpeg2000_batch_options_v1 options{};
      options.abi_size = sizeof(options);
      options.context = reinterpret_cast<uintptr_t>(context);
      options.max_compressed_bytes = 1 << 20;
      for (const auto &[preparation_handle, execution_handle] :
           std::array<std::pair<cudaStream_t, cudaStream_t>, 3>{{
               {streams[0], streams[1]}, {nullptr, nullptr}, {streams[1], nullptr}}}) {
        const cugeo::raster::cuda_context_ref current(reinterpret_cast<uintptr_t>(context));
        const cugeo::raster::cuda_stream_ref preparation_stream(reinterpret_cast<uintptr_t>(preparation_handle));
        const cugeo::raster::cuda_stream_ref execution_stream(reinterpret_cast<uintptr_t>(execution_handle));
        const auto warmed_before = second->info().warmed_states;
        jp2::prepare_options preparation(current, preparation_stream, 1 << 20);
        preparation.with_pool(*second);
        auto copied_options = preparation;
        auto decoder = jp2::prepared::create(source, copied_options);
        require(second->info().leased_states == 0 && second->info().warmed_states == warmed_before,
                "C++ preparation must not reserve or allocate a Slot");
        cugeo_raster_raster scalar{};
        scalar.abi_size = sizeof(scalar); scalar.dtype = CUGEO_RASTER_UINT8;
        scalar.width = scalar.height = scalar.bands = 4;
        scalar.data = outputs[2]; scalar.extent_bytes = 64;
        scalar.row_stride_bytes = 16; scalar.pixel_stride_bytes = 4; scalar.band_stride_bytes = 1;
        jp2::selection requested(0, cugeo::raster::window(0, 0, 4, 4));
        auto work = decoder.enqueue(requested, scalar, execution_stream);
        require(work.has_value() && second->info().leased_states == 1, "C++ shared scalar admission");
        decoder.close();
        work->wait();
        require(second->info().leased_states == 1, "C++ scalar wait keeps Slot");
        work->close();
        require(second->info().leased_states == 0, "C++ scalar close returns Slot");
      }
      output.data = outputs[0];
      options.stream = reinterpret_cast<uintptr_t>(streams[0]);
      auto a = first->submit(source, windows, output, options);
      require(a.pending.has_value(), "first bank");
      first->close();
      output.data = outputs[1];
      options.stream = reinterpret_cast<uintptr_t>(streams[1]);
      auto b = second->submit(source, windows, output, options);
      require(b.pending.has_value(), "second bank after other public close");
      output.data = outputs[2];
      auto busy = second->submit(source, windows, output, options);
      require(!busy.pending && busy.available.has_value(), "both banks share bounded authority");
      source.close();
      jp2::pool::shutdown_default();
      second->close();
      busy.available->wait();
      static_cast<void>(a.pending->query());
      a.pending->complete();
      b.pending->complete();
      a.pending->close();
      b.pending->close();
      busy.available->close();
      std::ifstream input("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip", std::ios::binary);
      const std::vector<unsigned char> oracle((std::istreambuf_iterator<char>(input)), {});
      require(oracle.size() == 98 * 130 * 4, "GDAL oracle is required");
      for (std::size_t index = 0; index < 3; ++index) {
        std::array<unsigned char, 64> pixels{};
        require(cudaMemcpy(pixels.data(), outputs[index], pixels.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "read completed pixels");
        for (std::size_t y = 0; y < 4; ++y)
          for (std::size_t x = 0; x < 4; ++x)
            for (std::size_t c = 0; c < 4; ++c)
              require(pixels[(y * 4 + x) * 4 + c] == oracle[(y * 130 + x) * 4 + c], "GDAL exact pixel mismatch");
      }
      bool terminal = false;
      try { static_cast<void>(jp2::pool::lookup_default()); }
      catch (const cugeo::raster::error &error) {
        terminal = error.code() == cugeo::raster::error_code::invalid_argument;
      }
      require(terminal, "default shutdown must leave a tombstone");
    }
    for (auto output : outputs) require(cudaFree(output) == cudaSuccess, "free caller output");
    for (auto stream : streams) require(cudaStreamDestroy(stream) == cudaSuccess, "destroy caller stream");
    std::cout << "public C++ pool close/shutdown/pending/availability and exact GDAL pixels passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

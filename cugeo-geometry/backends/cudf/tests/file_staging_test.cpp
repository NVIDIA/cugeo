// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "file_staging.hpp"
#include "support/host_io.hpp"
#include <cugeo_geometry_cuda_test_support/interposer.hpp>
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <numeric>

namespace {
using cugeo::geometry::cuda::test_support::StreamGate;
using cugeo::geometry::cudf::detail::FileStager;
std::atomic<StreamGate*> ordering_gate{};
std::atomic<cudaStream_t> ordered_stream{};
void check(bool value, char const* message) {
  if (!value) throw std::runtime_error(message);
}
void cuda(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }
struct Ordering {
  StreamGate gate;
  explicit Ordering(cudaStream_t stream) : gate(stream) {
    check(gate.wait_entered(), "the prior stream work reached its gate");
    ordered_stream = stream;
    ordering_gate = &gate;
  }
  ~Ordering() { gate.open(); ordering_gate = nullptr; ordered_stream = nullptr; }
};
class Source final : public ::cudf::io::datasource {
 public:
  explicit Source(bool direct) : direct_(direct), bytes_(32) {
    std::iota(bytes_.begin(), bytes_.end(), std::uint8_t{1});
  }
  size_t size() const override { return bytes_.size(); }
  bool supports_device_read() const override { return direct_; }
  std::unique_ptr<buffer> host_read(size_t, size_t) override {
    throw std::runtime_error("unexpected allocating source read");
  }
  size_t host_read(size_t offset, size_t count, std::uint8_t* out) override {
    check(offset <= size() && count <= size() - offset, "source read bounds");
    std::memcpy(out, bytes_.data() + offset, count);
    return count;
  }
  size_t device_read(size_t offset, size_t count, std::uint8_t* out,
                     ::cuda::stream_ref) override {
    if (auto* gate = ordering_gate.load())
      check(!gate->held(), "external write preceded required stream work");
    check(offset <= size() && count <= size() - offset, "device source bounds");
    cuda(cudaMemcpyAsync(out, bytes_.data() + offset, count, cudaMemcpyHostToDevice, io_.value()));
    cuda(cudaStreamSynchronize(io_.value()));
    return count;
  }
  std::vector<std::uint8_t> const& bytes() const { return bytes_; }
 private:
  bool direct_;
  std::vector<std::uint8_t> bytes_;
  rmm::cuda_stream io_;
};
void disjoint() {
  rmm::cuda_stream stream;
  rmm::mr::cuda_memory_resource resource;
  rmm::device_buffer out(32, ::cuda::stream_ref{stream}, resource);
  Source source(true);
  FileStager stager(source, 16, false, ::cuda::stream_ref{stream}, "disjoint staging", FileStager::Destination::disjoint);
  auto* data = static_cast<std::uint8_t*>(out.data());
  {
    Ordering prior(stream.value());
    stager.copy(0, 16, data);
    check(!prior.gate.expired(), "initial destination ordering completed");
  }
  StreamGate unrelated(stream.value());
  check(unrelated.wait_entered(), "unrelated work reached the gate");
  stager.copy(16, 16, data + 16);
  unrelated.open();
  stager.finish();
  auto values = cugeo::geometry::cudf::test::download(data, 32, stream.value());
  check(!unrelated.expired(), "disjoint writes must not wait on unrelated stream work");
  check(values == source.bytes(), "complete disjoint staging bytes");
}
void reused(bool direct) {
  rmm::cuda_stream stream;
  rmm::mr::cuda_memory_resource resource;
  rmm::device_buffer out(16, ::cuda::stream_ref{stream}, resource);
  Source source(direct);
  FileStager stager(source, 16, false, ::cuda::stream_ref{stream}, "reused staging", FileStager::Destination::reused);
  auto* data = static_cast<std::uint8_t*>(out.data());
  stager.copy(0, 16, data);
  if (direct) {
    Ordering reader(stream.value());
    stager.copy(16, 16, data);
    check(!reader.gate.expired(), "reused destination ordering completed");
  } else {
    stager.copy(16, 16, data);
    stager.copy(0, 16, data);
    stager.copy(16, 16, data);
  }
  stager.finish();
  auto values = cugeo::geometry::cudf::test::download(data, 16, stream.value());
  check(std::equal(values.begin(), values.end(), source.bytes().begin() + 16), "complete reused staging bytes");
}
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
  if (stream == ordered_stream.load())
    if (auto* gate = ordering_gate.load()) gate->open();
  return cugeo::geometry::cuda::test_support::next_symbol<decltype(&cudaStreamSynchronize)>("cudaStreamSynchronize")(stream);
}
int main() try {
  disjoint(); reused(true); reused(false);
  std::cout << "PASS disjoint/prior-work/reused/host-staging ordering and complete bytes\n";
  return 0;
} catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
